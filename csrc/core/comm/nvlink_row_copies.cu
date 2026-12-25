// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// 1Cat-vLLM — L1 exchange of a prompt's rows by the copy engines (SM70).
//
// A layer step of a long prompt exchanges its rows twice: the partial sums go
// to the rank that owns a row, and the finished rows go to all ranks. In both,
// the pair of cards with a single NVLink sets the pace (21 to 24 GB/s), and
// with kernels that load from and store to the peers no SM computes meanwhile:
// a fifth of the time of a 4,096 token chunk on four V100s.
//
// Here the copy engines carry the rows. A call queues the copies behind the
// work that is on the caller's stream and returns, so the stream goes on with
// other rows; `onecat_comm_rows_wait` later holds the stream until the peers'
// rows are in. The stream waits on a word of memory that the peer's copy stream
// writes behind its copy (a stream memory operation), so no kernel spins and no
// SM is taken.
//
// One slot is one exchange in flight. Its counter runs on the host, the same on
// every rank, because the ranks make the same calls in the same order.
#include <cuda.h>
#include <dlfcn.h>

#include <algorithm>

#include "comm/nvlink_comm_common.cuh"

namespace onecat::comm {

namespace {

struct StreamWordApi {
  decltype(&cuStreamWriteValue32) write = nullptr;
  decltype(&cuStreamWaitValue32) wait = nullptr;
};

// Null where the driver has none.
const StreamWordApi* stream_word_api() {
  static const StreamWordApi api = [] {
    StreamWordApi a;
    if (void* lib = dlopen("libcuda.so.1", RTLD_LAZY | RTLD_LOCAL)) {
      a.write = reinterpret_cast<decltype(a.write)>(
          dlsym(lib, "cuStreamWriteValue32_v2"));
      a.wait = reinterpret_cast<decltype(a.wait)>(
          dlsym(lib, "cuStreamWaitValue32_v2"));
    }
    return a;
  }();
  return api.write != nullptr && api.wait != nullptr ? &api : nullptr;
}

constexpr int32_t kOwnRowsThreads = 256;
constexpr int32_t kOwnRowsBlocksPerSm = 2;
constexpr int32_t kOwnRowsMaxVecs = 1024;  // hidden_size <= 8192

// The squares are added as in nvlink_prefill_sandwich.cu and rmsnorm.cu.
__device__ __forceinline__ float sum_sq_in_order(uint4 h) {
  const float2 f0 = __half22float2(u32_to_half2(h.x));
  const float2 f1 = __half22float2(u32_to_half2(h.y));
  const float2 f2 = __half22float2(u32_to_half2(h.z));
  const float2 f3 = __half22float2(u32_to_half2(h.w));
  float s = fmaf(f0.x, f0.x, f0.y * f0.y);
  s = fmaf(f1.x, f1.x, s);
  s = fmaf(f1.y, f1.y, s);
  s = fmaf(f2.x, f2.x, s);
  s = fmaf(f2.y, f2.y, s);
  s = fmaf(f3.x, f3.x, s);
  return fmaf(f3.y, f3.y, s);
}

// Steps 1 and 2 of p2p_prefill_sandwich_norm_fp16_kernel on rows that are all
// in this card's memory: `part[r]` are rank r's partial sums of the own rows,
// `out` the place of the own rows in the hidden buffer (`out` == part[self]).
template <int WORLD_SIZE>
__global__
__launch_bounds__(kOwnRowsThreads, kOwnRowsBlocksPerSm) void sandwich_norm_own_rows_kernel(
    const uint4* __restrict__ part0, const uint4* __restrict__ part1,
    const uint4* __restrict__ part2, const uint4* __restrict__ part3,
    uint4* out, uint4* __restrict__ residual, const uint4* __restrict__ post_w,
    const uint4* __restrict__ next_w, int32_t rows, int32_t hidden_size,
    float post_eps, float next_eps, float post_bias, float next_bias) {
  static_assert(WORLD_SIZE == 2 || WORLD_SIZE == 4);
  __shared__ uint4 s_row[kOwnRowsMaxVecs];
  __shared__ float s_sum1[32];
  __shared__ float s_sum2[32];
  constexpr int kT = kOwnRowsThreads;
  const int tid = static_cast<int>(threadIdx.x);
  const int vecs = hidden_size >> 3;
  const float hd = static_cast<float>(hidden_size);
  for (int32_t row = static_cast<int32_t>(blockIdx.x); row < rows;
       row += static_cast<int32_t>(gridDim.x)) {
    const size_t at = static_cast<size_t>(row) * static_cast<size_t>(vecs);
    float sum_sq = 0.0f;
    for (int i = tid; i < vecs; i += kT) {
      const uint4 v0 = ld_global_cv_v4_u32(part0 + at + i);
      const uint4 v1 = ld_global_cv_v4_u32(part1 + at + i);
      uint4 sum;
      if constexpr (WORLD_SIZE == 2) {
        sum = ll_ar_sum2<true>(v0, v1);
      } else {
        const uint4 v2 = ld_global_cv_v4_u32(part2 + at + i);
        const uint4 v3 = ld_global_cv_v4_u32(part3 + at + i);
        sum = ll_ar_sum4<true>(v0, v1, v2, v3);
      }
      s_row[i] = sum;
      sum_sq += sum_sq_in_order(sum);
    }
    const float post_rms =
        rsqrtf(fast_block_reduce_sum(sum_sq, s_sum1) / hd + post_eps);
    sum_sq = 0.0f;
    for (int i = tid; i < vecs; i += kT) {
      const uint4 update =
          norm_scale_u4(s_row[i], __ldg(post_w + i), post_rms, post_bias);
      const uint4 r = ll_ar_sum2<true>(update, residual[at + i]);
      residual[at + i] = r;
      s_row[i] = r;
      sum_sq += sum_sq_in_order(r);
    }
    const float next_rms =
        rsqrtf(fast_block_reduce_sum(sum_sq, s_sum2) / hd + next_eps);
    for (int i = tid; i < vecs; i += kT) {
      st_cs_v4_u32(out + at + i, norm_scale_u4(s_row[i], __ldg(next_w + i),
                                               next_rms, next_bias));
    }
    __syncthreads();
  }
}

// The rows that rank `r` owns of `num_rows`.
struct Share {
  int32_t first = 0;
  int32_t rows = 0;
};
Share share_of(int32_t r, int32_t world_size, int32_t num_rows) {
  const int32_t per_rank = (num_rows + world_size - 1) / world_size;
  const int32_t first = std::min(r * per_rank, num_rows);
  return {first, std::min(per_rank, num_rows - first)};
}

// Where the partial sums of rank `from` lie in the staging rows of rank `at`.
int32_t stage_place(int32_t from, int32_t at) {
  return from < at ? from : from - 1;
}

OnecatStatus unsupported(const char* call, const char* why) {
  detail::set_last_error("%s: %s", call, why);
  return ONECAT_ERR_UNSUPPORTED;
}

// What every call checks; `*rank` is the caller's side of the copies.
OnecatStatus enter(OnecatComm comm, int32_t slot, const char* call,
                   RowCopies::Rank** rank) {
  if (!comm || slot < 0 || slot >= RowCopies::kSlots) {
    detail::set_last_error("%s: invalid arg", call);
    return ONECAT_ERR_INVALID_ARG;
  }
  if (comm->backend != CommBackend::LOCAL_P2P || !comm->p2p_group ||
      comm->p2p_group->row_copies.rank[comm->rank].flags == nullptr) {
    return unsupported(call, "onecat_comm_rows_prepare has not been called");
  }
  *rank = &comm->p2p_group->row_copies.rank[comm->rank];
  return ONECAT_OK;
}

// Queues `rows_of(p)` for every peer p behind the work on `stream`.
template <typename Copies>
OnecatStatus start_copies(OnecatComm comm, int32_t slot, const char* call,
                          OnecatStream stream, const Copies& copies) {
  auto& g = *comm->p2p_group;
  const int32_t self = comm->rank;
  RowCopies::Rank& me = g.row_copies.rank[self];
  const StreamWordApi* api = stream_word_api();
  detail::ScopedDevice sd(comm->device_id);
  ONECAT_CUDA_CHECK(sd.err);
  const uint32_t gen = __atomic_add_fetch(&me.gen[slot], 1u, __ATOMIC_RELEASE);
  ONECAT_CUDA_CHECK(cudaEventRecord(me.ready, detail::unwrap_stream(stream)));
  for (int32_t k = 1; k < g.world_size; ++k) {
    const int32_t p = (self + k) % g.world_size;
    const cudaStream_t to = me.to[p];
    ONECAT_CUDA_CHECK(cudaStreamWaitEvent(to, me.ready, 0));
    const RowCopies::Piece piece = copies(p);
    if (piece.bytes > 0) {
      ONECAT_CUDA_CHECK(cudaMemcpyAsync(piece.dst, piece.src, piece.bytes,
                                        cudaMemcpyDeviceToDevice, to));
    }
    ONECAT_CUDA_CHECK(cudaEventRecord(me.sent[slot][p], to));
    const CUdeviceptr flag = reinterpret_cast<CUdeviceptr>(
        g.row_copies.rank[p].flags + slot * kMaxP2PRanks + self);
    if (api->write(to, flag, gen, CU_STREAM_WRITE_VALUE_DEFAULT) !=
        CUDA_SUCCESS) {
      detail::set_last_error("%s: cuStreamWriteValue32 failed", call);
      return ONECAT_ERR_CUDA;
    }
  }
  return ONECAT_OK;
}

}  // namespace

void RowCopies::release_rank(int32_t r) {
  Rank& me = rank[r];
  for (cudaStream_t& s : me.to) {
    if (s) (void)cudaStreamDestroy(s);
    s = nullptr;
  }
  if (me.release) (void)cudaStreamDestroy(me.release);
  if (me.ready) (void)cudaEventDestroy(me.ready);
  for (auto& slot : me.sent) {
    for (cudaEvent_t& e : slot) {
      if (e) (void)cudaEventDestroy(e);
      e = nullptr;
    }
  }
  if (me.flags) (void)cudaFree(me.flags);
  me.release = nullptr;
  me.ready = nullptr;
  me.flags = nullptr;
}

// Lets every stream go that waits for a rank which will not come: the words get
// values far ahead of the counters.
void RowCopies::abort(const int32_t* device_ids, int32_t world_size) {
  const StreamWordApi* api = stream_word_api();
  for (int32_t r = 0; api != nullptr && r < world_size; ++r) {
    Rank& me = rank[r];
    if (me.flags == nullptr) continue;
    detail::ScopedDevice sd(device_ids[r]);
    for (int32_t s = 0; s < kSlots; ++s) {
      const uint32_t ahead =
          __atomic_load_n(&me.gen[s], __ATOMIC_ACQUIRE) + 0x40000000u;
      for (int32_t p = 0; p < world_size; ++p) {
        (void)api->write(
            me.release,
            reinterpret_cast<CUdeviceptr>(me.flags + s * kMaxP2PRanks + p),
            ahead, CU_STREAM_WRITE_VALUE_DEFAULT);
      }
    }
  }
}

}  // namespace onecat::comm

extern "C" OnecatStatus onecat_comm_rows_prepare(OnecatComm comm) {
  using namespace onecat::comm;
  static constexpr const char* kCall = "onecat_comm_rows_prepare";
  if (!comm) {
    onecat::detail::set_last_error("%s: invalid arg", kCall);
    return ONECAT_ERR_INVALID_ARG;
  }
  if (comm->backend != CommBackend::LOCAL_P2P || !comm->p2p_group ||
      !comm->has_nvlink_p2p ||
      (comm->p2p_group->world_size != 2 && comm->p2p_group->world_size != 4)) {
    return unsupported(kCall,
                       "requires 2 or 4 ranks with full-mesh NVLink P2P");
  }
  if (stream_word_api() == nullptr) {
    return unsupported(kCall, "the driver has no stream memory operations");
  }
  auto& g = *comm->p2p_group;
  RowCopies::Rank& me = g.row_copies.rank[comm->rank];
  onecat::detail::ScopedDevice sd(comm->device_id);
  ONECAT_CUDA_CHECK(sd.err);
  if (me.flags == nullptr) {
    constexpr size_t kBytes =
        sizeof(uint32_t) * RowCopies::kSlots * kMaxP2PRanks;
    ONECAT_CUDA_CHECK(
        cudaStreamCreateWithFlags(&me.release, cudaStreamNonBlocking));
    ONECAT_CUDA_CHECK(
        cudaEventCreateWithFlags(&me.ready, cudaEventDisableTiming));
    for (int32_t p = 0; p < g.world_size; ++p) {
      if (p == comm->rank) continue;
      ONECAT_CUDA_CHECK(
          cudaStreamCreateWithFlags(&me.to[p], cudaStreamNonBlocking));
      for (auto& slot : me.sent) {
        ONECAT_CUDA_CHECK(
            cudaEventCreateWithFlags(&slot[p], cudaEventDisableTiming));
      }
    }
    uint32_t* flags = nullptr;
    ONECAT_CUDA_CHECK(cudaMalloc(&flags, kBytes));
    if (const cudaError_t err = cudaMemsetAsync(flags, 0, kBytes, me.release);
        err != cudaSuccess ||
        cudaStreamSynchronize(me.release) != cudaSuccess) {
      (void)cudaFree(flags);
      ONECAT_CUDA_CHECK(err != cudaSuccess ? err : cudaErrorUnknown);
    }
    me.flags = flags;
  }
  // The peers' words are there once every rank is here.
  if (!g.gather_barrier.arrive_and_wait(g.world_size)) {
    onecat::detail::set_last_error("%s: the group was aborted", kCall);
    return ONECAT_ERR_COMM;
  }
  return ONECAT_OK;
}

extern "C" OnecatStatus onecat_comm_rows_to_owners(
    OnecatComm comm, int32_t slot, const void* src, size_t src_offset,
    void* stage, size_t stage_offset, int32_t num_rows, size_t row_bytes,
    OnecatStream stream) {
  using namespace onecat::comm;
  static constexpr const char* kCall = "onecat_comm_rows_to_owners";
  RowCopies::Rank* me = nullptr;
  if (const OnecatStatus st = enter(comm, slot, kCall, &me); st != ONECAT_OK) {
    return st;
  }
  if (!src || !stage || num_rows <= 0 || row_bytes == 0) {
    onecat::detail::set_last_error("%s: invalid arg", kCall);
    return ONECAT_ERR_INVALID_ARG;
  }
  const void* unused0[kMaxP2PRanks] = {};
  void* stages[kMaxP2PRanks] = {};
  void* unused2[kMaxP2PRanks] = {};
  if (!p2p_exchange_3ptrs_cached(comm, stage, stage, stage,
                                 /*allow_barrier=*/true, unused0, stages,
                                 unused2)) {
    onecat::detail::set_last_error("%s: no peer buffers", kCall);
    return ONECAT_ERR_INTERNAL;
  }
  const int32_t W = comm->p2p_group->world_size;
  const size_t per_rank = static_cast<size_t>((num_rows + W - 1) / W);
  return start_copies(comm, slot, kCall, stream, [&](int32_t p) {
    const Share its = share_of(p, W, num_rows);
    return RowCopies::Piece{
        static_cast<const uint8_t*>(src) + src_offset +
            static_cast<size_t>(its.first) * row_bytes,
        static_cast<uint8_t*>(stages[p]) + stage_offset +
            static_cast<size_t>(stage_place(comm->rank, p)) * per_rank *
                row_bytes,
        static_cast<size_t>(its.rows) * row_bytes};
  });
}

extern "C" OnecatStatus onecat_comm_rows_to_all(OnecatComm comm, int32_t slot,
                                                void* buf, size_t offset,
                                                int32_t num_rows,
                                                size_t row_bytes,
                                                OnecatStream stream) {
  using namespace onecat::comm;
  static constexpr const char* kCall = "onecat_comm_rows_to_all";
  RowCopies::Rank* me = nullptr;
  if (const OnecatStatus st = enter(comm, slot, kCall, &me); st != ONECAT_OK) {
    return st;
  }
  if (!buf || num_rows <= 0 || row_bytes == 0) {
    onecat::detail::set_last_error("%s: invalid arg", kCall);
    return ONECAT_ERR_INVALID_ARG;
  }
  const void* unused0[kMaxP2PRanks] = {};
  void* bufs[kMaxP2PRanks] = {};
  void* unused2[kMaxP2PRanks] = {};
  if (!p2p_exchange_3ptrs_cached(comm, buf, buf, buf, /*allow_barrier=*/true,
                                 unused0, bufs, unused2)) {
    onecat::detail::set_last_error("%s: no peer buffers", kCall);
    return ONECAT_ERR_INTERNAL;
  }
  const Share mine =
      share_of(comm->rank, comm->p2p_group->world_size, num_rows);
  const size_t at = offset + static_cast<size_t>(mine.first) * row_bytes;
  return start_copies(comm, slot, kCall, stream, [&](int32_t p) {
    return RowCopies::Piece{static_cast<const uint8_t*>(buf) + at,
                            static_cast<uint8_t*>(bufs[p]) + at,
                            static_cast<size_t>(mine.rows) * row_bytes};
  });
}

extern "C" OnecatStatus onecat_comm_rows_wait(OnecatComm comm, int32_t slot,
                                              OnecatStream stream) {
  using namespace onecat::comm;
  static constexpr const char* kCall = "onecat_comm_rows_wait";
  RowCopies::Rank* me = nullptr;
  if (const OnecatStatus st = enter(comm, slot, kCall, &me); st != ONECAT_OK) {
    return st;
  }
  onecat::detail::ScopedDevice sd(comm->device_id);
  ONECAT_CUDA_CHECK(sd.err);
  const cudaStream_t cs = onecat::detail::unwrap_stream(stream);
  const uint32_t gen = me->gen[slot];
  for (int32_t p = 0; p < comm->p2p_group->world_size; ++p) {
    if (p == comm->rank) continue;
    // The own rows must be on their way too before anything overwrites them.
    ONECAT_CUDA_CHECK(cudaStreamWaitEvent(cs, me->sent[slot][p], 0));
    if (stream_word_api()->wait(
            cs,
            reinterpret_cast<CUdeviceptr>(me->flags + slot * kMaxP2PRanks + p),
            gen, CU_STREAM_WAIT_VALUE_GEQ) != CUDA_SUCCESS) {
      onecat::detail::set_last_error("%s: cuStreamWaitValue32 failed", kCall);
      return ONECAT_ERR_CUDA;
    }
  }
  return ONECAT_OK;
}

extern "C" OnecatStatus onecat_comm_sandwich_norm_own_rows_fp16(
    OnecatComm comm, const OnecatCommSandwichNormDesc* desc, const void* stage,
    OnecatStream stream) {
  using namespace onecat::comm;
  static constexpr const char* kCall =
      "onecat_comm_sandwich_norm_own_rows_fp16";
  if (!comm || !desc || !stage || !desc->hidden_inout ||
      !desc->residual_inout || !desc->post_norm_weight ||
      !desc->next_norm_weight || desc->num_tokens < 0 ||
      desc->hidden_size <= 0) {
    onecat::detail::set_last_error("%s: invalid arg", kCall);
    return ONECAT_ERR_INVALID_ARG;
  }
  const int32_t W = comm->world_size;
  const uintptr_t bits = reinterpret_cast<uintptr_t>(desc->hidden_inout) |
                         reinterpret_cast<uintptr_t>(desc->residual_inout) |
                         reinterpret_cast<uintptr_t>(desc->post_norm_weight) |
                         reinterpret_cast<uintptr_t>(desc->next_norm_weight) |
                         reinterpret_cast<uintptr_t>(stage);
  if ((W != 2 && W != 4) || desc->recv_only || desc->k16_output != nullptr ||
      (desc->hidden_size & 7) != 0 ||
      (desc->hidden_size >> 3) > kOwnRowsMaxVecs || (bits & 15u) != 0u) {
    return unsupported(kCall, "unsupported shape/alignment");
  }
  const int32_t self = comm->rank;
  const Share mine = share_of(self, W, desc->num_tokens);
  if (mine.rows <= 0) return ONECAT_OK;
  onecat::detail::ScopedDevice sd(comm->device_id);
  ONECAT_CUDA_CHECK(sd.err);
  int32_t sms = 0;
  if (const OnecatStatus st =
          query_onecat_stream_sm_count(comm->device_id, stream, &sms);
      st != ONECAT_OK) {
    return st;
  }
  const size_t vecs = static_cast<size_t>(desc->hidden_size >> 3);
  const size_t off = static_cast<size_t>(mine.first) * vecs;
  const size_t per_rank = static_cast<size_t>((desc->num_tokens + W - 1) / W);
  uint4* own = static_cast<uint4*>(desc->hidden_inout) + off;
  const uint4* part[4] = {};
  for (int32_t r = 0; r < W; ++r) {
    part[r] = r == self ? own
                        : static_cast<const uint4*>(stage) +
                              static_cast<size_t>(stage_place(r, self)) *
                                  per_rank * vecs;
  }
  const int32_t blocks = std::max<int32_t>(
      1, std::min<int32_t>(mine.rows, kOwnRowsBlocksPerSm * std::max(sms, 1)));
  const auto kernel = W == 4 ? &sandwich_norm_own_rows_kernel<4>
                             : &sandwich_norm_own_rows_kernel<2>;
  kernel<<<blocks, kOwnRowsThreads, 0, onecat::detail::unwrap_stream(stream)>>>(
      part[0], part[1], part[2], part[3], own,
      static_cast<uint4*>(desc->residual_inout) + off,
      static_cast<const uint4*>(desc->post_norm_weight),
      static_cast<const uint4*>(desc->next_norm_weight), mine.rows,
      desc->hidden_size, desc->post_eps, desc->next_eps,
      desc->post_gemma_style ? 1.0f : 0.0f,
      desc->next_gemma_style ? 1.0f : 0.0f);
  ONECAT_CUDA_CHECK(cudaGetLastError());
  return ONECAT_OK;
}
