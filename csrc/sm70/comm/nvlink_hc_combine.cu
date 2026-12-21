// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.0.0 — L1 1-Stage Sentinel-Push AR + HC Combine + GemmaRMSNorm
// (+ Optional Next-Sublayer Injection Dot) for SM70 TP2/TP4.
//
// Fuses:
//   1. 1-stage zero-barrier sentinel-push AllReduce of `block_partial` [M, H] FP16
//      in exact canonical rank order (0..W-1) -> FP16
//   2. 4-branch HyperConnection residual combine:
//      `out_hyper[m, j, :] = clamp_fp16(x_residual[m, j, :] + block_out[m, :] * 2*sigmoid(inj[m, j]/4))`
//   3. Optional per-branch GemmaRMSNorm `(1 + w)` -> `out_normed[m, j, :]`
//   4. Optional next-sublayer injection dot `out_normed @ next_w_inj^T` -> `out_next_inj[m, 0..3]` FP16
//
// 1 CTA per token (M CTAs for 1 <= M <= 64, ZERO idle CTAs), kHidden / 8 threads/CTA
// (256T for H=2048, 320T for H=2560), 100% CUDA-Graph-capture safe via GPU-resident
// `tbl->push_gen` ping-pong slot.
// SILICON HYGIENE: Zero local-memory spill (lmem == 0), <= 64 regs, 100% AOT sm_70.

#include "comm/nvlink_comm_common.cuh"

namespace onecat::comm {

namespace {

static __device__ __forceinline__ float hc_fast_sigmoid_f32(float x) {
  return 1.0f / (1.0f + __expf(-x));
}

static __device__ __forceinline__ float hc_clamp_fp16_f32(float x) {
  return fminf(fmaxf(x, -65504.0f), 65504.0f);
}

static __device__ __forceinline__ void hc_prefetch_l2(const void* ptr) {
  asm volatile("prefetch.global.L2 [%0];" : : "l"(ptr));
}

static __device__ __forceinline__ float hc_warp_reduce_sum(float val) {
#pragma unroll
  for (int mask = 16; mask > 0; mask >>= 1) {
    val += __shfl_xor_sync(0xFFFFFFFFu, val, mask);
  }
  return val;
}

// 1-barrier XOR-butterfly block sum reduction (bit-exact with hc_mix.cu
// `onecat::sm70::block_reduce_sum<kWarps>`).
template <int kWarps>
static __device__ __forceinline__ float hc_block_reduce_sum_xor(float val,
                                                                float* smem) {
  const int lane = static_cast<int>(threadIdx.x) & 31;
  const int warp = static_cast<int>(threadIdx.x) >> 5;
  val = hc_warp_reduce_sum(val);
  if (lane == 0) {
    smem[warp] = val;
  }
  __syncthreads();
  float total = (lane < kWarps) ? smem[lane] : 0.0f;
  return hc_warp_reduce_sum(total);
}

// Canonical rank-order (0..W-1) FP32->FP16 reduction of 16B FP16 vectors.
template <int WORLD_SIZE>
static __device__ __forceinline__ uint4 hc_canon_reduce_fp16_u4(
    int self, uint4 own_v, uint4 v1, uint4 v2, uint4 v3) {
  float a0, a1, a2, a3, a4, a5, a6, a7;
  if constexpr (WORLD_SIZE == 2) {
    const uint4 r0 = (self == 0) ? own_v : v1;
    const uint4 r1 = (self == 0) ? v1 : own_v;
    unpack_u4_to_f8(r0, a0, a1, a2, a3, a4, a5, a6, a7);
    add_u4_to_f8(r1, a0, a1, a2, a3, a4, a5, a6, a7);
  } else {
    uint4 r0, r1, r2, r3;
    if (self == 0) {
      r0 = own_v; r1 = v1; r2 = v2; r3 = v3;
    } else if (self == 1) {
      r0 = v3; r1 = own_v; r2 = v1; r3 = v2;
    } else if (self == 2) {
      r0 = v2; r1 = v3; r2 = own_v; r3 = v1;
    } else {
      r0 = v1; r1 = v2; r2 = v3; r3 = own_v;
    }
    unpack_u4_to_f8(r0, a0, a1, a2, a3, a4, a5, a6, a7);
    add_u4_to_f8(r1, a0, a1, a2, a3, a4, a5, a6, a7);
    add_u4_to_f8(r2, a0, a1, a2, a3, a4, a5, a6, a7);
    add_u4_to_f8(r3, a0, a1, a2, a3, a4, a5, a6, a7);
  }
  return pack_f8_to_u4(a0, a1, a2, a3, a4, a5, a6, a7);
}

struct CommHcCombineArgs {
  const __half* x_residual;
  const __half* block_partial;
  const __half* inj_logits;
  const __half* norm_w;
  const __half* next_w_inj;
  __half* out_hyper;
  __half* out_normed;
  __half* out_next_inj;
  float eps;
  int32_t self;
};

template <int WORLD_SIZE, int kHidden, bool kHasNorm, bool kPerBranchWeight,
          bool kHasNextInj>
__global__ __launch_bounds__(
    kHidden / 8, kHasNextInj ? 2 : ((kHidden == 2048) ? 4 : 3)) void
p2p_allreduce_push_hc_combine_rms_norm_fp16_kernel(
    const P2PDevTable* __restrict__ tbl, CommHcCombineArgs args) {
  static_assert(WORLD_SIZE == 2 || WORLD_SIZE == 4,
                "1-stage sentinel push supports WORLD_SIZE 2 or 4");
  static_assert(kHidden == 2048 || kHidden == 2560,
                "HC combine push supports H in {2048, 2560}");
  static_assert(!kHasNextInj || kHasNorm,
                "next_w_inj requires RMSNorm output");

  constexpr int kThreads = kHidden / 8;
  constexpr int kWarps = kThreads / 32;
  constexpr size_t kChanStrideU4 = kPushMaxElems >> 3;

  __shared__ float s_reduce[4][kWarps];
  __shared__ float s_inj[4][kWarps];

  const uint32_t gen = ld_global_cv_u32(tbl->push_gen) + 1u;
  const uint32_t slot = gen & 1u;

  const int32_t tok = static_cast<int32_t>(blockIdx.x);
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int self = args.self;

  const size_t row_u4 = static_cast<size_t>(tok) * static_cast<size_t>(kThreads);
  const int p1 = (WORLD_SIZE == 2) ? (self ^ 1) : ((self + 1) & 3);
  const int p2 = (WORLD_SIZE == 4) ? ((self + 2) & 3) : 0;
  const int p3 = (WORLD_SIZE == 4) ? ((self + 3) & 3) : 0;

  // 1. Load local partial, escape 0x7F7F sentinel, and immediately push to peer(s).
  const uint4* partial_u4 =
      reinterpret_cast<const uint4*>(args.block_partial) + row_u4;
  const uint4 own_esc = push_escape_sentinel_u4(__ldg(partial_u4 + tid));

  uint4* peer1_tx = static_cast<uint4*>(tbl->push_buf[slot][p1]) +
                    static_cast<size_t>(self) * kChanStrideU4 + row_u4;
  st_volatile_v4_u32(peer1_tx + tid, own_esc);
  if constexpr (WORLD_SIZE == 4) {
    uint4* peer2_tx = static_cast<uint4*>(tbl->push_buf[slot][p2]) +
                      static_cast<size_t>(self) * kChanStrideU4 + row_u4;
    uint4* peer3_tx = static_cast<uint4*>(tbl->push_buf[slot][p3]) +
                      static_cast<size_t>(self) * kChanStrideU4 + row_u4;
    st_volatile_v4_u32(peer2_tx + tid, own_esc);
    st_volatile_v4_u32(peer3_tx + tid, own_esc);
  }

  // 2. Overlap ALL 4 local HBM2 branch loads & SFU sigmoid ops behind peer P2P flight:
  //    - Load all 4 cur_inj_logits (safe if out_next_inj aliases inj_logits!)
  //    - Preload all 4 x_residual branches (rv0..rv3) and branch-0/shared norm_w into registers
  //    - Prefetch per-branch norm_w[1..3] / next_w_inj into L2 while BAR1 push traverses PCIe.
  const int64_t inj_base = static_cast<int64_t>(tok) * 4;
  const float w_inj0 =
      2.0f * hc_fast_sigmoid_f32(__half2float(__ldg(args.inj_logits + inj_base + 0)) * 0.25f);
  const float w_inj1 =
      2.0f * hc_fast_sigmoid_f32(__half2float(__ldg(args.inj_logits + inj_base + 1)) * 0.25f);
  const float w_inj2 =
      2.0f * hc_fast_sigmoid_f32(__half2float(__ldg(args.inj_logits + inj_base + 2)) * 0.25f);
  const float w_inj3 =
      2.0f * hc_fast_sigmoid_f32(__half2float(__ldg(args.inj_logits + inj_base + 3)) * 0.25f);

  const int64_t tok_hyper_off = static_cast<int64_t>(tok) * 4 * kHidden;
  uint4 h0_u4 = __ldg(
      reinterpret_cast<const uint4*>(args.x_residual + tok_hyper_off) + tid);
  uint4 h1_u4 = __ldg(
      reinterpret_cast<const uint4*>(args.x_residual + tok_hyper_off + kHidden) + tid);
  uint4 h2_u4 = __ldg(
      reinterpret_cast<const uint4*>(args.x_residual + tok_hyper_off + 2 * kHidden) + tid);
  uint4 h3_u4 = __ldg(
      reinterpret_cast<const uint4*>(args.x_residual + tok_hyper_off + 3 * kHidden) + tid);

  uint4 wv0 = make_uint4(0u, 0u, 0u, 0u);
  if constexpr (kHasNorm) {
    wv0 = __ldg(reinterpret_cast<const uint4*>(args.norm_w) + tid);
    if constexpr (kPerBranchWeight) {
      hc_prefetch_l2(reinterpret_cast<const uint4*>(args.norm_w + kHidden) + tid);
      hc_prefetch_l2(reinterpret_cast<const uint4*>(args.norm_w + 2 * kHidden) + tid);
      hc_prefetch_l2(reinterpret_cast<const uint4*>(args.norm_w + 3 * kHidden) + tid);
    }
    if constexpr (kHasNextInj) {
      constexpr int64_t kTotalCols = 4LL * kHidden;
      hc_prefetch_l2(reinterpret_cast<const uint4*>(args.next_w_inj + 0 * kTotalCols) + tid);
      hc_prefetch_l2(reinterpret_cast<const uint4*>(args.next_w_inj + 1 * kTotalCols) + tid);
      hc_prefetch_l2(reinterpret_cast<const uint4*>(args.next_w_inj + 2 * kTotalCols) + tid);
      hc_prefetch_l2(reinterpret_cast<const uint4*>(args.next_w_inj + 3 * kTotalCols) + tid);
    }
  } else {
    (void)wv0;
  }

  // 3. Poll peer mailbox(es), immediately reset sentinel to 0x7F7F, and reduce
  //    in canonical rank order (0..W-1) -> exact FP16 block_out.
  uint4* self_rx = static_cast<uint4*>(tbl->push_buf[slot][self]);
  uint4 v1 = make_uint4(0u, 0u, 0u, 0u);
  uint4 v2 = make_uint4(0u, 0u, 0u, 0u);
  uint4 v3 = make_uint4(0u, 0u, 0u, 0u);
  p2p_recv_peers_and_reset_u4<WORLD_SIZE>(self_rx, p1, p2, p3, row_u4, tid, v1,
                                          v2, v3);
  const uint4 blk_u4 =
      hc_canon_reduce_fp16_u4<WORLD_SIZE>(self, own_esc, v1, v2, v3);

  // 4. Compute all 4 HC residual combines, store out_hyper, and accumulate
  //    sum-of-squares for all 4 branches before ONE SINGLE __syncthreads()!
  float b0, b1, b2, b3, b4, b5, b6, b7;
  unpack_u4_to_f8(blk_u4, b0, b1, b2, b3, b4, b5, b6, b7);

  auto combine_branch = [&](uint4& hv, float w_inj, int br) -> float {
    float r0, r1, r2, r3, r4, r5, r6, r7;
    unpack_u4_to_f8(hv, r0, r1, r2, r3, r4, r5, r6, r7);
    hv = pack_f8_to_u4(
        hc_clamp_fp16_f32(fmaf(b0, w_inj, r0)),
        hc_clamp_fp16_f32(fmaf(b1, w_inj, r1)),
        hc_clamp_fp16_f32(fmaf(b2, w_inj, r2)),
        hc_clamp_fp16_f32(fmaf(b3, w_inj, r3)),
        hc_clamp_fp16_f32(fmaf(b4, w_inj, r4)),
        hc_clamp_fp16_f32(fmaf(b5, w_inj, r5)),
        hc_clamp_fp16_f32(fmaf(b6, w_inj, r6)),
        hc_clamp_fp16_f32(fmaf(b7, w_inj, r7)));
    const int64_t row_off = tok_hyper_off + static_cast<int64_t>(br) * kHidden;
    *(reinterpret_cast<uint4*>(args.out_hyper + row_off) + tid) = hv;
    if constexpr (kHasNorm) {
      float f0, f1, f2, f3, f4, f5, f6, f7;
      unpack_u4_to_f8(hv, f0, f1, f2, f3, f4, f5, f6, f7);
      float ss = fmaf(f0, f0, fmaf(f1, f1, fmaf(f2, f2, f3 * f3)));
      return fmaf(f4, f4, fmaf(f5, f5, fmaf(f6, f6, fmaf(f7, f7, ss))));
    }
    return 0.0f;
  };

  float ss0 = combine_branch(h0_u4, w_inj0, 0);
  float ss1 = combine_branch(h1_u4, w_inj1, 1);
  float ss2 = combine_branch(h2_u4, w_inj2, 2);
  float ss3 = combine_branch(h3_u4, w_inj3, 3);

  float inj0 = 0.0f, inj1 = 0.0f, inj2 = 0.0f, inj3 = 0.0f;
  if constexpr (kHasNorm) {
    const int lane = tid & 31;
    const int warp = tid >> 5;
    ss0 = hc_warp_reduce_sum(ss0);
    ss1 = hc_warp_reduce_sum(ss1);
    ss2 = hc_warp_reduce_sum(ss2);
    ss3 = hc_warp_reduce_sum(ss3);
    if (lane == 0) {
      s_reduce[0][warp] = ss0;
      s_reduce[1][warp] = ss1;
      s_reduce[2][warp] = ss2;
      s_reduce[3][warp] = ss3;
    }
    __syncthreads();
    p2p_commit_push_gen_post_barrier(tbl, gen);

    constexpr float kInvH = 1.0f / static_cast<float>(kHidden);
    const float inv0 = rsqrtf(
        hc_warp_reduce_sum((lane < kWarps) ? s_reduce[0][lane] : 0.0f) * kInvH +
        args.eps);
    const float inv1 = rsqrtf(
        hc_warp_reduce_sum((lane < kWarps) ? s_reduce[1][lane] : 0.0f) * kInvH +
        args.eps);
    const float inv2 = rsqrtf(
        hc_warp_reduce_sum((lane < kWarps) ? s_reduce[2][lane] : 0.0f) * kInvH +
        args.eps);
    const float inv3 = rsqrtf(
        hc_warp_reduce_sum((lane < kWarps) ? s_reduce[3][lane] : 0.0f) * kInvH +
        args.eps);

    auto norm_branch = [&](uint4 hv, float inv_rms, int br) {
      const int64_t row_off = tok_hyper_off + static_cast<int64_t>(br) * kHidden;
      const uint4 wv =
          (!kPerBranchWeight || br == 0)
              ? wv0
              : __ldg(reinterpret_cast<const uint4*>(
                          args.norm_w + static_cast<int64_t>(br) * kHidden) +
                      tid);
      float f0, f1, f2, f3, f4, f5, f6, f7;
      float w0, w1, w2, w3, w4, w5, w6, w7;
      unpack_u4_to_f8(hv, f0, f1, f2, f3, f4, f5, f6, f7);
      unpack_u4_to_f8(wv, w0, w1, w2, w3, w4, w5, w6, w7);
      const uint4 n_u4 = pack_f8_to_u4(
          f0 * inv_rms * (1.0f + w0), f1 * inv_rms * (1.0f + w1),
          f2 * inv_rms * (1.0f + w2), f3 * inv_rms * (1.0f + w3),
          f4 * inv_rms * (1.0f + w4), f5 * inv_rms * (1.0f + w5),
          f6 * inv_rms * (1.0f + w6), f7 * inv_rms * (1.0f + w7));
      *(reinterpret_cast<uint4*>(args.out_normed + row_off) + tid) = n_u4;
      if constexpr (kHasNextInj) {
        constexpr int64_t kTotalCols = 4LL * kHidden;
        float n0, n1, n2, n3, n4, n5, n6, n7;
        unpack_u4_to_f8(n_u4, n0, n1, n2, n3, n4, n5, n6, n7);
        const int64_t br_col = static_cast<int64_t>(br) * kHidden;
        auto dot_row = [&](int r_idx, float& acc) {
          const uint4 iv = __ldg(
              reinterpret_cast<const uint4*>(
                  args.next_w_inj + static_cast<int64_t>(r_idx) * kTotalCols + br_col) +
              tid);
          float i0, i1, i2, i3, i4, i5, i6, i7;
          unpack_u4_to_f8(iv, i0, i1, i2, i3, i4, i5, i6, i7);
          acc = fmaf(n0, i0, fmaf(n1, i1, fmaf(n2, i2, fmaf(n3, i3, acc))));
          acc = fmaf(n4, i4, fmaf(n5, i5, fmaf(n6, i6, fmaf(n7, i7, acc))));
        };
        dot_row(0, inj0);
        dot_row(1, inj1);
        dot_row(2, inj2);
        dot_row(3, inj3);
      }
    };

    norm_branch(h0_u4, inv0, 0);
    norm_branch(h1_u4, inv1, 1);
    norm_branch(h2_u4, inv2, 2);
    norm_branch(h3_u4, inv3, 3);
  } else {
    __syncthreads();
    p2p_commit_push_gen_post_barrier(tbl, gen);
  }

  if constexpr (kHasNextInj) {
    const int32_t lane = tid & 31;
    const int32_t warp = tid >> 5;
    inj0 = hc_warp_reduce_sum(inj0);
    inj1 = hc_warp_reduce_sum(inj1);
    inj2 = hc_warp_reduce_sum(inj2);
    inj3 = hc_warp_reduce_sum(inj3);
    if (lane == 0) {
      s_inj[0][warp] = inj0;
      s_inj[1][warp] = inj1;
      s_inj[2][warp] = inj2;
      s_inj[3][warp] = inj3;
    }
    __syncthreads();
    if (tid < 4) {
      float tot = 0.0f;
#pragma unroll
      for (int w = 0; w < kWarps; ++w) {
        tot += s_inj[tid][w];
      }
      args.out_next_inj[inj_base + tid] = __float2half_rn(tot);
    }
  } else {
    (void)inj0;
    (void)inj1;
    (void)inj2;
    (void)inj3;
  }
}

template <int WORLD_SIZE, int kHidden>
void launch_hc_combine_push_dispatch(
    const P2PDevTable* tbl, const CommHcCombineArgs& args, int32_t num_tokens,
    bool has_norm, bool per_branch_weight, bool has_next_inj,
    cudaStream_t cu_stream) {
  constexpr int kThreads = kHidden / 8;
  const unsigned int grid = static_cast<unsigned int>(num_tokens);
  if (!has_norm) {
    p2p_allreduce_push_hc_combine_rms_norm_fp16_kernel<WORLD_SIZE, kHidden,
                                                       false, false, false>
        <<<grid, kThreads, 0, cu_stream>>>(tbl, args);
  } else if (!has_next_inj) {
    if (per_branch_weight) {
      p2p_allreduce_push_hc_combine_rms_norm_fp16_kernel<WORLD_SIZE, kHidden,
                                                         true, true, false>
          <<<grid, kThreads, 0, cu_stream>>>(tbl, args);
    } else {
      p2p_allreduce_push_hc_combine_rms_norm_fp16_kernel<WORLD_SIZE, kHidden,
                                                         true, false, false>
          <<<grid, kThreads, 0, cu_stream>>>(tbl, args);
    }
  } else {
    if (per_branch_weight) {
      p2p_allreduce_push_hc_combine_rms_norm_fp16_kernel<WORLD_SIZE, kHidden,
                                                         true, true, true>
          <<<grid, kThreads, 0, cu_stream>>>(tbl, args);
    } else {
      p2p_allreduce_push_hc_combine_rms_norm_fp16_kernel<WORLD_SIZE, kHidden,
                                                         true, false, true>
          <<<grid, kThreads, 0, cu_stream>>>(tbl, args);
    }
  }
}

template <int WORLD_SIZE, int kHidden>
void preload_hc_combine_for_dim() {
  cudaFuncAttributes attr{};
  (void)cudaFuncGetAttributes(
      &attr,
      p2p_allreduce_push_hc_combine_rms_norm_fp16_kernel<WORLD_SIZE, kHidden,
                                                         false, false, false>);
  (void)cudaFuncGetAttributes(
      &attr,
      p2p_allreduce_push_hc_combine_rms_norm_fp16_kernel<WORLD_SIZE, kHidden,
                                                         true, false, false>);
  (void)cudaFuncGetAttributes(
      &attr,
      p2p_allreduce_push_hc_combine_rms_norm_fp16_kernel<WORLD_SIZE, kHidden,
                                                         true, true, false>);
  (void)cudaFuncGetAttributes(
      &attr,
      p2p_allreduce_push_hc_combine_rms_norm_fp16_kernel<WORLD_SIZE, kHidden,
                                                         true, false, true>);
  (void)cudaFuncGetAttributes(
      &attr,
      p2p_allreduce_push_hc_combine_rms_norm_fp16_kernel<WORLD_SIZE, kHidden,
                                                         true, true, true>);
}

}  // namespace

void preload_comm_hc_combine_module(int world_size) {
  if (world_size == 2) {
    preload_hc_combine_for_dim<2, 2048>();
    preload_hc_combine_for_dim<2, 2560>();
  } else if (world_size == 4) {
    preload_hc_combine_for_dim<4, 2048>();
    preload_hc_combine_for_dim<4, 2560>();
  }
}

}  // namespace onecat::comm

extern "C" OnecatStatus onecat_comm_1stage_push_hc_combine_rms_norm_fp16(
    OnecatComm comm, const OnecatCommHcCombineDesc* desc, OnecatStream stream) {
  if (!comm || !desc || desc->num_tokens < 0) {
    onecat::detail::set_last_error(
        "onecat_comm_1stage_push_hc_combine_rms_norm_fp16: invalid arg");
    return ONECAT_ERR_INVALID_ARG;
  }
  if (desc->num_tokens == 0) {
    return ONECAT_OK;
  }
  if (!desc->x_residual || !desc->block_partial || !desc->inj_logits ||
      !desc->out_hyper) {
    onecat::detail::set_last_error(
        "onecat_comm_1stage_push_hc_combine_rms_norm_fp16: null required ptr");
    return ONECAT_ERR_INVALID_ARG;
  }
  const bool has_norm = (desc->norm_w != nullptr || desc->out_normed != nullptr);
  if (has_norm && (!desc->norm_w || !desc->out_normed)) {
    onecat::detail::set_last_error(
        "onecat_comm_1stage_push_hc_combine_rms_norm_fp16: incomplete norm args");
    return ONECAT_ERR_INVALID_ARG;
  }
  const bool has_next_inj =
      (desc->next_w_inj != nullptr || desc->out_next_inj != nullptr);
  if (has_next_inj && (!desc->next_w_inj || !desc->out_next_inj || !has_norm)) {
    onecat::detail::set_last_error(
        "onecat_comm_1stage_push_hc_combine_rms_norm_fp16: incomplete next_inj args");
    return ONECAT_ERR_INVALID_ARG;
  }

  if (comm->backend != onecat::comm::CommBackend::LOCAL_P2P ||
      !comm->p2p_group || !comm->p2p_group->all_p2p) {
    onecat::detail::set_last_error(
        "onecat_comm_1stage_push_hc_combine_rms_norm_fp16: requires full-mesh P2P");
    return ONECAT_ERR_UNSUPPORTED;
  }

  auto& g = *comm->p2p_group;
  const int W = g.world_size;
  const int32_t hc_count = (desc->hc_count > 0) ? desc->hc_count : 4;
  const int32_t hidden_size = (desc->hidden_size > 0) ? desc->hidden_size : 2048;
  const size_t total_elems =
      static_cast<size_t>(desc->num_tokens) * static_cast<size_t>(hidden_size);
  const uintptr_t ptr_bits =
      reinterpret_cast<uintptr_t>(desc->x_residual) |
      reinterpret_cast<uintptr_t>(desc->block_partial) |
      reinterpret_cast<uintptr_t>(desc->out_hyper) |
      (has_norm ? (reinterpret_cast<uintptr_t>(desc->norm_w) |
                   reinterpret_cast<uintptr_t>(desc->out_normed))
                : 0u) |
      (has_next_inj ? reinterpret_cast<uintptr_t>(desc->next_w_inj) : 0u);

  if ((W != 2 && W != 4) || hc_count != 4 ||
      (hidden_size != 2048 && hidden_size != 2560) || desc->num_tokens > 64 ||
      total_elems > onecat::comm::kPushMaxElems || (ptr_bits & 15u) != 0u) {
    onecat::detail::set_last_error(
        "onecat_comm_1stage_push_hc_combine_rms_norm_fp16: unsupported shape/alignment");
    return ONECAT_ERR_UNSUPPORTED;
  }

  onecat::detail::ScopedDevice sd(comm->device_id);
  ONECAT_CUDA_CHECK(sd.err);
  cudaStream_t cu_stream = onecat::detail::unwrap_stream(stream);
  const onecat::comm::P2PDevTable* tbl = g.dev_tables[comm->rank];

  const onecat::comm::CommHcCombineArgs args{
      static_cast<const __half*>(desc->x_residual),
      static_cast<const __half*>(desc->block_partial),
      static_cast<const __half*>(desc->inj_logits),
      static_cast<const __half*>(desc->norm_w),
      static_cast<const __half*>(desc->next_w_inj),
      static_cast<__half*>(desc->out_hyper),
      static_cast<__half*>(desc->out_normed),
      static_cast<__half*>(desc->out_next_inj),
      desc->eps,
      comm->rank};

  if (W == 2) {
    if (hidden_size == 2048) {
      onecat::comm::launch_hc_combine_push_dispatch<2, 2048>(
          tbl, args, desc->num_tokens, has_norm, desc->per_branch_weight,
          has_next_inj, cu_stream);
    } else {
      onecat::comm::launch_hc_combine_push_dispatch<2, 2560>(
          tbl, args, desc->num_tokens, has_norm, desc->per_branch_weight,
          has_next_inj, cu_stream);
    }
  } else {
    if (hidden_size == 2048) {
      onecat::comm::launch_hc_combine_push_dispatch<4, 2048>(
          tbl, args, desc->num_tokens, has_norm, desc->per_branch_weight,
          has_next_inj, cu_stream);
    } else {
      onecat::comm::launch_hc_combine_push_dispatch<4, 2560>(
          tbl, args, desc->num_tokens, has_norm, desc->per_branch_weight,
          has_next_inj, cu_stream);
    }
  }

  ONECAT_CUDA_CHECK(cudaGetLastError());
  return ONECAT_OK;
}
