// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// 1CatRT V2 — CUDA-Graph-Safe Shared-Host-RAM RS + Residual + RMSNorm + AG for Host-Mapped PCIe.
//
// Exploits shared pinned host memory on PCIE_HOST_MAPPED (TP4/TP8, M=16..128):
//   Phase 1: Write only non-owned (W-1)/W partial rows to own stage_in[slot][self]  (D2H = 0.75 B)
//   Phase 2: Reduce own 1/W rows from peers' stage_in + own HBM, write ONE copy of
//            reduced sum to own stage_out[slot][self], and run Residual+RMSNorm     (H2D = 0.75 B, D2H = 0.25 B)
//   Phase 3: Read peers' (W-1)/W reduced sums from peers' stage_out and run
//            Residual+RMSNorm locally in registers                                   (H2D = 0.75 B)
// Total PCIe traffic on TP4: 1.00 B D2H + 1.50 B H2D = 2.50 B (vs 4.00 B OneShot -> 2x less H2D!).
// Maintains bit-identical replicated residual_inout & hidden_inout on every rank, <= 16 CTAs
// (Green-Context safe), 100% CUDA-Graph capturable, and 0 B local memory spill (lmem == 0).
#include "comm/nvlink_comm_common.cuh"

namespace onecat::comm {

namespace {

// Block-strided ownership: block `b` exclusively processes tokens `tok = b + k * gridDim.x`
// across all 3 phases, with rank `owner = k % WORLD_SIZE`. Because per-block p2p_block_barrier
// synchronizes block `b` strictly with peer block `b`, every read in Phase 2/3 is guaranteed
// to see Phase 1/2 writes from the exact same peer block `b`.
template <int WORLD_SIZE>
__global__ __launch_bounds__(512, 1) void p2p_host_rs_norm_ag_fp16_kernel(
    const P2PDevTable* __restrict__ tbl, __half* __restrict__ hidden_inout,
    __half* __restrict__ residual_inout, const __half* __restrict__ norm_weight,
    float eps, bool gemma_style, int32_t num_tokens, int32_t hidden_size,
    int self) {
  static_assert(WORLD_SIZE == 4 || WORLD_SIZE == 8,
                "p2p_host_rs_norm_ag_fp16_kernel supports WORLD_SIZE 4 or 8");
  const uint32_t gen = ld_global_cv_u32(tbl->local_gen) + 1u;
  const uint32_t slot = gen & 1u;

  const int vec_h = hidden_size >> 3;
  const float weight_bias = gemma_style ? 1.0f : 0.0f;
  const int G = static_cast<int>(gridDim.x);
  const int b = static_cast<int>(blockIdx.x);

  uint4* const hidden_v = reinterpret_cast<uint4*>(hidden_inout);
  uint4* const res_v = (residual_inout != nullptr)
                           ? reinterpret_cast<uint4*>(residual_inout)
                           : nullptr;
  const uint4* const weight_v = reinterpret_cast<const uint4*>(norm_weight);
  uint4* const self_in = reinterpret_cast<uint4*>(tbl->stage_in[slot][self]);
  uint4* const self_out = reinterpret_cast<uint4*>(tbl->stage_out[slot][self]);

  // Phase 1: Write non-owned (W-1)/W partial rows to own pinned host stage_in[slot][self].
  for (int tok = b, k = 0; tok < num_tokens; tok += G, ++k) {
    if ((k & (WORLD_SIZE - 1)) == self) continue;
    const size_t row_u4 = static_cast<size_t>(tok) * static_cast<size_t>(vec_h);
    for (int i = static_cast<int>(threadIdx.x); i < vec_h; i += static_cast<int>(blockDim.x)) {
      st_cs_v4_u32(self_in + row_u4 + i, hidden_v[row_u4 + i]);
    }
  }

  p2p_block_barrier<WORLD_SIZE>(tbl, tbl->ready_flags[slot], self, WORLD_SIZE, gen);

  // Phase 2: Reduce own 1/W rows in symmetric FP32 order, fuse FP32 residual add before a single
  // FP16 rounding (100% bit-exact to p2p_allreduce_rms_norm_fp16_kernel), publish 1 copy of
  // `out_h` to own stage_out[slot][self], and finish RMSNorm in registers.
  for (int tok = b, k = 0; tok < num_tokens; tok += G, ++k) {
    if ((k & (WORLD_SIZE - 1)) != self) continue;
    const size_t row_u4 = static_cast<size_t>(tok) * static_cast<size_t>(vec_h);
    uint4* const h_row = hidden_v + row_u4;
    uint4* const r_row = (res_v != nullptr) ? (res_v + row_u4) : nullptr;
    uint4* const mid_row = (r_row != nullptr) ? r_row : h_row;

    uint4 reg_x0 = make_uint4(0u, 0u, 0u, 0u);
    uint4 reg_x1 = make_uint4(0u, 0u, 0u, 0u);
    float sum_sq = 0.0f;

    for (int i = static_cast<int>(threadIdx.x), iter = 0; i < vec_h;
         i += static_cast<int>(blockDim.x), ++iter) {
      float a0, a1, a2, a3, a4, a5, a6, a7;
      p2p_load_reduce_fp16_v4<WORLD_SIZE>(tbl->stage_in[slot], row_u4 + i, self,
                                          WORLD_SIZE, h_row[i], a0, a1, a2, a3,
                                          a4, a5, a6, a7);
      if (r_row != nullptr) {
        add_u4_to_f8(r_row[i], a0, a1, a2, a3, a4, a5, a6, a7);
      }
      const uint4 out_h = pack_f8_to_u4(a0, a1, a2, a3, a4, a5, a6, a7);
      // Publish exact single-rounded post-residual FP16 once to shared host RAM for peers.
      st_cs_v4_u32(self_out + row_u4 + i, out_h);
      if (r_row != nullptr) {
        r_row[i] = out_h;
      } else if (iter >= 2) {
        h_row[i] = out_h;
      }
      if (iter == 0) reg_x0 = out_h;
      if (iter == 1) reg_x1 = out_h;
      sum_sq += sum_sq_u4(out_h);
    }

    const float total_sum_sq = block_reduce_sum(sum_sq);
    const float inv_rms = rsqrtf(total_sum_sq / static_cast<float>(hidden_size) + eps);

    for (int i = static_cast<int>(threadIdx.x), iter = 0; i < vec_h;
         i += static_cast<int>(blockDim.x), ++iter) {
      const uint4 x_u4 = (iter == 0) ? reg_x0 : ((iter == 1) ? reg_x1 : mid_row[i]);
      h_row[i] = norm_scale_u4(x_u4, __ldg(weight_v + i), inv_rms, weight_bias);
    }
  }

  p2p_block_barrier<WORLD_SIZE>(tbl, tbl->gather_flags[slot], self, WORLD_SIZE, gen);

  // Phase 3: Read peers' single-rounded post-residual `out_h` from shared host stage_out,
  // mirror into local `residual_inout`, and finish RMSNorm in registers (zero residual HBM read!).
  for (int tok = b, k = 0; tok < num_tokens; tok += G, ++k) {
    const int owner = k & (WORLD_SIZE - 1);
    if (owner == self) continue;
    const size_t row_u4 = static_cast<size_t>(tok) * static_cast<size_t>(vec_h);
    const uint4* const owner_out = reinterpret_cast<const uint4*>(tbl->stage_out[slot][owner]);
    uint4* const h_row = hidden_v + row_u4;
    uint4* const r_row = (res_v != nullptr) ? (res_v + row_u4) : nullptr;
    uint4* const mid_row = (r_row != nullptr) ? r_row : h_row;

    uint4 reg_x0 = make_uint4(0u, 0u, 0u, 0u);
    uint4 reg_x1 = make_uint4(0u, 0u, 0u, 0u);
    float sum_sq = 0.0f;

    for (int i = static_cast<int>(threadIdx.x), iter = 0; i < vec_h;
         i += static_cast<int>(blockDim.x), ++iter) {
      const uint4 out_h = ld_global_cv_v4_u32(owner_out + row_u4 + i);
      if (r_row != nullptr) {
        r_row[i] = out_h;
      } else if (iter >= 2) {
        h_row[i] = out_h;
      }
      if (iter == 0) reg_x0 = out_h;
      if (iter == 1) reg_x1 = out_h;
      sum_sq += sum_sq_u4(out_h);
    }

    const float total_sum_sq = block_reduce_sum(sum_sq);
    const float inv_rms = rsqrtf(total_sum_sq / static_cast<float>(hidden_size) + eps);

    for (int i = static_cast<int>(threadIdx.x), iter = 0; i < vec_h;
         i += static_cast<int>(blockDim.x), ++iter) {
      const uint4 x_u4 = (iter == 0) ? reg_x0 : ((iter == 1) ? reg_x1 : mid_row[i]);
      h_row[i] = norm_scale_u4(x_u4, __ldg(weight_v + i), inv_rms, weight_bias);
    }
  }

  p2p_commit_generation(tbl, gen);
}

inline int32_t choose_pcie_norm_threads(int32_t hidden_size) noexcept {
  const int32_t vec_h = hidden_size >> 3;
  if (vec_h <= 128) return 128;
  if (vec_h <= 256) return 256;
  return 512;
}

}  // namespace

OnecatStatus launch_pcie_host_rs_norm_ag_fp16(
    OnecatComm comm, void* hidden_inout, void* residual_inout,
    const void* norm_weight, float eps, bool gemma_style, int32_t num_tokens,
    int32_t hidden_size, OnecatStream stream) {
  auto& g = *comm->p2p_group;
  const int W = g.world_size;
  if (W != 4 && W != 8) return ONECAT_ERR_UNSUPPORTED;

  detail::ScopedDevice sd(comm->device_id);
  ONECAT_CUDA_CHECK(sd.err);
  int32_t stream_sms = 0;
  const OnecatStatus sms_st =
      query_onecat_stream_sm_count(comm->device_id, stream, &stream_sms);
  if (sms_st != ONECAT_OK) return sms_st;
  cudaStream_t cu_stream = detail::unwrap_stream(stream);
  const P2PDevTable* tbl = g.dev_tables[comm->rank];
  const int self = comm->rank;

  // Choose grid <= min(16, stream_sms) (Green-Context safe) with balanced per-rank ownership.
  const int32_t grid = std::max<int32_t>(
      1, std::min<int32_t>(std::min<int32_t>(16, stream_sms), num_tokens / W));
  const int32_t threads = choose_pcie_norm_threads(hidden_size);
  if (W == 4) {
    p2p_host_rs_norm_ag_fp16_kernel<4><<<grid, threads, 0, cu_stream>>>(
        tbl, static_cast<__half*>(hidden_inout), static_cast<__half*>(residual_inout),
        static_cast<const __half*>(norm_weight), eps, gemma_style, num_tokens,
        hidden_size, self);
  } else {
    p2p_host_rs_norm_ag_fp16_kernel<8><<<grid, threads, 0, cu_stream>>>(
        tbl, static_cast<__half*>(hidden_inout), static_cast<__half*>(residual_inout),
        static_cast<const __half*>(norm_weight), eps, gemma_style, num_tokens,
        hidden_size, self);
  }
  ONECAT_CUDA_CHECK(cudaGetLastError());
  return ONECAT_OK;
}

// Fused Host-Mapped PCIe RS+AG + HC Combine + Per-Branch Gemma RMSNorm (H=2048, HC=4, W=4/8).
// Keeps reduced block_out in a single uint4 register per thread across all 4 branches (zero d_hidden roundtrip).
static __device__ __forceinline__ void hc_combine_branch_h2048(
    const uint4* __restrict__ x_res_v, const uint4 bo,
    const __half* __restrict__ inj_logits, const __half* __restrict__ norm_w,
    uint4* __restrict__ out_hyper_v, uint4* __restrict__ out_normed_v,
    int32_t tok, float eps, bool per_branch_weight, float s_w[8]) {
  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const __half2* bh = reinterpret_cast<const __half2*>(&bo);
  const float2 bf0 = __half22float2(bh[0]);
  const float2 bf1 = __half22float2(bh[1]);
  const float2 bf2 = __half22float2(bh[2]);
  const float2 bf3 = __half22float2(bh[3]);

#pragma unroll
  for (int br = 0; br < 4; ++br) {
    const size_t stream_idx = static_cast<size_t>(tok) * 4u + static_cast<size_t>(br);
    const float inj_v = __half2float(__ldg(inj_logits + stream_idx)) * 0.25f;
    const float w_inj = 2.0f / (1.0f + expf(-inj_v));
    const size_t row_u4 = stream_idx * 256u + static_cast<size_t>(tid);
    const uint4 xr = __ldg(x_res_v + row_u4);
    const __half2* xh = reinterpret_cast<const __half2*>(&xr);
    const float2 xf0 = __half22float2(xh[0]);
    const float2 xf1 = __half22float2(xh[1]);
    const float2 xf2 = __half22float2(xh[2]);
    const float2 xf3 = __half22float2(xh[3]);

    __half2 oh_reg[4];
    float vf[8];
    const __half h0 = __float2half_rn(fmaf(w_inj, bf0.x, xf0.x));
    const __half h1 = __float2half_rn(fmaf(w_inj, bf0.y, xf0.y));
    const __half h2 = __float2half_rn(fmaf(w_inj, bf1.x, xf1.x));
    const __half h3 = __float2half_rn(fmaf(w_inj, bf1.y, xf1.y));
    const __half h4 = __float2half_rn(fmaf(w_inj, bf2.x, xf2.x));
    const __half h5 = __float2half_rn(fmaf(w_inj, bf2.y, xf2.y));
    const __half h6 = __float2half_rn(fmaf(w_inj, bf3.x, xf3.x));
    const __half h7 = __float2half_rn(fmaf(w_inj, bf3.y, xf3.y));
    oh_reg[0] = __halves2half2(h0, h1);
    oh_reg[1] = __halves2half2(h2, h3);
    oh_reg[2] = __halves2half2(h4, h5);
    oh_reg[3] = __halves2half2(h6, h7);
    out_hyper_v[row_u4] = *reinterpret_cast<const uint4*>(oh_reg);

    if (out_normed_v != nullptr && norm_w != nullptr) {
      vf[0] = __half2float(h0); vf[1] = __half2float(h1);
      vf[2] = __half2float(h2); vf[3] = __half2float(h3);
      vf[4] = __half2float(h4); vf[5] = __half2float(h5);
      vf[6] = __half2float(h6); vf[7] = __half2float(h7);
      float sq = 0.0f;
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        sq = fmaf(vf[i * 2 + 0], vf[i * 2 + 0],
                  fmaf(vf[i * 2 + 1], vf[i * 2 + 1], sq));
      }
#pragma unroll
      for (int off = 16; off > 0; off >>= 1) {
        sq += __shfl_xor_sync(0xffffffffu, sq, off);
      }
      if (lane == 0) s_w[warp] = sq;
      __syncthreads();
      float sum = 0.0f;
#pragma unroll
      for (int w = 0; w < 8; ++w) sum += s_w[w];
      const float rstd = rsqrtf(sum * (1.0f / 2048.0f) + eps);
      const __half* nw =
          per_branch_weight ? (norm_w + static_cast<size_t>(br) * 2048u) : norm_w;
      const uint4 nw_v = __ldg(reinterpret_cast<const uint4*>(nw) + tid);
      const __half2* nwh = reinterpret_cast<const __half2*>(&nw_v);
      __half2 on_reg[4];
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        const float2 wf = __half22float2(nwh[i]);
        on_reg[i] = __halves2half2(
            __float2half_rn(vf[i * 2 + 0] * rstd * (1.0f + wf.x)),
            __float2half_rn(vf[i * 2 + 1] * rstd * (1.0f + wf.y)));
      }
      out_normed_v[row_u4] = *reinterpret_cast<const uint4*>(on_reg);
      __syncthreads();
    }
  }
}

template <int WORLD_SIZE>
__global__ __launch_bounds__(256, 2) void p2p_host_oneshot_hc_combine_h2048_fp16_kernel(
    const P2PDevTable* __restrict__ tbl, const uint4* __restrict__ partial_v,
    const uint4* __restrict__ x_res_v, const __half* __restrict__ inj_logits,
    const __half* __restrict__ norm_w, uint4* __restrict__ out_hyper_v,
    uint4* __restrict__ out_normed_v, int32_t num_tokens, float eps,
    bool per_branch_weight, int self) {
  static_assert(WORLD_SIZE == 2 || WORLD_SIZE == 4 || WORLD_SIZE == 8);
  __shared__ float s_w[8];
  const uint32_t gen = ld_global_cv_u32(tbl->local_gen) + 1u;
  const uint32_t slot = gen & 1u;
  const int G = static_cast<int>(gridDim.x);
  const int b = static_cast<int>(blockIdx.x);
  const int tid = static_cast<int>(threadIdx.x);

  uint4* const self_in = reinterpret_cast<uint4*>(tbl->stage_in[slot][self]);

  // Phase 1: push own partial rows to stage_in[slot][self] (posted non-temporal PCIe write).
  for (int tok = b; tok < num_tokens; tok += G) {
    const size_t row_u4 = static_cast<size_t>(tok) * 256u + static_cast<size_t>(tid);
    st_cs_v4_u32(self_in + row_u4, partial_v[row_u4]);
  }

  // Single PCIe barrier per block (each block b owns tok = b, b+G, ... across all ranks).
  p2p_block_barrier<WORLD_SIZE>(tbl, tbl->ready_flags[slot], self, WORLD_SIZE, gen);

  // Phase 2: read (W-1) peer rows + own partial, reduce in symmetric FP32 order,
  // and fuse all 4 HC branches + RMSNorm directly from registers (0 HBM roundtrip).
  for (int tok = b; tok < num_tokens; tok += G) {
    const size_t row_u4 = static_cast<size_t>(tok) * 256u + static_cast<size_t>(tid);
    float a0, a1, a2, a3, a4, a5, a6, a7;
    p2p_load_reduce_fp16_v4<WORLD_SIZE>(tbl->stage_in[slot], row_u4, self,
                                        WORLD_SIZE, partial_v[row_u4],
                                        a0, a1, a2, a3, a4, a5, a6, a7);
    const uint4 bo = pack_f8_to_u4(a0, a1, a2, a3, a4, a5, a6, a7);
    hc_combine_branch_h2048(x_res_v, bo, inj_logits, norm_w, out_hyper_v,
                            out_normed_v, tok, eps, per_branch_weight, s_w);
  }

  p2p_commit_generation(tbl, gen);
}

template <int WORLD_SIZE>
__global__ __launch_bounds__(256, 2) void p2p_host_rs_hc_combine_h2048_fp16_kernel(
    const P2PDevTable* __restrict__ tbl, const uint4* __restrict__ partial_v,
    const uint4* __restrict__ x_res_v, const __half* __restrict__ inj_logits,
    const __half* __restrict__ norm_w, uint4* __restrict__ out_hyper_v,
    uint4* __restrict__ out_normed_v, int32_t num_tokens, float eps,
    bool per_branch_weight, int self) {
  static_assert(WORLD_SIZE == 4 || WORLD_SIZE == 8);
  __shared__ float s_w[8];
  const uint32_t gen = ld_global_cv_u32(tbl->local_gen) + 1u;
  const uint32_t slot = gen & 1u;
  const int G = static_cast<int>(gridDim.x);
  const int b = static_cast<int>(blockIdx.x);
  const int tid = static_cast<int>(threadIdx.x);

  uint4* const self_in = reinterpret_cast<uint4*>(tbl->stage_in[slot][self]);
  uint4* const self_out = reinterpret_cast<uint4*>(tbl->stage_out[slot][self]);

  // Phase 1: push non-owned (W-1)/W partial rows to own stage_in[slot][self].
  for (int tok = b, k = 0; tok < num_tokens; tok += G, ++k) {
    if ((k & (WORLD_SIZE - 1)) == self) continue;
    const size_t row_u4 = static_cast<size_t>(tok) * 256u + static_cast<size_t>(tid);
    st_cs_v4_u32(self_in + row_u4, partial_v[row_u4]);
  }

  p2p_block_barrier<WORLD_SIZE>(tbl, tbl->ready_flags[slot], self, WORLD_SIZE, gen);

  // Phase 2: reduce own 1/W rows, publish ONCE to stage_out[slot][self], and run HC combine+norm.
  for (int tok = b, k = 0; tok < num_tokens; tok += G, ++k) {
    if ((k & (WORLD_SIZE - 1)) != self) continue;
    const size_t row_u4 = static_cast<size_t>(tok) * 256u + static_cast<size_t>(tid);
    float a0, a1, a2, a3, a4, a5, a6, a7;
    p2p_load_reduce_fp16_v4<WORLD_SIZE>(tbl->stage_in[slot], row_u4, self,
                                        WORLD_SIZE, partial_v[row_u4],
                                        a0, a1, a2, a3, a4, a5, a6, a7);
    const uint4 bo = pack_f8_to_u4(a0, a1, a2, a3, a4, a5, a6, a7);
    st_cs_v4_u32(self_out + row_u4, bo);
    hc_combine_branch_h2048(x_res_v, bo, inj_logits, norm_w, out_hyper_v,
                            out_normed_v, tok, eps, per_branch_weight, s_w);
  }

  p2p_block_barrier<WORLD_SIZE>(tbl, tbl->gather_flags[slot], self, WORLD_SIZE, gen);

  // Phase 3: read peers reduced rows from peers stage_out[slot][owner] and run HC combine+norm.
  for (int tok = b, k = 0; tok < num_tokens; tok += G, ++k) {
    const int owner = k & (WORLD_SIZE - 1);
    if (owner == self) continue;
    const size_t row_u4 = static_cast<size_t>(tok) * 256u + static_cast<size_t>(tid);
    const uint4* const peer_out =
        reinterpret_cast<const uint4*>(tbl->stage_out[slot][owner]);
    const uint4 bo = ld_global_cv_v4_u32(peer_out + row_u4);
    hc_combine_branch_h2048(x_res_v, bo, inj_logits, norm_w, out_hyper_v,
                            out_normed_v, tok, eps, per_branch_weight, s_w);
  }

  p2p_commit_generation(tbl, gen);
}

// High-occupancy split inj_proj for 1 <= M < 32: 1 CTA per (token, branch).
__global__ __launch_bounds__(256, 2) void pcie_hc_inj_proj_hc4_split_kernel(
    const __half* __restrict__ x_normed, const __half* __restrict__ w_inj,
    __half* __restrict__ out_inj, int32_t num_tokens) {
  __shared__ float s_w[8];
  const int32_t tok = static_cast<int32_t>(blockIdx.x);
  const int32_t br = static_cast<int32_t>(blockIdx.y);
  if (tok >= num_tokens || br >= 4) return;
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t warp = tid >> 5;
  const int32_t lane = tid & 31;
  const uint4* xv = reinterpret_cast<const uint4*>(
      x_normed + static_cast<size_t>(tok) * 8192u);
  const uint4* wv = reinterpret_cast<const uint4*>(
      w_inj + static_cast<size_t>(br) * 8192u);
  float acc = 0.0f;
  for (int i = tid; i < 1024; i += 256) {
    const uint4 x = __ldg(xv + i);
    const uint4 w = __ldg(wv + i);
    const __half2* xh = reinterpret_cast<const __half2*>(&x);
    const __half2* wh = reinterpret_cast<const __half2*>(&w);
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const float2 xf = __half22float2(xh[j]);
      const float2 wf = __half22float2(wh[j]);
      acc = fmaf(xf.x, wf.x, fmaf(xf.y, wf.y, acc));
    }
  }
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) acc += __shfl_xor_sync(0xffffffffu, acc, off);
  if (lane == 0) s_w[warp] = acc;
  __syncthreads();
  if (tid == 0) {
    float sum = 0.0f;
#pragma unroll
    for (int w = 0; w < 8; ++w) sum += s_w[w];
    out_inj[static_cast<size_t>(tok) * 4u + static_cast<size_t>(br)] =
        __float2half_rn(sum);
  }
}

// Companion next_inj projection for M >= 16 when fused AR+HC combine produces out_normed.
__global__ __launch_bounds__(256, 2) void pcie_hc_inj_proj_hc4_kernel(
    const __half* __restrict__ x_normed, const __half* __restrict__ w_inj,
    __half* __restrict__ out_inj, int32_t num_tokens) {
  __shared__ float s_w[4][4][8];
  const int32_t t0 = static_cast<int32_t>(blockIdx.x) * 4;
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t warp = tid >> 5;
  const int32_t lane = tid & 31;
  const int32_t t_lim = (num_tokens - t0 < 4) ? (num_tokens - t0) : 4;
  constexpr int32_t kVec = 1024;  // 8192 / 8
  const uint4* w0 = reinterpret_cast<const uint4*>(w_inj + 0u * 8192u);
  const uint4* w1 = reinterpret_cast<const uint4*>(w_inj + 1u * 8192u);
  const uint4* w2 = reinterpret_cast<const uint4*>(w_inj + 2u * 8192u);
  const uint4* w3 = reinterpret_cast<const uint4*>(w_inj + 3u * 8192u);
  float a[4][4] = {};
  for (int i = tid; i < kVec; i += 256) {
    const uint4 vw0 = __ldg(w0 + i), vw1 = __ldg(w1 + i),
                vw2 = __ldg(w2 + i), vw3 = __ldg(w3 + i);
    const __half2* wh0 = reinterpret_cast<const __half2*>(&vw0);
    const __half2* wh1 = reinterpret_cast<const __half2*>(&vw1);
    const __half2* wh2 = reinterpret_cast<const __half2*>(&vw2);
    const __half2* wh3 = reinterpret_cast<const __half2*>(&vw3);
#pragma unroll
    for (int tm = 0; tm < 4; ++tm) {
      if (tm < t_lim) {
        const uint4 x = __ldcs(
            reinterpret_cast<const uint4*>(x_normed + static_cast<size_t>(t0 + tm) * 8192u) + i);
        const __half2* xh = reinterpret_cast<const __half2*>(&x);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          const float2 xf = __half22float2(xh[j]);
          const float2 f0 = __half22float2(wh0[j]);
          const float2 f1 = __half22float2(wh1[j]);
          const float2 f2 = __half22float2(wh2[j]);
          const float2 f3 = __half22float2(wh3[j]);
          a[tm][0] = fmaf(xf.x, f0.x, fmaf(xf.y, f0.y, a[tm][0]));
          a[tm][1] = fmaf(xf.x, f1.x, fmaf(xf.y, f1.y, a[tm][1]));
          a[tm][2] = fmaf(xf.x, f2.x, fmaf(xf.y, f2.y, a[tm][2]));
          a[tm][3] = fmaf(xf.x, f3.x, fmaf(xf.y, f3.y, a[tm][3]));
        }
      }
    }
  }
#pragma unroll
  for (int tm = 0; tm < 4; ++tm) {
    if (tm < t_lim) {
#pragma unroll
      for (int c = 0; c < 4; ++c) {
        float v = a[tm][c];
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) v += __shfl_xor_sync(0xffffffffu, v, off);
        if (lane == 0) s_w[tm][c][warp] = v;
      }
    }
  }
  __syncthreads();
  if (tid < 16) {
    const int tm = tid >> 2;
    const int c = tid & 3;
    if (tm < t_lim) {
      float sum = 0.0f;
#pragma unroll
      for (int w = 0; w < 8; ++w) sum += s_w[tm][c][w];
      out_inj[static_cast<size_t>(t0 + tm) * 4u + static_cast<size_t>(c)] =
          __float2half_rn(sum);
    }
  }
}

OnecatStatus launch_pcie_host_rs_hc_combine_rms_norm_fp16(
    OnecatComm comm, const OnecatCommHcCombineDesc* desc, OnecatStream stream) {
  if (!comm || !desc || !desc->partial_in || !desc->x_residual ||
      !desc->inj_logits || !desc->out_hyper || desc->num_tokens < 0) {
    return ONECAT_ERR_INVALID_ARG;
  }
  if (desc->num_tokens == 0) return ONECAT_OK;
  if (comm->backend != CommBackend::LOCAL_P2P || comm->p2p_group == nullptr) {
    return ONECAT_ERR_UNSUPPORTED;
  }
  auto& g = *comm->p2p_group;
  const int W = g.world_size;
  const bool use_oneshot = (desc->num_tokens <= 8);
  if (!g.host_mapped || comm->has_nvlink_p2p || desc->hc_count != 4 ||
      desc->hidden_size != 2048) {
    return ONECAT_ERR_UNSUPPORTED;
  }
  if (use_oneshot) {
    if (W != 2 && W != 4 && W != 8) return ONECAT_ERR_UNSUPPORTED;
  } else {
    if ((W != 4 && W != 8) || desc->num_tokens < W || (desc->num_tokens % W) != 0) {
      return ONECAT_ERR_UNSUPPORTED;
    }
  }
  const size_t total_bytes =
      static_cast<size_t>(desc->num_tokens) * 2048u * sizeof(__half);
  if (total_bytes > kStageSlotBytes) {
    return ONECAT_ERR_UNSUPPORTED;
  }
  const uintptr_t align_mask =
      reinterpret_cast<uintptr_t>(desc->partial_in) |
      reinterpret_cast<uintptr_t>(desc->x_residual) |
      reinterpret_cast<uintptr_t>(desc->out_hyper) |
      (desc->out_normed ? reinterpret_cast<uintptr_t>(desc->out_normed) : 0u) |
      (desc->norm_w ? reinterpret_cast<uintptr_t>(desc->norm_w) : 0u);
  if ((align_mask & 15u) != 0u) {
    return ONECAT_ERR_UNSUPPORTED;
  }

  detail::ScopedDevice sd(comm->device_id);
  ONECAT_CUDA_CHECK(sd.err);
  int32_t stream_sms = 0;
  const OnecatStatus sms_st =
      query_onecat_stream_sm_count(comm->device_id, stream, &stream_sms);
  if (sms_st != ONECAT_OK) return sms_st;

  cudaStream_t cu_stream = detail::unwrap_stream(stream);
  const P2PDevTable* tbl = g.dev_tables[comm->rank];
  const int self = comm->rank;
  if (use_oneshot) {
    const int32_t grid =
        std::max<int32_t>(1, std::min<int32_t>({8, stream_sms, desc->num_tokens}));
    if (W == 2) {
      p2p_host_oneshot_hc_combine_h2048_fp16_kernel<2><<<grid, 256, 0, cu_stream>>>(
          tbl, static_cast<const uint4*>(desc->partial_in),
          static_cast<const uint4*>(desc->x_residual),
          static_cast<const __half*>(desc->inj_logits),
          static_cast<const __half*>(desc->norm_w),
          static_cast<uint4*>(desc->out_hyper),
          static_cast<uint4*>(desc->out_normed), desc->num_tokens, desc->eps,
          desc->per_branch_weight, self);
    } else if (W == 4) {
      p2p_host_oneshot_hc_combine_h2048_fp16_kernel<4><<<grid, 256, 0, cu_stream>>>(
          tbl, static_cast<const uint4*>(desc->partial_in),
          static_cast<const uint4*>(desc->x_residual),
          static_cast<const __half*>(desc->inj_logits),
          static_cast<const __half*>(desc->norm_w),
          static_cast<uint4*>(desc->out_hyper),
          static_cast<uint4*>(desc->out_normed), desc->num_tokens, desc->eps,
          desc->per_branch_weight, self);
    } else {
      p2p_host_oneshot_hc_combine_h2048_fp16_kernel<8><<<grid, 256, 0, cu_stream>>>(
          tbl, static_cast<const uint4*>(desc->partial_in),
          static_cast<const uint4*>(desc->x_residual),
          static_cast<const __half*>(desc->inj_logits),
          static_cast<const __half*>(desc->norm_w),
          static_cast<uint4*>(desc->out_hyper),
          static_cast<uint4*>(desc->out_normed), desc->num_tokens, desc->eps,
          desc->per_branch_weight, self);
    }
  } else {
    const int32_t grid = std::max<int32_t>(
        1, std::min<int32_t>({8, stream_sms, desc->num_tokens / W}));
    if (W == 4) {
      p2p_host_rs_hc_combine_h2048_fp16_kernel<4><<<grid, 256, 0, cu_stream>>>(
          tbl, static_cast<const uint4*>(desc->partial_in),
          static_cast<const uint4*>(desc->x_residual),
          static_cast<const __half*>(desc->inj_logits),
          static_cast<const __half*>(desc->norm_w),
          static_cast<uint4*>(desc->out_hyper),
          static_cast<uint4*>(desc->out_normed), desc->num_tokens, desc->eps,
          desc->per_branch_weight, self);
    } else {
      p2p_host_rs_hc_combine_h2048_fp16_kernel<8><<<grid, 256, 0, cu_stream>>>(
          tbl, static_cast<const uint4*>(desc->partial_in),
          static_cast<const uint4*>(desc->x_residual),
          static_cast<const __half*>(desc->inj_logits),
          static_cast<const __half*>(desc->norm_w),
          static_cast<uint4*>(desc->out_hyper),
          static_cast<uint4*>(desc->out_normed), desc->num_tokens, desc->eps,
          desc->per_branch_weight, self);
    }
  }
  ONECAT_CUDA_CHECK(cudaGetLastError());

  if (desc->out_normed != nullptr && desc->next_w_inj != nullptr &&
      desc->out_next_inj != nullptr) {
    if (desc->num_tokens >= 32) {
      const unsigned igrid =
          static_cast<unsigned>((desc->num_tokens + 3) / 4);
      pcie_hc_inj_proj_hc4_kernel<<<igrid, 256, 0, cu_stream>>>(
          static_cast<const __half*>(desc->out_normed),
          static_cast<const __half*>(desc->next_w_inj),
          static_cast<__half*>(desc->out_next_inj), desc->num_tokens);
    } else {
      const dim3 igrid(static_cast<unsigned>(desc->num_tokens), 4u);
      pcie_hc_inj_proj_hc4_split_kernel<<<igrid, 256, 0, cu_stream>>>(
          static_cast<const __half*>(desc->out_normed),
          static_cast<const __half*>(desc->next_w_inj),
          static_cast<__half*>(desc->out_next_inj), desc->num_tokens);
    }
    ONECAT_CUDA_CHECK(cudaGetLastError());
  }
  return ONECAT_OK;
}

void preload_comm_pcie_norm_module(int world_size) {
  cudaFuncAttributes attr{};
  if (world_size == 2) {
    (void)cudaFuncGetAttributes(&attr, p2p_host_oneshot_hc_combine_h2048_fp16_kernel<2>);
    (void)cudaFuncGetAttributes(&attr, pcie_hc_inj_proj_hc4_split_kernel);
  } else if (world_size == 4) {
    (void)cudaFuncGetAttributes(&attr, p2p_host_rs_norm_ag_fp16_kernel<4>);
    (void)cudaFuncGetAttributes(&attr, p2p_host_oneshot_hc_combine_h2048_fp16_kernel<4>);
    (void)cudaFuncGetAttributes(&attr, p2p_host_rs_hc_combine_h2048_fp16_kernel<4>);
    (void)cudaFuncGetAttributes(&attr, pcie_hc_inj_proj_hc4_kernel);
    (void)cudaFuncGetAttributes(&attr, pcie_hc_inj_proj_hc4_split_kernel);
  } else if (world_size == 8) {
    (void)cudaFuncGetAttributes(&attr, p2p_host_rs_norm_ag_fp16_kernel<8>);
    (void)cudaFuncGetAttributes(&attr, p2p_host_oneshot_hc_combine_h2048_fp16_kernel<8>);
    (void)cudaFuncGetAttributes(&attr, p2p_host_rs_hc_combine_h2048_fp16_kernel<8>);
    (void)cudaFuncGetAttributes(&attr, pcie_hc_inj_proj_hc4_kernel);
    (void)cudaFuncGetAttributes(&attr, pcie_hc_inj_proj_hc4_split_kernel);
  }
}

}  // namespace onecat::comm
