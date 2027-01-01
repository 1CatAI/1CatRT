// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Modified by 1CatAI. Incorporated vLLM portions retain Apache-2.0. See NOTICE.
// 1Cat-vLLM 2.0.0 — Fused Multi-Output SM70 Coalesced FP16 Projection (M <= 16).
// Split out of fp16_m8_packed.cu: the multi5 family (pod + tile resolver + both
// M=8 tile kernels + the chunked-M host wrapper) is one cohesive group and keeps
// the anti-monolith LOC cap honest as the wrapper grows with M support.

#include "fp16_gemm_common.cuh"
#include "fp8_gemm_common.cuh"  // FP16_MMA_8N8K4 mma macros

using onecat::sm70::check_kernel_launch;

namespace {

// ============================================================================
// 5. Fused Multi-Output Coalesced BK=64 / BK=128 FP16 Projection (1 <= M <= 8)
//    Serves GDN (qkv+z+ba), QSA (q+q_gate+k+v+idx_qk), DFlash2 (q+k+v),
//    and PLE (key+val) in ONE single coalesced 128B/256B-burst launch!
// ============================================================================

struct Multi5Pod {
  const half* w[5];
  half* out[5];
  int n[5];
  int tile_end[5];
  int num_outs;
  int total_tiles;
  const half* w_tail16;
  half* out_tail16;
};

__device__ __forceinline__ void resolve_multi5_tile(
    const Multi5Pod& d, int bx, int tile_n, const half*& w_base,
    half*& out_base, int& out_n, int& col_base) {
  if (bx >= d.total_tiles) {
    w_base = d.w_tail16;
    out_base = d.out_tail16;
    out_n = 16;
    col_base = (bx - d.total_tiles) * tile_n;
    return;
  }
  int prev = 0;
  int which = 0;
#pragma unroll
  for (int i = 0; i < 5; ++i) {
    if (i < d.num_outs && bx >= d.tile_end[i]) {
      prev = d.tile_end[i];
      which = i + 1;
    }
  }
  w_base = d.w[which];
  out_base = d.out[which];
  out_n = d.n[which];
  col_base = (bx - prev) * tile_n;
}

// Unified TileN=16, BK=64 (160..200+ CTAs on GDN/QSA/PLE -> 2.5 waves on 80 SMs)
__global__ __launch_bounds__(128, 6) void fp16_multi5_bk64_n16_m8_kernel(
    const half* __restrict__ a, Multi5Pod d, int m, int k) {
  constexpr int kLd = 72;
  __shared__ __align__(16) half sb[2][16][kLd];
  __shared__ __align__(16) half sa[2][8][kLd];
  __shared__ float sred[4][8][16];

  const int tid = threadIdx.x;
  const int lane = tid & 31;
  const int warp = tid >> 5;
  const int bx = static_cast<int>(blockIdx.x);
  const int quad = (lane >> 2) & 3;
  const int n_half = quad & 1;
  const int q_split = quad >> 1;
  const int r = (lane & 3) + ((lane & 16) ? 4 : 0);
  const int col = n_half * 8 + r;
  const int b_r = tid >> 3;
  const int b_c8 = (tid & 7) * 8;
  const int n_steps = k >> 6;  // K / 64

  const half* w_base = nullptr;
  half* out_base = nullptr;
  int out_n = 0;
  int col_base = 0;
  resolve_multi5_tile(d, bx, 16, w_base, out_base, out_n, col_base);

  *reinterpret_cast<uint4*>(&sb[0][b_r][b_c8]) = __ldcs(
      reinterpret_cast<const uint4*>(
          w_base + static_cast<size_t>(col_base + b_r) * k + b_c8));
  if (tid < 64) {
    const uint4 av =
        (b_r < m)
            ? __ldg(reinterpret_cast<const uint4*>(
                  a + static_cast<size_t>(b_r) * k + b_c8))
            : make_uint4(0, 0, 0, 0);
    *reinterpret_cast<uint4*>(&sa[0][b_r][b_c8]) = av;
  }
  __syncthreads();

  float acc[8] = {};
  int cur = 0;
  const int kw = warp * 16 + q_split * 8;
  for (int st = 0; st < n_steps; ++st) {
    uint4 nb, na;
    if (st + 1 < n_steps) {
      const int kb = (st + 1) * 64;
      nb = __ldcs(reinterpret_cast<const uint4*>(
          w_base + static_cast<size_t>(col_base + b_r) * k + kb + b_c8));
      if (tid < 64) {
        na = (b_r < m)
                 ? __ldg(reinterpret_cast<const uint4*>(
                       a + static_cast<size_t>(b_r) * k + kb + b_c8))
                 : make_uint4(0, 0, 0, 0);
      }
    }
    const uint4 wv = *reinterpret_cast<const uint4*>(&sb[cur][col][kw]);
    const uint4 av = *reinterpret_cast<const uint4*>(&sa[cur][r][kw]);
    FP16_MMA_8N8K4(acc, av.x, av.y, wv.x, wv.y);
    FP16_MMA_8N8K4(acc, av.z, av.w, wv.z, wv.w);
    if (st + 1 < n_steps) {
      const int nxt = cur ^ 1;
      *reinterpret_cast<uint4*>(&sb[nxt][b_r][b_c8]) = nb;
      if (tid < 64) *reinterpret_cast<uint4*>(&sa[nxt][b_r][b_c8]) = na;
      __syncthreads();
      cur = nxt;
    }
  }

#pragma unroll
  for (int i = 0; i < 8; ++i) {
    const float v = acc[i] + __shfl_xor_sync(0xffffffffu, acc[i], 8);
    if (q_split == 0) {
      const int rr = (i & 2) | ((lane & 16) ? 4 : 0) | (lane & 1);
      const int cc =
          n_half * 8 + ((i & 1) | (((lane >> 1) & 1) << 1) | ((i >> 2) << 2));
      sred[warp][rr][cc] = v;
    }
  }
  __syncthreads();
  if (tid < m * 16) {
    const int rr = tid >> 4;
    const int cc = tid & 15;
    const float sum = sred[0][rr][cc] + sred[1][rr][cc] + sred[2][rr][cc] +
                      sred[3][rr][cc];
    out_base[static_cast<size_t>(rr) * out_n + col_base + cc] =
        __float2half_rn(sum);
  }
}

// Small total-N multi-output (DFlash2 QKV N=768 -> 96 CTAs, ctx KV N=256 -> 32 CTAs):
// TileN=8, BK=128, 256B coalesced bursts, kLd=144 (0 bank conflicts).
__global__ __launch_bounds__(128, 6) void fp16_multi5_bk128_n8_m8_kernel(
    const half* __restrict__ a, Multi5Pod d, int m, int k) {
  constexpr int kLd = 144;
  __shared__ __align__(16) half sb[2][8][kLd];
  __shared__ __align__(16) half sa[2][8][kLd];
  __shared__ float sred[4][8][8];

  const int tid = threadIdx.x;
  const int lane = tid & 31;
  const int warp = tid >> 5;
  const int bx = static_cast<int>(blockIdx.x);
  const int q_split = (lane >> 2) & 3;
  const int r = (lane & 3) + ((lane & 16) ? 4 : 0);
  const int b_r = tid >> 4;
  const int b_c8 = (tid & 15) * 8;
  const int n_steps = k >> 7;  // K / 128

  const half* w_base = nullptr;
  half* out_base = nullptr;
  int out_n = 0;
  int col_base = 0;
  resolve_multi5_tile(d, bx, 8, w_base, out_base, out_n, col_base);

  *reinterpret_cast<uint4*>(&sb[0][b_r][b_c8]) = __ldcs(
      reinterpret_cast<const uint4*>(
          w_base + static_cast<size_t>(col_base + b_r) * k + b_c8));
  *reinterpret_cast<uint4*>(&sa[0][b_r][b_c8]) =
      (b_r < m) ? __ldg(reinterpret_cast<const uint4*>(
                      a + static_cast<size_t>(b_r) * k + b_c8))
                : make_uint4(0, 0, 0, 0);
  __syncthreads();

  float acc[8] = {};
  int cur = 0;
  const int kw = warp * 32 + q_split * 8;
  for (int st = 0; st < n_steps; ++st) {
    uint4 nb, na;
    if (st + 1 < n_steps) {
      const int kb = (st + 1) * 128;
      nb = __ldcs(reinterpret_cast<const uint4*>(
          w_base + static_cast<size_t>(col_base + b_r) * k + kb + b_c8));
      na = (b_r < m) ? __ldg(reinterpret_cast<const uint4*>(
                           a + static_cast<size_t>(b_r) * k + kb + b_c8))
                     : make_uint4(0, 0, 0, 0);
    }
    const uint4 wv = *reinterpret_cast<const uint4*>(&sb[cur][r][kw]);
    const uint4 av = *reinterpret_cast<const uint4*>(&sa[cur][r][kw]);
    FP16_MMA_8N8K4(acc, av.x, av.y, wv.x, wv.y);
    FP16_MMA_8N8K4(acc, av.z, av.w, wv.z, wv.w);
    if (st + 1 < n_steps) {
      const int nxt = cur ^ 1;
      *reinterpret_cast<uint4*>(&sb[nxt][b_r][b_c8]) = nb;
      *reinterpret_cast<uint4*>(&sa[nxt][b_r][b_c8]) = na;
      __syncthreads();
      cur = nxt;
    }
  }

#pragma unroll
  for (int i = 0; i < 8; ++i) {
    float v = acc[i] + __shfl_xor_sync(0xffffffffu, acc[i], 4);
    v += __shfl_xor_sync(0xffffffffu, v, 8);
    if (q_split == 0) {
      const int rr = (i & 2) | ((lane & 16) ? 4 : 0) | (lane & 1);
      const int cc = (i & 1) | (((lane >> 1) & 1) << 1) | ((i >> 2) << 2);
      sred[warp][rr][cc] = v;
    }
  }
  __syncthreads();
  if (tid < m * 8) {
    const int rr = tid >> 3;
    const int cc = tid & 7;
    const float sum = sred[0][rr][cc] + sred[1][rr][cc] + sred[2][rr][cc] +
                      sred[3][rr][cc];
    out_base[static_cast<size_t>(rr) * out_n + col_base + cc] =
        __float2half_rn(sum);
  }
}
extern "C" OnecatStatus onecat_gemm_fp16_multi5_sm70(
    const OnecatGemmFp16MultiDesc* desc, OnecatStream stream) {
  if (desc == nullptr) {
    onecat::detail::set_last_error("onecat_gemm_fp16_multi5_sm70: null desc");
    return ONECAT_ERR_INVALID_ARG;
  }
  const void* a = desc->a;
  const void* const* weights = desc->weights;
  void* const* outputs = desc->outputs;
  const int32_t* n_list = desc->n_list;
  const int32_t num_outs = desc->num_outs;
  const void* w_tail16 = desc->w_tail16;
  void* out_tail16 = desc->out_tail16;
  const int32_t m = desc->m;
  const int32_t k = desc->k;
  if (a == nullptr || weights == nullptr || outputs == nullptr ||
      n_list == nullptr || num_outs <= 0 || num_outs > 5 || m <= 0 || m > 16 ||
      k <= 0 || (k % 64) != 0) {
    onecat::detail::set_last_error("onecat_gemm_fp16_multi5_sm70: invalid args");
    return ONECAT_ERR_INVALID_ARG;
  }
  const bool has_tail = (w_tail16 != nullptr && out_tail16 != nullptr);
  int total_n = has_tail ? 16 : 0;
  for (int i = 0; i < num_outs; ++i) {
    if (weights[i] == nullptr || outputs[i] == nullptr || n_list[i] <= 0 ||
        (n_list[i] % 16) != 0) {
      onecat::detail::set_last_error(
          "onecat_gemm_fp16_multi5_sm70: each output requires n%16==0");
      return ONECAT_ERR_INVALID_ARG;
    }
    total_n += n_list[i];
  }
  onecat::detail::ScopedDevice dev_guard(
      onecat::detail::unwrap_stream_device(stream));
  if (dev_guard.err != cudaSuccess) {
    return onecat::detail::check_cuda(dev_guard.err,
                                      "onecat_gemm_fp16_multi5_sm70");
  }
  const cudaStream_t cu_stream = onecat::detail::unwrap_stream(stream);

  const bool use_n8 = (total_n <= 1024) && ((k % 128) == 0);
  const int tile_n = use_n8 ? 8 : 16;
  Multi5Pod pod{};
  pod.num_outs = num_outs;
  pod.w_tail16 = static_cast<const half*>(w_tail16);
  pod.out_tail16 = static_cast<half*>(out_tail16);
  int acc_t = 0;
  for (int i = 0; i < num_outs; ++i) {
    pod.w[i] = static_cast<const half*>(weights[i]);
    pod.out[i] = static_cast<half*>(outputs[i]);
    pod.n[i] = n_list[i];
    acc_t += n_list[i] / tile_n;
    pod.tile_end[i] = acc_t;
  }
  pod.total_tiles = acc_t;
  const int grid_x = acc_t + (has_tail ? (16 / tile_n) : 0);
  // M 9..=16 rides the M=8 tile kernels as off-by-8 chunks (they guard by m),
  // so conc2 MTP verify (M = 10) fuses as 8+2 instead of the unfused chain.
  for (int32_t off = 0; off < m; off += 8) {
    const int32_t chunk = (m - off > 8) ? 8 : (m - off);
    Multi5Pod pod_c = pod;
    for (int i = 0; i < num_outs; ++i)
      pod_c.out[i] = static_cast<half*>(outputs[i]) + size_t(off) * n_list[i];
    if (has_tail)
      pod_c.out_tail16 = static_cast<half*>(out_tail16) + size_t(off) * 16;
    const half* a_c = static_cast<const half*>(a) + size_t(off) * k;
    OnecatStatus st;
    if (use_n8) {
      fp16_multi5_bk128_n8_m8_kernel<<<grid_x, 128, 0, cu_stream>>>(
          a_c, pod_c, chunk, k);
      st = check_kernel_launch("fp16_multi5_bk128_n8_m8_kernel");
    } else {
      fp16_multi5_bk64_n16_m8_kernel<<<grid_x, 128, 0, cu_stream>>>(
          a_c, pod_c, chunk, k);
      st = check_kernel_launch("fp16_multi5_bk64_n16_m8_kernel");
    }
    if (st != ONECAT_OK) return st;
  }
  return ONECAT_OK;
}

}  // namespace
