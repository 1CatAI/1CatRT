// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// 1CatRT V2 — Native Turing SM75 4-Stream HyperConnection (mHC) RMSNorm,
// Combine, Mix Epilogue, Down-SiLU-Inj, Up-Mix (mma.m16n8k8 + ldmatrix_x4 +
// Register-Staged Double-Buffered SMEM), Packed M8, 1-Hop & 5-Way Concat.
// STRICT HYGIENE: Zero Torch / Python / env lookups / hot-path heap allocs.
// lmem == 0B, shared <= 64 KiB, max 1024 threads/SM.

#include "onecat/ops_norm_quant.h"

#include "kernels/common/sm75_mma.cuh"
#include "runtime/internal.hpp"

#include <cstdint>
#include <math.h>

namespace {

using onecat::sm70::sigmoid_f32;
using onecat::sm75::ceil_div;
using onecat::sm75::check_kernel_launch;
using onecat::sm75::ld_global_cs_u4;
using onecat::sm75::ldmatrix_x4;
using onecat::sm75::mma_m16n8k8_pair_f16_f32;
using onecat::sm75::silu_f32;
using onecat::sm75::smem_u32_addr;
using onecat::sm75::warp_reduce_sum;

// ============================================================================
// 1. HC RMSNorm & Injection Logits Projection
// ============================================================================

__global__ __launch_bounds__(256, 2) void hc_rms_norm_sm75_kernel(
    const half* __restrict__ x, const half* __restrict__ weight,
    half* __restrict__ output, int32_t num_tokens, int32_t hc_count,
    int32_t hidden_size, float eps, bool per_branch_weight) {
  __shared__ float s_w[8];
  const int32_t stream_idx = static_cast<int32_t>(blockIdx.x);
  const int32_t total = num_tokens * hc_count;
  if (stream_idx >= total) return;
  const int32_t br = stream_idx % hc_count;
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t warp = tid >> 5;
  const int32_t lane = tid & 31;

  const half* xp = x + static_cast<size_t>(stream_idx) * hidden_size;
  half* op = output + static_cast<size_t>(stream_idx) * hidden_size;
  const half* wp = per_branch_weight
                       ? (weight + static_cast<size_t>(br) * hidden_size)
                       : weight;

  float sq = 0.0f;
  for (int d = tid; d < hidden_size; d += 256) {
    const float v = __half2float(__ldg(xp + d));
    sq = fmaf(v, v, sq);
  }
  sq = warp_reduce_sum(sq);
  if (lane == 0) s_w[warp] = sq;
  __syncthreads();
  float sum = 0.0f;
#pragma unroll
  for (int w = 0; w < 8; ++w) sum += s_w[w];
  const float rstd = rsqrtf(sum / static_cast<float>(hidden_size) + eps);

  for (int d = tid; d < hidden_size; d += 256) {
    const float nv = __half2float(__ldg(xp + d)) * rstd *
                     (1.0f + __half2float(__ldg(wp + d)));
    op[d] = __float2half(nv);
  }
}

// 4x wider SM occupancy for small decode batches (1 <= M < 32): 1 CTA per (token, branch).
__global__ __launch_bounds__(256, 2) void hc_inj_proj_hc4_split_sm75_kernel(
    const half* __restrict__ x_normed, const half* __restrict__ w_inj,
    half* __restrict__ out_inj, int32_t num_tokens, int32_t hidden_size) {
  __shared__ float s_w[8];
  const int32_t tok = static_cast<int32_t>(blockIdx.x);
  const int32_t br = static_cast<int32_t>(blockIdx.y);
  if (tok >= num_tokens || br >= 4) return;
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t warp = tid >> 5;
  const int32_t lane = tid & 31;
  const int32_t total_k = 4 * hidden_size;
  const int32_t k_vec = total_k >> 3;
  const uint4* xv = reinterpret_cast<const uint4*>(
      x_normed + static_cast<size_t>(tok) * total_k);
  const uint4* wv = reinterpret_cast<const uint4*>(
      w_inj + static_cast<size_t>(br) * total_k);
  float acc = 0.0f;
  for (int i = tid; i < k_vec; i += 256) {
    const uint4 x = __ldg(xv + i);
    const uint4 w = __ldg(wv + i);
    const half2* xh = reinterpret_cast<const half2*>(&x);
    const half2* wh = reinterpret_cast<const half2*>(&w);
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const float2 xf = __half22float2(xh[j]);
      const float2 wf = __half22float2(wh[j]);
      acc = fmaf(xf.x, wf.x, fmaf(xf.y, wf.y, acc));
    }
  }
  acc = warp_reduce_sum(acc);
  if (lane == 0) s_w[warp] = acc;
  __syncthreads();
  if (tid == 0) {
    float s = 0.0f;
#pragma unroll
    for (int w = 0; w < 8; ++w) s += s_w[w];
    out_inj[static_cast<size_t>(tok) * 4 + br] = __float2half_rn(s);
  }
}

// Prefill multi-token (4 tokens/CTA) HC4 injection projection:
// keeps 64 KB w_inj hot in L1/L2 (__ldg) while streaming 64 MB x_normed (__ldcs).
__global__ __launch_bounds__(256, 2) void hc_combine_h2048_vec_sm75_kernel(
    const half* __restrict__ x_residual, const half* __restrict__ block_out,
    const half* __restrict__ inj_logits, const half* __restrict__ norm_w,
    half* __restrict__ out_hyper, half* __restrict__ out_normed,
    int32_t num_tokens, int32_t hc_count, float eps, bool per_branch_weight) {
  __shared__ float s_w[8];
  const int32_t stream_idx = static_cast<int32_t>(blockIdx.x);
  if (stream_idx >= num_tokens * hc_count) return;
  const int32_t tok = stream_idx / hc_count;
  const int32_t br = stream_idx - tok * hc_count;
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t warp = tid >> 5;
  const int32_t lane = tid & 31;
  const float inv_hc = 1.0f / static_cast<float>(hc_count);
  const float w_inj =
      2.0f *
      sigmoid_f32(__half2float(__ldg(
                      inj_logits + static_cast<size_t>(tok) * hc_count + br)) *
                  inv_hc);
  const uint4 xr = __ldg(
      reinterpret_cast<const uint4*>(x_residual +
                                     static_cast<size_t>(stream_idx) * 2048) +
      tid);
  const uint4 bo = __ldg(
      reinterpret_cast<const uint4*>(block_out +
                                     static_cast<size_t>(tok) * 2048) +
      tid);
  const half2* xh = reinterpret_cast<const half2*>(&xr);
  const half2* bh = reinterpret_cast<const half2*>(&bo);
  half2 oh_reg[4];
  float vf[8];
  float sq = 0.0f;
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const float2 xf = __half22float2(xh[i]);
    const float2 bf = __half22float2(bh[i]);
    const half h0 = __float2half(fmaf(w_inj, bf.x, xf.x));
    const half h1 = __float2half(fmaf(w_inj, bf.y, xf.y));
    oh_reg[i] = __halves2half2(h0, h1);
    vf[i * 2 + 0] = __half2float(h0);
    vf[i * 2 + 1] = __half2float(h1);
    sq = fmaf(vf[i * 2 + 0], vf[i * 2 + 0],
              fmaf(vf[i * 2 + 1], vf[i * 2 + 1], sq));
  }
  *(reinterpret_cast<uint4*>(out_hyper +
                             static_cast<size_t>(stream_idx) * 2048) +
    tid) = *reinterpret_cast<const uint4*>(oh_reg);
  if (out_normed != nullptr && norm_w != nullptr) {
    sq = warp_reduce_sum(sq);
    if (lane == 0) s_w[warp] = sq;
    __syncthreads();
    float sum = 0.0f;
#pragma unroll
    for (int w = 0; w < 8; ++w) sum += s_w[w];
    const float rstd = rsqrtf(sum * (1.0f / 2048.0f) + eps);
    const half* nw =
        per_branch_weight ? (norm_w + static_cast<size_t>(br) * 2048) : norm_w;
    const uint4 nw_v = __ldg(reinterpret_cast<const uint4*>(nw) + tid);
    const half2* nwh = reinterpret_cast<const half2*>(&nw_v);
    half2 on_reg[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const float2 wf = __half22float2(nwh[i]);
      on_reg[i] =
          __halves2half2(__float2half(vf[i * 2 + 0] * rstd * (1.0f + wf.x)),
                         __float2half(vf[i * 2 + 1] * rstd * (1.0f + wf.y)));
    }
    *(reinterpret_cast<uint4*>(out_normed +
                               static_cast<size_t>(stream_idx) * 2048) +
      tid) = *reinterpret_cast<const uint4*>(on_reg);
  }
}

__global__ __launch_bounds__(256, 2) void hc_inj_proj_sm75_kernel(
    const half* __restrict__ x_normed, const half* __restrict__ w_inj,
    half* __restrict__ out_inj, int32_t num_tokens, int32_t hc_count,
    int32_t hidden_size) {
  __shared__ float s_w[8];
  const int32_t tok = static_cast<int32_t>(blockIdx.x);
  const int32_t c = static_cast<int32_t>(blockIdx.y);
  if (tok >= num_tokens || c >= hc_count) return;
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t warp = tid >> 5;
  const int32_t lane = tid & 31;
  const int32_t total_k = hc_count * hidden_size;
  const half* xp = x_normed + static_cast<size_t>(tok) * total_k;
  const half* wp = w_inj + static_cast<size_t>(c) * total_k;

  float acc = 0.0f;
  for (int j = tid; j < total_k; j += 256) {
    acc = fmaf(__half2float(__ldg(xp + j)), __half2float(__ldg(wp + j)), acc);
  }
  acc = warp_reduce_sum(acc);
  if (lane == 0) s_w[warp] = acc;
  __syncthreads();
  if (tid == 0) {
    float s = 0.0f;
#pragma unroll
    for (int w = 0; w < 8; ++w) s += s_w[w];
    out_inj[static_cast<size_t>(tok) * hc_count + c] = __float2half(s);
  }
}

// ============================================================================
// 2. HC Combine & Fused Combine + RMSNorm
// ============================================================================

__global__ __launch_bounds__(256, 2) void hc_combine_sm75_kernel(
    const half* __restrict__ x_residual, const half* __restrict__ block_out,
    const half* __restrict__ inj_logits, const half* __restrict__ norm_w,
    half* __restrict__ out_hyper, half* __restrict__ out_normed,
    int32_t num_tokens, int32_t hc_count, int32_t hidden_size, float eps,
    bool per_branch_weight) {
  __shared__ float s_w[8];
  const int32_t stream_idx = static_cast<int32_t>(blockIdx.x);
  if (stream_idx >= num_tokens * hc_count) return;
  const int32_t tok = stream_idx / hc_count;
  const int32_t br = stream_idx % hc_count;
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t warp = tid >> 5;
  const int32_t lane = tid & 31;

  const float inv_hc = 1.0f / static_cast<float>(hc_count);
  const float w_inj =
      2.0f *
      sigmoid_f32(__half2float(__ldg(
                      inj_logits + static_cast<size_t>(tok) * hc_count + br)) *
                  inv_hc);
  const half* xr = x_residual + static_cast<size_t>(stream_idx) * hidden_size;
  const half* bo = block_out + static_cast<size_t>(tok) * hidden_size;
  half* oh = out_hyper + static_cast<size_t>(stream_idx) * hidden_size;

  float sq = 0.0f;
  for (int d = tid; d < hidden_size; d += 256) {
    const float v =
        fmaf(w_inj, __half2float(__ldg(bo + d)), __half2float(__ldg(xr + d)));
    const half vh = __float2half(v);
    oh[d] = vh;
    const float vf = __half2float(vh);
    sq = fmaf(vf, vf, sq);
  }
  if (out_normed != nullptr && norm_w != nullptr) {
    sq = warp_reduce_sum(sq);
    if (lane == 0) s_w[warp] = sq;
    __syncthreads();
    float sum = 0.0f;
#pragma unroll
    for (int w = 0; w < 8; ++w) sum += s_w[w];
    const float rstd = rsqrtf(sum / static_cast<float>(hidden_size) + eps);
    const half* nw = per_branch_weight
                         ? (norm_w + static_cast<size_t>(br) * hidden_size)
                         : norm_w;
    half* on = out_normed + static_cast<size_t>(stream_idx) * hidden_size;
    for (int d = tid; d < hidden_size; d += 256) {
      on[d] = __float2half(__half2float(oh[d]) * rstd *
                           (1.0f + __half2float(__ldg(nw + d))));
    }
  }
}

// ============================================================================
// 3. HC Mix Epilogue: mean_hc(sigmoid(gate_logits) * x_normed)
// ============================================================================

__global__ __launch_bounds__(256, 2) void hc_mix_epilogue_sm75_kernel(
    const half* __restrict__ x_normed, const half* __restrict__ gate_logits,
    half* __restrict__ out_mixed, int32_t num_tokens, int32_t hc_count,
    int32_t hidden_size) {
  const int32_t tok = static_cast<int32_t>(blockIdx.x);
  if (tok >= num_tokens) return;
  const float inv_hc = 1.0f / static_cast<float>(hc_count);
  const size_t base = static_cast<size_t>(tok) * hc_count * hidden_size;
  half* dst = out_mixed + static_cast<size_t>(tok) * hidden_size;
  for (int d = static_cast<int32_t>(threadIdx.x); d < hidden_size; d += 256) {
    float acc = 0.0f;
    for (int c = 0; c < hc_count; ++c) {
      const size_t off = base + static_cast<size_t>(c) * hidden_size + d;
      acc = fmaf(sigmoid_f32(__half2float(__ldg(gate_logits + off))),
                 __half2float(__ldg(x_normed + off)), acc);
    }
    dst[d] = __float2half(acc * inv_hc);
  }
}

// ============================================================================
// 4. HC Down-SiLU-Inj & Up-Mix (Native Turing mma.m16n8k8 + ldmatrix_x4)
// ============================================================================

template <int M_MAX>
__global__ __launch_bounds__(256, 2) void hc_down_silu_inj_vec_sm75_kernel(
    const half* __restrict__ x_normed, const half* __restrict__ w_down,
    const half* __restrict__ w_inj, half* __restrict__ out_lora,
    half* __restrict__ out_inj, int32_t m_actual, int32_t m_off,
    int32_t total_cols, int32_t lora_dim, int32_t hc_count) {
  __shared__ float s_w[8][M_MAX];
  const int32_t row = static_cast<int32_t>(blockIdx.x);
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t warp = tid >> 5;
  const int32_t lane = tid & 31;

  const bool is_inj = (row >= lora_dim);
  if (is_inj && ((row - lora_dim) >= hc_count || w_inj == nullptr ||
                 out_inj == nullptr)) {
    return;
  }
  const int32_t k_vec = total_cols >> 3;
  const uint4* wv = reinterpret_cast<const uint4*>(
      is_inj ? (w_inj + static_cast<size_t>(row - lora_dim) * total_cols)
             : (w_down + static_cast<size_t>(row) * total_cols));
  const uint4* x_base = reinterpret_cast<const uint4*>(
      x_normed + static_cast<size_t>(m_off) * total_cols);

  float acc[M_MAX];
#pragma unroll
  for (int mi = 0; mi < M_MAX; ++mi) acc[mi] = 0.0f;

  uint4 w_cur = (tid < k_vec) ? ld_global_cs_u4(wv + tid)
                              : make_uint4(0u, 0u, 0u, 0u);
  for (int i = tid; i < k_vec; i += 256) {
    const int i_nxt = i + 256;
    uint4 w_nxt = (i_nxt < k_vec) ? ld_global_cs_u4(wv + i_nxt)
                                  : make_uint4(0u, 0u, 0u, 0u);
    const half2* wh = reinterpret_cast<const half2*>(&w_cur);
#pragma unroll
    for (int mi = 0; mi < M_MAX; ++mi) {
      if (mi < m_actual) {
        const uint4 x = __ldg(x_base + static_cast<size_t>(mi) * k_vec + i);
        const half2* xh = reinterpret_cast<const half2*>(&x);
        half2 p = __hmul2(wh[0], xh[0]);
        p = __hfma2(wh[1], xh[1], p);
        p = __hfma2(wh[2], xh[2], p);
        p = __hfma2(wh[3], xh[3], p);
        const float2 pf = __half22float2(p);
        acc[mi] += pf.x + pf.y;
      }
    }
    w_cur = w_nxt;
  }

#pragma unroll
  for (int mi = 0; mi < M_MAX; ++mi) {
    if (mi < m_actual) {
      const float ws = warp_reduce_sum(acc[mi]);
      if (lane == 0) s_w[warp][mi] = ws;
    }
  }
  __syncthreads();

  if (warp == 0 && lane < m_actual) {
    float s = 0.0f;
#pragma unroll
    for (int w = 0; w < 8; ++w) s += s_w[w][lane];
    const int32_t tok = m_off + lane;
    if (is_inj) {
      out_inj[static_cast<size_t>(tok) * hc_count + (row - lora_dim)] =
          __float2half_rn(s);
    } else {
      const float scaled = __half2float(__float2half_rn(s)) *
                           (1.0f / static_cast<float>(hc_count));
      out_lora[static_cast<size_t>(tok) * lora_dim + row] =
          __float2half_rn(silu_f32(scaled));
    }
  }
}

template <int M_MAX>
__global__ __launch_bounds__(128, 4) void hc_up_mix_vec_sm75_kernel(
    const half* __restrict__ lora, const half* __restrict__ w_up,
    const half* __restrict__ x_normed, half* __restrict__ out_hidden,
    int32_t m_actual, int32_t m_off, int32_t hidden_size, int32_t lora_dim,
    int32_t hc_count) {
  const int32_t warp = static_cast<int32_t>(threadIdx.x) >> 5;
  const int32_t lane = static_cast<int32_t>(threadIdx.x) & 31;
  const int32_t d = static_cast<int32_t>(blockIdx.x) * 4 + warp;
  if (d >= hidden_size) return;

  const float inv_hc = 1.0f / static_cast<float>(hc_count);
  const int32_t r_vec = lora_dim >> 3;
  const uint4* l_base = reinterpret_cast<const uint4*>(
      lora + static_cast<size_t>(m_off) * lora_dim);

  float sum[M_MAX];
#pragma unroll
  for (int mi = 0; mi < M_MAX; ++mi) sum[mi] = 0.0f;

  for (int32_t br = 0; br < hc_count; ++br) {
    const uint4* wv = reinterpret_cast<const uint4*>(
        w_up + (static_cast<size_t>(br) * hidden_size + d) * lora_dim);
    float gate[M_MAX];
#pragma unroll
    for (int mi = 0; mi < M_MAX; ++mi) gate[mi] = 0.0f;

    for (int i = lane; i < r_vec; i += 32) {
      const uint4 w = ld_global_cs_u4(wv + i);
      const half2* wh = reinterpret_cast<const half2*>(&w);
#pragma unroll
      for (int mi = 0; mi < M_MAX; ++mi) {
        if (mi < m_actual) {
          const uint4 l = __ldg(l_base + static_cast<size_t>(mi) * r_vec + i);
          const half2* lh = reinterpret_cast<const half2*>(&l);
          const float2 p0 = __half22float2(__hmul2(wh[0], lh[0]));
          const float2 p1 = __half22float2(__hmul2(wh[1], lh[1]));
          const float2 p2 = __half22float2(__hmul2(wh[2], lh[2]));
          const float2 p3 = __half22float2(__hmul2(wh[3], lh[3]));
          gate[mi] +=
              (p0.x + p0.y) + (p1.x + p1.y) + (p2.x + p2.y) + (p3.x + p3.y);
        }
      }
    }

#pragma unroll
    for (int mi = 0; mi < M_MAX; ++mi) {
      if (mi < m_actual) {
        const float gs = warp_reduce_sum(gate[mi]);
        if (lane == 0) {
          const float g = sigmoid_f32(__half2float(__float2half_rn(gs)));
          const int32_t tok = m_off + mi;
          const float xv = __half2float(__ldg(
              x_normed +
              (static_cast<size_t>(tok) * hc_count + br) * hidden_size + d));
          sum[mi] = fmaf(g, xv, sum[mi]);
        }
      }
    }
  }

  if (lane == 0) {
#pragma unroll
    for (int mi = 0; mi < M_MAX; ++mi) {
      if (mi < m_actual) {
        out_hidden[static_cast<size_t>(m_off + mi) * hidden_size + d] =
            __float2half_rn(sum[mi] * inv_hc);
      }
    }
  }
}

__global__ __launch_bounds__(128, 4) void hc_up_mix_tc8_sm75_kernel(
    const half* __restrict__ lora, const half* __restrict__ w_up,
    const half* __restrict__ x_normed, half* __restrict__ out_hidden,
    int32_t m_actual, int32_t m_off, int32_t hidden_size, int32_t lora_dim) {
  __shared__ float s_br[4][32][2];
  const int32_t nt = static_cast<int32_t>(blockIdx.x);
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t br = tid >> 5;
  const int32_t lane = tid & 31;
  const int32_t g = lane >> 2;
  const int32_t t = lane & 3;
  const bool r0_ok = (g < m_actual);

  const half* a_row =
      lora + static_cast<size_t>(m_off + (r0_ok ? g : 0)) * lora_dim;
  const half* w_row =
      w_up + (static_cast<size_t>(br) * hidden_size + (nt << 3) + g) * lora_dim;

  float c0 = 0.0f, c1 = 0.0f;
  for (int32_t ks = 0; ks < lora_dim; ks += 16) {
    const uint32_t a0 =
        r0_ok ? __ldg(reinterpret_cast<const uint32_t*>(a_row + ks + t * 2))
              : 0u;
    const uint32_t a2 =
        r0_ok ? __ldg(reinterpret_cast<const uint32_t*>(a_row + ks + t * 2 + 8))
              : 0u;
    const uint32_t b0 =
        __ldcs(reinterpret_cast<const uint32_t*>(w_row + ks + t * 2));
    const uint32_t b1 =
        __ldcs(reinterpret_cast<const uint32_t*>(w_row + ks + t * 2 + 8));
    float t2 = 0.f, t3 = 0.f;
    mma_m16n8k8_pair_f16_f32(c0, c1, t2, t3, a0, 0u, a2, 0u, b0, b1);
  }

  float v0 = 0.0f, v1 = 0.0f;
  if (r0_ok) {
    const int32_t tok = m_off + g;
    const int32_t col0 = (nt << 3) + 2 * t;
    const size_t x_off =
        (static_cast<size_t>(tok) * 4u + br) * hidden_size + col0;
    const half2 xv2 = __ldg(reinterpret_cast<const half2*>(x_normed + x_off));
    const float2 xf = __half22float2(xv2);
    v0 = sigmoid_f32(__half2float(__float2half_rn(c0))) * xf.x;
    v1 = sigmoid_f32(__half2float(__float2half_rn(c1))) * xf.y;
  }
  s_br[br][lane][0] = v0;
  s_br[br][lane][1] = v1;
  __syncthreads();

  if (br == 0 && r0_ok) {
    const int32_t tok = m_off + g;
    const int32_t col0 = (nt << 3) + 2 * t;
    const float s0 = (s_br[0][lane][0] + s_br[1][lane][0] + s_br[2][lane][0] +
                      s_br[3][lane][0]) *
                     0.25f;
    const float s1 = (s_br[0][lane][1] + s_br[1][lane][1] + s_br[2][lane][1] +
                      s_br[3][lane][1]) *
                     0.25f;
    *reinterpret_cast<half2*>(
        out_hidden + static_cast<size_t>(tok) * hidden_size + col0) =
        __halves2half2(__float2half_rn(s0), __float2half_rn(s1));
  }
}

static __device__ __forceinline__ void hc_mma_k16_sm75(
    float (&acc)[4], const uint4 w_lo, const uint4 w_hi, const uint4 x) {
  onecat::sm75::mma_m16n8k8_f16_f32(acc[0], acc[1], acc[2], acc[3], w_lo.x, w_hi.x, x.x);
  onecat::sm75::mma_m16n8k8_f16_f32(acc[0], acc[1], acc[2], acc[3], w_lo.y, w_hi.y, x.y);
  onecat::sm75::mma_m16n8k8_f16_f32(acc[0], acc[1], acc[2], acc[3], w_lo.z, w_hi.z, x.z);
  onecat::sm75::mma_m16n8k8_f16_f32(acc[0], acc[1], acc[2], acc[3], w_lo.w, w_hi.w, x.w);
}

// High-bandwidth Split-K Turing Tensor Core HC down_proj + optional w_inj (1 <= M <= 8, H=2048, R=256).
// 128-bit __ldcs streaming loads, zero SMEM weight staging, pure FP32 accum, 128-136 CTAs saturating 68 SMs.
template <int WARPS, int SPLIT_K>
__global__ __launch_bounds__(WARPS * 32, 2) void hc_down_tc16_splitk_sm75_kernel(
    const half* __restrict__ x_normed, const half* __restrict__ w_down,
    const half* __restrict__ w_inj, float* __restrict__ partials,
    int32_t m_actual, int32_t m_off, bool has_inj) {
  constexpr int kTotalK = 8192;
  constexpr int kWin = 64;
  constexpr int kTotalWin = kTotalK / kWin;
  constexpr int kWinPerSplit = kTotalWin / SPLIT_K;
  __shared__ float s_part[WARPS][4][32];

  const int32_t tile = static_cast<int32_t>(blockIdx.x);
  const int32_t split = static_cast<int32_t>(blockIdx.y);
  const int32_t row0 = tile * 16;
  const bool is_inj_tile = (row0 >= 256);
  if (is_inj_tile && !has_inj) return;

  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t warp = tid >> 5;
  const int32_t lane = tid & 31;
  const int32_t g = lane >> 2;
  const int32_t t = lane & 3;

  const int32_t w_beg = split * kWinPerSplit;
  const int32_t w_end = w_beg + kWinPerSplit;

  const int32_t r_lo = row0 + g;
  const int32_t r_hi = row0 + g + 8;
  const half* w_lo_base = is_inj_tile
                              ? (w_inj + static_cast<size_t>(min(g, 3)) * kTotalK)
                              : (w_down + static_cast<size_t>(r_lo) * kTotalK);
  const half* w_hi_base = is_inj_tile
                              ? w_lo_base
                              : (w_down + static_cast<size_t>(r_hi) * kTotalK);
  const uint4* w_lo_ptr = reinterpret_cast<const uint4*>(w_lo_base) + 2 * t;
  const uint4* w_hi_ptr = reinterpret_cast<const uint4*>(w_hi_base) + 2 * t;
  const int32_t tok = m_off + min(g, m_actual - 1);
  const uint4* x_ptr =
      reinterpret_cast<const uint4*>(x_normed + static_cast<size_t>(tok) * kTotalK) + 2 * t;

  float acc_a[4] = {0.f, 0.f, 0.f, 0.f};
  float acc_b[4] = {0.f, 0.f, 0.f, 0.f};
  for (int32_t w = w_beg + warp; w < w_end; w += WARPS) {
    const uint4 wl0 = ld_global_cs_u4(w_lo_ptr + 8 * w);
    const uint4 wl1 = ld_global_cs_u4(w_lo_ptr + 8 * w + 1);
    const uint4 wh0 = is_inj_tile ? wl0 : ld_global_cs_u4(w_hi_ptr + 8 * w);
    const uint4 wh1 = is_inj_tile ? wl1 : ld_global_cs_u4(w_hi_ptr + 8 * w + 1);
    const uint4 xv0 = __ldg(x_ptr + 8 * w);
    const uint4 xv1 = __ldg(x_ptr + 8 * w + 1);
    hc_mma_k16_sm75(acc_a, wl0, wh0, xv0);
    hc_mma_k16_sm75(acc_b, wl1, wh1, xv1);
  }

  s_part[warp][0][lane] = acc_a[0] + acc_b[0];
  s_part[warp][1][lane] = acc_a[1] + acc_b[1];
  s_part[warp][2][lane] = acc_a[2] + acc_b[2];
  s_part[warp][3][lane] = acc_a[3] + acc_b[3];
  __syncthreads();

  if (warp == 0) {
    float v0 = 0.f, v1 = 0.f, v2 = 0.f, v3 = 0.f;
#pragma unroll
    for (int w = 0; w < WARPS; ++w) {
      v0 += s_part[w][0][lane];
      v1 += s_part[w][1][lane];
      v2 += s_part[w][2][lane];
      v3 += s_part[w][3][lane];
    }
    float* dst = partials + static_cast<size_t>(split) * (260 * 8);
    if (!is_inj_tile) {
      if (2 * t < m_actual) dst[r_lo * 8 + 2 * t] = v0;
      if (2 * t + 1 < m_actual) dst[r_lo * 8 + 2 * t + 1] = v1;
      if (2 * t < m_actual) dst[r_hi * 8 + 2 * t] = v2;
      if (2 * t + 1 < m_actual) dst[r_hi * 8 + 2 * t + 1] = v3;
    } else if (g < 4) {
      if (2 * t < m_actual) dst[(256 + g) * 8 + 2 * t] = v0;
      if (2 * t + 1 < m_actual) dst[(256 + g) * 8 + 2 * t + 1] = v1;
    }
  }
}

template <int SPLIT_K>
__global__ __launch_bounds__(256, 4) void hc_down_splitk_reduce_silu_sm75_kernel(
    const float* __restrict__ partials, half* __restrict__ out_lora,
    half* __restrict__ out_inj, int32_t m_actual, int32_t m_off, bool has_inj) {
  const int32_t idx = static_cast<int32_t>(blockIdx.x) * 256 + static_cast<int32_t>(threadIdx.x);
  const int32_t total_rows = has_inj ? 260 : 256;
  if (idx >= total_rows * m_actual) return;
  const int32_t row = idx / m_actual;
  const int32_t mi = idx - row * m_actual;
  float sum = 0.f;
#pragma unroll
  for (int s = 0; s < SPLIT_K; ++s) {
    sum += partials[static_cast<size_t>(s) * (260 * 8) + row * 8 + mi];
  }
  const int32_t tok = m_off + mi;
  if (row >= 256) {
    out_inj[static_cast<size_t>(tok) * 4 + (row - 256)] = __float2half_rn(sum);
  } else {
    const float scaled = __half2float(__float2half_rn(sum)) * 0.25f;
    out_lora[static_cast<size_t>(tok) * 256 + row] = __float2half_rn(silu_f32(scaled));
  }
}

// 128-bit streaming Tensor Core HC up-mix (1 <= M <= 8, H=2048, R=256, HC=4):
// 128 CTAs (16 cols/CTA), 4 warps = 4 branches, zero shuffles, ~507 GB/s (~8.3 us).
__global__ __launch_bounds__(128, 4) void hc_up_mix_tc16_sm75_kernel(
    const half* __restrict__ lora, const half* __restrict__ w_up,
    const half* __restrict__ x_normed, half* __restrict__ out_hidden,
    int32_t m_actual, int32_t m_off) {
  __shared__ float s_br[4][8][16];
  const int32_t col0 = static_cast<int32_t>(blockIdx.x) * 16;
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t br = tid >> 5;
  const int32_t lane = tid & 31;
  const int32_t g = lane >> 2;
  const int32_t t = lane & 3;
  const int32_t r_lo = col0 + g;
  const int32_t r_hi = col0 + g + 8;

  const uint4* w_lo_ptr =
      reinterpret_cast<const uint4*>(w_up + (static_cast<size_t>(br) * 2048 + r_lo) * 256) + 2 * t;
  const uint4* w_hi_ptr =
      reinterpret_cast<const uint4*>(w_up + (static_cast<size_t>(br) * 2048 + r_hi) * 256) + 2 * t;
  const int32_t tok = m_off + min(g, m_actual - 1);
  const uint4* x_ptr =
      reinterpret_cast<const uint4*>(lora + static_cast<size_t>(tok) * 256) + 2 * t;

  float acc_a[4] = {0.f, 0.f, 0.f, 0.f};
  float acc_b[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
  for (int w = 0; w < 4; ++w) {
    const uint4 wl0 = ld_global_cs_u4(w_lo_ptr + 8 * w);
    const uint4 wl1 = ld_global_cs_u4(w_lo_ptr + 8 * w + 1);
    const uint4 wh0 = ld_global_cs_u4(w_hi_ptr + 8 * w);
    const uint4 wh1 = ld_global_cs_u4(w_hi_ptr + 8 * w + 1);
    const uint4 xv0 = __ldg(x_ptr + 8 * w);
    const uint4 xv1 = __ldg(x_ptr + 8 * w + 1);
    hc_mma_k16_sm75(acc_a, wl0, wh0, xv0);
    hc_mma_k16_sm75(acc_b, wl1, wh1, xv1);
  }

  const int32_t t0 = 2 * t;
  const int32_t t1 = 2 * t + 1;
  const float c0 = acc_a[0] + acc_b[0];
  const float c1 = acc_a[1] + acc_b[1];
  const float c2 = acc_a[2] + acc_b[2];
  const float c3 = acc_a[3] + acc_b[3];
  if (t0 < m_actual) {
    const size_t base = (static_cast<size_t>(m_off + t0) * 4u + br) * 2048u;
    const float x0 = __half2float(__ldg(x_normed + base + r_lo));
    const float x2 = __half2float(__ldg(x_normed + base + r_hi));
    s_br[br][t0][g] = sigmoid_f32(__half2float(__float2half_rn(c0))) * x0;
    s_br[br][t0][g + 8] = sigmoid_f32(__half2float(__float2half_rn(c2))) * x2;
  }
  if (t1 < m_actual) {
    const size_t base = (static_cast<size_t>(m_off + t1) * 4u + br) * 2048u;
    const float x1 = __half2float(__ldg(x_normed + base + r_lo));
    const float x3 = __half2float(__ldg(x_normed + base + r_hi));
    s_br[br][t1][g] = sigmoid_f32(__half2float(__float2half_rn(c1))) * x1;
    s_br[br][t1][g + 8] = sigmoid_f32(__half2float(__float2half_rn(c3))) * x3;
  }
  __syncthreads();

  const int32_t out_mi = tid >> 4;
  const int32_t out_c = tid & 15;
  if (out_mi < m_actual) {
    const float s = (s_br[0][out_mi][out_c] + s_br[1][out_mi][out_c] +
                     s_br[2][out_mi][out_c] + s_br[3][out_mi][out_c]) * 0.25f;
    out_hidden[static_cast<size_t>(m_off + out_mi) * 2048u + col0 + out_c] =
        __float2half_rn(s);
  }
}

// BM=64, BN=32, BK=32, 256 threads (8 warps = 2 M-groups x 4 branches).
// Register-staged 2-stage XOR-swizzled SMEM (24 KiB <= 48 KiB / 64 KiB) +
// native Turing ldmatrix_x4 + mma_m16n8k8_pair_f16_f32.
#include "kernels/norm_quant/hc_prefill_sm75.cuh"
// ============================================================================
// 5. SiLU-Scale & 5-Way Concat
// ============================================================================

__global__ __launch_bounds__(256, 4) void silu_scale_fp16_sm75_kernel(
    const half* __restrict__ input, half* __restrict__ output, int64_t numel,
    float scale) {
  const int64_t idx =
      static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx < numel) {
    output[idx] =
        __float2half(silu_f32(__half2float(__ldg(input + idx)) * scale));
  }
}

__global__ __launch_bounds__(256, 4) void concat_5way_fp16_sm75_kernel(
    const half* __restrict__ s0, const half* __restrict__ s1,
    const half* __restrict__ s2, const half* __restrict__ s3,
    const half* __restrict__ s4, half* __restrict__ dst, int32_t num_rows,
    int32_t cols_per_src) {
  const int32_t row = static_cast<int32_t>(blockIdx.y);
  const int32_t col = static_cast<int32_t>(blockIdx.x) * 256 + threadIdx.x;
  if (row >= num_rows || col >= cols_per_src) return;
  const size_t src_off = static_cast<size_t>(row) * cols_per_src + col;
  const size_t dst_row = static_cast<size_t>(row) * (5 * cols_per_src);
  dst[dst_row + 0 * cols_per_src + col] = s0[src_off];
  dst[dst_row + 1 * cols_per_src + col] = s1[src_off];
  dst[dst_row + 2 * cols_per_src + col] = s2[src_off];
  dst[dst_row + 3 * cols_per_src + col] = s3[src_off];
  dst[dst_row + 4 * cols_per_src + col] = s4[src_off];
}

}  // namespace

// ============================================================================
// Public C ABI Exports (22 symbols)
// ============================================================================

extern "C" OnecatStatus onecat_hc_rms_norm_fp16(const OnecatHcNormDesc* desc,
                                                OnecatStream stream) {
  if (!desc || desc->num_tokens < 0) return ONECAT_ERR_INVALID_ARG;
  if (desc->num_tokens == 0) return ONECAT_OK;
  const int32_t hc = (desc->hc_count > 0) ? desc->hc_count : 4;
  const int32_t H = (desc->hidden_size > 0) ? desc->hidden_size : 2048;
  onecat::detail::ScopedDevice dg(onecat::detail::unwrap_stream_device(stream));
  if (dg.err != cudaSuccess) return onecat::detail::check_cuda(dg.err, "hcn");
  hc_rms_norm_sm75_kernel<<<static_cast<unsigned>(desc->num_tokens * hc), 256,
                            0, onecat::detail::unwrap_stream(stream)>>>(
      static_cast<const half*>(desc->x), static_cast<const half*>(desc->weight),
      static_cast<half*>(desc->output), desc->num_tokens, hc, H, desc->eps,
      desc->per_branch_weight);
  return check_kernel_launch("hc_rms_norm_sm75");
}

extern "C" OnecatStatus onecat_hc_rms_norm_inj_fp16(const OnecatHcNormDesc* desc,
                                                    OnecatStream stream) {
  OnecatStatus st = onecat_hc_rms_norm_fp16(desc, stream);
  if (st != ONECAT_OK || !desc || desc->num_tokens == 0) return st;
  if (desc->w_inj != nullptr && desc->out_inj != nullptr) {
    onecat::detail::ScopedDevice dg(
        onecat::detail::unwrap_stream_device(stream));
    if (dg.err != cudaSuccess) return onecat::detail::check_cuda(dg.err, "hci");
    const int32_t hc = (desc->hc_count > 0) ? desc->hc_count : 4;
    const int32_t H = (desc->hidden_size > 0) ? desc->hidden_size : 2048;
    if (hc == 4 && (H & 7) == 0) {
      if (desc->num_tokens >= 32) {
        hc_inj_proj_hc4_prefill_sm75_kernel<<<
            static_cast<unsigned>(ceil_div(desc->num_tokens, 4)), 256, 0,
            onecat::detail::unwrap_stream(stream)>>>(
            static_cast<const half*>(desc->output),
            static_cast<const half*>(desc->w_inj),
            static_cast<half*>(desc->out_inj), desc->num_tokens, H);
      } else {
        const dim3 grid(static_cast<unsigned>(desc->num_tokens), 4u);
        hc_inj_proj_hc4_split_sm75_kernel<<<
            grid, 256, 0, onecat::detail::unwrap_stream(stream)>>>(
            static_cast<const half*>(desc->output),
            static_cast<const half*>(desc->w_inj),
            static_cast<half*>(desc->out_inj), desc->num_tokens, H);
      }
    } else {
      const dim3 grid(static_cast<unsigned>(desc->num_tokens),
                      static_cast<unsigned>(hc));
      hc_inj_proj_sm75_kernel<<<grid, 256, 0,
                                onecat::detail::unwrap_stream(stream)>>>(
          static_cast<const half*>(desc->output),
          static_cast<const half*>(desc->w_inj),
          static_cast<half*>(desc->out_inj), desc->num_tokens, hc, H);
    }
    return check_kernel_launch("hc_inj_proj_sm75");
  }
  return ONECAT_OK;
}

extern "C" OnecatStatus onecat_hc_combine_fp16(const OnecatHcCombineDesc* desc,
                                               OnecatStream stream) {
  if (!desc || desc->num_tokens < 0) return ONECAT_ERR_INVALID_ARG;
  if (desc->num_tokens == 0) return ONECAT_OK;
  const int32_t hc = (desc->hc_count > 0) ? desc->hc_count : 4;
  const int32_t H = (desc->hidden_size > 0) ? desc->hidden_size : 2048;
  onecat::detail::ScopedDevice dg(onecat::detail::unwrap_stream_device(stream));
  if (dg.err != cudaSuccess) return onecat::detail::check_cuda(dg.err, "hcc");
  if (H == 2048) {
    hc_combine_h2048_vec_sm75_kernel<<<
        static_cast<unsigned>(desc->num_tokens * hc), 256, 0,
        onecat::detail::unwrap_stream(stream)>>>(
        static_cast<const half*>(desc->x_residual),
        static_cast<const half*>(desc->block_out),
        static_cast<const half*>(desc->inj_logits), nullptr,
        static_cast<half*>(desc->out_hyper), nullptr, desc->num_tokens, hc,
        desc->eps, desc->per_branch_weight);
  } else {
    hc_combine_sm75_kernel<<<static_cast<unsigned>(desc->num_tokens * hc), 256,
                             0, onecat::detail::unwrap_stream(stream)>>>(
        static_cast<const half*>(desc->x_residual),
        static_cast<const half*>(desc->block_out),
        static_cast<const half*>(desc->inj_logits), nullptr,
        static_cast<half*>(desc->out_hyper), nullptr, desc->num_tokens, hc, H,
        desc->eps, desc->per_branch_weight);
  }
  return check_kernel_launch("hc_combine_sm75");
}

extern "C" OnecatStatus onecat_hc_combine_rms_norm_fp16(
    const OnecatHcCombineDesc* desc, OnecatStream stream) {
  if (!desc || desc->num_tokens < 0) return ONECAT_ERR_INVALID_ARG;
  if (desc->num_tokens == 0) return ONECAT_OK;
  const int32_t hc = (desc->hc_count > 0) ? desc->hc_count : 4;
  const int32_t H = (desc->hidden_size > 0) ? desc->hidden_size : 2048;
  onecat::detail::ScopedDevice dg(onecat::detail::unwrap_stream_device(stream));
  if (dg.err != cudaSuccess) return onecat::detail::check_cuda(dg.err, "hccn");
  if (H == 2048) {
    hc_combine_h2048_vec_sm75_kernel<<<
        static_cast<unsigned>(desc->num_tokens * hc), 256, 0,
        onecat::detail::unwrap_stream(stream)>>>(
        static_cast<const half*>(desc->x_residual),
        static_cast<const half*>(desc->block_out),
        static_cast<const half*>(desc->inj_logits),
        static_cast<const half*>(desc->norm_w),
        static_cast<half*>(desc->out_hyper),
        static_cast<half*>(desc->out_normed), desc->num_tokens, hc, desc->eps,
        desc->per_branch_weight);
  } else {
    hc_combine_sm75_kernel<<<static_cast<unsigned>(desc->num_tokens * hc), 256,
                             0, onecat::detail::unwrap_stream(stream)>>>(
        static_cast<const half*>(desc->x_residual),
        static_cast<const half*>(desc->block_out),
        static_cast<const half*>(desc->inj_logits),
        static_cast<const half*>(desc->norm_w),
        static_cast<half*>(desc->out_hyper),
        static_cast<half*>(desc->out_normed), desc->num_tokens, hc, H,
        desc->eps, desc->per_branch_weight);
  }
  return check_kernel_launch("hc_combine_rms_norm_sm75");
}

extern "C" OnecatStatus onecat_hc_combine_rms_norm_inj_fp16(
    const OnecatHcCombineDesc* desc, OnecatStream stream) {
  OnecatStatus st = onecat_hc_combine_rms_norm_fp16(desc, stream);
  if (st != ONECAT_OK || !desc || desc->num_tokens == 0) return st;
  if (desc->next_w_inj != nullptr && desc->out_next_inj != nullptr) {
    onecat::detail::ScopedDevice dg(
        onecat::detail::unwrap_stream_device(stream));
    if (dg.err != cudaSuccess) {
      return onecat::detail::check_cuda(dg.err, "hccni");
    }
    const int32_t hc = (desc->hc_count > 0) ? desc->hc_count : 4;
    const int32_t H = (desc->hidden_size > 0) ? desc->hidden_size : 2048;
    if (hc == 4 && (H & 7) == 0) {
      if (desc->num_tokens >= 32) {
        hc_inj_proj_hc4_prefill_sm75_kernel<<<
            static_cast<unsigned>(ceil_div(desc->num_tokens, 4)), 256, 0,
            onecat::detail::unwrap_stream(stream)>>>(
            static_cast<const half*>(desc->out_normed),
            static_cast<const half*>(desc->next_w_inj),
            static_cast<half*>(desc->out_next_inj), desc->num_tokens, H);
      } else {
        const dim3 grid(static_cast<unsigned>(desc->num_tokens), 4u);
        hc_inj_proj_hc4_split_sm75_kernel<<<
            grid, 256, 0, onecat::detail::unwrap_stream(stream)>>>(
            static_cast<const half*>(desc->out_normed),
            static_cast<const half*>(desc->next_w_inj),
            static_cast<half*>(desc->out_next_inj), desc->num_tokens, H);
      }
    } else {
      const dim3 grid(static_cast<unsigned>(desc->num_tokens),
                      static_cast<unsigned>(hc));
      hc_inj_proj_sm75_kernel<<<grid, 256, 0,
                                onecat::detail::unwrap_stream(stream)>>>(
          static_cast<const half*>(desc->out_normed),
          static_cast<const half*>(desc->next_w_inj),
          static_cast<half*>(desc->out_next_inj), desc->num_tokens, hc, H);
    }
    return check_kernel_launch("hc_combine_inj_proj_sm75");
  }
  return ONECAT_OK;
}

extern "C" OnecatStatus onecat_hc_mix_epilogue_fp16(
    const void* x_normed, const void* gate_logits, void* out_mixed,
    int32_t num_tokens, int32_t hc_count, int32_t hidden_size,
    OnecatStream stream) {
  if (num_tokens < 0 || hc_count <= 0 || hidden_size <= 0) {
    return ONECAT_ERR_INVALID_ARG;
  }
  if (num_tokens == 0) return ONECAT_OK;
  onecat::detail::ScopedDevice dg(onecat::detail::unwrap_stream_device(stream));
  if (dg.err != cudaSuccess) return onecat::detail::check_cuda(dg.err, "hcme");
  hc_mix_epilogue_sm75_kernel<<<static_cast<unsigned>(num_tokens), 256, 0,
                                onecat::detail::unwrap_stream(stream)>>>(
      static_cast<const half*>(x_normed), static_cast<const half*>(gate_logits),
      static_cast<half*>(out_mixed), num_tokens, hc_count, hidden_size);
  return check_kernel_launch("hc_mix_epilogue_sm75");
}

extern "C" OnecatStatus onecat_hc_down_silu_inj(
    const void* x_normed, const void* w_down, const void* w_inj, void* out_lora,
    void* out_inj, int32_t num_tokens, OnecatStream stream) {
  if (num_tokens < 0) return ONECAT_ERR_INVALID_ARG;
  if (num_tokens == 0) return ONECAT_OK;
  onecat::detail::ScopedDevice dg(onecat::detail::unwrap_stream_device(stream));
  if (dg.err != cudaSuccess) return onecat::detail::check_cuda(dg.err, "hcd");
  const bool has_inj = (w_inj != nullptr && out_inj != nullptr);
  cudaStream_t cu_stream = onecat::detail::unwrap_stream(stream);
  if (num_tokens > 8) {
    const int32_t total_n = 256 + (has_inj ? 4 : 0);
    const dim3 grid(static_cast<unsigned>(ceil_div(total_n, 64)),
                    static_cast<unsigned>(ceil_div(num_tokens, 64)));
    hc_down_silu_inj_prefill_sm75_kernel<<<grid, 128, 0, cu_stream>>>(
        static_cast<const half*>(x_normed), static_cast<const half*>(w_down),
        static_cast<const half*>(w_inj), static_cast<half*>(out_lora),
        static_cast<half*>(out_inj), num_tokens, 8192, 256, 4, has_inj);
    return check_kernel_launch("hc_down_silu_inj_prefill_sm75");
  }
  float* splitk_part = onecat::detail::stream_hc_down_splitk_partial(stream);
  const bool tc_aligned =
      splitk_part != nullptr &&
      (((reinterpret_cast<uintptr_t>(x_normed) |
         reinterpret_cast<uintptr_t>(w_down) |
         (has_inj ? reinterpret_cast<uintptr_t>(w_inj) : 0u)) & 15u) == 0u);
  if (tc_aligned) {
    constexpr int kSplitK = 8;
    const unsigned tile_x = has_inj ? 17u : 16u;
    const int32_t total_rows = has_inj ? 260 : 256;
    for (int32_t m0 = 0; m0 < num_tokens; m0 += 8) {
      const int32_t bm = (num_tokens - m0 < 8) ? (num_tokens - m0) : 8;
      const dim3 g1(tile_x, static_cast<unsigned>(kSplitK));
      hc_down_tc16_splitk_sm75_kernel<4, kSplitK><<<g1, 128, 0, cu_stream>>>(
          static_cast<const half*>(x_normed), static_cast<const half*>(w_down),
          static_cast<const half*>(w_inj), splitk_part, bm, m0, has_inj);
      OnecatStatus st = check_kernel_launch("hc_down_tc16_splitk_sm75");
      if (st != ONECAT_OK) return st;
      const unsigned rblk = static_cast<unsigned>(ceil_div(total_rows * bm, 256));
      hc_down_splitk_reduce_silu_sm75_kernel<kSplitK><<<rblk, 256, 0, cu_stream>>>(
          splitk_part, static_cast<half*>(out_lora),
          static_cast<half*>(out_inj), bm, m0, has_inj);
      st = check_kernel_launch("hc_down_splitk_reduce_silu_sm75");
      if (st != ONECAT_OK) return st;
    }
    return ONECAT_OK;
  }
  const unsigned rows = static_cast<unsigned>(256 + (has_inj ? 4 : 0));
  for (int32_t m0 = 0; m0 < num_tokens; m0 += 8) {
    const int32_t bm = (num_tokens - m0 < 8) ? (num_tokens - m0) : 8;
    if (bm == 1) {
      hc_down_silu_inj_vec_sm75_kernel<1><<<rows, 256, 0, cu_stream>>>(
          static_cast<const half*>(x_normed), static_cast<const half*>(w_down),
          static_cast<const half*>(w_inj), static_cast<half*>(out_lora),
          static_cast<half*>(out_inj), bm, m0, 8192, 256, 4);
    } else if (bm <= 4) {
      hc_down_silu_inj_vec_sm75_kernel<4><<<rows, 256, 0, cu_stream>>>(
          static_cast<const half*>(x_normed), static_cast<const half*>(w_down),
          static_cast<const half*>(w_inj), static_cast<half*>(out_lora),
          static_cast<half*>(out_inj), bm, m0, 8192, 256, 4);
    } else {
      hc_down_silu_inj_vec_sm75_kernel<8><<<rows, 256, 0, cu_stream>>>(
          static_cast<const half*>(x_normed), static_cast<const half*>(w_down),
          static_cast<const half*>(w_inj), static_cast<half*>(out_lora),
          static_cast<half*>(out_inj), bm, m0, 8192, 256, 4);
    }
  }
  return check_kernel_launch("hc_down_silu_inj_vec_sm75");
}

extern "C" OnecatStatus onecat_hc_up_mix(const void* lora, const void* w_up,
                                         const void* x_normed, void* out_hidden,
                                         int32_t num_tokens,
                                         OnecatStream stream) {
  if (num_tokens < 0) return ONECAT_ERR_INVALID_ARG;
  if (num_tokens == 0) return ONECAT_OK;
  onecat::detail::ScopedDevice dg(onecat::detail::unwrap_stream_device(stream));
  if (dg.err != cudaSuccess) return onecat::detail::check_cuda(dg.err, "hcu");
  cudaStream_t cu_stream = onecat::detail::unwrap_stream(stream);
  if (num_tokens > 8) {
    const dim3 grid(64u, static_cast<unsigned>(ceil_div(num_tokens, 64)));
    hc_up_mix_prefill_sm75_kernel<<<grid, 256, 0, cu_stream>>>(
        static_cast<const half*>(lora), static_cast<const half*>(w_up),
        static_cast<const half*>(x_normed), static_cast<half*>(out_hidden),
        num_tokens, 2048, 256);
    return check_kernel_launch("hc_up_mix_prefill_sm75");
  }
  const bool up_tc16_aligned =
      (((reinterpret_cast<uintptr_t>(lora) |
         reinterpret_cast<uintptr_t>(w_up)) & 15u) == 0u);
  const unsigned gx = static_cast<unsigned>(ceil_div(2048, 4));
  for (int32_t m0 = 0; m0 < num_tokens; m0 += 8) {
    const int32_t bm = (num_tokens - m0 < 8) ? (num_tokens - m0) : 8;
    if (up_tc16_aligned) {
      hc_up_mix_tc16_sm75_kernel<<<128, 128, 0, cu_stream>>>(
          static_cast<const half*>(lora), static_cast<const half*>(w_up),
          static_cast<const half*>(x_normed), static_cast<half*>(out_hidden),
          bm, m0);
    } else if (bm == 1) {
      hc_up_mix_vec_sm75_kernel<1><<<gx, 128, 0, cu_stream>>>(
          static_cast<const half*>(lora), static_cast<const half*>(w_up),
          static_cast<const half*>(x_normed), static_cast<half*>(out_hidden),
          bm, m0, 2048, 256, 4);
    } else {
      hc_up_mix_tc8_sm75_kernel<<<256, 128, 0, cu_stream>>>(
          static_cast<const half*>(lora), static_cast<const half*>(w_up),
          static_cast<const half*>(x_normed), static_cast<half*>(out_hidden),
          bm, m0, 2048, 256);
    }
  }
  return check_kernel_launch("hc_up_mix_vec_sm75");
}

extern "C" OnecatStatus onecat_hc_pack_m8_weights(
    const void* w_down, const void* w_inj, void* dst_down_packed,
    const void* w_up, void* dst_up_packed, OnecatStream stream) {
  onecat::detail::ScopedDevice dg(onecat::detail::unwrap_stream_device(stream));
  if (dg.err != cudaSuccess) return onecat::detail::check_cuda(dg.err, "hcp");
  cudaStream_t cu = onecat::detail::unwrap_stream(stream);
  if (w_down && dst_down_packed) {
    const size_t wd_bytes = 256u * 8192u * sizeof(half);
    cudaError_t e = cudaMemcpyAsync(dst_down_packed, w_down, wd_bytes,
                                    cudaMemcpyDeviceToDevice, cu);
    if (e != cudaSuccess) return onecat::detail::check_cuda(e, "hcp_wd");
    if (w_inj) {
      e = cudaMemcpyAsync(static_cast<uint8_t*>(dst_down_packed) + wd_bytes,
                          w_inj, 4u * 8192u * sizeof(half),
                          cudaMemcpyDeviceToDevice, cu);
      if (e != cudaSuccess) return onecat::detail::check_cuda(e, "hcp_wi");
    }
  }
  if (w_up && dst_up_packed) {
    cudaError_t e = cudaMemcpyAsync(dst_up_packed, w_up,
                                    8192u * 256u * sizeof(half),
                                    cudaMemcpyDeviceToDevice, cu);
    if (e != cudaSuccess) return onecat::detail::check_cuda(e, "hcp_wu");
  }
  return ONECAT_OK;
}

extern "C" OnecatStatus onecat_hc_down_silu_inj_m8_packed(
    const void* x_normed, const void* w_down_packed, void* out_lora,
    void* out_inj, int32_t num_tokens, bool has_inj, OnecatStream stream) {
  const void* w_inj =
      has_inj ? (static_cast<const uint8_t*>(w_down_packed) +
                 256u * 8192u * sizeof(half))
              : nullptr;
  return onecat_hc_down_silu_inj(x_normed, w_down_packed, w_inj, out_lora,
                                 has_inj ? out_inj : nullptr, num_tokens,
                                 stream);
}

extern "C" OnecatStatus onecat_hc_up_mix_m8_packed(
    const void* lora, const void* w_up_packed, const void* x_normed,
    void* out_hidden, int32_t num_tokens, OnecatStream stream) {
  return onecat_hc_up_mix(lora, w_up_packed, x_normed, out_hidden, num_tokens,
                          stream);
}

extern "C" OnecatStatus onecat_silu_scale_fp16(const void* input, void* output,
                                               int64_t numel, float scale,
                                               OnecatStream stream) {
  if (numel <= 0) return ONECAT_OK;
  if (!input || !output) return ONECAT_ERR_INVALID_ARG;
  onecat::detail::ScopedDevice dg(onecat::detail::unwrap_stream_device(stream));
  if (dg.err != cudaSuccess) return onecat::detail::check_cuda(dg.err, "ss");
  silu_scale_fp16_sm75_kernel<<<static_cast<unsigned>((numel + 255) / 256), 256,
                                0, onecat::detail::unwrap_stream(stream)>>>(
      static_cast<const half*>(input), static_cast<half*>(output), numel, scale);
  return check_kernel_launch("silu_scale_fp16_sm75");
}

extern "C" OnecatStatus onecat_concat_5way_fp16(
    const OnecatConcat5WayDesc* desc, OnecatStream stream) {
  if (!desc || desc->num_rows < 0 || desc->cols_per_src <= 0) {
    return ONECAT_ERR_INVALID_ARG;
  }
  if (desc->num_rows == 0) return ONECAT_OK;
  onecat::detail::ScopedDevice dg(onecat::detail::unwrap_stream_device(stream));
  if (dg.err != cudaSuccess) return onecat::detail::check_cuda(dg.err, "c5");
  const dim3 grid(static_cast<unsigned>(ceil_div(desc->cols_per_src, 256)),
                  static_cast<unsigned>(desc->num_rows));
  concat_5way_fp16_sm75_kernel<<<grid, 256, 0,
                                 onecat::detail::unwrap_stream(stream)>>>(
      static_cast<const half*>(desc->src0),
      static_cast<const half*>(desc->src1),
      static_cast<const half*>(desc->src2),
      static_cast<const half*>(desc->src3),
      static_cast<const half*>(desc->src4), static_cast<half*>(desc->dst),
      desc->num_rows, desc->cols_per_src);
  return check_kernel_launch("concat_5way_fp16_sm75");
}

// TP4-only 1-hop HCX & Prefill Peer ops return ONECAT_ERR_UNSUPPORTED cleanly
// so the Rust engine automatically uses standard HC + NVLink AllReduce path.
extern "C" OnecatStatus onecat_hc_pack_1hop_fp16_weights(
    const OnecatHcPack1HopDesc* desc, OnecatStream stream) {
  (void)desc;
  (void)stream;
  onecat::detail::set_last_error("onecat_hc_pack_1hop_fp16_weights: TP4 only");
  return ONECAT_ERR_UNSUPPORTED;
}

extern "C" OnecatStatus onecat_hc_1hop_ex(const OnecatHc1HopDesc* desc,
                                          OnecatStream stream) {
  (void)desc;
  (void)stream;
  onecat::detail::set_last_error("onecat_hc_1hop_ex: TP4 only");
  return ONECAT_ERR_UNSUPPORTED;
}

extern "C" OnecatStatus onecat_hc_1hop_ar_combine(const OnecatHc1HopDesc* desc,
                                                  OnecatStream stream) {
  (void)desc;
  (void)stream;
  onecat::detail::set_last_error("onecat_hc_1hop_ar_combine: TP4 only");
  return ONECAT_ERR_UNSUPPORTED;
}

extern "C" OnecatStatus onecat_hc_1hop(const OnecatHc1HopDesc* desc,
                                       OnecatStream stream) {
  (void)desc;
  (void)stream;
  onecat::detail::set_last_error("onecat_hc_1hop: TP4 only");
  return ONECAT_ERR_UNSUPPORTED;
}

extern "C" OnecatStatus onecat_hc_prefill_peer_create(
    OnecatSession sess, OnecatComm comm, int32_t max_rows, int32_t hidden_size,
    OnecatStream stream, OnecatHcPeerPool* out_pool) {
  (void)sess;
  (void)comm;
  (void)max_rows;
  (void)hidden_size;
  (void)stream;
  if (out_pool) *out_pool = nullptr;
  onecat::detail::set_last_error("onecat_hc_prefill_peer_create: TP4 only");
  return ONECAT_ERR_UNSUPPORTED;
}

extern "C" void onecat_hc_prefill_peer_destroy(OnecatHcPeerPool pool) {
  (void)pool;
}

extern "C" OnecatStatus onecat_hc_prefill_peer_rs_slot_ptr(
    OnecatHcPeerPool pool, void** out_ptr) {
  (void)pool;
  if (out_ptr) *out_ptr = nullptr;
  return ONECAT_ERR_UNSUPPORTED;
}

extern "C" OnecatStatus onecat_hc_prefill_peer_reduce_combine_norm(
    OnecatHcPeerPool pool, const OnecatHcPeerReduceDesc* desc,
    OnecatStream stream) {
  (void)pool;
  (void)desc;
  (void)stream;
  return ONECAT_ERR_UNSUPPORTED;
}

extern "C" OnecatStatus onecat_hc_prefill_peer_up_mix_allgather(
    OnecatHcPeerPool pool, const OnecatHcPeerUpMixDesc* desc,
    void** out_ag_ptr, OnecatStream stream) {
  (void)pool;
  (void)desc;
  (void)stream;
  if (out_ag_ptr) *out_ag_ptr = nullptr;
  return ONECAT_ERR_UNSUPPORTED;
}
