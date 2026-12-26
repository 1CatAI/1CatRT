// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// 1CatRT — Portable L2 Multi-Head FP8 E4M3 N-Gram Embedding Dequant+Norm & Gated Residual Add.
// STRICT HYGIENE: Zero Torch / ATen / c10 / Python. Zero env lookups. lmem == 0.

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cmath>
#include <cstdint>

#include "onecat/ops_norm_quant.h"
#include "runtime/internal.hpp"

namespace {

__device__ __forceinline__ float e4m3fn_to_f32(uint8_t b) {
  const uint32_t sign = (static_cast<uint32_t>(b) & 0x80u) << 24;
  const uint32_t exp = (static_cast<uint32_t>(b) >> 3) & 0x0Fu;
  const uint32_t mant = static_cast<uint32_t>(b) & 0x07u;
  if (exp == 0u) {
    if (mant == 0u) return __uint_as_float(sign);
    // Subnormal: (-1)^s * (mant / 8) * 2^-6 = mant * 2^-9
    float val = static_cast<float>(mant) * 0.001953125f;
    return (sign != 0u) ? -val : val;
  }
  if (exp == 15u && mant == 7u) {
    return 0.0f;  // NaN guard
  }
  const uint32_t f32_bits = sign | ((exp + 120u) << 23) | (mant << 20);
  return __uint_as_float(f32_bits);
}

__device__ __forceinline__ float bf16_round_f32(float x) {
  return __bfloat162float(__float2bfloat16_rn(x));
}

__device__ __forceinline__ float warp_sum_f32(float v) {
  v += __shfl_xor_sync(0xFFFFFFFFu, v, 16);
  v += __shfl_xor_sync(0xFFFFFFFFu, v, 8);
  v += __shfl_xor_sync(0xFFFFFFFFu, v, 4);
  v += __shfl_xor_sync(0xFFFFFFFFu, v, 2);
  v += __shfl_xor_sync(0xFFFFFFFFu, v, 1);
  return v;
}

// One CTA (128 threads = 4 warps) per (token, local_head). Supports head_dim <= 256.
__global__ __launch_bounds__(128, 4) void ngram_fp8_dequant_norm_fp16_kernel(
    const uint8_t* __restrict__ raw_fp8, const __nv_bfloat16* __restrict__ scales_bf16,
    const uint8_t* __restrict__ owned_mask, const __half* __restrict__ head_norm_w,
    __half* __restrict__ out_fp16, int32_t num_tokens, int32_t local_heads,
    int32_t head_dim, float eps) {
  const int32_t tok = static_cast<int32_t>(blockIdx.x);
  const int32_t head = static_cast<int32_t>(blockIdx.y);
  if (tok >= num_tokens || head >= local_heads) return;

  const int32_t row_id = tok * local_heads + head;
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t warp = tid >> 5;
  const int32_t lane = tid & 31;
  const bool owned = (__ldg(owned_mask + row_id) != 0u);
  const float scale = owned ? __bfloat162float(__ldg(scales_bf16 + row_id)) : 0.0f;

  float val0 = 0.0f;
  float val1 = 0.0f;
  const int32_t d0 = tid;
  const int32_t d1 = tid + 128;
  if (owned && d0 < head_dim) {
    val0 = bf16_round_f32(
        e4m3fn_to_f32(__ldg(raw_fp8 + static_cast<int64_t>(row_id) * head_dim + d0)) *
        scale);
  }
  if (owned && d1 < head_dim) {
    val1 = bf16_round_f32(
        e4m3fn_to_f32(__ldg(raw_fp8 + static_cast<int64_t>(row_id) * head_dim + d1)) *
        scale);
  }

  float sq = val0 * val0 + val1 * val1;
  sq = warp_sum_f32(sq);
  __shared__ float s_sq[4];
  if (lane == 0) s_sq[warp] = sq;
  __syncthreads();

  float inv_rms = 0.0f;
  if (warp == 0) {
    float tot = (lane < 4) ? s_sq[lane] : 0.0f;
    tot = warp_sum_f32(tot);
    if (lane == 0) s_sq[0] = rsqrtf(tot / static_cast<float>(head_dim) + eps);
  }
  __syncthreads();
  inv_rms = s_sq[0];

  const __half* nw = head_norm_w + static_cast<int64_t>(head) * head_dim;
  __half* dst = out_fp16 + static_cast<int64_t>(row_id) * head_dim;
  if (d0 < head_dim) {
    const float w0 = (head_norm_w != nullptr) ? __half2float(__ldg(nw + d0)) : 1.0f;
    dst[d0] = __float2half_rn(val0 * inv_rms * w0);
  }
  if (d1 < head_dim) {
    const float w1 = (head_norm_w != nullptr) ? __half2float(__ldg(nw + d1)) : 1.0f;
    dst[d1] = __float2half_rn(val1 * inv_rms * w1);
  }
}

// One CTA (256 threads = 8 warps) per (token, hc_channel).
// Computes:
//   k_norm = rmsnorm(keys[tok, ch], norm_key[ch], eps)
//   q_norm = rmsnorm(streams[tok, ch], norm_query[ch], eps)
//   dot = sum(k_norm * q_norm) / sqrt(H)
//   gate = sigmoid(sign(dot) * sqrt(max(|dot|, 1e-6)))
//   signal = pre_gamma * rmsnorm(value[tok], 1, eps)
//   delta = half((gate + per_hc_scales[ch]) * signal)
//   streams[tok, ch] += valid_mask[tok] ? delta : 0
__global__ __launch_bounds__(256, 2) void ngram_multihead_gate_add_fp16_kernel(
    __half* __restrict__ streams_inout, const uint8_t* __restrict__ valid_mask,
    const __half* __restrict__ keys_fp16, const __half* __restrict__ value_fp16,
    const __half* __restrict__ norm_key_w, const __half* __restrict__ norm_query_w,
    const __half* __restrict__ pre_gamma, const __half* __restrict__ per_hc_scales,
    int32_t num_tokens, int32_t hc_mult, int32_t hidden_size, float eps) {
  const int32_t tok = static_cast<int32_t>(blockIdx.x);
  const int32_t ch = static_cast<int32_t>(blockIdx.y);
  if (tok >= num_tokens || ch >= hc_mult) return;
  if (__ldg(valid_mask + tok) == 0u) return;

  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t warp = tid >> 5;
  const int32_t lane = tid & 31;

  __half* s_row = streams_inout + (static_cast<int64_t>(tok) * hc_mult + ch) * hidden_size;
  const __half* k_row = keys_fp16 + (static_cast<int64_t>(tok) * hc_mult + ch) * hidden_size;
  const __half* v_row = value_fp16 + static_cast<int64_t>(tok) * hidden_size;
  const __half* nk_w = norm_key_w + static_cast<int64_t>(ch) * hidden_size;
  const __half* nq_w = norm_query_w + static_cast<int64_t>(ch) * hidden_size;
  const __half* sc_w = per_hc_scales + static_cast<int64_t>(ch) * hidden_size;

  float ksq = 0.0f;
  float qsq = 0.0f;
  float vsq = 0.0f;
  float dot_raw = 0.0f;
  for (int32_t d = tid * 2; d < hidden_size; d += 512) {
    const float2 kf = __half22float2(__ldg(reinterpret_cast<const half2*>(k_row + d)));
    const float2 qf = __half22float2(__ldg(reinterpret_cast<const half2*>(s_row + d)));
    const float2 vf = __half22float2(__ldg(reinterpret_cast<const half2*>(v_row + d)));
    const float2 kw = __half22float2(__ldg(reinterpret_cast<const half2*>(nk_w + d)));
    const float2 qw = __half22float2(__ldg(reinterpret_cast<const half2*>(nq_w + d)));
    ksq += kf.x * kf.x + kf.y * kf.y;
    qsq += qf.x * qf.x + qf.y * qf.y;
    vsq += vf.x * vf.x + vf.y * vf.y;
    dot_raw += (kf.x * kw.x) * (qf.x * qw.x) + (kf.y * kw.y) * (qf.y * qw.y);
  }

  __shared__ float s_buf[4][8];
  ksq = warp_sum_f32(ksq);
  qsq = warp_sum_f32(qsq);
  vsq = warp_sum_f32(vsq);
  dot_raw = warp_sum_f32(dot_raw);
  if (lane == 0) {
    s_buf[0][warp] = ksq;
    s_buf[1][warp] = qsq;
    s_buf[2][warp] = vsq;
    s_buf[3][warp] = dot_raw;
  }
  __syncthreads();

  __shared__ float s_gate;
  __shared__ float s_inv_v;
  if (warp == 0) {
    float tk = warp_sum_f32((lane < 8) ? s_buf[0][lane] : 0.0f);
    float tq = warp_sum_f32((lane < 8) ? s_buf[1][lane] : 0.0f);
    float tv = warp_sum_f32((lane < 8) ? s_buf[2][lane] : 0.0f);
    float td = warp_sum_f32((lane < 8) ? s_buf[3][lane] : 0.0f);
    if (lane == 0) {
      const float inv_h = 1.0f / static_cast<float>(hidden_size);
      const float inv_k = rsqrtf(tk * inv_h + eps);
      const float inv_q = rsqrtf(tq * inv_h + eps);
      const float inv_v = rsqrtf(tv * inv_h + eps);
      const float dot = td * inv_k * inv_q * rsqrtf(static_cast<float>(hidden_size));
      const float mag = sqrtf(fmaxf(fabsf(dot), 1e-6f));
      const float signed_v = (dot > 0.0f) ? mag : ((dot < 0.0f) ? -mag : 0.0f);
      s_gate = 1.0f / (1.0f + expf(-signed_v));
      s_inv_v = inv_v;
    }
  }
  __syncthreads();

  const float gate = s_gate;
  const float inv_v = s_inv_v;
  for (int32_t d = tid * 2; d < hidden_size; d += 512) {
    const float2 vf = __half22float2(__ldg(reinterpret_cast<const half2*>(v_row + d)));
    const float2 gf = __half22float2(__ldg(reinterpret_cast<const half2*>(pre_gamma + d)));
    const float2 sf = __half22float2(__ldg(reinterpret_cast<const half2*>(sc_w + d)));
    half2* dst = reinterpret_cast<half2*>(s_row + d);
    const float2 rf = __half22float2(*dst);
    const float sig0 = gf.x * vf.x * inv_v;
    const float sig1 = gf.y * vf.y * inv_v;
    const half2 delta_h = __floats2half2_rn((gate + sf.x) * sig0, (gate + sf.y) * sig1);
    const float2 delta_f = __half22float2(delta_h);
    *dst = __floats2half2_rn(rf.x + delta_f.x, rf.y + delta_f.y);
  }
}

}  // namespace

extern "C" OnecatStatus onecat_ngram_fp8_dequant_norm_fp16(
    const OnecatNgramFp8DequantNormDesc* desc, OnecatStream stream) {
  if (desc == nullptr) {
    onecat::detail::set_last_error("onecat_ngram_fp8_dequant_norm_fp16: null desc");
    return ONECAT_ERR_INVALID_ARG;
  }
  if (desc->num_tokens <= 0 || desc->local_heads <= 0) return ONECAT_OK;
  if (desc->raw_fp8 == nullptr || desc->scales_bf16 == nullptr ||
      desc->owned_mask == nullptr || desc->out_fp16 == nullptr ||
      desc->head_dim <= 0 || desc->head_dim > 256) {
    onecat::detail::set_last_error("onecat_ngram_fp8_dequant_norm_fp16: invalid args");
    return ONECAT_ERR_INVALID_ARG;
  }
  onecat::detail::ScopedDevice dev_guard(onecat::detail::unwrap_stream_device(stream));
  if (dev_guard.err != cudaSuccess) {
    return onecat::detail::check_cuda(dev_guard.err, __FILE__, __LINE__);
  }
  const dim3 grid(static_cast<unsigned int>(desc->num_tokens),
                  static_cast<unsigned int>(desc->local_heads));
  ngram_fp8_dequant_norm_fp16_kernel<<<grid, 128, 0,
                                       onecat::detail::unwrap_stream(stream)>>>(
      desc->raw_fp8, static_cast<const __nv_bfloat16*>(desc->scales_bf16),
      desc->owned_mask, static_cast<const __half*>(desc->head_norm_w_fp16),
      static_cast<__half*>(desc->out_fp16), desc->num_tokens, desc->local_heads,
      desc->head_dim, desc->eps);
  return onecat::detail::check_cuda(cudaGetLastError(), __FILE__, __LINE__);
}

extern "C" OnecatStatus onecat_ngram_multihead_gate_add_fp16(
    const OnecatNgramMultiheadGateAddDesc* desc, OnecatStream stream) {
  if (desc == nullptr) {
    onecat::detail::set_last_error("onecat_ngram_multihead_gate_add_fp16: null desc");
    return ONECAT_ERR_INVALID_ARG;
  }
  if (desc->num_tokens <= 0 || desc->hc_mult <= 0) return ONECAT_OK;
  if (desc->streams_inout_fp16 == nullptr || desc->valid_mask == nullptr ||
      desc->keys_fp16 == nullptr || desc->value_fp16 == nullptr ||
      desc->norm_key_w_fp16 == nullptr || desc->norm_query_w_fp16 == nullptr ||
      desc->pre_gamma_fp16 == nullptr || desc->per_hc_scales_fp16 == nullptr ||
      desc->hidden_size <= 0 || (desc->hidden_size & 1) != 0) {
    onecat::detail::set_last_error("onecat_ngram_multihead_gate_add_fp16: invalid args");
    return ONECAT_ERR_INVALID_ARG;
  }
  onecat::detail::ScopedDevice dev_guard(onecat::detail::unwrap_stream_device(stream));
  if (dev_guard.err != cudaSuccess) {
    return onecat::detail::check_cuda(dev_guard.err, __FILE__, __LINE__);
  }
  const dim3 grid(static_cast<unsigned int>(desc->num_tokens),
                  static_cast<unsigned int>(desc->hc_mult));
  ngram_multihead_gate_add_fp16_kernel<<<grid, 256, 0,
                                         onecat::detail::unwrap_stream(stream)>>>(
      static_cast<__half*>(desc->streams_inout_fp16), desc->valid_mask,
      static_cast<const __half*>(desc->keys_fp16),
      static_cast<const __half*>(desc->value_fp16),
      static_cast<const __half*>(desc->norm_key_w_fp16),
      static_cast<const __half*>(desc->norm_query_w_fp16),
      static_cast<const __half*>(desc->pre_gamma_fp16),
      static_cast<const __half*>(desc->per_hc_scales_fp16), desc->num_tokens,
      desc->hc_mult, desc->hidden_size, desc->eps);
  return onecat::detail::check_cuda(cudaGetLastError(), __FILE__, __LINE__);
}
