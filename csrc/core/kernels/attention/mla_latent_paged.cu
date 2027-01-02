// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// 1CatRT — Portable L2 Absorbed Latent MLA (K=576 = 512+64, V=512) with
// Interleaved 1D/3D MRoPE, Sliding-Window / Sparse-Indexed / Cross-KV Attention,
// and Learnable Attention Sink. Zero Torch/Python/getenv. lmem == 0.

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cmath>
#include <cstdint>

#include "onecat/ops_attention_mla.h"
#include "runtime/internal.hpp"
#include "kernels/attention/mla_latent_paged_hmma.cuh"

namespace {

__device__ __forceinline__ float warp_sum_f32(float v) {
  v += __shfl_xor_sync(0xFFFFFFFFu, v, 16);
  v += __shfl_xor_sync(0xFFFFFFFFu, v, 8);
  v += __shfl_xor_sync(0xFFFFFFFFu, v, 4);
  v += __shfl_xor_sync(0xFFFFFFFFu, v, 2);
  v += __shfl_xor_sync(0xFFFFFFFFu, v, 1);
  return v;
}

__device__ __forceinline__ float interleaved_mrope_angle(
    int32_t tok, int32_t pair_idx, const int32_t* __restrict__ positions,
    const int32_t* __restrict__ mrope_pos3, int32_t mrope_s0, int32_t mrope_s1,
    int32_t mrope_s2, float inv_freq) {
  float pos = 0.0f;
  if (mrope_pos3 != nullptr) {
    // Interleaved MRoPE: axis 0 default, axis 1 at 1,4,7... (< s1*3), axis 2 at 2,5,8... (< s2*3)
    const int32_t mod3 = pair_idx % 3;
    int32_t axis = 0;
    if (mod3 == 1 && pair_idx < mrope_s1 * 3) {
      axis = 1;
    } else if (mod3 == 2 && pair_idx < mrope_s2 * 3) {
      axis = 2;
    }
    pos = static_cast<float>(__ldg(mrope_pos3 + static_cast<int64_t>(tok) * 3 + axis));
  } else {
    pos = static_cast<float>(__ldg(positions + tok));
  }
  return pos * inv_freq;
}

// One CTA (256 threads) per (token, head_or_kv).
// blockIdx.y < num_heads: joins q_latent[tok, h, 0..512] + rot(q_pe[tok, h, 0..64]) -> q_out[tok, h, 0..576]
// blockIdx.y == num_heads: writes [kv_c[tok, 0..512], rot(k_pe[tok, 0..64])] to paged KV cache or ring cache!
__global__ __launch_bounds__(256, 4) void mla_interleaved_rope_join_fp16_kernel(
    const __half* __restrict__ q_latent, const __half* __restrict__ q_pe,
    const __half* __restrict__ kv_c, const __half* __restrict__ k_pe,
    const float* __restrict__ inv_freq, const int32_t* __restrict__ positions,
    const int32_t* __restrict__ mrope_pos3, const int32_t* __restrict__ slot_mapping,
    __half* __restrict__ q_out, __half* __restrict__ kv_cache,
    int32_t num_tokens, int32_t num_heads, int32_t kv_lora_rank, int32_t rope_dim,
    int32_t mrope_s0, int32_t mrope_s1, int32_t mrope_s2) {
  const int32_t tok = static_cast<int32_t>(blockIdx.x);
  const int32_t bh = static_cast<int32_t>(blockIdx.y);
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  if (tok >= num_tokens) return;

  const int32_t total_dim = kv_lora_rank + rope_dim;
  const int32_t half_rope = rope_dim >> 1;

  if (bh < num_heads) {
    const __half* ql_src =
        q_latent + (static_cast<int64_t>(tok) * num_heads + bh) * kv_lora_rank;
    const __half* qp_src =
        q_pe + (static_cast<int64_t>(tok) * num_heads + bh) * rope_dim;
    __half* dst = q_out + (static_cast<int64_t>(tok) * num_heads + bh) * total_dim;

    for (int32_t d = tid * 2; d < kv_lora_rank; d += 512) {
      *reinterpret_cast<half2*>(dst + d) =
          __ldg(reinterpret_cast<const half2*>(ql_src + d));
    }
    if (tid < half_rope) {
      const float angle = interleaved_mrope_angle(
          tok, tid, positions, mrope_pos3, mrope_s0, mrope_s1, mrope_s2,
          __ldg(inv_freq + tid));
      float s_v, c_v;
      __sincosf(angle, &s_v, &c_v);
      const float2 eo = __half22float2(__ldg(reinterpret_cast<const half2*>(qp_src + tid * 2)));
      const float re = eo.x * c_v - eo.y * s_v;
      const float ro = eo.y * c_v + eo.x * s_v;
      *reinterpret_cast<half2*>(dst + kv_lora_rank + tid * 2) = __floats2half2_rn(re, ro);
    }
  } else if (kv_cache != nullptr && slot_mapping != nullptr) {
    const int32_t slot = __ldg(slot_mapping + tok);
    if (slot < 0) return;
    const __half* kc_src = kv_c + static_cast<int64_t>(tok) * kv_lora_rank;
    const __half* kp_src = k_pe + static_cast<int64_t>(tok) * rope_dim;
    __half* dst = kv_cache + static_cast<int64_t>(slot) * total_dim;

    for (int32_t d = tid * 2; d < kv_lora_rank; d += 512) {
      *reinterpret_cast<half2*>(dst + d) =
          __ldg(reinterpret_cast<const half2*>(kc_src + d));
    }
    if (tid < half_rope) {
      const float angle = interleaved_mrope_angle(
          tok, tid, positions, mrope_pos3, mrope_s0, mrope_s1, mrope_s2,
          __ldg(inv_freq + tid));
      float s_v, c_v;
      __sincosf(angle, &s_v, &c_v);
      const float2 eo = __half22float2(__ldg(reinterpret_cast<const half2*>(kp_src + tid * 2)));
      const float re = eo.x * c_v - eo.y * s_v;
      const float ro = eo.y * c_v + eo.x * s_v;
      *reinterpret_cast<half2*>(dst + kv_lora_rank + tid * 2) = __floats2half2_rn(re, ro);
    }
  }
}

// Cooperative 8-warp CTA (8 Q heads per CTA, 32 lanes per head).
// Each lane holds 18 Q dims (576 / 32 = 18 -> 9 half2s, strided by 32 half2s!)
// and 16 V output accumulators (512 / 32 = 16 floats)!
// Zero local memory (all scalars in registers), shared SMEM tile of 4 KV vectors (4 * 576 * 2B = 4.5 KiB).
__global__ __launch_bounds__(256, 2) void mla_latent576_attn_fp16_kernel(
    const __half* __restrict__ q_fp16,
    const __half* __restrict__ kv_cache_fp16,
    const __half* __restrict__ extra_kv_fp16,
    const int32_t* __restrict__ block_table,
    const int32_t* __restrict__ token_to_seq,
    const int32_t* __restrict__ positions,
    const int32_t* __restrict__ topk_indices,
    const float* __restrict__ attn_sink_fp32,
    __half* __restrict__ out_fp16,
    float* __restrict__ partial_m,
    float* __restrict__ partial_l,
    float* __restrict__ partial_o,
    int32_t num_tokens,
    int32_t num_q_heads,
    int32_t max_blocks_per_seq,
    int32_t block_size,
    int32_t window_size,
    int32_t topk,
    int32_t extra_kv_width,
    float softmax_scale,
    int32_t num_splits) {
  __shared__ alignas(16) __half s_kv[4][576];

  const int32_t tok = static_cast<int32_t>(blockIdx.x);
  const int32_t head_grp = static_cast<int32_t>(blockIdx.y);
  const int32_t split_id = static_cast<int32_t>(blockIdx.z);
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t warp = tid >> 5;
  const int32_t lane = tid & 31;
  const int32_t h = head_grp * 8 + warp;

  if (tok >= num_tokens) return;

  // Load 18 Q values (9 half2s) strided by 32 half2s (64 halfs).
  // First 8 half2s cover 0..512 (latent), 9th half2 covers 512..576 (rope).
  uint32_t q0 = 0u, q1 = 0u, q2 = 0u, q3 = 0u;
  uint32_t q4 = 0u, q5 = 0u, q6 = 0u, q7 = 0u, q8 = 0u;
  if (h < num_q_heads) {
    const auto* q_u32 = reinterpret_cast<const uint32_t*>(
        q_fp16 + (static_cast<int64_t>(tok) * num_q_heads + h) * 576);
    q0 = __ldg(q_u32 + lane + 0);
    q1 = __ldg(q_u32 + lane + 32);
    q2 = __ldg(q_u32 + lane + 64);
    q3 = __ldg(q_u32 + lane + 96);
    q4 = __ldg(q_u32 + lane + 128);
    q5 = __ldg(q_u32 + lane + 160);
    q6 = __ldg(q_u32 + lane + 192);
    q7 = __ldg(q_u32 + lane + 224);
    q8 = __ldg(q_u32 + lane + 256);
  }

  const float sink_val =
      (h < num_q_heads && attn_sink_fp32 != nullptr) ? __ldg(attn_sink_fp32 + h) : -1e30f;
  const bool has_sink = (attn_sink_fp32 != nullptr);
  float m_val = (split_id == 0 && has_sink) ? sink_val : -1e30f;
  float l_val = (split_id == 0 && has_sink) ? 1.0f : 0.0f;

  float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
  float a4 = 0.0f, a5 = 0.0f, a6 = 0.0f, a7 = 0.0f;
  float a8 = 0.0f, a9 = 0.0f, a10 = 0.0f, a11 = 0.0f;
  float a12 = 0.0f, a13 = 0.0f, a14 = 0.0f, a15 = 0.0f;

  const int32_t seq = __ldg(token_to_seq + tok);
  const int32_t pos = __ldg(positions + tok);
  const int32_t* bt_row = (seq >= 0) ? (block_table + static_cast<int64_t>(seq) * max_blocks_per_seq) : nullptr;

  int32_t total_items = 0;
  int32_t base_start = 0;
  const bool use_topk = (topk_indices != nullptr && topk > 0);
  if (seq >= 0 && pos >= 0) {
    if (use_topk) {
      total_items = topk;
    } else if (window_size > 0) {
      base_start = (pos >= window_size) ? (pos - window_size + 1) : 0;
      total_items = pos - base_start + 1;
    } else {
      base_start = 0;
      total_items = pos + 1;
    }
  }
  const int32_t extra_items = (extra_kv_fp16 != nullptr && extra_kv_width > 0 && seq >= 0)
                                  ? extra_kv_width
                                  : 0;
  const int32_t grand_total = total_items + extra_items;
  const int32_t split_begin = (split_id * grand_total) / num_splits;
  const int32_t split_end = ((split_id + 1) * grand_total) / num_splits;

  auto dot2 = [](uint32_t qu, uint32_t ku) -> float {
    const float2 qf = __half22float2(*reinterpret_cast<const half2*>(&qu));
    const float2 kf = __half22float2(*reinterpret_cast<const half2*>(&ku));
    return qf.x * kf.x + qf.y * kf.y;
  };
  auto acc2 = [](float& ax, float& ay, float w, uint32_t ku) {
    const float2 kf = __half22float2(*reinterpret_cast<const half2*>(&ku));
    ax = fmaf(w, kf.x, ax);
    ay = fmaf(w, kf.y, ay);
  };

  for (int32_t it = split_begin; it < split_end; it += 4) {
    const int32_t tile_n = ((split_end - it) < 4) ? (split_end - it) : 4;
    __shared__ uint8_t s_valid[4];

    if (tid < 4) {
      s_valid[tid] = 0u;
    }
    __syncthreads();

    // Cooperative load of up to 4 KV vectors (576 halfs = 72 uint4s each).
    for (int32_t j = 0; j < tile_n; ++j) {
      const int32_t idx = it + j;
      const __half* src_kv = nullptr;
      if (idx < total_items) {
        const int32_t kv_pos = use_topk
                                   ? __ldg(topk_indices + static_cast<int64_t>(tok) * topk + idx)
                                   : (base_start + idx);
        if (kv_pos >= 0 && kv_pos <= pos && bt_row != nullptr) {
          const int32_t blk_idx = kv_pos / block_size;
          const int32_t blk_off = kv_pos - blk_idx * block_size;
          if (blk_idx < max_blocks_per_seq) {
            const int32_t phys_blk = __ldg(bt_row + blk_idx);
            if (phys_blk >= 0) {
              src_kv = kv_cache_fp16 +
                       (static_cast<int64_t>(phys_blk) * block_size + blk_off) * 576;
            }
          }
        }
      } else {
        const int32_t e_idx = idx - total_items;
        const int32_t local_q = tok % extra_kv_width;
        if (e_idx <= local_q) {
          src_kv = extra_kv_fp16 +
                   (static_cast<int64_t>(seq) * extra_kv_width + e_idx) * 576;
        }
      }
      if (tid == 0) {
        s_valid[j] = (src_kv != nullptr) ? 1u : 0u;
      }
      if (src_kv != nullptr && tid < 72) {
        reinterpret_cast<uint4*>(&s_kv[j][0])[tid] =
            __ldg(reinterpret_cast<const uint4*>(src_kv) + tid);
      }
    }
    __syncthreads();

    if (h < num_q_heads) {
      for (int32_t j = 0; j < tile_n; ++j) {
        if (s_valid[j] == 0u) continue;
        const auto* k_u32 = reinterpret_cast<const uint32_t*>(&s_kv[j][0]);
        const uint32_t k0 = k_u32[lane + 0];
        const uint32_t k1 = k_u32[lane + 32];
        const uint32_t k2 = k_u32[lane + 64];
        const uint32_t k3 = k_u32[lane + 96];
        const uint32_t k4 = k_u32[lane + 128];
        const uint32_t k5 = k_u32[lane + 160];
        const uint32_t k6 = k_u32[lane + 192];
        const uint32_t k7 = k_u32[lane + 224];
        const uint32_t k8 = k_u32[lane + 256];

        float s = dot2(q0, k0) + dot2(q1, k1) + dot2(q2, k2) + dot2(q3, k3) +
                  dot2(q4, k4) + dot2(q5, k5) + dot2(q6, k6) + dot2(q7, k7) +
                  dot2(q8, k8);
        s = warp_sum_f32(s) * softmax_scale;

        const float m_new = fmaxf(m_val, s);
        const float exp_old = (m_val > -1e29f) ? expf(m_val - m_new) : 0.0f;
        const float p = expf(s - m_new);
        l_val = l_val * exp_old + p;
        m_val = m_new;

        a0 *= exp_old;  a1 *= exp_old;  a2 *= exp_old;  a3 *= exp_old;
        a4 *= exp_old;  a5 *= exp_old;  a6 *= exp_old;  a7 *= exp_old;
        a8 *= exp_old;  a9 *= exp_old;  a10 *= exp_old; a11 *= exp_old;
        a12 *= exp_old; a13 *= exp_old; a14 *= exp_old; a15 *= exp_old;

        acc2(a0, a1, p, k0);
        acc2(a2, a3, p, k1);
        acc2(a4, a5, p, k2);
        acc2(a6, a7, p, k3);
        acc2(a8, a9, p, k4);
        acc2(a10, a11, p, k5);
        acc2(a12, a13, p, k6);
        acc2(a14, a15, p, k7);
      }
    }
    __syncthreads();
  }

  if (h >= num_q_heads) return;

  if (num_splits == 1) {
    const float inv_l = (l_val > 0.0f) ? (1.0f / l_val) : 0.0f;
    auto* o_u32 = reinterpret_cast<uint32_t*>(
        out_fp16 + (static_cast<int64_t>(tok) * num_q_heads + h) * 512);
    auto pack2 = [inv_l](float x, float y) -> uint32_t {
      const half2 hh = __floats2half2_rn(x * inv_l, y * inv_l);
      return *reinterpret_cast<const uint32_t*>(&hh);
    };
    o_u32[lane + 0] = pack2(a0, a1);
    o_u32[lane + 32] = pack2(a2, a3);
    o_u32[lane + 64] = pack2(a4, a5);
    o_u32[lane + 96] = pack2(a6, a7);
    o_u32[lane + 128] = pack2(a8, a9);
    o_u32[lane + 160] = pack2(a10, a11);
    o_u32[lane + 192] = pack2(a12, a13);
    o_u32[lane + 224] = pack2(a14, a15);
  } else {
    const int64_t th_s =
        (static_cast<int64_t>(tok) * num_q_heads + h) * num_splits + split_id;
    if (lane == 0) {
      partial_m[th_s] = m_val;
      partial_l[th_s] = l_val;
    }
    float* po = partial_o + th_s * 512;
    po[2 * (lane + 0) + 0] = a0;   po[2 * (lane + 0) + 1] = a1;
    po[2 * (lane + 32) + 0] = a2;  po[2 * (lane + 32) + 1] = a3;
    po[2 * (lane + 64) + 0] = a4;  po[2 * (lane + 64) + 1] = a5;
    po[2 * (lane + 96) + 0] = a6;  po[2 * (lane + 96) + 1] = a7;
    po[2 * (lane + 128) + 0] = a8; po[2 * (lane + 128) + 1] = a9;
    po[2 * (lane + 160) + 0] = a10; po[2 * (lane + 160) + 1] = a11;
    po[2 * (lane + 192) + 0] = a12; po[2 * (lane + 192) + 1] = a13;
    po[2 * (lane + 224) + 0] = a14; po[2 * (lane + 224) + 1] = a15;
  }
}

__global__ __launch_bounds__(256, 4) void mla_latent576_splitk_reduce_kernel(
    const float* __restrict__ partial_m, const float* __restrict__ partial_l,
    const float* __restrict__ partial_o, __half* __restrict__ out_fp16,
    int32_t num_tokens, int32_t num_q_heads, int32_t num_splits) {
  const int32_t tok = static_cast<int32_t>(blockIdx.x);
  const int32_t h = static_cast<int32_t>(blockIdx.y);
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  if (tok >= num_tokens || h >= num_q_heads) return;

  const int64_t base_s = (static_cast<int64_t>(tok) * num_q_heads + h) * num_splits;
  float m_max = -1e30f;
  for (int32_t s = 0; s < num_splits; ++s) {
    m_max = fmaxf(m_max, __ldg(partial_m + base_s + s));
  }
  float l_tot = 0.0f;
  float v0 = 0.0f;
  float v1 = 0.0f;
  const int32_t d0 = tid * 2;
  for (int32_t s = 0; s < num_splits; ++s) {
    const float ms = __ldg(partial_m + base_s + s);
    const float ls = __ldg(partial_l + base_s + s);
    const float w = (ms > -1e29f) ? expf(ms - m_max) : 0.0f;
    l_tot += ls * w;
    const float* po = partial_o + (base_s + s) * 512 + d0;
    v0 += __ldg(po + 0) * w;
    v1 += __ldg(po + 1) * w;
  }
  const float inv_l = (l_tot > 0.0f) ? (1.0f / l_tot) : 0.0f;
  __half* dst = out_fp16 + (static_cast<int64_t>(tok) * num_q_heads + h) * 512 + d0;
  *reinterpret_cast<half2*>(dst) = __floats2half2_rn(v0 * inv_l, v1 * inv_l);
}


__device__ __forceinline__ float warp_max_f32(float v) {
  v = fmaxf(v, __shfl_xor_sync(0xFFFFFFFFu, v, 16));
  v = fmaxf(v, __shfl_xor_sync(0xFFFFFFFFu, v, 8));
  v = fmaxf(v, __shfl_xor_sync(0xFFFFFFFFu, v, 4));
  v = fmaxf(v, __shfl_xor_sync(0xFFFFFFFFu, v, 2));
  v = fmaxf(v, __shfl_xor_sync(0xFFFFFFFFu, v, 1));
  return v;
}

__global__ __launch_bounds__(256, 4) void mla_interleaved_rope_join_i8_kernel(
    const __half* __restrict__ q_latent, const __half* __restrict__ q_pe,
    const __half* __restrict__ kv_c, const __half* __restrict__ k_pe,
    const float* __restrict__ inv_freq, const int32_t* __restrict__ positions,
    const int32_t* __restrict__ mrope_pos3, const int32_t* __restrict__ slot_mapping,
    __half* __restrict__ q_out, int8_t* __restrict__ kv_cache_i8,
    float* __restrict__ kv_scales_fp32, int32_t num_tokens, int32_t num_heads,
    int32_t kv_lora_rank, int32_t rope_dim, int32_t mrope_s0, int32_t mrope_s1,
    int32_t mrope_s2) {
  const int32_t tok = static_cast<int32_t>(blockIdx.x);
  const int32_t bh = static_cast<int32_t>(blockIdx.y);
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  if (tok >= num_tokens) return;

  const int32_t total_dim = kv_lora_rank + rope_dim;
  const int32_t half_rope = rope_dim >> 1;

  if (bh < num_heads) {
    const __half* ql_src =
        q_latent + (static_cast<int64_t>(tok) * num_heads + bh) * kv_lora_rank;
    const __half* qp_src =
        q_pe + (static_cast<int64_t>(tok) * num_heads + bh) * rope_dim;
    __half* dst = q_out + (static_cast<int64_t>(tok) * num_heads + bh) * total_dim;

    for (int32_t d = tid * 2; d < kv_lora_rank; d += 512) {
      *reinterpret_cast<half2*>(dst + d) =
          __ldg(reinterpret_cast<const half2*>(ql_src + d));
    }
    if (tid < half_rope) {
      const float angle = interleaved_mrope_angle(
          tok, tid, positions, mrope_pos3, mrope_s0, mrope_s1, mrope_s2,
          __ldg(inv_freq + tid));
      float s_v, c_v;
      __sincosf(angle, &s_v, &c_v);
      const float2 eo = __half22float2(__ldg(reinterpret_cast<const half2*>(qp_src + tid * 2)));
      const float re = eo.x * c_v - eo.y * s_v;
      const float ro = eo.y * c_v + eo.x * s_v;
      *reinterpret_cast<half2*>(dst + kv_lora_rank + tid * 2) = __floats2half2_rn(re, ro);
    }
  } else if (kv_cache_i8 != nullptr && kv_scales_fp32 != nullptr && slot_mapping != nullptr) {
    __shared__ float s_kv_f32[576];
    __shared__ float s_warp_max[8];

    const int32_t slot = __ldg(slot_mapping + tok);
    if (slot < 0) return;
    const __half* kc_src = kv_c + static_cast<int64_t>(tok) * kv_lora_rank;
    const __half* kp_src = k_pe + static_cast<int64_t>(tok) * rope_dim;

    float local_max = 0.0f;
    for (int32_t d = tid * 2; d < kv_lora_rank; d += 512) {
      const float2 v = __half22float2(__ldg(reinterpret_cast<const half2*>(kc_src + d)));
      s_kv_f32[d] = v.x;
      s_kv_f32[d + 1] = v.y;
      local_max = fmaxf(local_max, fmaxf(fabsf(v.x), fabsf(v.y)));
    }
    if (tid < half_rope) {
      const float angle = interleaved_mrope_angle(
          tok, tid, positions, mrope_pos3, mrope_s0, mrope_s1, mrope_s2,
          __ldg(inv_freq + tid));
      float s_v, c_v;
      __sincosf(angle, &s_v, &c_v);
      const float2 eo = __half22float2(__ldg(reinterpret_cast<const half2*>(kp_src + tid * 2)));
      const float re = eo.x * c_v - eo.y * s_v;
      const float ro = eo.y * c_v + eo.x * s_v;
      s_kv_f32[kv_lora_rank + tid * 2] = re;
      s_kv_f32[kv_lora_rank + tid * 2 + 1] = ro;
      local_max = fmaxf(local_max, fmaxf(fabsf(re), fabsf(ro)));
    }

    const float wmax = warp_max_f32(local_max);
    if ((tid & 31) == 0) {
      s_warp_max[tid >> 5] = wmax;
    }
    __syncthreads();

    if (tid == 0) {
      float amax = 0.0f;
      for (int i = 0; i < 8; ++i) {
        amax = fmaxf(amax, s_warp_max[i]);
      }
      const float safe_amax = fmaxf(amax, 1e-6f);
      kv_scales_fp32[slot] = safe_amax * (1.0f / 127.0f);
      s_warp_max[0] = 127.0f / safe_amax;
    }
    __syncthreads();

    const float inv_scale = s_warp_max[0];
    const int32_t n_u32 = total_dim >> 2;
    auto* dst_u32 = reinterpret_cast<uint32_t*>(
        kv_cache_i8 + static_cast<int64_t>(slot) * total_dim);
    if (tid < n_u32) {
      const int32_t d0 = tid * 4;
      auto q8 = [inv_scale](float x) -> uint32_t {
        const float clamped = fminf(fmaxf(x * inv_scale, -127.0f), 127.0f);
        const int32_t qi = __float2int_rn(clamped);
        return static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(qi)));
      };
      const uint32_t packed = q8(s_kv_f32[d0 + 0]) | (q8(s_kv_f32[d0 + 1]) << 8) |
                              (q8(s_kv_f32[d0 + 2]) << 16) | (q8(s_kv_f32[d0 + 3]) << 24);
      dst_u32[tid] = packed;
    }
  }
}

__global__ __launch_bounds__(256, 2) void mla_latent576_attn_i8_kernel(
    const __half* __restrict__ q_fp16,
    const int8_t* __restrict__ kv_cache_i8,
    const float* __restrict__ kv_scales_fp32,
    const __half* __restrict__ extra_kv_fp16,
    const int32_t* __restrict__ block_table,
    const int32_t* __restrict__ token_to_seq,
    const int32_t* __restrict__ positions,
    const int32_t* __restrict__ topk_indices,
    const float* __restrict__ attn_sink_fp32,
    __half* __restrict__ out_fp16,
    float* __restrict__ partial_m,
    float* __restrict__ partial_l,
    float* __restrict__ partial_o,
    int32_t num_tokens,
    int32_t num_q_heads,
    int32_t max_blocks_per_seq,
    int32_t block_size,
    int32_t window_size,
    int32_t topk,
    int32_t extra_kv_width,
    float softmax_scale,
    int32_t num_splits) {
  __shared__ alignas(16) __half s_kv[4][576];

  const int32_t tok = static_cast<int32_t>(blockIdx.x);
  const int32_t head_grp = static_cast<int32_t>(blockIdx.y);
  const int32_t split_id = static_cast<int32_t>(blockIdx.z);
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t warp = tid >> 5;
  const int32_t lane = tid & 31;
  const int32_t h = head_grp * 8 + warp;

  if (tok >= num_tokens) return;

  uint32_t q0 = 0u, q1 = 0u, q2 = 0u, q3 = 0u;
  uint32_t q4 = 0u, q5 = 0u, q6 = 0u, q7 = 0u, q8 = 0u;
  if (h < num_q_heads) {
    const auto* q_u32 = reinterpret_cast<const uint32_t*>(
        q_fp16 + (static_cast<int64_t>(tok) * num_q_heads + h) * 576);
    q0 = __ldg(q_u32 + lane + 0);
    q1 = __ldg(q_u32 + lane + 32);
    q2 = __ldg(q_u32 + lane + 64);
    q3 = __ldg(q_u32 + lane + 96);
    q4 = __ldg(q_u32 + lane + 128);
    q5 = __ldg(q_u32 + lane + 160);
    q6 = __ldg(q_u32 + lane + 192);
    q7 = __ldg(q_u32 + lane + 224);
    q8 = __ldg(q_u32 + lane + 256);
  }

  const float sink_val =
      (h < num_q_heads && attn_sink_fp32 != nullptr) ? __ldg(attn_sink_fp32 + h) : -1e30f;
  const bool has_sink = (attn_sink_fp32 != nullptr);
  float m_val = (split_id == 0 && has_sink) ? sink_val : -1e30f;
  float l_val = (split_id == 0 && has_sink) ? 1.0f : 0.0f;

  float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
  float a4 = 0.0f, a5 = 0.0f, a6 = 0.0f, a7 = 0.0f;
  float a8 = 0.0f, a9 = 0.0f, a10 = 0.0f, a11 = 0.0f;
  float a12 = 0.0f, a13 = 0.0f, a14 = 0.0f, a15 = 0.0f;

  const int32_t seq = __ldg(token_to_seq + tok);
  const int32_t pos = __ldg(positions + tok);
  const int32_t* bt_row = (seq >= 0) ? (block_table + static_cast<int64_t>(seq) * max_blocks_per_seq) : nullptr;

  int32_t total_items = 0;
  int32_t base_start = 0;
  const bool use_topk = (topk_indices != nullptr && topk > 0);
  if (seq >= 0 && pos >= 0) {
    if (use_topk) {
      total_items = topk;
    } else if (window_size > 0) {
      base_start = (pos >= window_size) ? (pos - window_size + 1) : 0;
      total_items = pos - base_start + 1;
    } else {
      base_start = 0;
      total_items = pos + 1;
    }
  }
  const int32_t extra_items = (extra_kv_fp16 != nullptr && extra_kv_width > 0 && seq >= 0)
                                  ? extra_kv_width
                                  : 0;
  const int32_t grand_total = total_items + extra_items;
  const int32_t split_begin = (split_id * grand_total) / num_splits;
  const int32_t split_end = ((split_id + 1) * grand_total) / num_splits;

  auto dot2 = [](uint32_t qu, uint32_t ku) -> float {
    const float2 qf = __half22float2(*reinterpret_cast<const half2*>(&qu));
    const float2 kf = __half22float2(*reinterpret_cast<const half2*>(&ku));
    return qf.x * kf.x + qf.y * kf.y;
  };
  auto acc2 = [](float& ax, float& ay, float w, uint32_t ku) {
    const float2 kf = __half22float2(*reinterpret_cast<const half2*>(&ku));
    ax = fmaf(w, kf.x, ax);
    ay = fmaf(w, kf.y, ay);
  };

  for (int32_t it = split_begin; it < split_end; it += 4) {
    const int32_t tile_n = ((split_end - it) < 4) ? (split_end - it) : 4;
    __shared__ uint8_t s_valid[4];

    if (tid < 4) {
      s_valid[tid] = 0u;
    }
    __syncthreads();

    for (int32_t j = 0; j < tile_n; ++j) {
      const int32_t idx = it + j;
      if (idx < total_items) {
        int64_t kv_slot = -1;
        const int32_t kv_pos = use_topk
                                   ? __ldg(topk_indices + static_cast<int64_t>(tok) * topk + idx)
                                   : (base_start + idx);
        if (kv_pos >= 0 && kv_pos <= pos && bt_row != nullptr) {
          const int32_t blk_idx = kv_pos / block_size;
          const int32_t blk_off = kv_pos - blk_idx * block_size;
          if (blk_idx < max_blocks_per_seq) {
            const int32_t phys_blk = __ldg(bt_row + blk_idx);
            if (phys_blk >= 0) {
              kv_slot = static_cast<int64_t>(phys_blk) * block_size + blk_off;
            }
          }
        }
        if (tid == 0) {
          s_valid[j] = (kv_slot >= 0) ? 1u : 0u;
        }
        if (kv_slot >= 0 && tid < 72) {
          const float sc = __ldg(kv_scales_fp32 + kv_slot);
          const uint2 raw8 =
              __ldg(reinterpret_cast<const uint2*>(kv_cache_i8 + kv_slot * 576) + tid);
          auto deq2 = [sc](uint32_t word, int shift) -> uint32_t {
            const int8_t b0 = static_cast<int8_t>((word >> shift) & 0xFFu);
            const int8_t b1 = static_cast<int8_t>((word >> (shift + 8)) & 0xFFu);
            const half2 hh = __floats2half2_rn(static_cast<float>(b0) * sc,
                                               static_cast<float>(b1) * sc);
            return *reinterpret_cast<const uint32_t*>(&hh);
          };
          uint4 out4;
          out4.x = deq2(raw8.x, 0);
          out4.y = deq2(raw8.x, 16);
          out4.z = deq2(raw8.y, 0);
          out4.w = deq2(raw8.y, 16);
          reinterpret_cast<uint4*>(&s_kv[j][0])[tid] = out4;
        }
      } else {
        const __half* src_kv = nullptr;
        const int32_t e_idx = idx - total_items;
        const int32_t local_q = tok % extra_kv_width;
        if (e_idx <= local_q) {
          src_kv = extra_kv_fp16 +
                   (static_cast<int64_t>(seq) * extra_kv_width + e_idx) * 576;
        }
        if (tid == 0) {
          s_valid[j] = (src_kv != nullptr) ? 1u : 0u;
        }
        if (src_kv != nullptr && tid < 72) {
          reinterpret_cast<uint4*>(&s_kv[j][0])[tid] =
              __ldg(reinterpret_cast<const uint4*>(src_kv) + tid);
        }
      }
    }
    __syncthreads();

    if (h < num_q_heads) {
      for (int32_t j = 0; j < tile_n; ++j) {
        if (s_valid[j] == 0u) continue;
        const auto* k_u32 = reinterpret_cast<const uint32_t*>(&s_kv[j][0]);
        const uint32_t k0 = k_u32[lane + 0];
        const uint32_t k1 = k_u32[lane + 32];
        const uint32_t k2 = k_u32[lane + 64];
        const uint32_t k3 = k_u32[lane + 96];
        const uint32_t k4 = k_u32[lane + 128];
        const uint32_t k5 = k_u32[lane + 160];
        const uint32_t k6 = k_u32[lane + 192];
        const uint32_t k7 = k_u32[lane + 224];
        const uint32_t k8 = k_u32[lane + 256];

        float s = dot2(q0, k0) + dot2(q1, k1) + dot2(q2, k2) + dot2(q3, k3) +
                  dot2(q4, k4) + dot2(q5, k5) + dot2(q6, k6) + dot2(q7, k7) +
                  dot2(q8, k8);
        s = warp_sum_f32(s) * softmax_scale;

        const float m_new = fmaxf(m_val, s);
        const float exp_old = (m_val > -1e29f) ? expf(m_val - m_new) : 0.0f;
        const float p = expf(s - m_new);
        l_val = l_val * exp_old + p;
        m_val = m_new;

        a0 *= exp_old;  a1 *= exp_old;  a2 *= exp_old;  a3 *= exp_old;
        a4 *= exp_old;  a5 *= exp_old;  a6 *= exp_old;  a7 *= exp_old;
        a8 *= exp_old;  a9 *= exp_old;  a10 *= exp_old; a11 *= exp_old;
        a12 *= exp_old; a13 *= exp_old; a14 *= exp_old; a15 *= exp_old;

        acc2(a0, a1, p, k0);
        acc2(a2, a3, p, k1);
        acc2(a4, a5, p, k2);
        acc2(a6, a7, p, k3);
        acc2(a8, a9, p, k4);
        acc2(a10, a11, p, k5);
        acc2(a12, a13, p, k6);
        acc2(a14, a15, p, k7);
      }
    }
    __syncthreads();
  }

  if (h >= num_q_heads) return;

  if (num_splits == 1) {
    const float inv_l = (l_val > 0.0f) ? (1.0f / l_val) : 0.0f;
    auto* o_u32 = reinterpret_cast<uint32_t*>(
        out_fp16 + (static_cast<int64_t>(tok) * num_q_heads + h) * 512);
    auto pack2 = [inv_l](float x, float y) -> uint32_t {
      const half2 hh = __floats2half2_rn(x * inv_l, y * inv_l);
      return *reinterpret_cast<const uint32_t*>(&hh);
    };
    o_u32[lane + 0] = pack2(a0, a1);
    o_u32[lane + 32] = pack2(a2, a3);
    o_u32[lane + 64] = pack2(a4, a5);
    o_u32[lane + 96] = pack2(a6, a7);
    o_u32[lane + 128] = pack2(a8, a9);
    o_u32[lane + 160] = pack2(a10, a11);
    o_u32[lane + 192] = pack2(a12, a13);
    o_u32[lane + 224] = pack2(a14, a15);
  } else {
    const int64_t th_s =
        (static_cast<int64_t>(tok) * num_q_heads + h) * num_splits + split_id;
    if (lane == 0) {
      partial_m[th_s] = m_val;
      partial_l[th_s] = l_val;
    }
    float* po = partial_o + th_s * 512;
    po[2 * (lane + 0) + 0] = a0;   po[2 * (lane + 0) + 1] = a1;
    po[2 * (lane + 32) + 0] = a2;  po[2 * (lane + 32) + 1] = a3;
    po[2 * (lane + 64) + 0] = a4;  po[2 * (lane + 64) + 1] = a5;
    po[2 * (lane + 96) + 0] = a6;  po[2 * (lane + 96) + 1] = a7;
    po[2 * (lane + 128) + 0] = a8; po[2 * (lane + 128) + 1] = a9;
    po[2 * (lane + 160) + 0] = a10; po[2 * (lane + 160) + 1] = a11;
    po[2 * (lane + 192) + 0] = a12; po[2 * (lane + 192) + 1] = a13;
    po[2 * (lane + 224) + 0] = a14; po[2 * (lane + 224) + 1] = a15;
  }
}


// Branchless finite FP32 -> OCP FP8 E4M3FN round-to-nearest-even (max 448.0).
// Bit-exact match with qsa_prep.cu qsa_fp32_to_fp8_e4m3fn & vLLM fp8_ds_mla.
__device__ __forceinline__ uint8_t mla_fp32_to_fp8_e4m3fn(float x) {
  if (isnan(x)) return 0u;
  const uint32_t raw_bits = __float_as_uint(x);
  const uint32_t sign = (raw_bits >> 24) & 0x80u;
  const float val = fminf(fabsf(x), 448.0f);
  const uint32_t bits = __float_as_uint(val);
  const uint32_t rounded = (bits + 0x7FFFFu + ((bits >> 20) & 1u)) >> 20;
  int32_t normal = static_cast<int32_t>(rounded) - 960;
  normal = (normal < 8) ? 8 : ((normal > 126) ? 126 : normal);
  int32_t sub = __float2int_rn(val * 512.0f);
  sub = (sub < 0) ? 0 : ((sub > 8) ? 8 : sub);
  const uint32_t mag = (val < 0.015625f) ? static_cast<uint32_t>(sub)
                                         : static_cast<uint32_t>(normal);
  return static_cast<uint8_t>(sign | mag);
}

// Branchless OCP FP8 E4M3FN -> FP32 (0x7F/0xFF NaN -> 0.0f).
__device__ __forceinline__ float mla_fp8_e4m3fn_to_f32(uint8_t b) {
  if ((b & 0x7Fu) == 0x7Fu) return 0.0f;
  const uint16_t hb =
      static_cast<uint16_t>(((static_cast<uint32_t>(b) & 0x80u) << 8) |
                            ((static_cast<uint32_t>(b) & 0x7Fu) << 7));
  return __half2float(__hmul(__ushort_as_half(hb), __ushort_as_half(0x5C00u)));
}

// Standard DeepSeek / vLLM fp8_ds_mla 656B/slot layout:
//   [0..512)   512 x OCP FP8 E4M3FN latent codes (4 groups of 128)
//   [512..528) 4 x FP32 per-128-group scales (max(amax / 448, 2^-126))
//   [528..656) 64 x FP16 rotated k_pe tail (full FP16 precision)
__global__ __launch_bounds__(256, 4) void mla_interleaved_rope_join_fp8_ds_kernel(
    const __half* __restrict__ q_latent, const __half* __restrict__ q_pe,
    const __half* __restrict__ kv_c, const __half* __restrict__ k_pe,
    const float* __restrict__ inv_freq, const int32_t* __restrict__ positions,
    const int32_t* __restrict__ mrope_pos3, const int32_t* __restrict__ slot_mapping,
    __half* __restrict__ q_out, uint8_t* __restrict__ kv_cache_fp8_ds,
    int32_t num_tokens, int32_t num_heads, int32_t kv_lora_rank, int32_t rope_dim,
    int32_t mrope_s0, int32_t mrope_s1, int32_t mrope_s2) {
  const int32_t tok = static_cast<int32_t>(blockIdx.x);
  const int32_t bh = static_cast<int32_t>(blockIdx.y);
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  if (tok >= num_tokens) return;

  const int32_t total_dim = kv_lora_rank + rope_dim;
  const int32_t half_rope = rope_dim >> 1;

  if (bh < num_heads) {
    const __half* ql_src =
        q_latent + (static_cast<int64_t>(tok) * num_heads + bh) * kv_lora_rank;
    const __half* qp_src =
        q_pe + (static_cast<int64_t>(tok) * num_heads + bh) * rope_dim;
    __half* dst = q_out + (static_cast<int64_t>(tok) * num_heads + bh) * total_dim;

    for (int32_t d = tid * 2; d < kv_lora_rank; d += 512) {
      *reinterpret_cast<half2*>(dst + d) =
          __ldg(reinterpret_cast<const half2*>(ql_src + d));
    }
    if (tid < half_rope) {
      const float angle = interleaved_mrope_angle(
          tok, tid, positions, mrope_pos3, mrope_s0, mrope_s1, mrope_s2,
          __ldg(inv_freq + tid));
      float s_v, c_v;
      __sincosf(angle, &s_v, &c_v);
      const float2 eo = __half22float2(__ldg(reinterpret_cast<const half2*>(qp_src + tid * 2)));
      const float re = eo.x * c_v - eo.y * s_v;
      const float ro = eo.y * c_v + eo.x * s_v;
      *reinterpret_cast<half2*>(dst + kv_lora_rank + tid * 2) = __floats2half2_rn(re, ro);
    }
  } else if (kv_cache_fp8_ds != nullptr && slot_mapping != nullptr) {
    __shared__ float s_warp_max[8];

    const int32_t slot = __ldg(slot_mapping + tok);
    if (slot < 0) return;

    const __half* kc_src = kv_c + static_cast<int64_t>(tok) * 512;
    const __half* kp_src = k_pe + static_cast<int64_t>(tok) * 64;
    uint8_t* dst = kv_cache_fp8_ds + static_cast<int64_t>(slot) * 656;

    // 256 threads = 4 groups of 64 threads (2 warps/group), each thread handles 2 elems.
    const int32_t grp = tid >> 6;
    const int32_t j = tid & 63;
    const int32_t d = grp * 128 + j * 2;
    const float2 v = __half22float2(__ldg(reinterpret_cast<const half2*>(kc_src + d)));
    const float wmax = warp_max_f32(fmaxf(fabsf(v.x), fabsf(v.y)));
    if ((tid & 31) == 0) {
      s_warp_max[tid >> 5] = wmax;
    }
    __syncthreads();

    const float amax = fmaxf(s_warp_max[grp * 2], s_warp_max[grp * 2 + 1]);
    const float scale = fmaxf(amax / 448.0f, 1.17549435e-38f);
    const uint8_t c0 = mla_fp32_to_fp8_e4m3fn(v.x / scale);
    const uint8_t c1 = mla_fp32_to_fp8_e4m3fn(v.y / scale);
    reinterpret_cast<uint16_t*>(dst + grp * 128)[j] =
        static_cast<uint16_t>(c0) | (static_cast<uint16_t>(c1) << 8);
    if (j == 0) {
      reinterpret_cast<float*>(dst + 512)[grp] = scale;
    }

    if (tid < 32) {
      const float angle = interleaved_mrope_angle(
          tok, tid, positions, mrope_pos3, mrope_s0, mrope_s1, mrope_s2,
          __ldg(inv_freq + tid));
      float s_v, c_v;
      __sincosf(angle, &s_v, &c_v);
      const float2 eo = __half22float2(__ldg(reinterpret_cast<const half2*>(kp_src + tid * 2)));
      const float re = eo.x * c_v - eo.y * s_v;
      const float ro = eo.y * c_v + eo.x * s_v;
      *reinterpret_cast<half2*>(dst + 528 + tid * 4) = __floats2half2_rn(re, ro);
    }
  }
}

__global__ __launch_bounds__(256, 2) void mla_latent576_attn_fp8_ds_kernel(
    const __half* __restrict__ q_fp16,
    const uint8_t* __restrict__ kv_cache_fp8_ds,
    const __half* __restrict__ extra_kv_fp16,
    const int32_t* __restrict__ block_table,
    const int32_t* __restrict__ token_to_seq,
    const int32_t* __restrict__ positions,
    const int32_t* __restrict__ topk_indices,
    const float* __restrict__ attn_sink_fp32,
    __half* __restrict__ out_fp16,
    float* __restrict__ partial_m,
    float* __restrict__ partial_l,
    float* __restrict__ partial_o,
    int32_t num_tokens,
    int32_t num_q_heads,
    int32_t max_blocks_per_seq,
    int32_t block_size,
    int32_t window_size,
    int32_t topk,
    int32_t extra_kv_width,
    float softmax_scale,
    int32_t num_splits) {
  __shared__ alignas(16) __half s_kv[4][576];

  const int32_t tok = static_cast<int32_t>(blockIdx.x);
  const int32_t head_grp = static_cast<int32_t>(blockIdx.y);
  const int32_t split_id = static_cast<int32_t>(blockIdx.z);
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t warp = tid >> 5;
  const int32_t lane = tid & 31;
  const int32_t h = head_grp * 8 + warp;

  if (tok >= num_tokens) return;

  uint32_t q0 = 0u, q1 = 0u, q2 = 0u, q3 = 0u;
  uint32_t q4 = 0u, q5 = 0u, q6 = 0u, q7 = 0u, q8 = 0u;
  if (h < num_q_heads) {
    const auto* q_u32 = reinterpret_cast<const uint32_t*>(
        q_fp16 + (static_cast<int64_t>(tok) * num_q_heads + h) * 576);
    q0 = __ldg(q_u32 + lane + 0);
    q1 = __ldg(q_u32 + lane + 32);
    q2 = __ldg(q_u32 + lane + 64);
    q3 = __ldg(q_u32 + lane + 96);
    q4 = __ldg(q_u32 + lane + 128);
    q5 = __ldg(q_u32 + lane + 160);
    q6 = __ldg(q_u32 + lane + 192);
    q7 = __ldg(q_u32 + lane + 224);
    q8 = __ldg(q_u32 + lane + 256);
  }

  const float sink_val =
      (h < num_q_heads && attn_sink_fp32 != nullptr) ? __ldg(attn_sink_fp32 + h) : -1e30f;
  const bool has_sink = (attn_sink_fp32 != nullptr);
  float m_val = (split_id == 0 && has_sink) ? sink_val : -1e30f;
  float l_val = (split_id == 0 && has_sink) ? 1.0f : 0.0f;

  float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
  float a4 = 0.0f, a5 = 0.0f, a6 = 0.0f, a7 = 0.0f;
  float a8 = 0.0f, a9 = 0.0f, a10 = 0.0f, a11 = 0.0f;
  float a12 = 0.0f, a13 = 0.0f, a14 = 0.0f, a15 = 0.0f;

  const int32_t seq = __ldg(token_to_seq + tok);
  const int32_t pos = __ldg(positions + tok);
  const int32_t* bt_row =
      (seq >= 0) ? (block_table + static_cast<int64_t>(seq) * max_blocks_per_seq) : nullptr;

  int32_t total_items = 0;
  int32_t base_start = 0;
  const bool use_topk = (topk_indices != nullptr && topk > 0);
  if (seq >= 0 && pos >= 0) {
    if (use_topk) {
      total_items = topk;
    } else if (window_size > 0) {
      base_start = (pos >= window_size) ? (pos - window_size + 1) : 0;
      total_items = pos - base_start + 1;
    } else {
      base_start = 0;
      total_items = pos + 1;
    }
  }
  const int32_t extra_items = (extra_kv_fp16 != nullptr && extra_kv_width > 0 && seq >= 0)
                                  ? extra_kv_width
                                  : 0;
  const int32_t grand_total = total_items + extra_items;
  const int32_t split_begin = (split_id * grand_total) / num_splits;
  const int32_t split_end = ((split_id + 1) * grand_total) / num_splits;

  auto dot2 = [](uint32_t qu, uint32_t ku) -> float {
    const float2 qf = __half22float2(*reinterpret_cast<const half2*>(&qu));
    const float2 kf = __half22float2(*reinterpret_cast<const half2*>(&ku));
    return qf.x * kf.x + qf.y * kf.y;
  };
  auto acc2 = [](float& ax, float& ay, float w, uint32_t ku) {
    const float2 kf = __half22float2(*reinterpret_cast<const half2*>(&ku));
    ax = fmaf(w, kf.x, ax);
    ay = fmaf(w, kf.y, ay);
  };

  for (int32_t it = split_begin; it < split_end; it += 4) {
    const int32_t tile_n = ((split_end - it) < 4) ? (split_end - it) : 4;
    __shared__ uint8_t s_valid[4];

    if (tid < 4) {
      s_valid[tid] = 0u;
    }
    __syncthreads();

    for (int32_t j = 0; j < tile_n; ++j) {
      const int32_t idx = it + j;
      if (idx < total_items) {
        int64_t kv_slot = -1;
        const int32_t kv_pos = use_topk
                                   ? __ldg(topk_indices + static_cast<int64_t>(tok) * topk + idx)
                                   : (base_start + idx);
        if (kv_pos >= 0 && kv_pos <= pos && bt_row != nullptr) {
          const int32_t blk_idx = kv_pos / block_size;
          const int32_t blk_off = kv_pos - blk_idx * block_size;
          if (blk_idx < max_blocks_per_seq) {
            const int32_t phys_blk = __ldg(bt_row + blk_idx);
            if (phys_blk >= 0) {
              kv_slot = static_cast<int64_t>(phys_blk) * block_size + blk_off;
            }
          }
        }
        if (tid == 0) {
          s_valid[j] = (kv_slot >= 0) ? 1u : 0u;
        }
        if (kv_slot >= 0) {
          const uint8_t* src = kv_cache_fp8_ds + kv_slot * 656;
          if (tid < 64) {
            const int32_t grp = tid >> 4;
            const float sc = __ldg(reinterpret_cast<const float*>(src + 512) + grp);
            const uint2 raw8 = __ldg(reinterpret_cast<const uint2*>(src) + tid);
            auto deq2 = [sc](uint32_t word, int shift) -> uint32_t {
              const uint8_t b0 = static_cast<uint8_t>((word >> shift) & 0xFFu);
              const uint8_t b1 = static_cast<uint8_t>((word >> (shift + 8)) & 0xFFu);
              const half2 hh = __floats2half2_rn(mla_fp8_e4m3fn_to_f32(b0) * sc,
                                                 mla_fp8_e4m3fn_to_f32(b1) * sc);
              return *reinterpret_cast<const uint32_t*>(&hh);
            };
            uint4 out4;
            out4.x = deq2(raw8.x, 0);
            out4.y = deq2(raw8.x, 16);
            out4.z = deq2(raw8.y, 0);
            out4.w = deq2(raw8.y, 16);
            reinterpret_cast<uint4*>(&s_kv[j][0])[tid] = out4;
          } else if (tid < 72) {
            const int32_t r_idx = tid - 64;
            reinterpret_cast<uint4*>(&s_kv[j][0])[tid] =
                __ldg(reinterpret_cast<const uint4*>(src + 528) + r_idx);
          }
        }
      } else {
        const __half* src_kv = nullptr;
        const int32_t e_idx = idx - total_items;
        const int32_t local_q = tok % extra_kv_width;
        if (e_idx <= local_q) {
          src_kv = extra_kv_fp16 +
                   (static_cast<int64_t>(seq) * extra_kv_width + e_idx) * 576;
        }
        if (tid == 0) {
          s_valid[j] = (src_kv != nullptr) ? 1u : 0u;
        }
        if (src_kv != nullptr && tid < 72) {
          reinterpret_cast<uint4*>(&s_kv[j][0])[tid] =
              __ldg(reinterpret_cast<const uint4*>(src_kv) + tid);
        }
      }
    }
    __syncthreads();

    if (h < num_q_heads) {
      for (int32_t j = 0; j < tile_n; ++j) {
        if (s_valid[j] == 0u) continue;
        const auto* k_u32 = reinterpret_cast<const uint32_t*>(&s_kv[j][0]);
        const uint32_t k0 = k_u32[lane + 0];
        const uint32_t k1 = k_u32[lane + 32];
        const uint32_t k2 = k_u32[lane + 64];
        const uint32_t k3 = k_u32[lane + 96];
        const uint32_t k4 = k_u32[lane + 128];
        const uint32_t k5 = k_u32[lane + 160];
        const uint32_t k6 = k_u32[lane + 192];
        const uint32_t k7 = k_u32[lane + 224];
        const uint32_t k8 = k_u32[lane + 256];

        float s = dot2(q0, k0) + dot2(q1, k1) + dot2(q2, k2) + dot2(q3, k3) +
                  dot2(q4, k4) + dot2(q5, k5) + dot2(q6, k6) + dot2(q7, k7) +
                  dot2(q8, k8);
        s = warp_sum_f32(s) * softmax_scale;

        const float m_new = fmaxf(m_val, s);
        const float exp_old = (m_val > -1e29f) ? expf(m_val - m_new) : 0.0f;
        const float p = expf(s - m_new);
        l_val = l_val * exp_old + p;
        m_val = m_new;

        a0 *= exp_old;  a1 *= exp_old;  a2 *= exp_old;  a3 *= exp_old;
        a4 *= exp_old;  a5 *= exp_old;  a6 *= exp_old;  a7 *= exp_old;
        a8 *= exp_old;  a9 *= exp_old;  a10 *= exp_old; a11 *= exp_old;
        a12 *= exp_old; a13 *= exp_old; a14 *= exp_old; a15 *= exp_old;

        acc2(a0, a1, p, k0);
        acc2(a2, a3, p, k1);
        acc2(a4, a5, p, k2);
        acc2(a6, a7, p, k3);
        acc2(a8, a9, p, k4);
        acc2(a10, a11, p, k5);
        acc2(a12, a13, p, k6);
        acc2(a14, a15, p, k7);
      }
    }
    __syncthreads();
  }

  if (h >= num_q_heads) return;

  if (num_splits == 1) {
    const float inv_l = (l_val > 0.0f) ? (1.0f / l_val) : 0.0f;
    auto* o_u32 = reinterpret_cast<uint32_t*>(
        out_fp16 + (static_cast<int64_t>(tok) * num_q_heads + h) * 512);
    auto pack2 = [inv_l](float x, float y) -> uint32_t {
      const half2 hh = __floats2half2_rn(x * inv_l, y * inv_l);
      return *reinterpret_cast<const uint32_t*>(&hh);
    };
    o_u32[lane + 0] = pack2(a0, a1);
    o_u32[lane + 32] = pack2(a2, a3);
    o_u32[lane + 64] = pack2(a4, a5);
    o_u32[lane + 96] = pack2(a6, a7);
    o_u32[lane + 128] = pack2(a8, a9);
    o_u32[lane + 160] = pack2(a10, a11);
    o_u32[lane + 192] = pack2(a12, a13);
    o_u32[lane + 224] = pack2(a14, a15);
  } else {
    const int64_t th_s =
        (static_cast<int64_t>(tok) * num_q_heads + h) * num_splits + split_id;
    if (lane == 0) {
      partial_m[th_s] = m_val;
      partial_l[th_s] = l_val;
    }
    float* po = partial_o + th_s * 512;
    po[lane * 2 + 0] = a0;   po[lane * 2 + 1] = a1;
    po[lane * 2 + 64] = a2;  po[lane * 2 + 65] = a3;
    po[lane * 2 + 128] = a4; po[lane * 2 + 129] = a5;
    po[lane * 2 + 192] = a6; po[lane * 2 + 193] = a7;
    po[lane * 2 + 256] = a8; po[lane * 2 + 257] = a9;
    po[lane * 2 + 320] = a10; po[lane * 2 + 321] = a11;
    po[lane * 2 + 384] = a12; po[lane * 2 + 385] = a13;
    po[lane * 2 + 448] = a14; po[lane * 2 + 449] = a15;
  }
}

}  // namespace

extern "C" OnecatStatus onecat_mla_interleaved_rope_join_fp16(
    const OnecatInterleavedRopeJoinDesc* desc, OnecatStream stream) {
  if (desc == nullptr) {
    onecat::detail::set_last_error(
        "onecat_mla_interleaved_rope_join_fp16: null desc");
    return ONECAT_ERR_INVALID_ARG;
  }
  if (desc->num_tokens <= 0) return ONECAT_OK;
  if (desc->q_latent_fp16 == nullptr || desc->q_pe_fp16 == nullptr ||
      desc->inv_freq_fp32 == nullptr || desc->q_out_fp16 == nullptr ||
      (desc->positions == nullptr && desc->mrope_pos3 == nullptr) ||
      desc->num_heads <= 0 || desc->kv_lora_rank <= 0 ||
      (desc->kv_lora_rank & 1) != 0 || desc->rope_dim <= 0 ||
      (desc->rope_dim & 1) != 0 || desc->rope_dim > 512) {
    onecat::detail::set_last_error(
        "onecat_mla_interleaved_rope_join_fp16: invalid args");
    return ONECAT_ERR_INVALID_ARG;
  }
  onecat::detail::ScopedDevice dev_guard(onecat::detail::unwrap_stream_device(stream));
  if (dev_guard.err != cudaSuccess) {
    return onecat::detail::check_cuda(dev_guard.err, __FILE__, __LINE__);
  }
  const bool write_kv = (desc->kv_cache_fp16 != nullptr && desc->slot_mapping != nullptr &&
                         desc->kv_c_fp16 != nullptr && desc->k_pe_fp16 != nullptr);
  const dim3 grid(static_cast<unsigned int>(desc->num_tokens),
                  static_cast<unsigned int>(desc->num_heads + (write_kv ? 1 : 0)));
  mla_interleaved_rope_join_fp16_kernel<<<grid, 256, 0,
                                          onecat::detail::unwrap_stream(stream)>>>(
      static_cast<const __half*>(desc->q_latent_fp16),
      static_cast<const __half*>(desc->q_pe_fp16),
      static_cast<const __half*>(desc->kv_c_fp16),
      static_cast<const __half*>(desc->k_pe_fp16), desc->inv_freq_fp32,
      desc->positions, desc->mrope_pos3, desc->slot_mapping,
      static_cast<__half*>(desc->q_out_fp16),
      static_cast<__half*>(desc->kv_cache_fp16), desc->num_tokens,
      desc->num_heads, desc->kv_lora_rank, desc->rope_dim, desc->mrope_s0,
      desc->mrope_s1, desc->mrope_s2);
  return onecat::detail::check_cuda(cudaGetLastError(), __FILE__, __LINE__);
}

extern "C" OnecatStatus onecat_attn_mla_latent_fp16(
    const OnecatMlaLatentAttnDesc* desc, OnecatStream stream) {
  if (desc == nullptr) {
    onecat::detail::set_last_error("onecat_attn_mla_latent_fp16: null desc");
    return ONECAT_ERR_INVALID_ARG;
  }
  if (desc->num_tokens <= 0) return ONECAT_OK;
  if (desc->q_fp16 == nullptr || desc->kv_cache_fp16 == nullptr ||
      desc->block_table == nullptr || desc->token_to_seq == nullptr ||
      desc->positions == nullptr || desc->out_fp16 == nullptr ||
      desc->num_q_heads <= 0 || desc->block_size <= 0 ||
      desc->max_blocks_per_seq <= 0) {
    onecat::detail::set_last_error("onecat_attn_mla_latent_fp16: invalid args");
    return ONECAT_ERR_INVALID_ARG;
  }
  onecat::detail::ScopedDevice dev_guard(onecat::detail::unwrap_stream_device(stream));
  if (dev_guard.err != cudaSuccess) {
    return onecat::detail::check_cuda(dev_guard.err, __FILE__, __LINE__);
  }

  const int32_t head_groups = (desc->num_q_heads + 7) / 8;
  int32_t num_splits = 1;
  if (desc->workspace != nullptr && desc->num_tokens <= 64) {
    int32_t target = (desc->num_tokens <= 4)
                         ? 16
                         : ((desc->num_tokens <= 16)
                                ? 8
                                : ((desc->num_tokens <= 32) ? 4 : 2));
    if (desc->window_size == 0 && desc->num_tokens <= 8 && head_groups <= 2) {
      target = (desc->topk == 0) ? 32 : 16;
    }
    const size_t per_split_bytes =
        static_cast<size_t>(desc->num_tokens) * desc->num_q_heads * (2 + 512) * sizeof(float);
    while (target > 1 && static_cast<size_t>(target) * per_split_bytes > desc->workspace_bytes) {
      target >>= 1;
    }
    num_splits = target;
  }

  float* partial_m = nullptr;
  float* partial_l = nullptr;
  float* partial_o = nullptr;
  if (num_splits > 1) {
    const size_t ml_elems =
        static_cast<size_t>(desc->num_tokens) * desc->num_q_heads * num_splits;
    partial_m = static_cast<float*>(desc->workspace);
    partial_l = partial_m + ml_elems;
    partial_o = partial_l + ml_elems;
  }

  cudaStream_t cu_stream = onecat::detail::unwrap_stream(stream);
  if (desc->extra_kv_fp16 == nullptr && desc->extra_kv_width == 0 &&
      (desc->num_tokens >= 128 || (desc->topk > 0 && desc->num_tokens >= 16))) {
    return onecat::mla_hmma::launch_prefill_hmma<false>(
        static_cast<const __half*>(desc->q_fp16), desc->kv_cache_fp16, desc->block_table,
        desc->token_to_seq, desc->positions, desc->topk_indices, desc->attn_sink_fp32,
        static_cast<__half*>(desc->out_fp16), desc->num_tokens, desc->num_q_heads,
        desc->max_blocks_per_seq, desc->block_size, desc->window_size, desc->topk,
        desc->softmax_scale, cu_stream);
  }
  const dim3 grid(static_cast<unsigned int>(desc->num_tokens),
                  static_cast<unsigned int>(head_groups),
                  static_cast<unsigned int>(num_splits));
  mla_latent576_attn_fp16_kernel<<<grid, 256, 0, cu_stream>>>(
      static_cast<const __half*>(desc->q_fp16),
      static_cast<const __half*>(desc->kv_cache_fp16),
      static_cast<const __half*>(desc->extra_kv_fp16), desc->block_table,
      desc->token_to_seq, desc->positions, desc->topk_indices,
      desc->attn_sink_fp32, static_cast<__half*>(desc->out_fp16), partial_m,
      partial_l, partial_o, desc->num_tokens, desc->num_q_heads,
      desc->max_blocks_per_seq, desc->block_size, desc->window_size, desc->topk,
      desc->extra_kv_width, desc->softmax_scale, num_splits);
  OnecatStatus st = onecat::detail::check_cuda(cudaGetLastError(), __FILE__, __LINE__);
  if (st != ONECAT_OK) return st;

  if (num_splits > 1) {
    const dim3 rgrid(static_cast<unsigned int>(desc->num_tokens),
                     static_cast<unsigned int>(desc->num_q_heads));
    mla_latent576_splitk_reduce_kernel<<<rgrid, 256, 0, cu_stream>>>(
        partial_m, partial_l, partial_o, static_cast<__half*>(desc->out_fp16),
        desc->num_tokens, desc->num_q_heads, num_splits);
    return onecat::detail::check_cuda(cudaGetLastError(), __FILE__, __LINE__);
  }
  return ONECAT_OK;
}


extern "C" OnecatStatus onecat_mla_interleaved_rope_join_i8(
    const OnecatInterleavedRopeJoinI8Desc* desc, OnecatStream stream) {
  if (desc == nullptr) {
    onecat::detail::set_last_error(
        "onecat_mla_interleaved_rope_join_i8: null desc");
    return ONECAT_ERR_INVALID_ARG;
  }
  if (desc->num_tokens <= 0) return ONECAT_OK;
  if (desc->q_latent_fp16 == nullptr || desc->q_pe_fp16 == nullptr ||
      desc->inv_freq_fp32 == nullptr || desc->positions == nullptr ||
      desc->q_out_fp16 == nullptr || desc->num_heads <= 0 ||
      desc->kv_lora_rank != 512 || desc->rope_dim != 64) {
    onecat::detail::set_last_error(
        "onecat_mla_interleaved_rope_join_i8: invalid args");
    return ONECAT_ERR_INVALID_ARG;
  }
  onecat::detail::ScopedDevice dev_guard(onecat::detail::unwrap_stream_device(stream));
  if (dev_guard.err != cudaSuccess) {
    return onecat::detail::check_cuda(dev_guard.err, __FILE__, __LINE__);
  }
  const bool write_kv = (desc->kv_cache_i8 != nullptr && desc->kv_scales_fp32 != nullptr &&
                         desc->slot_mapping != nullptr && desc->kv_c_fp16 != nullptr &&
                         desc->k_pe_fp16 != nullptr);
  const dim3 grid(static_cast<unsigned int>(desc->num_tokens),
                  static_cast<unsigned int>(desc->num_heads + (write_kv ? 1 : 0)));
  mla_interleaved_rope_join_i8_kernel<<<grid, 256, 0,
                                        onecat::detail::unwrap_stream(stream)>>>(
      static_cast<const __half*>(desc->q_latent_fp16),
      static_cast<const __half*>(desc->q_pe_fp16),
      static_cast<const __half*>(desc->kv_c_fp16),
      static_cast<const __half*>(desc->k_pe_fp16), desc->inv_freq_fp32,
      desc->positions, desc->mrope_pos3, desc->slot_mapping,
      static_cast<__half*>(desc->q_out_fp16), desc->kv_cache_i8,
      desc->kv_scales_fp32, desc->num_tokens, desc->num_heads,
      desc->kv_lora_rank, desc->rope_dim, desc->mrope_s0, desc->mrope_s1,
      desc->mrope_s2);
  return onecat::detail::check_cuda(cudaGetLastError(), __FILE__, __LINE__);
}

extern "C" OnecatStatus onecat_attn_mla_latent_i8(
    const OnecatMlaLatentAttnI8Desc* desc, OnecatStream stream) {
  if (desc == nullptr) {
    onecat::detail::set_last_error("onecat_attn_mla_latent_i8: null desc");
    return ONECAT_ERR_INVALID_ARG;
  }
  if (desc->num_tokens <= 0) return ONECAT_OK;
  if (desc->q_fp16 == nullptr || desc->kv_cache_i8 == nullptr ||
      desc->kv_scales_fp32 == nullptr || desc->block_table == nullptr ||
      desc->token_to_seq == nullptr || desc->positions == nullptr ||
      desc->out_fp16 == nullptr || desc->num_q_heads <= 0 ||
      desc->block_size <= 0 || desc->max_blocks_per_seq <= 0) {
    onecat::detail::set_last_error("onecat_attn_mla_latent_i8: invalid args");
    return ONECAT_ERR_INVALID_ARG;
  }
  onecat::detail::ScopedDevice dev_guard(onecat::detail::unwrap_stream_device(stream));
  if (dev_guard.err != cudaSuccess) {
    return onecat::detail::check_cuda(dev_guard.err, __FILE__, __LINE__);
  }

  const int32_t head_groups = (desc->num_q_heads + 7) / 8;
  int32_t num_splits = 1;
  if (desc->workspace != nullptr && desc->num_tokens <= 64) {
    int32_t target = (desc->num_tokens <= 4)
                         ? 16
                         : ((desc->num_tokens <= 16)
                                ? 8
                                : ((desc->num_tokens <= 32) ? 4 : 2));
    if (desc->window_size == 0 && desc->num_tokens <= 8 && head_groups <= 2) {
      target = (desc->topk == 0) ? 32 : 16;
    }
    const size_t per_split_bytes =
        static_cast<size_t>(desc->num_tokens) * desc->num_q_heads * (2 + 512) * sizeof(float);
    while (target > 1 && static_cast<size_t>(target) * per_split_bytes > desc->workspace_bytes) {
      target >>= 1;
    }
    num_splits = target;
  }

  float* partial_m = nullptr;
  float* partial_l = nullptr;
  float* partial_o = nullptr;
  if (num_splits > 1) {
    const size_t ml_elems =
        static_cast<size_t>(desc->num_tokens) * desc->num_q_heads * num_splits;
    partial_m = static_cast<float*>(desc->workspace);
    partial_l = partial_m + ml_elems;
    partial_o = partial_l + ml_elems;
  }

  cudaStream_t cu_stream = onecat::detail::unwrap_stream(stream);
  const dim3 grid(static_cast<unsigned int>(desc->num_tokens),
                  static_cast<unsigned int>(head_groups),
                  static_cast<unsigned int>(num_splits));
  mla_latent576_attn_i8_kernel<<<grid, 256, 0, cu_stream>>>(
      static_cast<const __half*>(desc->q_fp16), desc->kv_cache_i8,
      desc->kv_scales_fp32, static_cast<const __half*>(desc->extra_kv_fp16),
      desc->block_table, desc->token_to_seq, desc->positions, desc->topk_indices,
      desc->attn_sink_fp32, static_cast<__half*>(desc->out_fp16), partial_m,
      partial_l, partial_o, desc->num_tokens, desc->num_q_heads,
      desc->max_blocks_per_seq, desc->block_size, desc->window_size, desc->topk,
      desc->extra_kv_width, desc->softmax_scale, num_splits);
  OnecatStatus st = onecat::detail::check_cuda(cudaGetLastError(), __FILE__, __LINE__);
  if (st != ONECAT_OK) return st;

  if (num_splits > 1) {
    const dim3 rgrid(static_cast<unsigned int>(desc->num_tokens),
                     static_cast<unsigned int>(desc->num_q_heads));
    mla_latent576_splitk_reduce_kernel<<<rgrid, 256, 0, cu_stream>>>(
        partial_m, partial_l, partial_o, static_cast<__half*>(desc->out_fp16),
        desc->num_tokens, desc->num_q_heads, num_splits);
    return onecat::detail::check_cuda(cudaGetLastError(), __FILE__, __LINE__);
  }
  return ONECAT_OK;
}


extern "C" OnecatStatus onecat_mla_interleaved_rope_join_fp8_ds(
    const OnecatInterleavedRopeJoinFp8DsDesc* desc, OnecatStream stream) {
  if (desc == nullptr) {
    onecat::detail::set_last_error(
        "onecat_mla_interleaved_rope_join_fp8_ds: null desc");
    return ONECAT_ERR_INVALID_ARG;
  }
  if (desc->num_tokens <= 0) return ONECAT_OK;
  if (desc->q_latent_fp16 == nullptr || desc->q_pe_fp16 == nullptr ||
      desc->inv_freq_fp32 == nullptr || desc->positions == nullptr ||
      desc->q_out_fp16 == nullptr || desc->num_heads <= 0 ||
      desc->kv_lora_rank != 512 || desc->rope_dim != 64) {
    onecat::detail::set_last_error(
        "onecat_mla_interleaved_rope_join_fp8_ds: invalid args");
    return ONECAT_ERR_INVALID_ARG;
  }
  onecat::detail::ScopedDevice dev_guard(onecat::detail::unwrap_stream_device(stream));
  if (dev_guard.err != cudaSuccess) {
    return onecat::detail::check_cuda(dev_guard.err, __FILE__, __LINE__);
  }
  const bool write_kv =
      (desc->kv_cache_fp8_ds != nullptr && desc->slot_mapping != nullptr &&
       desc->kv_c_fp16 != nullptr && desc->k_pe_fp16 != nullptr);
  const dim3 grid(static_cast<unsigned int>(desc->num_tokens),
                  static_cast<unsigned int>(desc->num_heads + (write_kv ? 1 : 0)));
  mla_interleaved_rope_join_fp8_ds_kernel<<<grid, 256, 0,
                                            onecat::detail::unwrap_stream(stream)>>>(
      static_cast<const __half*>(desc->q_latent_fp16),
      static_cast<const __half*>(desc->q_pe_fp16),
      static_cast<const __half*>(desc->kv_c_fp16),
      static_cast<const __half*>(desc->k_pe_fp16), desc->inv_freq_fp32,
      desc->positions, desc->mrope_pos3, desc->slot_mapping,
      static_cast<__half*>(desc->q_out_fp16), desc->kv_cache_fp8_ds,
      desc->num_tokens, desc->num_heads, desc->kv_lora_rank, desc->rope_dim,
      desc->mrope_s0, desc->mrope_s1, desc->mrope_s2);
  return onecat::detail::check_cuda(cudaGetLastError(), __FILE__, __LINE__);
}

extern "C" OnecatStatus onecat_attn_mla_latent_fp8_ds(
    const OnecatMlaLatentAttnFp8DsDesc* desc, OnecatStream stream) {
  if (desc == nullptr) {
    onecat::detail::set_last_error("onecat_attn_mla_latent_fp8_ds: null desc");
    return ONECAT_ERR_INVALID_ARG;
  }
  if (desc->num_tokens <= 0) return ONECAT_OK;
  if (desc->q_fp16 == nullptr || desc->kv_cache_fp8_ds == nullptr ||
      desc->block_table == nullptr || desc->token_to_seq == nullptr ||
      desc->positions == nullptr || desc->out_fp16 == nullptr ||
      desc->num_q_heads <= 0 || desc->block_size <= 0 ||
      desc->max_blocks_per_seq <= 0) {
    onecat::detail::set_last_error("onecat_attn_mla_latent_fp8_ds: invalid args");
    return ONECAT_ERR_INVALID_ARG;
  }
  onecat::detail::ScopedDevice dev_guard(onecat::detail::unwrap_stream_device(stream));
  if (dev_guard.err != cudaSuccess) {
    return onecat::detail::check_cuda(dev_guard.err, __FILE__, __LINE__);
  }

  const int32_t head_groups = (desc->num_q_heads + 7) / 8;
  int32_t num_splits = 1;
  if (desc->workspace != nullptr && desc->num_tokens <= 64) {
    int32_t target = (desc->num_tokens <= 4)
                         ? 16
                         : ((desc->num_tokens <= 16)
                                ? 8
                                : ((desc->num_tokens <= 32) ? 4 : 2));
    if (desc->window_size == 0 && desc->num_tokens <= 8 && head_groups <= 2) {
      target = (desc->topk == 0) ? 32 : 16;
    }
    const size_t per_split_bytes =
        static_cast<size_t>(desc->num_tokens) * desc->num_q_heads * (2 + 512) * sizeof(float);
    while (target > 1 && static_cast<size_t>(target) * per_split_bytes > desc->workspace_bytes) {
      target >>= 1;
    }
    num_splits = target;
  }

  float* partial_m = nullptr;
  float* partial_l = nullptr;
  float* partial_o = nullptr;
  if (num_splits > 1) {
    const size_t ml_elems =
        static_cast<size_t>(desc->num_tokens) * desc->num_q_heads * num_splits;
    partial_m = static_cast<float*>(desc->workspace);
    partial_l = partial_m + ml_elems;
    partial_o = partial_l + ml_elems;
  }

  cudaStream_t cu_stream = onecat::detail::unwrap_stream(stream);
  if (desc->extra_kv_fp16 == nullptr && desc->extra_kv_width == 0 &&
      (desc->num_tokens >= 128 || (desc->topk > 0 && desc->num_tokens >= 16))) {
    return onecat::mla_hmma::launch_prefill_hmma<true>(
        static_cast<const __half*>(desc->q_fp16), desc->kv_cache_fp8_ds, desc->block_table,
        desc->token_to_seq, desc->positions, desc->topk_indices, desc->attn_sink_fp32,
        static_cast<__half*>(desc->out_fp16), desc->num_tokens, desc->num_q_heads,
        desc->max_blocks_per_seq, desc->block_size, desc->window_size, desc->topk,
        desc->softmax_scale, cu_stream);
  }
  const dim3 grid(static_cast<unsigned int>(desc->num_tokens),
                  static_cast<unsigned int>(head_groups),
                  static_cast<unsigned int>(num_splits));
  mla_latent576_attn_fp8_ds_kernel<<<grid, 256, 0, cu_stream>>>(
      static_cast<const __half*>(desc->q_fp16), desc->kv_cache_fp8_ds,
      static_cast<const __half*>(desc->extra_kv_fp16), desc->block_table,
      desc->token_to_seq, desc->positions, desc->topk_indices,
      desc->attn_sink_fp32, static_cast<__half*>(desc->out_fp16), partial_m,
      partial_l, partial_o, desc->num_tokens, desc->num_q_heads,
      desc->max_blocks_per_seq, desc->block_size, desc->window_size, desc->topk,
      desc->extra_kv_width, desc->softmax_scale, num_splits);
  OnecatStatus st = onecat::detail::check_cuda(cudaGetLastError(), __FILE__, __LINE__);
  if (st != ONECAT_OK) return st;

  if (num_splits > 1) {
    const dim3 rgrid(static_cast<unsigned int>(desc->num_tokens),
                     static_cast<unsigned int>(desc->num_q_heads));
    mla_latent576_splitk_reduce_kernel<<<rgrid, 256, 0, cu_stream>>>(
        partial_m, partial_l, partial_o, static_cast<__half*>(desc->out_fp16),
        desc->num_tokens, desc->num_q_heads, num_splits);
    return onecat::detail::check_cuda(cudaGetLastError(), __FILE__, __LINE__);
  }
  return ONECAT_OK;
}
