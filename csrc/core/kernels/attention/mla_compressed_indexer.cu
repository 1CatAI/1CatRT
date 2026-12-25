// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// 1CatRT — Portable L2 Gated Ratio-R Compressed Indexer (Pool + Score + Top-K Expand).
// STRICT HYGIENE: Zero Torch / ATen / c10 / Python. Zero env lookups. lmem == 0.

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cmath>
#include <cstdint>

#include "onecat/ops_attention_mla.h"
#include "runtime/internal.hpp"

namespace {

__device__ __forceinline__ float warp_sum_f32(float v) {
  v += __shfl_xor_sync(0xFFFFFFFFu, v, 16);
  v += __shfl_xor_sync(0xFFFFFFFFu, v, 8);
  v += __shfl_xor_sync(0xFFFFFFFFu, v, 4);
  v += __shfl_xor_sync(0xFFFFFFFFu, v, 2);
  v += __shfl_xor_sync(0xFFFFFFFFu, v, 1);
  return v;
}

__device__ __forceinline__ uint32_t warp_sum_u32(uint32_t v) {
  v += __shfl_xor_sync(0xFFFFFFFFu, v, 16);
  v += __shfl_xor_sync(0xFFFFFFFFu, v, 8);
  v += __shfl_xor_sync(0xFFFFFFFFu, v, 4);
  v += __shfl_xor_sync(0xFFFFFFFFu, v, 2);
  v += __shfl_xor_sync(0xFFFFFFFFu, v, 1);
  return v;
}

__device__ __forceinline__ float idx_mrope_angle(
    int32_t pos1d, const int32_t* __restrict__ pos3_row, int32_t pair_idx,
    int32_t s1, int32_t s2, float inv_freq) {
  float pos = static_cast<float>(pos1d);
  if (pos3_row != nullptr) {
    const int32_t mod3 = pair_idx % 3;
    int32_t axis = 0;
    if (mod3 == 1 && pair_idx < s1 * 3) {
      axis = 1;
    } else if (mod3 == 2 && pair_idx < s2 * 3) {
      axis = 2;
    }
    pos = static_cast<float>(__ldg(pos3_row + axis));
  }
  return pos * inv_freq;
}

// Updates per-seq token key ring [cap, ratio, dim] (FP32) + first-member position [cap, 3] (i32).
// Whenever (pos % ratio == ratio - 1), pools the 4 tokens in FP32 using:
//   val[r]  = key_val_w @ raw[r]   (dim x dim, FP32)
//   gate[r] = key_gate_w @ raw[r] + intra_group_ape[r]
//   pooled  = key_norm(sum_r softmax_r(gate[r]) * val[r])
// Applies interleaved RoPE to the last rope_dim dims at the group's FIRST token position
// (member == 0, matching Hy4 FlashCompressedIndexer), and writes to paged index cache.
__global__ __launch_bounds__(128, 2) void compressed_indexer_pool_fp16_kernel(
    const __half* __restrict__ k_tok_fp16,
    const float* __restrict__ key_val_w_fp32,
    const float* __restrict__ key_gate_w_fp32,
    const float* __restrict__ intra_group_ape_fp32,
    const float* __restrict__ key_norm_w_fp32,
    const float* __restrict__ inv_freq_fp32,
    const int32_t* __restrict__ query_start_loc,
    const int32_t* __restrict__ state_slots,
    const int32_t* __restrict__ positions,
    const int32_t* __restrict__ mrope_pos3,
    const int32_t* __restrict__ block_table,
    float* __restrict__ tail_ring_fp32,
    int32_t* __restrict__ tail_pos_ring_i32,
    __half* __restrict__ index_cache_fp16,
    int32_t num_seqs, int32_t max_blocks_per_seq, int32_t block_size,
    int32_t ratio, int32_t dim, int32_t rope_dim, float eps, int32_t mrope_s1,
    int32_t mrope_s2) {
  const int32_t seq = static_cast<int32_t>(blockIdx.x);
  const int32_t d = static_cast<int32_t>(threadIdx.x);
  if (seq >= num_seqs || d >= dim) return;

  const int32_t slot = __ldg(state_slots + seq);
  if (slot < 0) return;

  const int32_t t_begin = __ldg(query_start_loc + seq);
  const int32_t t_end = __ldg(query_start_loc + seq + 1);
  const int32_t* bt_row = block_table + static_cast<int64_t>(seq) * max_blocks_per_seq;
  float* ring = tail_ring_fp32 + static_cast<int64_t>(slot) * ratio * dim;
  int32_t* pos_ring = (tail_pos_ring_i32 != nullptr)
                          ? (tail_pos_ring_i32 + static_cast<int64_t>(slot) * 3)
                          : nullptr;
  const int32_t groups_per_block = block_size / ratio;

  __shared__ float s_raw[4][128];
  __shared__ float s_pooled[128];
  __shared__ float s_sq[4];

  for (int32_t t = t_begin; t < t_end; ++t) {
    const int32_t pos = __ldg(positions + t);
    if (pos < 0) continue;
    const int32_t r = pos % ratio;
    const float kv = __half2float(__ldg(k_tok_fp16 + static_cast<int64_t>(t) * dim + d));
    ring[r * dim + d] = kv;
    if (r == 0 && pos_ring != nullptr && mrope_pos3 != nullptr && d < 3) {
      pos_ring[d] = __ldg(mrope_pos3 + static_cast<int64_t>(t) * 3 + d);
    }
    __syncthreads();

    if (r == ratio - 1) {
      for (int32_t j = 0; j < ratio; ++j) {
        s_raw[j][d] = ring[j * dim + d];
      }
      __syncthreads();

      float v0 = 0.0f, v1 = 0.0f, v2 = 0.0f, v3 = 0.0f;
      float g0 = __ldg(intra_group_ape_fp32 + 0 * dim + d);
      float g1 = __ldg(intra_group_ape_fp32 + 1 * dim + d);
      float g2 = __ldg(intra_group_ape_fp32 + 2 * dim + d);
      float g3 = __ldg(intra_group_ape_fp32 + 3 * dim + d);
      const float* vw_row = key_val_w_fp32 + static_cast<int64_t>(d) * dim;
      const float* gw_row = key_gate_w_fp32 + static_cast<int64_t>(d) * dim;
      for (int32_t k = 0; k < dim; ++k) {
        const float wv = __ldg(vw_row + k);
        const float wg = __ldg(gw_row + k);
        const float r0 = s_raw[0][k];
        const float r1 = s_raw[1][k];
        const float r2 = s_raw[2][k];
        const float r3 = s_raw[3][k];
        v0 = fmaf(wv, r0, v0);
        v1 = fmaf(wv, r1, v1);
        v2 = fmaf(wv, r2, v2);
        v3 = fmaf(wv, r3, v3);
        g0 = fmaf(wg, r0, g0);
        g1 = fmaf(wg, r1, g1);
        g2 = fmaf(wg, r2, g2);
        g3 = fmaf(wg, r3, g3);
      }
      const float gm = fmaxf(fmaxf(g0, g1), fmaxf(g2, g3));
      const float e0 = expf(g0 - gm);
      const float e1 = expf(g1 - gm);
      const float e2 = expf(g2 - gm);
      const float e3 = expf(g3 - gm);
      const float inv_e = 1.0f / (e0 + e1 + e2 + e3);
      const float pooled = (e0 * v0 + e1 * v1 + e2 * v2 + e3 * v3) * inv_e;

      const int32_t warp = d >> 5;
      const int32_t lane = d & 31;
      float sq = warp_sum_f32(pooled * pooled);
      if (lane == 0) s_sq[warp] = sq;
      __syncthreads();
      if (warp == 0) {
        float tot = warp_sum_f32((lane < 4) ? s_sq[lane] : 0.0f);
        if (lane == 0) s_sq[0] = rsqrtf(tot / static_cast<float>(dim) + eps);
      }
      __syncthreads();
      const float inv_rms = s_sq[0];
      const float normed =
          __half2float(__float2half_rn(pooled * inv_rms * __ldg(key_norm_w_fp32 + d)));
      s_pooled[d] = normed;
      __syncthreads();

      const int32_t group_id = pos / ratio;
      const int32_t first_pos = group_id * ratio;
      float out_v = s_pooled[d];
      const int32_t rope_start = dim - rope_dim;
      if (d >= rope_start) {
        const int32_t rd = d - rope_start;
        const int32_t pair = rd >> 1;
        const int32_t* p3 = (mrope_pos3 != nullptr) ? pos_ring : nullptr;
        const float angle = idx_mrope_angle(
            first_pos, p3, pair, mrope_s1, mrope_s2, __ldg(inv_freq_fp32 + pair));
        float sv, cv;
        __sincosf(angle, &sv, &cv);
        const float ev = s_pooled[rope_start + pair * 2];
        const float ov = s_pooled[rope_start + pair * 2 + 1];
        out_v = ((rd & 1) == 0) ? (ev * cv - ov * sv) : (ov * cv + ev * sv);
      }

      const int32_t blk_idx = group_id / groups_per_block;
      const int32_t blk_off = group_id - blk_idx * groups_per_block;
      if (blk_idx < max_blocks_per_seq) {
        const int32_t phys_blk = __ldg(bt_row + blk_idx);
        if (phys_blk >= 0) {
          index_cache_fp16[(static_cast<int64_t>(phys_blk) * groups_per_block + blk_off) *
                               dim +
                           d] = __float2half_rn(out_v);
        }
      }
      __syncthreads();
    }
  }
}

__global__ __launch_bounds__(256, 2) void compressed_indexer_score_fp16_kernel(
    const __half* __restrict__ q_raw_fp16,
    const __half* __restrict__ head_w_fp16,
    const __half* __restrict__ index_cache_fp16,
    const float* __restrict__ inv_freq_fp32,
    const int32_t* __restrict__ block_table,
    const int32_t* __restrict__ token_to_seq,
    const int32_t* __restrict__ positions,
    const int32_t* __restrict__ mrope_pos3,
    float* __restrict__ out_scores_fp32,
    int32_t num_tokens, int32_t num_heads, int32_t dim, int32_t rope_dim,
    int32_t max_blocks_per_seq, int32_t block_size, int32_t ratio,
    int32_t max_groups, float weight_scale, int32_t mrope_s1, int32_t mrope_s2) {
  const int32_t tok = static_cast<int32_t>(blockIdx.x);
  const int32_t g_base = static_cast<int32_t>(blockIdx.y) * 8;
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t warp = tid >> 5;
  const int32_t lane = tid & 31;
  const int32_t g = g_base + warp;
  if (tok >= num_tokens) return;

  const int32_t seq = __ldg(token_to_seq + tok);
  const int32_t pos = __ldg(positions + tok);
  const int32_t num_complete = (seq >= 0 && pos >= 0) ? (pos / ratio) : 0;

  __shared__ alignas(16) __half s_q[16][128];
  __shared__ float s_hw[16];
  if (tid < num_heads) {
    s_hw[tid] = __half2float(__ldg(head_w_fp16 + static_cast<int64_t>(tok) * num_heads + tid)) *
                weight_scale;
  }
  const int32_t rope_start = dim - rope_dim;
  const int32_t* p3 =
      (mrope_pos3 != nullptr) ? (mrope_pos3 + static_cast<int64_t>(tok) * 3) : nullptr;
  for (int32_t idx2 = tid; idx2 < (num_heads * dim) / 2; idx2 += 256) {
    const int32_t h = (idx2 * 2) / dim;
    const int32_t d = (idx2 * 2) - h * dim;
    const __half* qsrc = q_raw_fp16 + (static_cast<int64_t>(tok) * num_heads + h) * dim + d;
    if (d < rope_start) {
      *reinterpret_cast<half2*>(&s_q[h][d]) = __ldg(reinterpret_cast<const half2*>(qsrc));
    } else {
      const int32_t pair = (d - rope_start) >> 1;
      const float angle = idx_mrope_angle(
          pos, p3, pair, mrope_s1, mrope_s2, __ldg(inv_freq_fp32 + pair));
      float sv, cv;
      __sincosf(angle, &sv, &cv);
      const float2 eo = __half22float2(__ldg(reinterpret_cast<const half2*>(qsrc)));
      *reinterpret_cast<half2*>(&s_q[h][d]) =
          __floats2half2_rn(eo.x * cv - eo.y * sv, eo.y * cv + eo.x * sv);
    }
  }
  __syncthreads();

  if (g >= max_groups) return;
  if (g >= num_complete) {
    if (lane == 0) out_scores_fp32[static_cast<int64_t>(tok) * max_groups + g] = -1e30f;
    return;
  }

  const int32_t groups_per_block = block_size / ratio;
  const int32_t blk_idx = g / groups_per_block;
  const int32_t blk_off = g - blk_idx * groups_per_block;
  const int32_t phys_blk =
      (blk_idx < max_blocks_per_seq)
          ? __ldg(block_table + static_cast<int64_t>(seq) * max_blocks_per_seq + blk_idx)
          : -1;
  if (phys_blk < 0) {
    if (lane == 0) out_scores_fp32[static_cast<int64_t>(tok) * max_groups + g] = -1e30f;
    return;
  }

  const auto* k_u32 = reinterpret_cast<const uint32_t*>(
      index_cache_fp16 +
      (static_cast<int64_t>(phys_blk) * groups_per_block + blk_off) * dim);
  const float2 k0 = __half22float2(*reinterpret_cast<const half2*>(k_u32 + lane));
  const float2 k1 = __half22float2(*reinterpret_cast<const half2*>(k_u32 + lane + 32));

  float total = 0.0f;
  for (int32_t h = 0; h < num_heads; ++h) {
    const auto* q_u32 = reinterpret_cast<const uint32_t*>(&s_q[h][0]);
    const float2 q0 = __half22float2(*reinterpret_cast<const half2*>(q_u32 + lane));
    const float2 q1 = __half22float2(*reinterpret_cast<const half2*>(q_u32 + lane + 32));
    float dot = q0.x * k0.x + q0.y * k0.y + q1.x * k1.x + q1.y * k1.y;
    dot = warp_sum_f32(dot);
    if (dot > 0.0f) {
      total += s_hw[h] * dot;
    }
  }
  if (lane == 0) {
    out_scores_fp32[static_cast<int64_t>(tok) * max_groups + g] = total;
  }
}

__global__ __launch_bounds__(256, 2) void compressed_indexer_select_expand_kernel(
    const float* __restrict__ scores_fp32,
    const int32_t* __restrict__ token_to_seq,
    const int32_t* __restrict__ positions,
    int32_t* __restrict__ out_topk_indices,
    int32_t num_tokens, int32_t max_groups, int32_t ratio, int32_t group_topk) {
  const int32_t tok = static_cast<int32_t>(blockIdx.x);
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  if (tok >= num_tokens) return;

  const int32_t width = group_topk * ratio;
  const int32_t history = group_topk - 1;
  int32_t* out_row = out_topk_indices + static_cast<int64_t>(tok) * width;
  const int32_t seq = __ldg(token_to_seq + tok);
  const int32_t pos = __ldg(positions + tok);

  if (seq < 0 || pos < 0) {
    for (int32_t i = tid; i < width; i += 256) out_row[i] = -1;
    return;
  }

  const int32_t cur_group = pos / ratio;
  const int32_t valid_groups = (cur_group < max_groups) ? cur_group : max_groups;
  if (cur_group <= history) {
    for (int32_t i = tid; i < width; i += 256) {
      out_row[i] = (i <= pos) ? i : -1;
    }
    return;
  }

  auto f2u = [](float f) -> uint32_t {
    uint32_t u = __float_as_uint(f);
    return (u & 0x80000000u) ? ~u : (u ^ 0x80000000u);
  };

  const float* s_row = scores_fp32 + static_cast<int64_t>(tok) * max_groups;
  __shared__ uint32_t s_lo;
  __shared__ uint32_t s_hi;
  __shared__ uint32_t s_cnt;
  __shared__ int32_t s_selected[512];

  if (tid == 0) {
    s_lo = 0u;
    s_hi = 0xFFFFFFFFu;
  }
  __syncthreads();

  for (int32_t bit = 31; bit >= 0; --bit) {
    const uint32_t mid = s_lo + ((s_hi - s_lo) >> 1);
    if (tid == 0) s_cnt = 0u;
    __syncthreads();
    uint32_t local_cnt = 0u;
    for (int32_t g = tid; g < valid_groups; g += 256) {
      if (f2u(__ldg(s_row + g)) > mid) ++local_cnt;
    }
    local_cnt = warp_sum_u32(local_cnt);
    if ((tid & 31) == 0 && local_cnt > 0u) atomicAdd(&s_cnt, local_cnt);
    __syncthreads();
    if (tid == 0) {
      if (s_cnt >= static_cast<uint32_t>(history)) {
        s_lo = mid + 1u;
      } else {
        s_hi = mid;
      }
    }
    __syncthreads();
  }

  const uint32_t thresh = s_lo;
  if (tid == 0) s_cnt = 0u;
  __syncthreads();

  for (int32_t g = tid; g < valid_groups; g += 256) {
    if (f2u(__ldg(s_row + g)) > thresh) {
      const uint32_t pos_idx = atomicAdd(&s_cnt, 1u);
      if (pos_idx < static_cast<uint32_t>(history)) {
        s_selected[pos_idx] = g;
      }
    }
  }
  __syncthreads();
  if (s_cnt < static_cast<uint32_t>(history)) {
    for (int32_t g = tid; g < valid_groups; g += 256) {
      if (f2u(__ldg(s_row + g)) == thresh) {
        const uint32_t pos_idx = atomicAdd(&s_cnt, 1u);
        if (pos_idx < static_cast<uint32_t>(history)) {
          s_selected[pos_idx] = g;
        }
      }
    }
  }
  __syncthreads();

  for (int32_t i = tid; i < 512; i += 256) {
    if (i >= history) s_selected[i] = 0x7FFFFFFF;
  }
  __syncthreads();

  for (int32_t k = 2; k <= 512; k <<= 1) {
    for (int32_t j = k >> 1; j > 0; j >>= 1) {
      for (int32_t i = tid; i < 512; i += 256) {
        const int32_t ixj = i ^ j;
        if (ixj > i) {
          const bool asc = ((i & k) == 0);
          const int32_t a = s_selected[i];
          const int32_t b = s_selected[ixj];
          if ((asc && a > b) || (!asc && a < b)) {
            s_selected[i] = b;
            s_selected[ixj] = a;
          }
        }
      }
      __syncthreads();
    }
  }

  const int32_t recalled_tokens = history * ratio;
  for (int32_t i = tid; i < width; i += 256) {
    if (i < recalled_tokens) {
      const int32_t g = s_selected[i / ratio];
      const int32_t off = i % ratio;
      out_row[i] = (g < valid_groups) ? (g * ratio + off) : -1;
    } else {
      const int32_t tail_pos = cur_group * ratio + (i - recalled_tokens);
      out_row[i] = (tail_pos <= pos) ? tail_pos : -1;
    }
  }
}

}  // namespace

extern "C" OnecatStatus onecat_compressed_indexer_pool_fp16(
    const OnecatCompressedIndexPoolDesc* desc, OnecatStream stream) {
  if (desc == nullptr) {
    onecat::detail::set_last_error("onecat_compressed_indexer_pool_fp16: null desc");
    return ONECAT_ERR_INVALID_ARG;
  }
  if (desc->num_seqs <= 0) return ONECAT_OK;
  if (desc->k_tok_fp16 == nullptr || desc->key_val_w_fp32 == nullptr ||
      desc->key_gate_w_fp32 == nullptr || desc->intra_group_ape_fp32 == nullptr ||
      desc->key_norm_w_fp32 == nullptr || desc->inv_freq_fp32 == nullptr ||
      desc->query_start_loc == nullptr || desc->state_slots == nullptr ||
      desc->positions == nullptr || desc->block_table == nullptr ||
      desc->tail_ring_fp32 == nullptr || desc->index_cache_fp16 == nullptr ||
      desc->ratio != 4 || desc->dim != 128 || desc->rope_dim <= 0 ||
      desc->rope_dim > desc->dim || desc->block_size <= 0 ||
      (desc->block_size % desc->ratio) != 0) {
    onecat::detail::set_last_error("onecat_compressed_indexer_pool_fp16: invalid args");
    return ONECAT_ERR_INVALID_ARG;
  }
  onecat::detail::ScopedDevice dev_guard(onecat::detail::unwrap_stream_device(stream));
  if (dev_guard.err != cudaSuccess) {
    return onecat::detail::check_cuda(dev_guard.err, __FILE__, __LINE__);
  }
  compressed_indexer_pool_fp16_kernel<<<static_cast<unsigned int>(desc->num_seqs), 128,
                                        0, onecat::detail::unwrap_stream(stream)>>>(
      static_cast<const __half*>(desc->k_tok_fp16), desc->key_val_w_fp32,
      desc->key_gate_w_fp32, desc->intra_group_ape_fp32, desc->key_norm_w_fp32,
      desc->inv_freq_fp32, desc->query_start_loc, desc->state_slots,
      desc->positions, desc->mrope_pos3, desc->block_table, desc->tail_ring_fp32,
      desc->tail_pos_ring_i32, static_cast<__half*>(desc->index_cache_fp16),
      desc->num_seqs, desc->max_blocks_per_seq, desc->block_size, desc->ratio,
      desc->dim, desc->rope_dim, desc->eps, desc->mrope_s1, desc->mrope_s2);
  return onecat::detail::check_cuda(cudaGetLastError(), __FILE__, __LINE__);
}

extern "C" OnecatStatus onecat_compressed_indexer_topk_fp16(
    const OnecatCompressedIndexTopkDesc* desc, OnecatStream stream) {
  if (desc == nullptr) {
    onecat::detail::set_last_error("onecat_compressed_indexer_topk_fp16: null desc");
    return ONECAT_ERR_INVALID_ARG;
  }
  if (desc->num_tokens <= 0) return ONECAT_OK;
  if (desc->q_raw_fp16 == nullptr || desc->head_w_fp16 == nullptr ||
      desc->index_cache_fp16 == nullptr || desc->inv_freq_fp32 == nullptr ||
      desc->block_table == nullptr || desc->token_to_seq == nullptr ||
      desc->positions == nullptr || desc->scores_scratch_fp32 == nullptr ||
      desc->out_topk_indices == nullptr || desc->num_heads != 16 ||
      desc->dim != 128 || desc->ratio != 4 || desc->group_topk <= 1 ||
      desc->group_topk > 512 || desc->max_groups <= 0) {
    onecat::detail::set_last_error("onecat_compressed_indexer_topk_fp16: invalid args");
    return ONECAT_ERR_INVALID_ARG;
  }
  onecat::detail::ScopedDevice dev_guard(onecat::detail::unwrap_stream_device(stream));
  if (dev_guard.err != cudaSuccess) {
    return onecat::detail::check_cuda(dev_guard.err, __FILE__, __LINE__);
  }
  cudaStream_t cu_stream = onecat::detail::unwrap_stream(stream);
  const int32_t g_blocks = (desc->max_groups + 7) / 8;
  const dim3 sgrid(static_cast<unsigned int>(desc->num_tokens),
                   static_cast<unsigned int>(g_blocks));
  compressed_indexer_score_fp16_kernel<<<sgrid, 256, 0, cu_stream>>>(
      static_cast<const __half*>(desc->q_raw_fp16),
      static_cast<const __half*>(desc->head_w_fp16),
      static_cast<const __half*>(desc->index_cache_fp16), desc->inv_freq_fp32,
      desc->block_table, desc->token_to_seq, desc->positions, desc->mrope_pos3,
      desc->scores_scratch_fp32, desc->num_tokens, desc->num_heads, desc->dim,
      desc->rope_dim, desc->max_blocks_per_seq, desc->block_size, desc->ratio,
      desc->max_groups, desc->weight_scale, desc->mrope_s1, desc->mrope_s2);
  OnecatStatus st = onecat::detail::check_cuda(cudaGetLastError(), __FILE__, __LINE__);
  if (st != ONECAT_OK) return st;

  compressed_indexer_select_expand_kernel<<<static_cast<unsigned int>(desc->num_tokens),
                                            256, 0, cu_stream>>>(
      desc->scores_scratch_fp32, desc->token_to_seq, desc->positions,
      desc->out_topk_indices, desc->num_tokens, desc->max_groups, desc->ratio,
      desc->group_topk);
  return onecat::detail::check_cuda(cudaGetLastError(), __FILE__, __LINE__);
}
