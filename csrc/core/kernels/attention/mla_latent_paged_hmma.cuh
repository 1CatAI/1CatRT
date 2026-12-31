// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// 1CatRT — SM70+ WMMA (HMMA884 16x16x16) Tiled Latent-576 MLA Prefill Kernels
// (FP16 and fp8_ds_mla, Token-Tiled SWA/Dense + Head-Tiled Sparse TopK).
// STRICT HYGIENE: Zero Torch / ATen / c10 / Python. Zero env lookups. lmem == 0.

#pragma once

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <mma.h>

#include <cstdint>

namespace onecat::mla_hmma {

__device__ __forceinline__ float fp8_e4m3fn_to_f32_hmma(uint8_t b) {
  if ((b & 0x7Fu) == 0x7Fu) return 0.0f;
  const uint16_t hb =
      static_cast<uint16_t>(((static_cast<uint32_t>(b) & 0x80u) << 8) |
                            ((static_cast<uint32_t>(b) & 0x7Fu) << 7));
  return __half2float(__hmul(__ushort_as_half(hb), __ushort_as_half(0x5C00u)));
}

template <bool IS_FP8_DS>
__device__ __forceinline__ void load_kv_tile_to_smem(
    __half* __restrict__ ks, int32_t kld,
    const void* __restrict__ kv_cache,
    const int64_t* __restrict__ kv_slots, int32_t tile_n, int32_t tid) {
  constexpr int32_t NT = 256;
  if constexpr (!IS_FP8_DS) {
    const auto* kv_fp16 = static_cast<const __half*>(kv_cache);
    // 16 * 576 halfs = 16 * 72 uint4s = 1152 uint4s
    for (int32_t idx = tid; idx < 16 * 72; idx += NT) {
      const int32_t j = idx / 72;
      const int32_t c8 = idx - j * 72;
      uint4 v = make_uint4(0u, 0u, 0u, 0u);
      if (j < tile_n) {
        const int64_t slot = kv_slots[j];
        if (slot >= 0) {
          v = __ldg(reinterpret_cast<const uint4*>(
              kv_fp16 + slot * 576 + c8 * 8));
        }
      }
      *reinterpret_cast<uint4*>(ks + j * kld + c8 * 8) = v;
    }
  } else {
    const auto* kv_u8 = static_cast<const uint8_t*>(kv_cache);
    // Dequantize 512 FP8 codes + copy 64 FP16 RoPE dims per slot (656B/slot)
    for (int32_t j = 0; j < 16; ++j) {
      __half* dst = ks + j * kld;
      const int64_t slot = (j < tile_n) ? kv_slots[j] : -1;
      if (slot < 0) {
        dst[tid] = __float2half(0.0f);
        dst[tid + 256] = __float2half(0.0f);
        if (tid < 64) dst[512 + tid] = __float2half(0.0f);
      } else {
        const uint8_t* slot_u8 = kv_u8 + slot * 656;
        const float* sc = reinterpret_cast<const float*>(slot_u8 + 512);
        dst[tid] = __float2half_rn(
            fp8_e4m3fn_to_f32_hmma(__ldg(slot_u8 + tid)) * __ldg(sc + (tid >> 7)));
        dst[tid + 256] = __float2half_rn(
            fp8_e4m3fn_to_f32_hmma(__ldg(slot_u8 + tid + 256)) *
            __ldg(sc + ((tid + 256) >> 7)));
        if (tid < 64) {
          dst[512 + tid] = __ldg(reinterpret_cast<const __half*>(slot_u8 + 528) + tid);
        }
      }
    }
  }
}


// Token-tiled WMMA 16x16x16 prefill kernel for dense causal & SWA (topk_indices == nullptr).
// Grid: (ceil_div(num_tokens, 16), num_q_heads), Block: 256 threads (8 warps).
template <bool IS_FP8_DS>
__global__ __launch_bounds__(256, 2) void mla_latent576_prefill_tok16_hmma_kernel(
    const __half* __restrict__ q_fp16,
    const void* __restrict__ kv_cache,
    const int32_t* __restrict__ block_table,
    const int32_t* __restrict__ token_to_seq,
    const int32_t* __restrict__ positions,
    const float* __restrict__ attn_sink_fp32,
    __half* __restrict__ out_fp16,
    int32_t num_tokens, int32_t num_q_heads,
    int32_t max_blocks_per_seq, int32_t block_size,
    int32_t window_size, float softmax_scale) {
  using namespace nvcuda;
  constexpr int32_t BM = 16;
  constexpr int32_t BN = 16;
  constexpr int32_t KLD = 584;
  constexpr int32_t SLD = 20;
  constexpr int32_t PLD = 24;
  constexpr int32_t NT = 256;

  __shared__ alignas(16) __half ks[BN * KLD];
  __shared__ alignas(16) __half s_q_rope[BM * 72];
  __shared__ alignas(16) float sc8[8 * BM * SLD];
  __shared__ alignas(16) __half ps[BM * PLD];
  __shared__ float run_m[BM];
  __shared__ float run_l[BM];
  __shared__ float alpha_sh[BM];
  __shared__ int32_t row_seq[BM];
  __shared__ int32_t row_pos[BM];
  __shared__ int32_t row_win[BM];
  __shared__ int64_t kv_slots[BN];
  __shared__ int32_t kv_pos_arr[BN];
  __shared__ int32_t uniq_seqs[BM];
  __shared__ int32_t n_uniq_sh;
  __shared__ int32_t kv_range[2];

  const int32_t tok_base = static_cast<int32_t>(blockIdx.x) * BM;
  const int32_t head = static_cast<int32_t>(blockIdx.y);
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t warp = tid >> 5;
  const int32_t lane = tid & 31;
  if (head >= num_q_heads) return;

  const bool has_sink = (attn_sink_fp32 != nullptr);
  const float sink_val = has_sink ? __ldg(attn_sink_fp32 + head) : -1e30f;

  // 1. Load row metadata and Q[16, 576] into ks, then preload into registers.
  if (tid < BM) {
    const int32_t t = tok_base + tid;
    if (t < num_tokens) {
      const int32_t s = __ldg(token_to_seq + t);
      const int32_t p = __ldg(positions + t);
      row_seq[tid] = s;
      row_pos[tid] = p;
      row_win[tid] = (window_size > 0 && p >= window_size) ? (p - window_size + 1) : 0;
    } else {
      row_seq[tid] = -1;
      row_pos[tid] = -1;
      row_win[tid] = 0;
    }
    run_m[tid] = has_sink ? sink_val : -1e30f;
    run_l[tid] = has_sink ? 1.0f : 0.0f;
  }
  for (int32_t idx = tid; idx < BM * 72; idx += NT) {
    const int32_t r = idx / 72;
    const int32_t c8 = idx - r * 72;
    const int32_t t = tok_base + r;
    uint4 v = make_uint4(0u, 0u, 0u, 0u);
    if (t < num_tokens) {
      v = __ldg(reinterpret_cast<const uint4*>(
          q_fp16 + (static_cast<int64_t>(t) * num_q_heads + head) * 576 + c8 * 8));
    }
    *reinterpret_cast<uint4*>(ks + r * KLD + c8 * 8) = v;
  }
  // Use sc8[0..255] temporarily to probe WMMA accumulator row layout.
  sc8[tid] = static_cast<float>(tid >> 4);
  __syncthreads();

  wmma::fragment<wmma::matrix_a, 16, 16, 16, half, wmma::row_major> qa[4];
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    wmma::load_matrix_sync(qa[j], ks + warp * 64 + j * 16, KLD);
  }
  // Keep Q RoPE slice (16x64) in SMEM so qa_rope does not stay live across the K-loop.
  if (tid < BM * 8) {
    const int32_t r = tid >> 3;
    const int32_t c8 = tid & 7;
    *reinterpret_cast<uint4*>(s_q_rope + r * 72 + c8 * 8) =
        *reinterpret_cast<const uint4*>(ks + r * KLD + 512 + c8 * 8);
  }

  wmma::fragment<wmma::accumulator, 16, 16, 16, float> rid_frag;
  wmma::load_matrix_sync(rid_frag, sc8, 16, wmma::mem_row_major);
  uint32_t frag_row_packed = 0u;
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    frag_row_packed |=
        (static_cast<uint32_t>(static_cast<int>(rid_frag.x[i])) & 15u) << (i * 4);
  }

  wmma::fragment<wmma::accumulator, 16, 16, 16, float> oacc[4];
#pragma unroll
  for (int j = 0; j < 4; ++j) wmma::fill_fragment(oacc[j], 0.0f);

  // Collect distinct valid sequence IDs present in this 16-token tile (almost always 1).
  if (tid == 0) {
    int32_t nu = 0;
    for (int32_t r = 0; r < BM; ++r) {
      const int32_t sq = row_seq[r];
      if (sq < 0 || row_pos[r] < 0) continue;
      bool found = false;
      for (int32_t u = 0; u < nu; ++u) {
        if (uniq_seqs[u] == sq) {
          found = true;
          break;
        }
      }
      if (!found) uniq_seqs[nu++] = sq;
    }
    n_uniq_sh = nu;
  }
  __syncthreads();
  const int32_t n_uniq = n_uniq_sh;

  for (int32_t u = 0; u < n_uniq; ++u) {
    const int32_t cur_seq = uniq_seqs[u];
    if (tid == 0) {
      int32_t kmin = 0x7FFFFFFF;
      int32_t kmax = -1;
      for (int32_t r = 0; r < BM; ++r) {
        if (row_seq[r] == cur_seq && row_pos[r] >= 0) {
          if (row_win[r] < kmin) kmin = row_win[r];
          if (row_pos[r] > kmax) kmax = row_pos[r];
        }
      }
      kv_range[0] = kmin;
      kv_range[1] = kmax;
    }
    __syncthreads();
    const int32_t kv_min = kv_range[0];
    const int32_t kv_max = kv_range[1];
    if (kv_min > kv_max) continue;
    const int32_t* bt_row =
        block_table + static_cast<int64_t>(cur_seq) * max_blocks_per_seq;

    for (int32_t k0 = kv_min; k0 <= kv_max; k0 += BN) {
      const int32_t tile_n = ((kv_max - k0 + 1) < BN) ? (kv_max - k0 + 1) : BN;
      if (tid < BN) {
        int64_t slot = -1;
        int32_t kp = -1;
        if (tid < tile_n) {
          kp = k0 + tid;
          const int32_t blk_idx = kp / block_size;
          const int32_t blk_off = kp - blk_idx * block_size;
          if (blk_idx < max_blocks_per_seq) {
            const int32_t pb = __ldg(bt_row + blk_idx);
            if (pb >= 0) slot = static_cast<int64_t>(pb) * block_size + blk_off;
          }
        }
        kv_slots[tid] = slot;
        kv_pos_arr[tid] = kp;
      }
      __syncthreads();

      load_kv_tile_to_smem<IS_FP8_DS>(ks, KLD, kv_cache, kv_slots, tile_n, tid);
      __syncthreads();

      // Q @ K^T via 8 warps cooperating over D_K = 576.
      wmma::fragment<wmma::accumulator, 16, 16, 16, float> s_acc;
      wmma::fill_fragment(s_acc, 0.0f);
      wmma::fragment<wmma::matrix_b, 16, 16, 16, half, wmma::col_major> kb;
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        wmma::load_matrix_sync(kb, ks + warp * 64 + j * 16, KLD);
        wmma::mma_sync(s_acc, qa[j], kb, s_acc);
      }
      if (warp < 4) {
        wmma::fragment<wmma::matrix_a, 16, 16, 16, half, wmma::row_major> qa_rope;
        wmma::load_matrix_sync(qa_rope, s_q_rope + warp * 16, 72);
        wmma::load_matrix_sync(kb, ks + 512 + warp * 16, KLD);
        wmma::mma_sync(s_acc, qa_rope, kb, s_acc);
      }
      wmma::store_matrix_sync(sc8 + warp * BM * SLD, s_acc, SLD, wmma::mem_row_major);
      __syncthreads();

      // Online softmax: 8 warps x 2 rows = 16 rows, 16 lanes per row.
      const int32_t r = warp * 2 + (lane >> 4);
      const int32_t c = lane & 15;
      float score = -1e30f;
      if (c < tile_n && kv_slots[c] >= 0 && row_seq[r] == cur_seq) {
        const int32_t kp = kv_pos_arr[c];
        if (kp >= row_win[r] && kp <= row_pos[r]) {
          float sum = 0.0f;
#pragma unroll
          for (int w = 0; w < 8; ++w) {
            sum += sc8[(w * BM + r) * SLD + c];
          }
          score = sum * softmax_scale;
        }
      }
      float tile_m = score;
      tile_m = fmaxf(tile_m, __shfl_xor_sync(0xFFFFFFFFu, tile_m, 8));
      tile_m = fmaxf(tile_m, __shfl_xor_sync(0xFFFFFFFFu, tile_m, 4));
      tile_m = fmaxf(tile_m, __shfl_xor_sync(0xFFFFFFFFu, tile_m, 2));
      tile_m = fmaxf(tile_m, __shfl_xor_sync(0xFFFFFFFFu, tile_m, 1));

      const float old_m = run_m[r];
      const float new_m = fmaxf(old_m, tile_m);
      const float p_val = (score > -1e29f) ? __expf(score - new_m) : 0.0f;
      float tile_l = p_val;
      tile_l += __shfl_xor_sync(0xFFFFFFFFu, tile_l, 8);
      tile_l += __shfl_xor_sync(0xFFFFFFFFu, tile_l, 4);
      tile_l += __shfl_xor_sync(0xFFFFFFFFu, tile_l, 2);
      tile_l += __shfl_xor_sync(0xFFFFFFFFu, tile_l, 1);

      if (c == 0) {
        const float old_l = run_l[r];
        const float alpha = (old_l > 0.0f && new_m > -1e29f) ? __expf(old_m - new_m) : 1.0f;
        alpha_sh[r] = alpha;
        run_m[r] = new_m;
        run_l[r] = old_l * alpha + tile_l;
      }
      ps[r * PLD + c] = __float2half_rn(p_val);
      __syncthreads();

      // Rescale oacc by alpha_sh[row].
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        const float a = alpha_sh[(frag_row_packed >> (i * 4)) & 15u];
        oacc[0].x[i] *= a;
        oacc[1].x[i] *= a;
        oacc[2].x[i] *= a;
        oacc[3].x[i] *= a;
      }

      // P @ V via WMMA (each warp covers 64 cols of D_V = 512).
      wmma::fragment<wmma::matrix_a, 16, 16, 16, half, wmma::row_major> pa;
      wmma::load_matrix_sync(pa, ps, PLD);
      wmma::fragment<wmma::matrix_b, 16, 16, 16, half, wmma::row_major> vb;
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        wmma::load_matrix_sync(vb, ks + warp * 64 + j * 16, KLD);
        wmma::mma_sync(oacc[j], pa, vb, oacc[j]);
      }
      __syncthreads();
    }
  }

  // Final normalize + store out_fp16[tok, head, 0..512).
  if (tid < BM) {
    const float l = run_l[tid];
    alpha_sh[tid] = (l > 0.0f) ? (1.0f / l) : 0.0f;
  }
  __syncthreads();

#pragma unroll
  for (int i = 0; i < 8; ++i) {
    const float inv_l = alpha_sh[(frag_row_packed >> (i * 4)) & 15u];
    oacc[0].x[i] *= inv_l;
    oacc[1].x[i] *= inv_l;
    oacc[2].x[i] *= inv_l;
    oacc[3].x[i] *= inv_l;
  }

  float* my_sc = sc8 + warp * BM * SLD;
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    wmma::store_matrix_sync(my_sc, oacc[j], SLD, wmma::mem_row_major);
    __syncwarp();
    const int32_t col_base = warp * 64 + j * 16;
    for (int32_t idx = lane; idx < BM * 16; idx += 32) {
      const int32_t r = idx >> 4;
      const int32_t c = idx & 15;
      const int32_t t = tok_base + r;
      if (t < num_tokens) {
        out_fp16[(static_cast<int64_t>(t) * num_q_heads + head) * 512 + col_base + c] =
            __float2half_rn(my_sc[r * SLD + c]);
      }
    }
    __syncwarp();
  }
}

// Head-tiled WMMA 16x16x16 kernel for Sparse TopK prefill (topk_indices != nullptr).
// Grid: (num_tokens, ceil_div(num_q_heads, 16)), Block: 256 threads (8 warps).
template <bool IS_FP8_DS>
__global__ __launch_bounds__(256, 2) void mla_latent576_prefill_head16_hmma_kernel(
    const __half* __restrict__ q_fp16,
    const void* __restrict__ kv_cache,
    const int32_t* __restrict__ block_table,
    const int32_t* __restrict__ token_to_seq,
    const int32_t* __restrict__ positions,
    const int32_t* __restrict__ topk_indices,
    const float* __restrict__ attn_sink_fp32,
    __half* __restrict__ out_fp16,
    int32_t num_tokens, int32_t num_q_heads,
    int32_t max_blocks_per_seq, int32_t block_size,
    int32_t topk, float softmax_scale) {
  using namespace nvcuda;
  constexpr int32_t BM = 16;
  constexpr int32_t BN = 16;
  constexpr int32_t KLD = 584;
  constexpr int32_t SLD = 20;
  constexpr int32_t PLD = 24;
  constexpr int32_t NT = 256;

  __shared__ alignas(16) __half ks[BN * KLD];
  __shared__ alignas(16) float sc8[8 * BM * SLD];
  __shared__ alignas(16) __half ps[BM * PLD];
  __shared__ float run_m[BM];
  __shared__ float run_l[BM];
  __shared__ float alpha_sh[BM];
  __shared__ int64_t kv_slots[BN];

  const int32_t tok = static_cast<int32_t>(blockIdx.x);
  const int32_t head_base = static_cast<int32_t>(blockIdx.y) * BM;
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t warp = tid >> 5;
  const int32_t lane = tid & 31;
  if (tok >= num_tokens) return;

  const int32_t seq = __ldg(token_to_seq + tok);
  const int32_t pos = __ldg(positions + tok);
  const bool has_sink = (attn_sink_fp32 != nullptr);

  if (tid < BM) {
    const int32_t h = head_base + tid;
    const float sv = (has_sink && h < num_q_heads) ? __ldg(attn_sink_fp32 + h) : -1e30f;
    run_m[tid] = (has_sink && h < num_q_heads) ? sv : -1e30f;
    run_l[tid] = (has_sink && h < num_q_heads) ? 1.0f : 0.0f;
  }
  for (int32_t idx = tid; idx < BM * 72; idx += NT) {
    const int32_t r = idx / 72;
    const int32_t c8 = idx - r * 72;
    const int32_t h = head_base + r;
    uint4 v = make_uint4(0u, 0u, 0u, 0u);
    if (h < num_q_heads) {
      v = __ldg(reinterpret_cast<const uint4*>(
          q_fp16 + (static_cast<int64_t>(tok) * num_q_heads + h) * 576 + c8 * 8));
    }
    *reinterpret_cast<uint4*>(ks + r * KLD + c8 * 8) = v;
  }
  sc8[tid] = static_cast<float>(tid >> 4);
  __syncthreads();

  wmma::fragment<wmma::matrix_a, 16, 16, 16, half, wmma::row_major> qa[4];
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    wmma::load_matrix_sync(qa[j], ks + warp * 64 + j * 16, KLD);
  }
  wmma::fragment<wmma::matrix_a, 16, 16, 16, half, wmma::row_major> qa_rope;
  if (warp < 4) {
    wmma::load_matrix_sync(qa_rope, ks + 512 + warp * 16, KLD);
  }

  wmma::fragment<wmma::accumulator, 16, 16, 16, float> rid_frag;
  wmma::load_matrix_sync(rid_frag, sc8, 16, wmma::mem_row_major);
  uint32_t frag_row_packed = 0u;
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    frag_row_packed |=
        (static_cast<uint32_t>(static_cast<int>(rid_frag.x[i])) & 15u) << (i * 4);
  }

  wmma::fragment<wmma::accumulator, 16, 16, 16, float> oacc[4];
#pragma unroll
  for (int j = 0; j < 4; ++j) wmma::fill_fragment(oacc[j], 0.0f);

  if (seq >= 0 && pos >= 0) {
    const int32_t* bt_row =
        block_table + static_cast<int64_t>(seq) * max_blocks_per_seq;
    const int32_t* tk_row = topk_indices + static_cast<int64_t>(tok) * topk;

    for (int32_t it = 0; it < topk; it += BN) {
      const int32_t tile_n = ((topk - it) < BN) ? (topk - it) : BN;
      if (tid < BN) {
        int64_t slot = -1;
        if (tid < tile_n) {
          const int32_t kp = __ldg(tk_row + it + tid);
          if (kp >= 0 && kp <= pos) {
            const int32_t blk_idx = kp / block_size;
            const int32_t blk_off = kp - blk_idx * block_size;
            if (blk_idx < max_blocks_per_seq) {
              const int32_t pb = __ldg(bt_row + blk_idx);
              if (pb >= 0) slot = static_cast<int64_t>(pb) * block_size + blk_off;
            }
          }
        }
        kv_slots[tid] = slot;
      }
      __syncthreads();

      // Quick skip if entire 16-entry topk tile is padded (-1).
      bool any_valid = false;
      for (int32_t j = 0; j < tile_n; ++j) {
        if (kv_slots[j] >= 0) {
          any_valid = true;
          break;
        }
      }
      if (!any_valid) continue;

      load_kv_tile_to_smem<IS_FP8_DS>(ks, KLD, kv_cache, kv_slots, tile_n, tid);
      __syncthreads();

      wmma::fragment<wmma::accumulator, 16, 16, 16, float> s_acc;
      wmma::fill_fragment(s_acc, 0.0f);
      wmma::fragment<wmma::matrix_b, 16, 16, 16, half, wmma::col_major> kb;
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        wmma::load_matrix_sync(kb, ks + warp * 64 + j * 16, KLD);
        wmma::mma_sync(s_acc, qa[j], kb, s_acc);
      }
      if (warp < 4) {
        wmma::load_matrix_sync(kb, ks + 512 + warp * 16, KLD);
        wmma::mma_sync(s_acc, qa_rope, kb, s_acc);
      }
      wmma::store_matrix_sync(sc8 + warp * BM * SLD, s_acc, SLD, wmma::mem_row_major);
      __syncthreads();

      const int32_t r = warp * 2 + (lane >> 4);
      const int32_t c = lane & 15;
      float score = -1e30f;
      if (c < tile_n && kv_slots[c] >= 0 && (head_base + r) < num_q_heads) {
        float sum = 0.0f;
#pragma unroll
        for (int w = 0; w < 8; ++w) {
          sum += sc8[(w * BM + r) * SLD + c];
        }
        score = sum * softmax_scale;
      }
      float tile_m = score;
      tile_m = fmaxf(tile_m, __shfl_xor_sync(0xFFFFFFFFu, tile_m, 8));
      tile_m = fmaxf(tile_m, __shfl_xor_sync(0xFFFFFFFFu, tile_m, 4));
      tile_m = fmaxf(tile_m, __shfl_xor_sync(0xFFFFFFFFu, tile_m, 2));
      tile_m = fmaxf(tile_m, __shfl_xor_sync(0xFFFFFFFFu, tile_m, 1));

      const float old_m = run_m[r];
      const float new_m = fmaxf(old_m, tile_m);
      const float p_val = (score > -1e29f) ? __expf(score - new_m) : 0.0f;
      float tile_l = p_val;
      tile_l += __shfl_xor_sync(0xFFFFFFFFu, tile_l, 8);
      tile_l += __shfl_xor_sync(0xFFFFFFFFu, tile_l, 4);
      tile_l += __shfl_xor_sync(0xFFFFFFFFu, tile_l, 2);
      tile_l += __shfl_xor_sync(0xFFFFFFFFu, tile_l, 1);

      if (c == 0) {
        const float old_l = run_l[r];
        const float alpha = (old_l > 0.0f && new_m > -1e29f) ? __expf(old_m - new_m) : 1.0f;
        alpha_sh[r] = alpha;
        run_m[r] = new_m;
        run_l[r] = old_l * alpha + tile_l;
      }
      ps[r * PLD + c] = __float2half_rn(p_val);
      __syncthreads();

#pragma unroll
      for (int i = 0; i < 8; ++i) {
        const float a = alpha_sh[(frag_row_packed >> (i * 4)) & 15u];
        oacc[0].x[i] *= a;
        oacc[1].x[i] *= a;
        oacc[2].x[i] *= a;
        oacc[3].x[i] *= a;
      }

      wmma::fragment<wmma::matrix_a, 16, 16, 16, half, wmma::row_major> pa;
      wmma::load_matrix_sync(pa, ps, PLD);
      wmma::fragment<wmma::matrix_b, 16, 16, 16, half, wmma::row_major> vb;
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        wmma::load_matrix_sync(vb, ks + warp * 64 + j * 16, KLD);
        wmma::mma_sync(oacc[j], pa, vb, oacc[j]);
      }
      __syncthreads();
    }
  }

  if (tid < BM) {
    const float l = run_l[tid];
    alpha_sh[tid] = (l > 0.0f) ? (1.0f / l) : 0.0f;
  }
  __syncthreads();

#pragma unroll
  for (int i = 0; i < 8; ++i) {
    const float inv_l = alpha_sh[(frag_row_packed >> (i * 4)) & 15u];
    oacc[0].x[i] *= inv_l;
    oacc[1].x[i] *= inv_l;
    oacc[2].x[i] *= inv_l;
    oacc[3].x[i] *= inv_l;
  }

  float* my_sc = sc8 + warp * BM * SLD;
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    wmma::store_matrix_sync(my_sc, oacc[j], SLD, wmma::mem_row_major);
    __syncwarp();
    const int32_t col_base = warp * 64 + j * 16;
    for (int32_t idx = lane; idx < BM * 16; idx += 32) {
      const int32_t r = idx >> 4;
      const int32_t c = idx & 15;
      const int32_t h = head_base + r;
      if (h < num_q_heads) {
        out_fp16[(static_cast<int64_t>(tok) * num_q_heads + h) * 512 + col_base + c] =
            __float2half_rn(my_sc[r * SLD + c]);
      }
    }
    __syncwarp();
  }
}



template <bool IS_FP8_DS>
inline OnecatStatus launch_prefill_hmma(
    const __half* q_fp16, const void* kv_cache, const int32_t* block_table,
    const int32_t* token_to_seq, const int32_t* positions,
    const int32_t* topk_indices, const float* attn_sink_fp32, __half* out_fp16,
    int32_t num_tokens, int32_t num_q_heads, int32_t max_blocks_per_seq,
    int32_t block_size, int32_t window_size, int32_t topk, float softmax_scale,
    cudaStream_t cu_stream) {
  if (topk_indices == nullptr || topk <= 0) {
    const dim3 hgrid(static_cast<unsigned int>((num_tokens + 15) / 16),
                     static_cast<unsigned int>(num_q_heads));
    mla_latent576_prefill_tok16_hmma_kernel<IS_FP8_DS>
        <<<hgrid, 256, 0, cu_stream>>>(
            q_fp16, kv_cache, block_table, token_to_seq, positions,
            attn_sink_fp32, out_fp16, num_tokens, num_q_heads,
            max_blocks_per_seq, block_size, window_size, softmax_scale);
  } else {
    const dim3 hgrid(static_cast<unsigned int>(num_tokens),
                     static_cast<unsigned int>((num_q_heads + 15) / 16));
    mla_latent576_prefill_head16_hmma_kernel<IS_FP8_DS>
        <<<hgrid, 256, 0, cu_stream>>>(
            q_fp16, kv_cache, block_table, token_to_seq, positions,
            topk_indices, attn_sink_fp32, out_fp16, num_tokens, num_q_heads,
            max_blocks_per_seq, block_size, topk, softmax_scale);
  }
  return onecat::detail::check_cuda(cudaGetLastError(), __FILE__, __LINE__);
}

}  // namespace onecat::mla_hmma
