// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// Native Turing SM75 Tensor-Core (m16n8k8) DCP Sharded Paged & QSA-Sparse D=256 Prefill Kernel.
// Supports FP16, INT8 (per-token-head), and FP8_E4M3 KV caches, dense and sparse topk_pages,
// with zero extra workspace (in-SMEM bitonic sort/dedupe) and SMEM <= 64 KiB.
#pragma once

#include "onecat/ops_attention.h"

#include "kernels/attention/paged_attn_core.cuh"
#include "kernels/common/sm75_mma.cuh"

#include <atomic>
#include <cstdint>
#include <math.h>

namespace onecat::sm75::dcp_detail {

using onecat::sm75::ceil_div;
using onecat::sm75::check_kernel_launch;
using onecat::sm75::fast_exp2_f32;
using onecat::sm75::kSm75MaxSharedBytes;
using onecat::sm75::ld_global_cs_u4;
using onecat::sm75::ldmatrix_x4;
using onecat::sm75::mma_m16n8k8_pair_f16_f32;
using onecat::sm75::smem_u32_addr;

static constexpr float kDcpNegInf = -1e30f;
static constexpr float kDcpLog2E = 1.4426950408889634074f;
static constexpr float kDcpLn2 = 0.69314718055994530942f;
static constexpr int32_t kMaxDcpUnion = 1040;

template <int kVecs>
static __device__ __forceinline__ int dcp_swiz8(int row, int c8) {
  return row * kVecs + (c8 ^ (row & 7));
}

static __device__ __forceinline__ int dcp_swiz4(int row, int c8) {
  return row * 4 + (c8 ^ (row & 3));
}

static __device__ __forceinline__ uint4 dcp_unpack_int8x8_div64(uint2 r) {
  const uint32_t wx = r.x ^ 0x80808080u;
  const uint32_t wy = r.y ^ 0x80808080u;
  const uint32_t c = 0x4C804C80u;
  const half2 hc = *reinterpret_cast<const half2*>(&c);
  const uint32_t b0 = __byte_perm(wx, 0x4C4C4C4Cu, 0x4140u);
  const uint32_t b1 = __byte_perm(wx, 0x4C4C4C4Cu, 0x4342u);
  const uint32_t b2 = __byte_perm(wy, 0x4C4C4C4Cu, 0x4140u);
  const uint32_t b3 = __byte_perm(wy, 0x4C4C4C4Cu, 0x4342u);
  const half2 h0 = __hsub2(*reinterpret_cast<const half2*>(&b0), hc);
  const half2 h1 = __hsub2(*reinterpret_cast<const half2*>(&b1), hc);
  const half2 h2 = __hsub2(*reinterpret_cast<const half2*>(&b2), hc);
  const half2 h3 = __hsub2(*reinterpret_cast<const half2*>(&b3), hc);
  return make_uint4(*reinterpret_cast<const uint32_t*>(&h0),
                    *reinterpret_cast<const uint32_t*>(&h1),
                    *reinterpret_cast<const uint32_t*>(&h2),
                    *reinterpret_cast<const uint32_t*>(&h3));
}

static __device__ __forceinline__ uint4 dcp_unpack_fp8x8_div256(uint2 r) {
  return make_uint4(e4m3x2_to_half2_div256(r.x, 0x4140u),
                    e4m3x2_to_half2_div256(r.x, 0x4342u),
                    e4m3x2_to_half2_div256(r.y, 0x4140u),
                    e4m3x2_to_half2_div256(r.y, 0x4342u));
}

static __device__ __forceinline__ uint4 dcp_scale_u4_h2(uint4 v, half2 sc) {
  const half2 h0 = __hmul2(*reinterpret_cast<const half2*>(&v.x), sc);
  const half2 h1 = __hmul2(*reinterpret_cast<const half2*>(&v.y), sc);
  const half2 h2 = __hmul2(*reinterpret_cast<const half2*>(&v.z), sc);
  const half2 h3 = __hmul2(*reinterpret_cast<const half2*>(&v.w), sc);
  return make_uint4(*reinterpret_cast<const uint32_t*>(&h0),
                    *reinterpret_cast<const uint32_t*>(&h1),
                    *reinterpret_cast<const uint32_t*>(&h2),
                    *reinterpret_cast<const uint32_t*>(&h3));
}

static __device__ __forceinline__ int32_t dcp_filter_vb(
    int32_t vb, int32_t dcp_mask, int32_t dcp_shift, int32_t dcp_rank,
    int32_t virtual_dummy_block, int32_t phys_dummy_block) {
  if (vb < 0) return -1;
  if (virtual_dummy_block > 0 && vb == virtual_dummy_block) {
    return phys_dummy_block;
  }
  if ((vb & dcp_mask) == dcp_rank) return vb >> dcp_shift;
  return -1;
}

struct __align__(16) SmemDcpD256Sm75 {
  uint4 s_q[64 * 32];             // 32,768 B (64 Q rows x 256 halfs)
  union {
    uint4 s_kv[32 * 32];          // 16,384 B (32 K/V rows x 256 halfs)
    float s_part[64 * 32];        //  8,192 B (disjoint row-half exchange)
    uint32_t s_keys[4096];        // 16,384 B (sparse union sort scratch)
  };
  uint4 s_p[64 * 4];              //  4,096 B (64 x 32 FP16 P)
  float s_so[64];                 //    256 B
  float s_invl[64];               //    256 B
  float s_lse[64];                //    256 B
  float s_ks[32];                 //    128 B
  float s_vs[32];                 //    128 B
  int32_t s_qlim[64];             //    256 B
  uint32_t s_u_lp[kMaxDcpUnion];  //  4,160 B
  uint16_t s_u_qm[kMaxDcpUnion];  //  2,080 B
  int32_t s_pb[2];                //      8 B
  int32_t s_lp[2];                //      8 B
  uint32_t s_qmask[2];            //      8 B
  int32_t s_cnt;                  //      4 B
  int32_t s_num_u;                //      4 B
  int32_t s_lp_scan;              //      4 B
};  // ~60.8 KiB <= 64 KiB SM75 limit!
static_assert(sizeof(SmemDcpD256Sm75) <= kSm75MaxSharedBytes,
              "SmemDcpD256Sm75 must fit <= 64 KiB on SM75");

template <OnecatKvCodec kCodec, bool kSparse>
__global__ __launch_bounds__(256, 1) void dcp_hmma_d256_sm75_kernel(
    const half* __restrict__ q, const void* __restrict__ k_cache,
    const void* __restrict__ v_cache, const float* __restrict__ k_scales,
    const float* __restrict__ v_scales, const int32_t* __restrict__ block_table,
    const int32_t* __restrict__ topk_pages, const int32_t* __restrict__ seq_lens,
    const int32_t* __restrict__ query_start_loc,
    const int32_t* __restrict__ query_positions, void* __restrict__ out_local,
    float* __restrict__ lse_local, int64_t peer_stride_bytes, int32_t num_seqs,
    int32_t num_tokens, int32_t max_blocks_per_seq, int32_t topk_num_pages,
    int32_t dcp_size, int32_t dcp_mask, int32_t dcp_shift, int32_t dcp_rank,
    int32_t virtual_dummy_block, int32_t phys_dummy_block,
    int32_t local_q_heads, int32_t num_kv_heads, int32_t num_q_tiles,
    float log2_scale, bool is_causal) {
  constexpr int kThreads = 256;
  extern __shared__ __align__(16) unsigned char smem_raw[];
  auto& sm = *reinterpret_cast<SmemDcpD256Sm75*>(smem_raw);

  const int32_t seq_idx = static_cast<int32_t>(blockIdx.x) / num_q_tiles;
  const int32_t tile_idx = static_cast<int32_t>(blockIdx.x) - seq_idx * num_q_tiles;
  const int32_t kvh = static_cast<int32_t>(blockIdx.y);
  if (seq_idx >= num_seqs || kvh >= num_kv_heads) return;

  const int32_t hq_per_kv = local_q_heads / num_kv_heads;
  const int32_t group_q = dcp_size * hq_per_kv;
  const int32_t toks_per_tile = 64 / group_q;
  const int32_t used_rows = toks_per_tile * group_q;

  const int32_t q_start = __ldg(query_start_loc + seq_idx);
  const int32_t q_end = __ldg(query_start_loc + seq_idx + 1);
  const int32_t q_len = q_end - q_start;
  const int32_t tok_base = q_start + tile_idx * toks_per_tile;
  if (tok_base >= q_end) return;

  const int32_t valid_toks = min(toks_per_tile, q_end - tok_base);
  const int32_t seq_len = __ldg(seq_lens + seq_idx);
  const int32_t* bt_row =
      block_table + static_cast<size_t>(seq_idx) * max_blocks_per_seq;

  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t warp = tid >> 5;
  const int32_t lane = tid & 31;
  const int32_t mw = warp >> 1;  // 0..3
  const int32_t dw = warp & 1;   // 0..1
  const int32_t d_slice0 = dw * 128;
  const int32_t g = lane >> 2;
  const int32_t t = lane & 3;

  if (tid < toks_per_tile) {
    int32_t lim = 0;
    if (tid < valid_toks) {
      const int32_t tok = tok_base + tid;
      const int32_t q_pos = (query_positions != nullptr)
                                ? __ldg(query_positions + tok)
                                : (seq_len - q_len + (tok - q_start));
      lim = is_causal ? min(seq_len, q_pos + 1) : seq_len;
      if (lim < 0) lim = 0;
    }
    sm.s_qlim[tid] = lim;
  }
  if (tid == 0) {
    sm.s_cnt = 0;
    sm.s_num_u = 0;
    sm.s_lp_scan = 0;
  }

  // Load Q[64 x 256] into XOR-swizzled SMEM
  const uint4 z4 = make_uint4(0u, 0u, 0u, 0u);
  const size_t q_sub_stride = static_cast<size_t>(num_tokens) * local_q_heads;
#pragma unroll 1
  for (int v = tid; v < 64 * 32; v += kThreads) {
    const int qr = v >> 5;
    const int c8 = v & 31;
    uint4 qv = z4;
    if (qr < used_rows) {
      const int t_loc = qr / group_q;
      if (t_loc < valid_toks) {
        const int gh = qr - t_loc * group_q;
        const int sub = gh / hq_per_kv;
        const int qh = kvh * hq_per_kv + (gh - sub * hq_per_kv);
        const int tok = tok_base + t_loc;
        const size_t row_idx =
            static_cast<size_t>(sub) * q_sub_stride +
            static_cast<size_t>(tok) * local_q_heads + qh;
        qv = __ldg(reinterpret_cast<const uint4*>(q + row_idx * 256u + c8 * 8));
      }
    }
    sm.s_q[dcp_swiz8<32>(qr, c8)] = qv;
  }
  __syncthreads();

  int32_t tile_kv_limit = 0;
  if constexpr (!kSparse) {
    for (int i = 0; i < valid_toks; ++i) {
      tile_kv_limit = max(tile_kv_limit, sm.s_qlim[i]);
    }
  } else {
    // Sparse: compact owned (lp, t_loc) pairs into s_keys, bitonic sort, dedupe into s_u_lp/s_u_qm
    const int32_t total_raw = valid_toks * topk_num_pages;
    for (int32_t idx = tid; idx < total_raw; idx += kThreads) {
      const int32_t t_loc = idx / topk_num_pages;
      const int32_t k_i = idx - t_loc * topk_num_pages;
      const int32_t tok = tok_base + t_loc;
      const int32_t lp =
          __ldg(topk_pages + static_cast<size_t>(tok) * topk_num_pages + k_i);
      if (lp < 0 || lp >= max_blocks_per_seq || (lp << 4) >= sm.s_qlim[t_loc]) {
        continue;
      }
      const int32_t vb = __ldg(bt_row + lp);
      const int32_t pb = dcp_filter_vb(vb, dcp_mask, dcp_shift, dcp_rank,
                                       virtual_dummy_block, phys_dummy_block);
      if (pb < 0) continue;
      const int32_t pos = atomicAdd(&sm.s_cnt, 1);
      if (pos < 4096) {
        sm.s_keys[pos] =
            (static_cast<uint32_t>(lp) << 4) | static_cast<uint32_t>(t_loc);
      }
    }
    __syncthreads();

    const int32_t cnt = min(sm.s_cnt, 4096);
    if (cnt > 0) {
      int32_t pow2_n = 1;
      while (pow2_n < cnt) pow2_n <<= 1;
      for (int32_t i = cnt + tid; i < pow2_n; i += kThreads) {
        sm.s_keys[i] = 0xFFFFFFFFu;
      }
      __syncthreads();

      for (int32_t k = 2; k <= pow2_n; k <<= 1) {
        for (int32_t j = k >> 1; j > 0; j >>= 1) {
          for (int32_t i = tid; i < pow2_n; i += kThreads) {
            const int32_t ixj = i ^ j;
            if (ixj > i) {
              const uint32_t a = sm.s_keys[i];
              const uint32_t b = sm.s_keys[ixj];
              const bool asc = ((i & k) == 0);
              if ((asc && a > b) || (!asc && a < b)) {
                sm.s_keys[i] = b;
                sm.s_keys[ixj] = a;
              }
            }
          }
          __syncthreads();
        }
      }

      if (tid == 0) {
        int32_t u = 0;
        uint32_t cur_lp = 0xFFFFFFFFu;
        uint16_t cur_qm = 0u;
        for (int32_t i = 0; i < cnt; ++i) {
          const uint32_t key = sm.s_keys[i];
          const uint32_t lp = key >> 4;
          const uint16_t bit = static_cast<uint16_t>(1u << (key & 15u));
          if (lp != cur_lp) {
            if (cur_lp != 0xFFFFFFFFu && u < kMaxDcpUnion) {
              sm.s_u_lp[u] = cur_lp;
              sm.s_u_qm[u] = cur_qm;
              ++u;
            }
            cur_lp = lp;
            cur_qm = bit;
          } else {
            cur_qm |= bit;
          }
        }
        if (cur_lp != 0xFFFFFFFFu && u < kMaxDcpUnion) {
          sm.s_u_lp[u] = cur_lp;
          sm.s_u_qm[u] = cur_qm;
          ++u;
        }
        sm.s_num_u = u;
      }
      __syncthreads();
    }
  }

  constexpr float kScaleMul =
      (kCodec == ONECAT_KV_INT8_PER_TOKEN_HEAD) ? 64.0f : 256.0f;

  auto load_k2 = [&]() {
    if constexpr (kCodec != ONECAT_KV_FP16) {
      if (tid < 32) {
        const int p_loc = tid >> 4;
        const int boff = tid & 15;
        const int pb = sm.s_pb[p_loc];
        float ks = 0.0f, vs = 0.0f;
        if (pb >= 0) {
          const size_t th_idx =
              (static_cast<size_t>(pb) * 16u + boff) * num_kv_heads + kvh;
          ks = ((k_scales != nullptr) ? __ldg(k_scales + th_idx) : 1.0f) *
               (kScaleMul * log2_scale);
          vs = ((v_scales != nullptr) ? __ldg(v_scales + th_idx) : 1.0f) *
               kScaleMul;
        }
        sm.s_ks[tid] = ks;
        sm.s_vs[tid] = vs;
      }
    }
#pragma unroll
    for (int it = 0; it < 4; ++it) {
      const int v = tid + it * kThreads;
      const int row = v >> 5;
      const int c8 = v & 31;
      const int p_loc = row >> 4;
      const int boff = row & 15;
      const int pb = sm.s_pb[p_loc];
      uint4 kv = z4;
      if (pb >= 0) {
        const size_t th_idx =
            (static_cast<size_t>(pb) * 16u + boff) * num_kv_heads + kvh;
        if constexpr (kCodec == ONECAT_KV_FP16) {
          kv = ld_global_cs_u4(static_cast<const half*>(k_cache) +
                               th_idx * 256u + c8 * 8);
        } else {
          const uint2 raw = __ldg(reinterpret_cast<const uint2*>(
              static_cast<const uint8_t*>(k_cache) + th_idx * 256u + c8 * 8));
          kv = (kCodec == ONECAT_KV_INT8_PER_TOKEN_HEAD)
                   ? dcp_unpack_int8x8_div64(raw)
                   : dcp_unpack_fp8x8_div256(raw);
        }
      }
      sm.s_kv[dcp_swiz8<32>(row, c8)] = kv;
    }
  };

  auto load_v2 = [&]() {
#pragma unroll
    for (int it = 0; it < 4; ++it) {
      const int v = tid + it * kThreads;
      const int row = v >> 5;
      const int c8 = v & 31;
      const int p_loc = row >> 4;
      const int boff = row & 15;
      const int pb = sm.s_pb[p_loc];
      uint4 vv = z4;
      if (pb >= 0) {
        const size_t th_idx =
            (static_cast<size_t>(pb) * 16u + boff) * num_kv_heads + kvh;
        if constexpr (kCodec == ONECAT_KV_FP16) {
          vv = ld_global_cs_u4(static_cast<const half*>(v_cache) +
                               th_idx * 256u + c8 * 8);
        } else {
          const uint2 raw = __ldg(reinterpret_cast<const uint2*>(
              static_cast<const uint8_t*>(v_cache) + th_idx * 256u + c8 * 8));
          const uint4 unp = (kCodec == ONECAT_KV_INT8_PER_TOKEN_HEAD)
                                ? dcp_unpack_int8x8_div64(raw)
                                : dcp_unpack_fp8x8_div256(raw);
          vv = dcp_scale_u4_h2(unp, __float2half2_rn(sm.s_vs[row]));
        }
      }
      sm.s_kv[dcp_swiz8<32>(row, c8)] = vv;
    }
  };

  float o[16][4];
#pragma unroll
  for (int db = 0; db < 16; ++db) {
    o[db][0] = 0.0f; o[db][1] = 0.0f; o[db][2] = 0.0f; o[db][3] = 0.0f;
  }
  float m_my = kDcpNegInf;
  float l_my = 0.0f;

  const int r0 = mw * 16 + g;
  const int r1 = r0 + 8;
  const int my_r = (dw == 0) ? r0 : r1;
  const int peer_r = (dw == 0) ? r1 : r0;
  const int my_ql = (my_r < used_rows) ? (my_r / group_q) : -1;
  const uint32_t my_bit = (my_ql >= 0 && my_ql < 32) ? (1u << my_ql) : 0u;
  const int my_lim = (my_ql >= 0) ? sm.s_qlim[my_ql] : 0;

  const int32_t total_dense_lp =
      (!kSparse && tile_kv_limit > 0) ? ((tile_kv_limit + 15) >> 4) : 0;
  const int32_t num_u = kSparse ? sm.s_num_u : 0;
  int32_t u_iter = 0;

  for (;;) {
    if constexpr (!kSparse) {
      if (tid == 0) {
        int found = 0;
        int32_t lp = sm.s_lp_scan;
        sm.s_pb[0] = -1; sm.s_pb[1] = -1;
        sm.s_lp[0] = 0;  sm.s_lp[1] = 0;
        sm.s_qmask[0] = 0xFFFFFFFFu; sm.s_qmask[1] = 0xFFFFFFFFu;
        while (lp < total_dense_lp && found < 2) {
          const int32_t vb = __ldg(bt_row + lp);
          const int32_t pb = dcp_filter_vb(vb, dcp_mask, dcp_shift, dcp_rank,
                                           virtual_dummy_block, phys_dummy_block);
          if (pb >= 0) {
            sm.s_pb[found] = pb;
            sm.s_lp[found] = lp;
            ++found;
          }
          ++lp;
        }
        sm.s_lp_scan = lp;
      }
      __syncthreads();
      if (sm.s_pb[0] < 0) break;
    } else {
      if (u_iter >= num_u) break;
      if (tid < 2) {
        const int32_t pi = u_iter + tid;
        if (pi < num_u) {
          const int32_t lp = static_cast<int32_t>(sm.s_u_lp[pi]);
          const int32_t vb = __ldg(bt_row + lp);
          sm.s_pb[tid] = dcp_filter_vb(vb, dcp_mask, dcp_shift, dcp_rank,
                                       virtual_dummy_block, phys_dummy_block);
          sm.s_lp[tid] = lp;
          sm.s_qmask[tid] = static_cast<uint32_t>(sm.s_u_qm[pi]);
        } else {
          sm.s_pb[tid] = -1;
          sm.s_lp[tid] = 0;
          sm.s_qmask[tid] = 0u;
        }
      }
      u_iter += 2;
      __syncthreads();
    }

    // 1. Load K[32 x 256] (+ scales), compute Q @ K^T via m16n8k8 pairs
    load_k2();
    __syncthreads();

    float s[4][4];
#pragma unroll
    for (int nb = 0; nb < 4; ++nb) {
      s[nb][0] = 0.0f; s[nb][1] = 0.0f; s[nb][2] = 0.0f; s[nb][3] = 0.0f;
    }
#pragma unroll 1
    for (int dk = 0; dk < 128; dk += 16) {
      const int c8_base = (d_slice0 + dk) >> 3;
      const uint4 qa = ldmatrix_x4<false>(smem_u32_addr(
          &sm.s_q[dcp_swiz8<32>(mw * 16 + (lane & 15), c8_base + (lane >> 4))]));
#pragma unroll
      for (int nb = 0; nb < 4; nb += 2) {
        const uint4 kb = ldmatrix_x4<false>(smem_u32_addr(
            &sm.s_kv[dcp_swiz8<32>(nb * 8 + ((lane >> 4) * 8) + (lane & 7),
                                   c8_base + ((lane >> 3) & 1))]));
        mma_m16n8k8_pair_f16_f32(s[nb][0], s[nb][1], s[nb][2], s[nb][3], qa.x,
                                 qa.y, qa.z, qa.w, kb.x, kb.y);
        mma_m16n8k8_pair_f16_f32(s[nb + 1][0], s[nb + 1][1], s[nb + 1][2],
                                 s[nb + 1][3], qa.x, qa.y, qa.z, qa.w, kb.z,
                                 kb.w);
      }
    }
    __syncthreads();

    // 2. Exchange disjoint row halves via s_part
#pragma unroll
    for (int nb = 0; nb < 4; ++nb) {
      const int c0 = nb * 8 + 2 * t;
      sm.s_part[peer_r * 32 + c0 + 0] = (dw == 0) ? s[nb][2] : s[nb][0];
      sm.s_part[peer_r * 32 + c0 + 1] = (dw == 0) ? s[nb][3] : s[nb][1];
    }
    __syncthreads();

    // 3. Parallel row-split softmax
    float rm = kDcpNegInf;
#pragma unroll
    for (int nb = 0; nb < 4; ++nb) {
      const int c0 = nb * 8 + 2 * t;
      const int c1 = c0 + 1;
      const int p_loc = nb >> 1;
      const int lp_base = sm.s_lp[p_loc] << 4;
      const bool page_present = (sm.s_pb[p_loc] >= 0);
      const bool p_ok = page_present && (!kSparse || ((sm.s_qmask[p_loc] & my_bit) != 0u));
      const bool v0 = p_ok && (lp_base + (c0 & 15) < my_lim);
      const bool v1 = p_ok && (lp_base + (c1 & 15) < my_lim);
      const float x0 =
          ((dw == 0) ? s[nb][0] : s[nb][2]) + sm.s_part[my_r * 32 + c0];
      const float x1 =
          ((dw == 0) ? s[nb][1] : s[nb][3]) + sm.s_part[my_r * 32 + c1];
      if constexpr (kCodec == ONECAT_KV_FP16) {
        s[nb][0] = v0 ? (x0 * log2_scale) : kDcpNegInf;
        s[nb][1] = v1 ? (x1 * log2_scale) : kDcpNegInf;
      } else {
        s[nb][0] = v0 ? (x0 * sm.s_ks[c0]) : kDcpNegInf;
        s[nb][1] = v1 ? (x1 * sm.s_ks[c1]) : kDcpNegInf;
      }
      rm = fmaxf(rm, fmaxf(s[nb][0], s[nb][1]));
    }
    rm = fmaxf(rm, __shfl_xor_sync(0xffffffffu, rm, 1));
    rm = fmaxf(rm, __shfl_xor_sync(0xffffffffu, rm, 2));

    const float nm = fmaxf(m_my, rm);
    const float so =
        (m_my > -1e29f && nm > -1e29f) ? fast_exp2_f32(m_my - nm) : 0.0f;
    l_my *= so;

    float pl = 0.0f;
#pragma unroll
    for (int nb = 0; nb < 4; ++nb) {
      const float e0 =
          (s[nb][0] > -1e29f) ? fast_exp2_f32(s[nb][0] - nm) : 0.0f;
      const float e1 =
          (s[nb][1] > -1e29f) ? fast_exp2_f32(s[nb][1] - nm) : 0.0f;
      pl += e0 + e1;
      half* p_row = reinterpret_cast<half*>(&sm.s_p[dcp_swiz4(my_r, nb)]);
      *reinterpret_cast<half2*>(p_row + 2 * t) = __floats2half2_rn(e0, e1);
    }
    pl += __shfl_xor_sync(0xffffffffu, pl, 1);
    pl += __shfl_xor_sync(0xffffffffu, pl, 2);
    l_my += pl;
    m_my = nm;
    if (t == 0) sm.s_so[my_r] = so;
    __syncthreads();

    // 4. Load V[32 x 256], rescale O, compute P @ V
    load_v2();
    __syncthreads();

    const float so0 = sm.s_so[r0];
    const float so1 = sm.s_so[r1];
#pragma unroll
    for (int db = 0; db < 16; ++db) {
      o[db][0] *= so0; o[db][1] *= so0;
      o[db][2] *= so1; o[db][3] *= so1;
    }

#pragma unroll 1
    for (int kb = 0; kb < 2; ++kb) {
      const uint4 pa = ldmatrix_x4<false>(smem_u32_addr(
          &sm.s_p[dcp_swiz4(mw * 16 + (lane & 15), kb * 2 + (lane >> 4))]));
      const int kv_k = kb * 16;
#pragma unroll
      for (int db = 0; db < 16; db += 2) {
        const int c8_base = (d_slice0 + db * 8) >> 3;
        const uint4 vb = ldmatrix_x4<true>(smem_u32_addr(
            &sm.s_kv[dcp_swiz8<32>(kv_k + (lane & 15),
                                   c8_base + (lane >> 4))]));
        mma_m16n8k8_pair_f16_f32(o[db][0], o[db][1], o[db][2], o[db][3], pa.x,
                                 pa.y, pa.z, pa.w, vb.x, vb.y);
        mma_m16n8k8_pair_f16_f32(o[db + 1][0], o[db + 1][1], o[db + 1][2],
                                 o[db + 1][3], pa.x, pa.y, pa.z, pa.w, vb.z,
                                 vb.w);
      }
    }
    __syncthreads();
  }

  if (t == 0) {
    const bool has_keys = (l_my > 0.0f) && (m_my > -1e29f);
    sm.s_invl[my_r] = has_keys ? (1.0f / l_my) : 0.0f;
    sm.s_lse[my_r] = has_keys ? ((m_my + __log2f(l_my)) * kDcpLn2) : kDcpNegInf;
  }
  __syncthreads();

  const float inv0 = sm.s_invl[r0];
  const float inv1 = sm.s_invl[r1];

  auto resolve_row = [&](int r, bool& ok, half*& out_row, float*& lse_ptr) {
    ok = false;
    out_row = nullptr;
    lse_ptr = nullptr;
    if (r >= used_rows) return;
    const int t_loc = r / group_q;
    if (t_loc >= valid_toks) return;
    const int gh = r - t_loc * group_q;
    const int sub = gh / hq_per_kv;
    const int qh = kvh * hq_per_kv + (gh - sub * hq_per_kv);
    const int tok = tok_base + t_loc;
    const size_t head_off = static_cast<size_t>(tok) * local_q_heads + qh;
    half* out_sub = (peer_stride_bytes > 0)
                        ? reinterpret_cast<half*>(
                              reinterpret_cast<uint8_t*>(out_local) +
                              static_cast<int64_t>(sub) * peer_stride_bytes)
                        : (static_cast<half*>(out_local) +
                           static_cast<size_t>(sub) * q_sub_stride * 256u);
    float* lse_sub = (peer_stride_bytes > 0)
                         ? reinterpret_cast<float*>(
                               reinterpret_cast<uint8_t*>(lse_local) +
                               static_cast<int64_t>(sub) * peer_stride_bytes)
                         : (lse_local + static_cast<size_t>(sub) * q_sub_stride);
    out_row = out_sub + head_off * 256u;
    lse_ptr = lse_sub + head_off;
    ok = true;
  };

  bool ok0 = false, ok1 = false;
  half *out0 = nullptr, *out1 = nullptr;
  float *lse0 = nullptr, *lse1 = nullptr;
  resolve_row(r0, ok0, out0, lse0);
  resolve_row(r1, ok1, out1, lse1);

#pragma unroll
  for (int db = 0; db < 16; ++db) {
    const int d0 = d_slice0 + db * 8 + 2 * t;
    if (ok0) {
      *reinterpret_cast<half2*>(out0 + d0) =
          __floats2half2_rn(o[db][0] * inv0, o[db][1] * inv0);
    }
    if (ok1) {
      *reinterpret_cast<half2*>(out1 + d0) =
          __floats2half2_rn(o[db][2] * inv1, o[db][3] * inv1);
    }
  }
  if (dw == 0 && t == 0) {
    if (ok0) *lse0 = sm.s_lse[r0];
    if (ok1) *lse1 = sm.s_lse[r1];
  }
}

template <OnecatKvCodec kCodec, bool kSparse>
inline OnecatStatus launch_dcp_hmma_typed(const OnecatDcpPagedLseDesc* d,
                                          int dev_id, int32_t num_q_tiles,
                                          int32_t dcp_mask, int32_t dcp_shift,
                                          cudaStream_t cu_stream) {
  static std::atomic<uint32_t> s_attr{0u};
  if (dev_id >= 0 && dev_id < 32) {
    const uint32_t bit = 1u << static_cast<unsigned>(dev_id);
    if ((s_attr.load(std::memory_order_acquire) & bit) == 0u) {
      cudaFuncSetAttribute(dcp_hmma_d256_sm75_kernel<kCodec, kSparse>,
                           cudaFuncAttributeMaxDynamicSharedMemorySize,
                           static_cast<int>(sizeof(SmemDcpD256Sm75)));
      cudaFuncSetAttribute(dcp_hmma_d256_sm75_kernel<kCodec, kSparse>,
                           cudaFuncAttributePreferredSharedMemoryCarveout, 100);
      s_attr.fetch_or(bit, std::memory_order_release);
    }
  }
  const dim3 grid(static_cast<unsigned>(d->num_seqs * num_q_tiles),
                  static_cast<unsigned>(d->num_kv_heads), 1u);
  const float log2_scale = d->softmax_scale * kDcpLog2E;
  dcp_hmma_d256_sm75_kernel<kCodec, kSparse>
      <<<grid, 256, sizeof(SmemDcpD256Sm75), cu_stream>>>(
          static_cast<const half*>(d->q), d->k_cache, d->v_cache, d->k_scales,
          d->v_scales, d->block_table, d->topk_pages, d->seq_lens,
          d->query_start_loc, d->query_positions, d->out_local, d->lse_local,
          d->peer_stride_bytes, d->num_seqs, d->num_tokens,
          d->max_blocks_per_seq, d->topk_num_pages, d->dcp_size, dcp_mask,
          dcp_shift, d->dcp_rank, d->virtual_dummy_block, d->phys_dummy_block,
          d->local_q_heads, d->num_kv_heads, num_q_tiles, log2_scale,
          d->is_causal);
  return check_kernel_launch("dcp_hmma_d256_sm75");
}

inline OnecatStatus try_launch_dcp_hmma_d256_sm75(
    const OnecatDcpPagedLseDesc* d, int dev_id, cudaStream_t cu_stream) {
  if (d->head_dim != 256 || d->block_size != 16 || d->num_kv_heads <= 0 ||
      d->local_q_heads <= 0 || (d->local_q_heads % d->num_kv_heads) != 0 ||
      (d->dcp_size & (d->dcp_size - 1)) != 0) {
    return ONECAT_ERR_UNSUPPORTED;
  }
  if (d->kv_codec != ONECAT_KV_FP16 &&
      d->kv_codec != ONECAT_KV_INT8_PER_TOKEN_HEAD &&
      d->kv_codec != ONECAT_KV_FP8_E4M3) {
    return ONECAT_ERR_UNSUPPORTED;
  }
  if (((reinterpret_cast<uintptr_t>(d->q) & 15u) != 0u) ||
      ((reinterpret_cast<uintptr_t>(d->k_cache) & 7u) != 0u) ||
      ((reinterpret_cast<uintptr_t>(d->v_cache) & 7u) != 0u)) {
    return ONECAT_ERR_UNSUPPORTED;
  }
  const int32_t hq_per_kv = d->local_q_heads / d->num_kv_heads;
  const int32_t group_q = d->dcp_size * hq_per_kv;
  if (group_q < 1 || group_q > 64) return ONECAT_ERR_UNSUPPORTED;
  const int32_t toks_per_tile = 64 / group_q;
  const int32_t eff_max_q = (d->max_q_len > 0) ? d->max_q_len : d->num_tokens;
  if (eff_max_q < 4 && d->num_tokens < 8) {
    return ONECAT_ERR_UNSUPPORTED;
  }
  const bool is_sparse = (d->topk_pages != nullptr && d->topk_num_pages > 0);
  if (is_sparse && (toks_per_tile > 16 ||
                    toks_per_tile * d->topk_num_pages > kMaxDcpUnion)) {
    return ONECAT_ERR_UNSUPPORTED;
  }
  int32_t dcp_shift = 0;
  while ((1 << dcp_shift) < d->dcp_size && dcp_shift < 16) ++dcp_shift;
  const int32_t dcp_mask = d->dcp_size - 1;
  const int32_t num_q_tiles = ceil_div(eff_max_q, toks_per_tile);
  if (is_sparse) {
    if (d->kv_codec == ONECAT_KV_FP16) {
      return launch_dcp_hmma_typed<ONECAT_KV_FP16, true>(
          d, dev_id, num_q_tiles, dcp_mask, dcp_shift, cu_stream);
    }
    if (d->kv_codec == ONECAT_KV_INT8_PER_TOKEN_HEAD) {
      return launch_dcp_hmma_typed<ONECAT_KV_INT8_PER_TOKEN_HEAD, true>(
          d, dev_id, num_q_tiles, dcp_mask, dcp_shift, cu_stream);
    }
    return launch_dcp_hmma_typed<ONECAT_KV_FP8_E4M3, true>(
        d, dev_id, num_q_tiles, dcp_mask, dcp_shift, cu_stream);
  } else {
    if (d->kv_codec == ONECAT_KV_FP16) {
      return launch_dcp_hmma_typed<ONECAT_KV_FP16, false>(
          d, dev_id, num_q_tiles, dcp_mask, dcp_shift, cu_stream);
    }
    if (d->kv_codec == ONECAT_KV_INT8_PER_TOKEN_HEAD) {
      return launch_dcp_hmma_typed<ONECAT_KV_INT8_PER_TOKEN_HEAD, false>(
          d, dev_id, num_q_tiles, dcp_mask, dcp_shift, cu_stream);
    }
    return launch_dcp_hmma_typed<ONECAT_KV_FP8_E4M3, false>(
        d, dev_id, num_q_tiles, dcp_mask, dcp_shift, cu_stream);
  }
}

}  // namespace onecat::sm75::dcp_detail
