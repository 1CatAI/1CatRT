// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// 1CatRT V2 — Native Turing SM75 QSA Sparse Prefill Union (D=256, Page-16) &
// Prefill QSA Indexer Scorer (m16n8k8 + ldmatrix.x4 + ex2.approx.ftz):
//   - Groups 8/16 query tokens x 8/4 GQA heads = 64 Q rows per CTA
//   - Single shared s_kv buffer + aliased s_part -> 52.6 KiB SMEM (<= 64 KiB!)
//   - QSA Indexer TC scorer: 32.5 KiB SMEM (<= 48 KiB, 2 CTAs/SM!)
// STRICT HYGIENE: Zero Torch / Python / getenv. lmem == 0B, smem <= 64 KiB.

#include "onecat/ops_attention.h"

#include "kernels/attention/paged_attn_core.cuh"
#include "kernels/attention/qsa_union_plan.cuh"
#include "kernels/common/sm75_mma.cuh"
#include "runtime/internal.hpp"

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <math.h>

namespace onecat::sm75::qsa_detail {

namespace {

using onecat::sm75::ceil_div;
using onecat::sm75::check_kernel_launch;
using onecat::sm75::fast_exp2_f32;
using onecat::sm75::kSm75MaxSharedBytes;
using onecat::sm75::ld_global_cs_u4;
using onecat::sm75::ldmatrix_x4;
using onecat::sm75::mma_m16n8k8_pair_f16_f32;
using onecat::sm75::smem_u32_addr;

static constexpr float kNegInf = -1e38f;
static constexpr float kLog2E = 1.4426950408889634074f;

template <int kVecs>
static __device__ __forceinline__ int swiz8(int row, int c8) {
  return row * kVecs + (c8 ^ (row & 7));
}

static __device__ __forceinline__ int swiz4(int row, int c8) {
  return row * 4 + (c8 ^ (row & 3));
}

static __device__ __forceinline__ half apply_qsa_gate(float val, half g_raw) {
  const float g = __half2float(g_raw);
  const float v_h = __half2float(__float2half_rn(val));
  return __float2half_rn(v_h / (1.0f + __expf(-g)));
}

static __device__ __forceinline__ uint4 qsa_unpack_int8x8_div64(uint2 r) {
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

static __device__ __forceinline__ uint4 qsa_unpack_fp8x8_div256(uint2 r) {
  return make_uint4(e4m3x2_to_half2_div256(r.x, 0x4140u),
                    e4m3x2_to_half2_div256(r.x, 0x4342u),
                    e4m3x2_to_half2_div256(r.y, 0x4140u),
                    e4m3x2_to_half2_div256(r.y, 0x4342u));
}

static __device__ __forceinline__ uint4 qsa_scale_u4_h2(uint4 v, half2 sc) {
  const half2 h0 = __hmul2(*reinterpret_cast<const half2*>(&v.x), sc);
  const half2 h1 = __hmul2(*reinterpret_cast<const half2*>(&v.y), sc);
  const half2 h2 = __hmul2(*reinterpret_cast<const half2*>(&v.z), sc);
  const half2 h3 = __hmul2(*reinterpret_cast<const half2*>(&v.w), sc);
  return make_uint4(*reinterpret_cast<const uint32_t*>(&h0),
                    *reinterpret_cast<const uint32_t*>(&h1),
                    *reinterpret_cast<const uint32_t*>(&h2),
                    *reinterpret_cast<const uint32_t*>(&h3));
}

struct __align__(16) SmemQsaUnionD256Sm75 {
  uint4 s_q[64 * 32];      // 32,768 B (64 Q rows x 256 halfs, swiz8<32>)
  union {
    uint4 s_kv[32 * 32];   // 16,384 B (32 K/V rows x 256 halfs, swiz8<32>)
    float s_part[64 * 32]; //  8,192 B (disjoint row-half exchange)
  };
  uint4 s_p[64 * 4];       //  4,096 B (64 x 32 FP16 P, swiz4)
  float s_so[64];          //    256 B
  float s_invl[64];        //    256 B
  float s_ks[32];          //    128 B
  float s_vs[32];          //    128 B
  int32_t s_qlim[16];      //     64 B
  int32_t s_pb[2];         //      8 B
  int32_t s_lp[2];         //      8 B
  uint16_t s_qmask[2];     //      4 B
};  // 54,112 B (~52.8 KiB <= 64 KiB SM75 limit!)
static_assert(sizeof(SmemQsaUnionD256Sm75) <= kSm75MaxSharedBytes,
              "SmemQsaUnionD256Sm75 must fit <= 64 KiB on SM75");

template <int kGroupTok, OnecatKvCodec kCodec>
__global__ __launch_bounds__(256, 1) void qsa_page16_union_d256_sm75_kernel(
    const half* __restrict__ q, const void* __restrict__ k_cache,
    const void* __restrict__ v_cache, const float* __restrict__ k_scales,
    const float* __restrict__ v_scales, const half* __restrict__ q_gate,
    half* __restrict__ output, const int32_t* __restrict__ token_to_seq,
    const int32_t* __restrict__ seq_lens,
    const int32_t* __restrict__ query_positions,
    const int32_t* __restrict__ group_phys,
    const int32_t* __restrict__ group_lp,
    const uint16_t* __restrict__ group_qmask,
    const int32_t* __restrict__ group_num_pages, int32_t num_seqs,
    int32_t num_tokens, int32_t num_q_heads, int32_t num_kv_heads,
    int32_t max_union_pages, float log2_scale) {
  constexpr int kThreads = 256;
  constexpr int kHeadsPerCta = 64 / kGroupTok;
  constexpr int kHeadShift = (kHeadsPerCta == 8) ? 3 : 2;
  constexpr int kHeadMask = kHeadsPerCta - 1;
  extern __shared__ __align__(16) unsigned char smem_raw[];
  auto& sm = *reinterpret_cast<SmemQsaUnionD256Sm75*>(smem_raw);

  const int32_t group_idx = static_cast<int32_t>(blockIdx.x);
  const int32_t group_linear = static_cast<int32_t>(blockIdx.y);
  const int32_t gqa_ratio = num_q_heads / num_kv_heads;
  const int32_t groups_per_kv = gqa_ratio >> kHeadShift;
  const int32_t kvh = group_linear / groups_per_kv;
  const int32_t sub_group = group_linear - kvh * groups_per_kv;
  const int32_t q_head_base = kvh * gqa_ratio + sub_group * kHeadsPerCta;
  const int32_t q_tok_base = group_idx * kGroupTok;

  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t warp = tid >> 5;
  const int32_t lane = tid & 31;
  const int32_t mw = warp >> 1;
  const int32_t dw = warp & 1;
  const int32_t d_slice0 = dw * 128;
  const int32_t g = lane >> 2;
  const int32_t t = lane & 3;

  const int32_t num_pages = __ldg(group_num_pages + group_idx);
  const int32_t* g_phys =
      group_phys + static_cast<int64_t>(group_idx) * max_union_pages;
  const int32_t* g_lp =
      group_lp + static_cast<int64_t>(group_idx) * max_union_pages;
  const uint16_t* g_qmask =
      group_qmask + static_cast<int64_t>(group_idx) * max_union_pages;

  if (tid < kGroupTok) {
    const int32_t tok = q_tok_base + tid;
    int32_t lim = 0;
    if (tok < num_tokens) {
      const int32_t seq = __ldg(token_to_seq + tok);
      const int32_t slen =
          (seq >= 0 && seq < num_seqs) ? __ldg(seq_lens + seq) : 0;
      const int32_t qpos = (query_positions != nullptr)
                               ? __ldg(query_positions + tok)
                               : (slen - 1);
      lim = (qpos + 1 < slen) ? (qpos + 1) : slen;
      if (lim < 0) lim = 0;
    }
    sm.s_qlim[tid] = lim;
  }

  // Load Q[64 x 256] into XOR-swizzled SMEM
  const uint4 z4 = make_uint4(0u, 0u, 0u, 0u);
#pragma unroll 1
  for (int v = tid; v < 64 * 32; v += kThreads) {
    const int qr = v >> 5;
    const int c8 = v & 31;
    const int tok = q_tok_base + (qr >> kHeadShift);
    const int h_loc = qr & kHeadMask;
    const uint4 qv =
        (tok < num_tokens)
            ? __ldg(reinterpret_cast<const uint4*>(
                  q + (static_cast<size_t>(tok) * num_q_heads +
                       (q_head_base + h_loc)) *
                          256u +
                  c8 * 8))
            : z4;
    sm.s_q[swiz8<32>(qr, c8)] = qv;
  }
  __syncthreads();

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
                   ? qsa_unpack_int8x8_div64(raw)
                   : qsa_unpack_fp8x8_div256(raw);
        }
      }
      sm.s_kv[swiz8<32>(row, c8)] = kv;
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
                                ? qsa_unpack_int8x8_div64(raw)
                                : qsa_unpack_fp8x8_div256(raw);
          vv = qsa_scale_u4_h2(unp, __float2half2_rn(sm.s_vs[row]));
        }
      }
      sm.s_kv[swiz8<32>(row, c8)] = vv;
    }
  };

  float o[16][4];
#pragma unroll
  for (int db = 0; db < 16; ++db) {
    o[db][0] = 0.0f; o[db][1] = 0.0f; o[db][2] = 0.0f; o[db][3] = 0.0f;
  }
  float m_my = kNegInf;
  float l_my = 0.0f;

  const int r0 = mw * 16 + g;
  const int r1 = r0 + 8;
  const int my_r = (dw == 0) ? r0 : r1;
  const int peer_r = (dw == 0) ? r1 : r0;
  const int my_ql = my_r >> kHeadShift;
  const uint16_t my_bit = static_cast<uint16_t>(1u << my_ql);
  const int my_lim = sm.s_qlim[my_ql];

  for (int32_t p0 = 0; p0 < num_pages; p0 += 2) {
    if (tid < 2) {
      const int32_t pi = p0 + tid;
      if (pi < num_pages) {
        sm.s_pb[tid] = __ldg(g_phys + pi);
        sm.s_lp[tid] = __ldg(g_lp + pi);
        sm.s_qmask[tid] = __ldg(g_qmask + pi);
      } else {
        sm.s_pb[tid] = -1;
        sm.s_lp[tid] = 0;
        sm.s_qmask[tid] = 0u;
      }
    }
    __syncthreads();

    // 1. Load K[32 x 256] into s_kv, compute Q @ K^T via m16n8k8 pairs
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
          &sm.s_q[swiz8<32>(mw * 16 + (lane & 15), c8_base + (lane >> 4))]));
#pragma unroll
      for (int nb = 0; nb < 4; nb += 2) {
        const uint4 kb = ldmatrix_x4<false>(smem_u32_addr(
            &sm.s_kv[swiz8<32>(nb * 8 + ((lane >> 4) * 8) + (lane & 7),
                               c8_base + ((lane >> 3) & 1))]));
        mma_m16n8k8_pair_f16_f32(s[nb][0], s[nb][1], s[nb][2], s[nb][3], qa.x,
                                 qa.y, qa.z, qa.w, kb.x, kb.y);
        mma_m16n8k8_pair_f16_f32(s[nb + 1][0], s[nb + 1][1], s[nb + 1][2],
                                 s[nb + 1][3], qa.x, qa.y, qa.z, qa.w, kb.z,
                                 kb.w);
      }
    }
    __syncthreads();  // Done reading s_kv; alias s_part inside s_kv

    // 2. Exchange disjoint row halves via s_part
#pragma unroll
    for (int nb = 0; nb < 4; ++nb) {
      const int c0 = nb * 8 + 2 * t;
      sm.s_part[peer_r * 32 + c0 + 0] = (dw == 0) ? s[nb][2] : s[nb][0];
      sm.s_part[peer_r * 32 + c0 + 1] = (dw == 0) ? s[nb][3] : s[nb][1];
    }
    __syncthreads();

    // 3. Parallel row-split softmax
    float rm = kNegInf;
#pragma unroll
    for (int nb = 0; nb < 4; ++nb) {
      const int c0 = nb * 8 + 2 * t;
      const int c1 = c0 + 1;
      const int p_loc = nb >> 1;
      const int lp_base = sm.s_lp[p_loc] << 4;
      const uint16_t qm = sm.s_qmask[p_loc];
      const bool p_ok = (qm & my_bit) != 0u;
      const bool v0 = p_ok && (lp_base + (c0 & 15) < my_lim);
      const bool v1 = p_ok && (lp_base + (c1 & 15) < my_lim);
      const float x0 =
          ((dw == 0) ? s[nb][0] : s[nb][2]) + sm.s_part[my_r * 32 + c0];
      const float x1 =
          ((dw == 0) ? s[nb][1] : s[nb][3]) + sm.s_part[my_r * 32 + c1];
      if constexpr (kCodec == ONECAT_KV_FP16) {
        s[nb][0] = v0 ? (x0 * log2_scale) : kNegInf;
        s[nb][1] = v1 ? (x1 * log2_scale) : kNegInf;
      } else {
        s[nb][0] = v0 ? (x0 * sm.s_ks[c0]) : kNegInf;
        s[nb][1] = v1 ? (x1 * sm.s_ks[c1]) : kNegInf;
      }
      rm = fmaxf(rm, fmaxf(s[nb][0], s[nb][1]));
    }
    rm = fmaxf(rm, __shfl_xor_sync(0xffffffffu, rm, 1));
    rm = fmaxf(rm, __shfl_xor_sync(0xffffffffu, rm, 2));

    const float nm = fmaxf(m_my, rm);
    const float so =
        (m_my > -1e30f && nm > -1e30f) ? fast_exp2_f32(m_my - nm) : 0.0f;
    l_my *= so;

    float pl = 0.0f;
#pragma unroll
    for (int nb = 0; nb < 4; ++nb) {
      const float e0 =
          (s[nb][0] > -1e30f) ? fast_exp2_f32(s[nb][0] - nm) : 0.0f;
      const float e1 =
          (s[nb][1] > -1e30f) ? fast_exp2_f32(s[nb][1] - nm) : 0.0f;
      pl += e0 + e1;
      half* p_row = reinterpret_cast<half*>(&sm.s_p[swiz4(my_r, nb)]);
      *reinterpret_cast<half2*>(p_row + 2 * t) = __floats2half2_rn(e0, e1);
    }
    pl += __shfl_xor_sync(0xffffffffu, pl, 1);
    pl += __shfl_xor_sync(0xffffffffu, pl, 2);
    l_my += pl;
    m_my = nm;
    if (t == 0) sm.s_so[my_r] = so;
    __syncthreads();  // Done reading s_part; load V into s_kv

    // 4. Load V[32 x 256] into s_kv, rescale O, compute P @ V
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
          &sm.s_p[swiz4(mw * 16 + (lane & 15), kb * 2 + (lane >> 4))]));
      const int kv_k = kb * 16;
#pragma unroll
      for (int db = 0; db < 16; db += 2) {
        const int c8_base = (d_slice0 + db * 8) >> 3;
        const uint4 vb = ldmatrix_x4<true>(smem_u32_addr(
            &sm.s_kv[swiz8<32>(kv_k + (lane & 15), c8_base + (lane >> 4))]));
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
    sm.s_invl[my_r] = (l_my > 0.0f) ? (1.0f / l_my) : 0.0f;
  }
  __syncthreads();
  const float inv0 = sm.s_invl[r0];
  const float inv1 = sm.s_invl[r1];

  const int tok0 = q_tok_base + (r0 >> kHeadShift);
  const int h0 = q_head_base + (r0 & kHeadMask);
  const int tok1 = q_tok_base + (r1 >> kHeadShift);
  const int h1 = q_head_base + (r1 & kHeadMask);
  const bool ok0 = (tok0 < num_tokens);
  const bool ok1 = (tok1 < num_tokens);
  const size_t base0 =
      ok0 ? (static_cast<size_t>(tok0) * num_q_heads + h0) * 256u : 0u;
  const size_t base1 =
      ok1 ? (static_cast<size_t>(tok1) * num_q_heads + h1) * 256u : 0u;

#pragma unroll
  for (int db = 0; db < 16; ++db) {
    const int d0 = d_slice0 + db * 8 + 2 * t;
    if (ok0) {
      const float v0 = o[db][0] * inv0;
      const float v1 = o[db][1] * inv0;
      if (q_gate != nullptr) {
        const half2 gh =
            __ldg(reinterpret_cast<const half2*>(q_gate + base0 + d0));
        *reinterpret_cast<half2*>(output + base0 + d0) =
            __halves2half2(apply_qsa_gate(v0, gh.x), apply_qsa_gate(v1, gh.y));
      } else {
        *reinterpret_cast<half2*>(output + base0 + d0) =
            __floats2half2_rn(v0, v1);
      }
    }
    if (ok1) {
      const float v2 = o[db][2] * inv1;
      const float v3 = o[db][3] * inv1;
      if (q_gate != nullptr) {
        const half2 gh =
            __ldg(reinterpret_cast<const half2*>(q_gate + base1 + d0));
        *reinterpret_cast<half2*>(output + base1 + d0) =
            __halves2half2(apply_qsa_gate(v2, gh.x), apply_qsa_gate(v3, gh.y));
      } else {
        *reinterpret_cast<half2*>(output + base1 + d0) =
            __floats2half2_rn(v2, v3);
      }
    }
  }
}

// ============================================================================
// Native Turing SM75 Prefill QSA Indexer Scorer (BM=64, BN=64, idx_dim=128)
// Single-buffered s_q + s_k = 32.5 KiB SMEM (<= 48 KiB static SMEM, 1 CTA/SM).
// ============================================================================

struct __align__(16) SmemQsaIdxTcSm75 {
  half s_k[64][128];     // 16,384 B
  half s_q[64][128];     // 16,384 B
  int32_t s_row_seq[64]; //    256 B
  int32_t s_row_vis[64]; //    256 B
};
static_assert(sizeof(SmemQsaIdxTcSm75) <= 49152u &&
                  sizeof(SmemQsaIdxTcSm75) <= kSm75MaxSharedBytes,
              "SmemQsaIdxTcSm75 must fit <= 48 KiB on SM75");

__global__ __launch_bounds__(256, 1) void qsa_index_score_prefill_tc_sm75_kernel(
    const half* __restrict__ q_idx, const half* __restrict__ k_idx_cache,
    const int32_t* __restrict__ block_table,
    const int32_t* __restrict__ token_to_seq,
    const int32_t* __restrict__ seq_lens, float* __restrict__ out_scores,
    int32_t num_rows, int32_t idx_heads, int32_t page_size, int32_t max_pages,
    int32_t min_sparse_cblocks, int32_t shard_rank, int32_t shard_count) {
  __shared__ SmemQsaIdxTcSm75 sm;

  const int32_t row0 = static_cast<int32_t>(blockIdx.y) * 64;
  const int32_t l_tile_base = static_cast<int32_t>(blockIdx.x) * 2;
  if (row0 >= num_rows) return;

  const int32_t total_cols = max_pages * page_size;
  const int32_t global_tiles = (total_cols + 31) >> 5;
  const int32_t local_tiles =
      (shard_count > 1) ? ((global_tiles + shard_count - 1) / shard_count)
                        : global_tiles;
  if (l_tile_base >= local_tiles) return;

  const int32_t out_stride = (shard_count > 1) ? (local_tiles * 32) : total_cols;
  const int32_t l_tile0 = l_tile_base;
  const int32_t l_tile1 = l_tile_base + 1;
  const bool has_t1 = (l_tile1 < local_tiles);
  const int32_t g_col0_a =
      ((shard_count > 1) ? (l_tile0 * shard_count + shard_rank) : l_tile0) * 32;
  const int32_t g_col0_b =
      has_t1 ? (((shard_count > 1) ? (l_tile1 * shard_count + shard_rank)
                                   : l_tile1) *
                32)
             : total_cols;
  const int32_t l_col0_a = l_tile0 * 32;
  const int32_t l_col0_b = l_tile1 * 32;

  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t warp = tid >> 5;
  const int32_t mw = warp >> 1;  // 0..3 (16 rows each)
  const int32_t nw = warp & 1;   // 0..1 (32 cols each)
  const int32_t lane = tid & 31;
  const int32_t g = lane >> 2;
  const int32_t t = lane & 3;
  const int32_t row_cnt = min(64, num_rows - row0);

  const bool ps_pow2 = (page_size & (page_size - 1)) == 0;
  const int32_t ps_shift = ps_pow2 ? (__ffs(page_size) - 1) : 0;
  const int32_t ps_mask = page_size - 1;

  if (tid < 64) {
    if (tid < row_cnt) {
      const int32_t seq = __ldg(token_to_seq + row0 + tid);
      const int32_t raw_vis = (seq >= 0) ? __ldg(seq_lens + seq) : 0;
      sm.s_row_seq[tid] = seq;
      sm.s_row_vis[tid] = max(0, min(raw_vis, total_cols));
    } else {
      sm.s_row_seq[tid] = -1;
      sm.s_row_vis[tid] = 0;
    }
  }
  __syncthreads();

  const uint4 z4 = make_uint4(0u, 0u, 0u, 0u);
  uint64_t pending = (row_cnt >= 64)
                         ? ~0ULL
                         : ((1ULL << static_cast<unsigned>(row_cnt)) - 1ULL);
  while (pending != 0ULL) {
    const int first_r = __ffsll(static_cast<long long>(pending)) - 1;
    const int32_t cur_seq = sm.s_row_seq[first_r];
    const int32_t vis = sm.s_row_vis[first_r];
    uint64_t cur_mask = 0ULL;
#pragma unroll 1
    for (int i = 0; i < row_cnt; ++i) {
      if (((pending >> i) & 1ULL) != 0ULL && sm.s_row_seq[i] == cur_seq) {
        cur_mask |= (1ULL << i);
      }
    }
    pending &= ~cur_mask;

    if (min_sparse_cblocks > 0 &&
        (vis <= min_sparse_cblocks || g_col0_a >= vis)) {
      continue;
    }
    if (g_col0_a >= vis || cur_seq < 0) {
      for (int tt = 0; tt < (has_t1 ? 2 : 1); ++tt) {
        const int32_t gc0 = (tt == 0) ? g_col0_a : g_col0_b;
        const int32_t lc0 = (tt == 0) ? l_col0_a : l_col0_b;
        const int32_t col_cnt = min(32, total_cols - gc0);
        if (col_cnt > 0) {
          const int32_t total_elems = row_cnt * col_cnt;
#pragma unroll 1
          for (int idx = tid; idx < total_elems; idx += 256) {
            const int32_t rr = idx / col_cnt;
            if (((cur_mask >> rr) & 1ULL) != 0ULL) {
              const int32_t cc = idx - rr * col_cnt;
              out_scores[static_cast<size_t>(row0 + rr) * out_stride +
                         (lc0 + cc)] = -INFINITY;
            }
          }
        }
      }
      continue;
    }

    const int32_t* bt = block_table + static_cast<size_t>(cur_seq) * max_pages;
#pragma unroll
    for (int it = 0; it < 4; ++it) {
      const int idx = tid + it * 256;
      const int kr = idx >> 4;
      const int c8 = idx & 15;
      const int32_t g_col =
          (kr < 32) ? (g_col0_a + kr) : (g_col0_b + (kr - 32));
      uint4 kv = z4;
      if ((kr < 32 || has_t1) && (g_col < total_cols) && (g_col < vis)) {
        const int32_t page =
            ps_pow2 ? (g_col >> ps_shift) : (g_col / page_size);
        const int32_t poff =
            ps_pow2 ? (g_col & ps_mask) : (g_col - page * page_size);
        const int32_t blk = __ldg(bt + page);
        if (blk >= 0) {
          kv = ld_global_cs_u4(
              k_idx_cache +
              (static_cast<size_t>(blk) * page_size + poff) * 128u +
              static_cast<size_t>(c8) * 8u);
        }
      }
      *reinterpret_cast<uint4*>(&sm.s_k[kr][(c8 ^ (kr & 7)) * 8]) = kv;
    }

    float tot[4][4] = {{0.0f}};
    for (int h = 0; h < idx_heads; ++h) {
#pragma unroll
      for (int it = 0; it < 4; ++it) {
        const int idx = tid + it * 256;
        const int qr = idx >> 4;
        const int c8 = idx & 15;
        const bool valid = ((cur_mask >> qr) & 1ULL) != 0ULL;
        const uint4 qv =
            valid ? __ldg(reinterpret_cast<const uint4*>(
                        q_idx +
                        (static_cast<size_t>(row0 + qr) * idx_heads + h) * 128u +
                        static_cast<size_t>(c8) * 8u))
                  : z4;
        *reinterpret_cast<uint4*>(&sm.s_q[qr][(c8 ^ (qr & 7)) * 8]) = qv;
      }
      __syncthreads();

      if (nw == 0 || has_t1) {
        float dot[4][4] = {{0.0f}};
        const int k_row_base = nw * 32;
#pragma unroll 1
        for (int ki = 0; ki < 8; ++ki) {
          const int k_c8 = ki * 2;
          const int a_r = mw * 16 + (lane & 15);
          const int a_c8 = k_c8 + (lane >> 4);
          const uint4 qa = ldmatrix_x4<false>(
              smem_u32_addr(&sm.s_q[a_r][(a_c8 ^ (a_r & 7)) * 8]));
#pragma unroll
          for (int nb = 0; nb < 4; nb += 2) {
            const int b_r = k_row_base + nb * 8 + ((lane >> 4) * 8) + (lane & 7);
            const int b_c8 = k_c8 + ((lane >> 3) & 1);
            const uint4 kb = ldmatrix_x4<false>(
                smem_u32_addr(&sm.s_k[b_r][(b_c8 ^ (b_r & 7)) * 8]));
            mma_m16n8k8_pair_f16_f32(dot[nb][0], dot[nb][1], dot[nb][2],
                                     dot[nb][3], qa.x, qa.y, qa.z, qa.w, kb.x,
                                     kb.y);
            mma_m16n8k8_pair_f16_f32(dot[nb + 1][0], dot[nb + 1][1],
                                     dot[nb + 1][2], dot[nb + 1][3], qa.x, qa.y,
                                     qa.z, qa.w, kb.z, kb.w);
          }
        }
#pragma unroll
        for (int nb = 0; nb < 4; ++nb) {
          tot[nb][0] += fmaxf(dot[nb][0], 0.0f);
          tot[nb][1] += fmaxf(dot[nb][1], 0.0f);
          tot[nb][2] += fmaxf(dot[nb][2], 0.0f);
          tot[nb][3] += fmaxf(dot[nb][3], 0.0f);
        }
      }
      __syncthreads();
    }

    if (nw == 0 || has_t1) {
      const int32_t my_gc0 = (nw == 0) ? g_col0_a : g_col0_b;
      const int32_t my_lc0 = (nw == 0) ? l_col0_a : l_col0_b;
      auto store_row = [&](int r_local, int sub_off) {
        if (((cur_mask >> r_local) & 1ULL) == 0ULL) return;
        const int32_t r_global = row0 + r_local;
        float* out_row =
            out_scores + static_cast<size_t>(r_global) * out_stride;
#pragma unroll
        for (int nb = 0; nb < 4; ++nb) {
#pragma unroll
          for (int e = 0; e < 2; ++e) {
            const int c_off = nb * 8 + 2 * t + e;
            const int32_t g_col = my_gc0 + c_off;
            if (g_col < total_cols) {
              out_row[my_lc0 + c_off] =
                  (g_col < vis) ? tot[nb][sub_off + e] : -INFINITY;
            }
          }
        }
      };
      store_row(mw * 16 + g, 0);
      store_row(mw * 16 + g + 8, 2);
    }
    __syncthreads();
  }
}

}  // namespace

OnecatStatus launch_qsa_sparse_prefill_union_d256_sm75(
    const OnecatQsaSparseAttnDesc* d, const void* q_gate, int target_dev,
    cudaStream_t stream) {
  if (!d || d->num_seqs <= 0 || d->num_tokens <= 0) return ONECAT_OK;
  if (d->head_dim != 256 || d->block_size != 16 ||
      (d->kv_codec != ONECAT_KV_FP16 &&
       d->kv_codec != ONECAT_KV_INT8_PER_TOKEN_HEAD &&
       d->kv_codec != ONECAT_KV_FP8_E4M3) ||
      d->num_kv_heads <= 0 ||
      (d->num_q_heads % (d->num_kv_heads * 4)) != 0 ||
      d->topk_num_pages <= 0 || d->topk_num_pages > 192) {
    return ONECAT_ERR_UNSUPPORTED;
  }
  const uintptr_t kv_align = (d->kv_codec == ONECAT_KV_FP16) ? 15u : 7u;
  if (((reinterpret_cast<uintptr_t>(d->q) & 15u) != 0u) ||
      ((reinterpret_cast<uintptr_t>(d->k_cache) & kv_align) != 0u) ||
      ((reinterpret_cast<uintptr_t>(d->v_cache) & kv_align) != 0u)) {
    return ONECAT_ERR_UNSUPPORTED;
  }

  const int32_t gqa_ratio = d->num_q_heads / d->num_kv_heads;
  const bool use_g8 = ((gqa_ratio & 7) == 0);
  const int32_t group_tok = use_g8 ? 8 : 16;
  const int32_t groups_per_kv = use_g8 ? (gqa_ratio >> 3) : (gqa_ratio >> 2);
  const int32_t num_groups = ceil_div(d->num_tokens, group_tok);
  const int32_t max_union_pages = group_tok * d->topk_num_pages;

  const size_t phys_bytes =
      ((static_cast<size_t>(num_groups) * max_union_pages * sizeof(int32_t) +
        255u) &
       ~size_t(255u));
  const size_t lp_bytes = phys_bytes;
  const size_t mask_bytes =
      ((static_cast<size_t>(num_groups) * max_union_pages * sizeof(uint16_t) +
        255u) &
       ~size_t(255u));
  const size_t cnt_bytes =
      ((static_cast<size_t>(num_groups) * sizeof(int32_t) + 255u) &
       ~size_t(255u));
  const size_t need_bytes = phys_bytes + lp_bytes + mask_bytes + cnt_bytes;
  if (d->workspace == nullptr || d->workspace_bytes < need_bytes) {
    return ONECAT_ERR_UNSUPPORTED;
  }

  auto* base = static_cast<uint8_t*>(d->workspace);
  int32_t* group_phys = reinterpret_cast<int32_t*>(base);
  int32_t* group_lp = reinterpret_cast<int32_t*>(base + phys_bytes);
  uint16_t* group_qmask =
      reinterpret_cast<uint16_t*>(base + phys_bytes + lp_bytes);
  int32_t* group_num_pages =
      reinterpret_cast<int32_t*>(base + phys_bytes + lp_bytes + mask_bytes);

  const auto launch_plan = use_g8 ? onecat::qsa_plan::launch_union_plan<8>
                                  : onecat::qsa_plan::launch_union_plan<16>;
  OnecatStatus st = onecat::detail::check_cuda(
      launch_plan(*d, num_groups, group_phys, group_lp, group_qmask,
                  group_num_pages, stream),
      "qsa_page16_union_plan_sm75");
  if (st != ONECAT_OK) return st;

  const dim3 fwd_grid(static_cast<unsigned>(num_groups),
                      static_cast<unsigned>(d->num_kv_heads * groups_per_kv));
  const float log2_scale = d->softmax_scale * kLog2E;
  auto launch_typed = [&]<int kG, OnecatKvCodec kC>() {
    static std::atomic<uint32_t> s_attr{0u};
    if (target_dev >= 0 && target_dev < 32) {
      const uint32_t bit = 1u << static_cast<unsigned>(target_dev);
      if ((s_attr.load(std::memory_order_acquire) & bit) == 0u) {
        cudaFuncSetAttribute(qsa_page16_union_d256_sm75_kernel<kG, kC>,
                             cudaFuncAttributeMaxDynamicSharedMemorySize,
                             static_cast<int>(sizeof(SmemQsaUnionD256Sm75)));
        cudaFuncSetAttribute(qsa_page16_union_d256_sm75_kernel<kG, kC>,
                             cudaFuncAttributePreferredSharedMemoryCarveout, 100);
        s_attr.fetch_or(bit, std::memory_order_release);
      }
    }
    qsa_page16_union_d256_sm75_kernel<kG, kC>
        <<<fwd_grid, 256, sizeof(SmemQsaUnionD256Sm75), stream>>>(
            static_cast<const half*>(d->q), d->k_cache, d->v_cache,
            static_cast<const float*>(d->k_scales),
            static_cast<const float*>(d->v_scales),
            static_cast<const half*>(q_gate), static_cast<half*>(d->output),
            d->token_to_seq, d->seq_lens, d->query_positions, group_phys,
            group_lp, group_qmask, group_num_pages, d->num_seqs, d->num_tokens,
            d->num_q_heads, d->num_kv_heads, max_union_pages, log2_scale);
  };
  if (use_g8) {
    if (d->kv_codec == ONECAT_KV_FP16) {
      launch_typed.template operator()<8, ONECAT_KV_FP16>();
    } else if (d->kv_codec == ONECAT_KV_INT8_PER_TOKEN_HEAD) {
      launch_typed.template operator()<8, ONECAT_KV_INT8_PER_TOKEN_HEAD>();
    } else {
      launch_typed.template operator()<8, ONECAT_KV_FP8_E4M3>();
    }
  } else {
    if (d->kv_codec == ONECAT_KV_FP16) {
      launch_typed.template operator()<16, ONECAT_KV_FP16>();
    } else if (d->kv_codec == ONECAT_KV_INT8_PER_TOKEN_HEAD) {
      launch_typed.template operator()<16, ONECAT_KV_INT8_PER_TOKEN_HEAD>();
    } else {
      launch_typed.template operator()<16, ONECAT_KV_FP8_E4M3>();
    }
  }
  return check_kernel_launch("qsa_page16_union_d256_sm75");
}

OnecatStatus try_launch_qsa_index_score_prefill_tc_sm75(
    const OnecatQsaScorerDesc* desc, int32_t min_sparse_cblocks,
    int32_t shard_rank, int32_t shard_count, cudaStream_t stream,
    bool* launched) {
  *launched = false;
  if (desc->num_rows < 16 || desc->idx_dim != 128 || desc->idx_heads <= 0 ||
      ((reinterpret_cast<uintptr_t>(desc->q_idx) & 15u) != 0u) ||
      ((reinterpret_cast<uintptr_t>(desc->k_idx_cache) & 15u) != 0u)) {
    return ONECAT_OK;
  }
  const int32_t total_cols = desc->max_pages * desc->page_size;
  const int32_t global_tiles = ceil_div(total_cols, 32);
  const int32_t local_tiles =
      (shard_count > 1) ? ceil_div(global_tiles, shard_count) : global_tiles;
  if (local_tiles <= 0) {
    *launched = true;
    return ONECAT_OK;
  }
  *launched = true;
  const dim3 grid(static_cast<unsigned>(ceil_div(local_tiles, 2)),
                  static_cast<unsigned>(ceil_div(desc->num_rows, 64)));
  qsa_index_score_prefill_tc_sm75_kernel<<<grid, 256, 0, stream>>>(
      static_cast<const half*>(desc->q_idx),
      static_cast<const half*>(desc->k_idx_cache), desc->block_table,
      desc->token_to_seq, desc->seq_lens, desc->out_scores, desc->num_rows,
      desc->idx_heads, desc->page_size, desc->max_pages, min_sparse_cblocks,
      shard_rank, shard_count);
  return check_kernel_launch("qsa_index_score_prefill_tc_sm75");
}

}  // namespace onecat::sm75::qsa_detail
