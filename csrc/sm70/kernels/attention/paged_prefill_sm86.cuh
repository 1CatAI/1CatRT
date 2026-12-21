// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2026 1CatAI and contributors
#pragma once

#include "onecat/ops_attention.h"
#include "runtime/internal.hpp"
#include "../common/sm86_mma.cuh"
#include <atomic>
#include <cfloat>

// Exact causal attention, following the split-Q schedule of FlashAttention-2
// (Dao, arXiv:2307.08691). Each warp owns eight queries and all 256 output
// dimensions. Compute K Q^T and V^T P in that order to bound register usage.
namespace onecat::sm86::paged {
using namespace onecat::sm86::tc;
constexpr int kWidth = 256;
constexpr int kRows = 64;
constexpr int kKeys = 32;
constexpr int kVectors = kWidth / 8;
constexpr int kTile = kKeys * kVectors;
constexpr int kSmem = (4 * kTile + kRows * kVectors) * sizeof(uint4);

template <bool Max>
__device__ __forceinline__ float reduce8(float x) {
#pragma unroll
  for (int mask = 4; mask <= 16; mask *= 2) {
    const float y = __shfl_xor_sync(0xffffffffu, x, mask);
    x = Max ? fmaxf(x, y) : x + y;
  }
  return x;
}

__device__ __forceinline__ void fetch(const OnecatPagedAttnDesc& d, int kvh, int start,
                                       int length, Word base) {
  const int lane = threadIdx.x & 31;
  const int warp = threadIdx.x / 32;
  const auto* k = static_cast<const uint4*>(d.k_cache);
  const auto* v = static_cast<const uint4*>(d.v_cache);
#pragma unroll
  for (int j = 0; j < kKeys; j += 8) {
    const int row = warp + j;
    const int pos = start + row;
    const int page = pos < length && pos / 16 < d.max_blocks_per_seq
        ? d.block_table[pos / 16] : -1;
    const int bytes = page >= 0 ? 16 : 0;
    const size_t physical = size_t(max(0, page)) * 16 + (pos & 15);
    const size_t src = ((physical * d.num_kv_heads + kvh) * kVectors) + lane;
    const Word dst = base + (row * kVectors + (lane ^ warp)) * 16;
    copy16(dst, k + (bytes ? src : 0), bytes);
    copy16(dst + kTile * 16, v + (bytes ? src : 0), bytes);
  }
  asm volatile("cp.async.commit_group;" ::: "memory");
}

__global__ __launch_bounds__(256, 2) void causal_d256(OnecatPagedAttnDesc d) {
  extern __shared__ __align__(16) uint4 tiles[];
  const int lane = threadIdx.x & 31;
  const int warp = threadIdx.x / 32;
  const int token = (gridDim.x - 1 - blockIdx.x) * kRows;
  const int head = blockIdx.y;
  const int kvh = head / (d.num_q_heads / d.num_kv_heads);
  const int length = d.seq_lens[0];
  if (length < d.num_tokens || length > d.max_blocks_per_seq * 16) return;
  const int prefix = length - d.num_tokens;
  const int limit = min(token + kRows + prefix, length);
  const int ocol = token + 8 * warp + 2 * (lane % 4);
  const int kvrow = lane / 4;
  const Word storage = addr(tiles);
  fetch(d, kvh, 0, length, storage);
  const auto* q = static_cast<const uint4*>(d.q);
  const Word qbase = storage + 4 * kTile * 16;
#pragma unroll
  for (int i = 0; i < kRows; i += 8) {
    const int row = token + warp + i;
    const size_t src = (size_t(row) * d.num_q_heads + head) * kVectors + lane;
    copy16(qbase + ((warp + i) * kVectors + (lane ^ warp)) * 16,
           q + (row < d.num_tokens ? src : 0), row < d.num_tokens ? 16 : 0);
  }
  asm volatile("cp.async.commit_group;" ::: "memory");
  float4 out[16] = {};
  float max0 = -FLT_MAX, max1 = -FLT_MAX;
  float sum0 = 0.f, sum1 = 0.f;
  const float scale = d.softmax_scale * 1.4426950408889634f;
  for (int start = 0; start < limit; start += kKeys) {
    const Word sm = storage + ((start / kKeys) & 1) * 2 * kTile * 16;
    if (start + kKeys < limit) {
      fetch(d, kvh, start + kKeys, length,
            storage + (1 - ((start / kKeys) & 1)) * 2 * kTile * 16);
    } else {
      asm volatile("cp.async.commit_group;" ::: "memory");
    }
    asm volatile("cp.async.wait_group 1;" ::: "memory");
    __syncthreads();
    float4 s[2] = {};
#pragma unroll 4
    for (int t = 0; t < 16; ++t) {
      const Word qp = qbase + ((warp * 8 + lane % 8) * kVectors +
                               ((2*t + lane/8%2) ^ (lane%8))) * 16;
      uint2 qf;
      asm volatile("ldmatrix.sync.aligned.x2.m8n8.shared.b16 {%0,%1}, [%2];"
                   : "=r"(qf.x), "=r"(qf.y) : "r"(qp));
      const Word ptr = sm + ((lane % 16) * kVectors + ((2*t + lane/16) ^ (lane%8))) * 16;
#pragma unroll
      for (int j = 0; j < 2; ++j)
        mma(s[j], load4<false>(ptr + j * 16 * kVectors * 16), qf.x, qf.y);
    }
    float m0 = max0, m1 = max1;
#pragma unroll
    for (int j = 0; j < 2; ++j) {
      const int key = start + 16*j + kvrow;
      s[j].x = key <= prefix + ocol ? s[j].x * scale : -FLT_MAX;
      s[j].y = key <= prefix + ocol + 1 ? s[j].y * scale : -FLT_MAX;
      s[j].z = key + 8 <= prefix + ocol ? s[j].z * scale : -FLT_MAX;
      s[j].w = key + 8 <= prefix + ocol + 1 ? s[j].w * scale : -FLT_MAX;
      m0 = fmaxf(m0, fmaxf(s[j].x, s[j].z));
      m1 = fmaxf(m1, fmaxf(s[j].y, s[j].w));
    }
    m0 = reduce8<true>(m0);
    m1 = reduce8<true>(m1);
    const float a0 = exp2f(max0 - m0);
    const float a1 = exp2f(max1 - m1);
    sum0 *= a0;
    sum1 *= a1;
    max0 = m0;
    max1 = m1;
    uint2 p[2];
#pragma unroll
    for (int j = 0; j < 2; ++j) {
      const float x = exp2f(s[j].x - m0), z = exp2f(s[j].z - m0);
      const float y = exp2f(s[j].y - m1), w = exp2f(s[j].w - m1);
      sum0 += x + z;
      sum1 += y + w;
      p[j] = make_uint2(transpose_pair(x, y), transpose_pair(z, w));
    }
#pragma unroll
    for (int t = 0; t < 16; ++t) {
      out[t].x *= a0; out[t].z *= a0;
      out[t].y *= a1; out[t].w *= a1;
      const int row = (lane & 7) + (lane / 16) * 8;
      const int col = (t * 2 + (lane / 8 % 2)) ^ (lane & 7);
      const Word ptr = sm + (kTile + row * kVectors + col) * 16;
#pragma unroll
      for (int j = 0; j < 2; ++j)
        mma(out[t], load4<true>(ptr + j * 16 * kVectors * 16), p[j].x, p[j].y);
    }
    __syncthreads();
  }
  const float inv0 = 1.f / reduce8<false>(sum0);
  const float inv1 = 1.f / reduce8<false>(sum1);
  auto* dst = static_cast<half*>(d.output);
#pragma unroll
  for (int t = 0; t < 16; ++t) {
    const size_t i = (size_t(ocol) * d.num_q_heads + head) * 256 + t * 16 + kvrow;
    if (ocol < d.num_tokens) {
      dst[i] = __float2half_rn(out[t].x * inv0);
      dst[i + 8] = __float2half_rn(out[t].z * inv0);
    }
    if (ocol + 1 < d.num_tokens) {
      dst[i + d.num_q_heads * 256] = __float2half_rn(out[t].y * inv1);
      dst[i + d.num_q_heads * 256 + 8] = __float2half_rn(out[t].w * inv1);
    }
  }
}

inline cudaError_t prepare(int device) {
  static std::atomic<uint32_t> ready{0};
  const uint32_t bit = unsigned(device) < 32 ? (1u << device) : 0;
  if (ready.load(std::memory_order_acquire) & bit) return cudaSuccess;
  auto err = cudaFuncSetAttribute(causal_d256, cudaFuncAttributeMaxDynamicSharedMemorySize, kSmem);
  if (err == cudaSuccess) ready.fetch_or(bit, std::memory_order_release);
  return err;
}
}  // namespace onecat::sm86::paged
