// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2026 1CatAI and contributors
#pragma once

#include "../common/sm86_mma.cuh"

namespace onecat::sm86::decode {

// One CTA serves all six queries of a KV head. Each warp owns 64 channels;
// only the QK sum crosses warps. The live length can change on graph replay.
// On an 82-SM 3090 the two KV heads give two CTAs per SM. The common
// FP16 combine kernel supports at most 256 splits.
constexpr int kSplits = 82;
static_assert(kSplits <= 256);
constexpr size_t kBytes = 12 * kSplits * (256 * sizeof(half) + sizeof(float));

__device__ __forceinline__ unsigned transpose(unsigned x) {
  unsigned r;
  asm("movmatrix.sync.aligned.m8n8.trans.b16 %0, %1;" : "=r"(r) : "r"(x));
  return r;
}

// Vector loads permute channels identically in K and Q. Apply the same
// permutation to V and undo it with vector stores in the epilogue.
__device__ __forceinline__ void dot(float4& s, uint4 a, uint4 b, uint4 q) {
  tc::mma(s, make_uint4(a.x, b.x, a.y, b.y), q.x, q.y);
  tc::mma(s, make_uint4(a.z, b.z, a.w, b.w), q.z, q.w);
}

__device__ __forceinline__ void add_value(float4& acc, unsigned a, unsigned b,
                                         unsigned c, unsigned d, unsigned p0,
                                         unsigned p1, float2 scale) {
  acc.x *= scale.x;
  acc.y *= scale.y;
  acc.z *= scale.x;
  acc.w *= scale.y;
  tc::mma(acc, make_uint4(transpose(a), transpose(b), transpose(c), transpose(d)), p0, p1);
}

// Eight lanes share the running maximum of each head. Reduce the
// normalization sum just once, after processing the last page.
__device__ __forceinline__ float prob(float& a, float& b, float& m, float& sum) {
  float next = fmaxf(a, b);
#pragma unroll
  for (int i = 4; i <= 16; i *= 2)
    next = fmaxf(next, __shfl_xor_sync(0xffffffff, next, i));
  next = fmaxf(m, next);
  float scale = exp2f(m - next);
  a = exp2f(a - next);
  b = exp2f(b - next);
  sum = sum * scale + (a + b);
  m = next;
  return scale;
}

__device__ __forceinline__ float normalize(float sum) {
#pragma unroll
  for (int i = 4; i <= 16; i *= 2)
    sum += __shfl_xor_sync(0xffffffff, sum, i);
  return sum;
}

__global__ __launch_bounds__(128, 4) void decode_gqa(OnecatPagedAttnDesc d,
                                                    half* partial, float* lse) {
  __shared__ float4 dots[4][32];
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const int head = blockIdx.x, split = blockIdx.y;
  const int n = d.seq_lens[0];
  // Each 128-bit vector holds eight channels. The second token half
  // of a page starts 8 * 2 * 32 = 512 vectors after the first.
  const int r = lane >> 2, col = warp * 8 + (lane & 3);
  const int row = head * 6 + r;
  if (split * 16 >= n) {
    if (threadIdx.x < 6) lse[(head * 6 + threadIdx.x) * kSplits + split] = -FLT_MAX;
    return;
  }
  uint4 q[2];
  float4 acc[4] = {};
#pragma unroll
  for (int j = 0; j < 2; ++j)
    q[j] = static_cast<const uint4*>(d.q)[(head * 6 + min(5, r)) * 32 + col + j * 4];
  float2 m = make_float2(-FLT_MAX, -FLT_MAX), z = make_float2(0, 0);
  const float scale = d.softmax_scale * 1.4426950408889634f;
  for (int pos = split * 16; pos < n; pos += kSplits * 16) {
    const int64_t page = d.block_table[pos / 16];
    const int64_t off = ((page * 16 + r) * 2 + head) * 32 + col;
    const uint4* k = static_cast<const uint4*>(d.k_cache) + off;
    const uint4* v = static_cast<const uint4*>(d.v_cache) + off;
    uint4 va[2], vb[2];
    float4 s = {};
#pragma unroll
    for (int j = 0; j < 2; ++j) {
      const uint4 ka = pos + r < n ? k[j * 4] : uint4{};
      const uint4 kb = pos + r + 8 < n ? k[512 + j * 4] : uint4{};
      dot(s, ka, kb, q[j]);
      va[j] = pos + r < n ? v[j * 4] : uint4{};
      vb[j] = pos + r + 8 < n ? v[512 + j * 4] : uint4{};
    }
    dots[warp][lane] = s;
    __syncthreads();
    s = dots[0][lane];
#pragma unroll
    for (int w = 1; w < 4; ++w) {
      const float4 f = dots[w][lane];
      s.x += f.x;
      s.y += f.y;
      s.z += f.z;
      s.w += f.w;
    }
    __syncthreads();
    s.x = pos + r < n ? s.x * scale : -FLT_MAX;
    s.y = pos + r < n ? s.y * scale : -FLT_MAX;
    s.z = pos + r + 8 < n ? s.z * scale : -FLT_MAX;
    s.w = pos + r + 8 < n ? s.w * scale : -FLT_MAX;
    const float2 rescale = make_float2(prob(s.x, s.z, m.x, z.x), prob(s.y, s.w, m.y, z.y));
    const unsigned p0 = tc::transpose_pair(s.x, s.y), p1 = tc::transpose_pair(s.z, s.w);
#pragma unroll
    for (int j = 0; j < 2; ++j) {
      const uint4 a = va[j], b = vb[j];
      add_value(acc[j * 2], a.x, a.y, b.x, b.y, p0, p1, rescale);
      add_value(acc[j * 2 + 1], a.z, a.w, b.z, b.w, p0, p1, rescale);
    }
  }
  z.x = normalize(z.x);
  z.y = normalize(z.y);
  if (threadIdx.x < 3) {
    const int dst = (head * 6 + 2 * lane) * kSplits + split;
    lse[dst] = (m.x + log2f(z.x)) * 0.6931471805599453f;
    lse[dst + kSplits] = (m.y + log2f(z.y)) * 0.6931471805599453f;
  }
  const float ix = 1.f / z.x, iy = 1.f / z.y;
#pragma unroll
  for (int j = 0; j < 2; ++j) {
    const float4 a = acc[j * 2], b = acc[j * 2 + 1];
    const uint4 out = make_uint4(tc::transpose_pair(a.x * ix, a.y * iy),
                                 tc::transpose_pair(a.z * ix, a.w * iy),
                                 tc::transpose_pair(b.x * ix, b.y * iy),
                                 tc::transpose_pair(b.z * ix, b.w * iy));
    if (r < 6)
      reinterpret_cast<uint4*>(partial)[(row * kSplits + split) * 32 + col + j * 4] = out;
  }
}

inline bool eligible(const OnecatPagedAttnDesc& d) {
  return d.num_tokens == 1 && d.num_seqs == 1 && d.max_q_len == 1 &&
         d.num_q_heads == 12 && d.num_kv_heads == 2 && d.block_size == 16 &&
         d.is_causal && d.sliding_window <= 0 && d.max_blocks_per_seq <= (1 << 22) &&
         d.workspace && d.workspace_bytes >= kBytes &&
         !((uintptr_t(d.k_cache) | uintptr_t(d.v_cache) | uintptr_t(d.q) |
            uintptr_t(d.workspace)) & 15);
}

inline OnecatStatus launch(const OnecatPagedAttnDesc& d, const half* gate, cudaStream_t stream) {
  half* partial = static_cast<half*>(d.workspace);
  float* lse = reinterpret_cast<float*>(partial + 12 * kSplits * 256);
  decode_gqa<<<dim3(2, kSplits), 128, 0, stream>>>(d, partial, lse);
  auto status = onecat::detail::check_cuda(cudaGetLastError(), "SM86 D256 decode");
  if (status != ONECAT_OK) return status;
  // Every split slot has an LSE, including empty ones. Skip the SM70
  // schedule in combine; only positive-weight partials are read.
  return onecat::paged_attn_detail::launch_splitk_combine_fp16(
      partial, lse, static_cast<half*>(d.output), gate, 1, 12, 256, kSplits,
      nullptr, nullptr, 1, 2, 0, true, 0, 8, stream);
}

}  // namespace onecat::sm86::decode
