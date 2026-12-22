// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2026 1CatAI and contributors
#pragma once
#include "../common/sm86_mma.cuh"

// Gated DeltaNet (Yang et al., arXiv:2412.06464). Reuse the chunked WY
// preparation. Each warp keeps all 128 x 8 elements of its recurrent state
// in FP32 registers, including the update across chunk boundaries.
namespace onecat::sm86::wy {
using namespace onecat::sm86::tc;

template <int Width>
__device__ __forceinline__ void stage(Word dst, const half* src, int valid) {
#pragma unroll
  for (int j = 0; j < Width / 16; ++j) {
    const int i = j * 128 + threadIdx.x;
    const int row = i / (Width / 8);
    copy16(dst + (i ^ (row & 7)) * 16, src + (row < valid ? 8 * i : 0),
           row < valid ? 16 : 0);
  }
}

template <int Width, bool Transpose = false>
__device__ __forceinline__ uint4 tile(Word src, int row, int col) {
  const int lane = threadIdx.x % 32;
  const int r = row * 16 + (lane & 7) + (Transpose ? (lane >> 4) * 8 : (lane & 8));
  const int c = col * 2 + (Transpose ? ((lane >> 3) & 1) : (lane >> 4));
  return load4<Transpose>(src + (r * (Width / 8) + (c ^ (r & 7))) * 16);
}

__device__ __forceinline__ float fast_exp(float x) {
  float y;
  asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x * 1.4426950408889634f));
  return y;
}

__device__ __forceinline__ float clip(float x) {
  return fminf(65504.f, fmaxf(-65504.f, x));
}

__device__ __forceinline__ uint2 as_b(float4 x, float lo, float hi) {
  return make_uint2(transpose_pair(clip(x.x * lo), clip(x.y * lo)),
                    transpose_pair(clip(x.z * hi), clip(x.w * hi)));
}

template <bool StateVK>
__global__ __launch_bounds__(128, 4) void recurrent(
    const half* __restrict__ q, const half* __restrict__ k, const half* __restrict__ v,
    const half* __restrict__ a, const half* __restrict__ p, const float* __restrict__ g,
    float* __restrict__ state, float* __restrict__ out, const int* slots,
    const int* starts, int tokens, int hk, int hv) {
  __shared__ __align__(16) uint4 storage[3072];
  const Word ks = addr(storage), qs = ks + 16384, as = qs + 16384, ps = as + 8192;
  const int head = blockIdx.x / 4, key = head / (hv / hk);
  const int seq = blockIdx.y, beg = starts[seq], end = starts[seq + 1];
  const int row = (threadIdx.x & 31) / 4;
  const int col = (blockIdx.x % 4) * 32 + threadIdx.x / 32 * 8 + (threadIdx.x & 3) * 2;
  const int slot = slots[seq];
  if (beg >= end) return;
  const size_t base = size_t(head) * tokens;
  if (slot < 0) {
    for (int i = beg + row; i < end; i += 8)
      *reinterpret_cast<float2*>(out + (base + i) * 128 + col) = make_float2(0.f, 0.f);
    return;
  }
  float* h = state + (size_t(slot) * hv + head) * 16384;
  auto index = [&](int r, int c) { return StateVK ? c * 128 + r : r * 128 + c; };
  float4 s[8];
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    const int r = i * 16 + row;
    s[i] = make_float4(h[index(r, col)], h[index(r, col+1)],
                       h[index(r+8, col)], h[index(r+8, col+1)]);
  }
  for (int left = beg; left < end; left += 64) {
    const int valid = min(64, end - left);
    const size_t kt = size_t(key) * tokens + left, vt = base + left;
    stage<128>(ks, k + kt * 128, valid);
    stage<64>(as, a + vt * 64, valid);
    asm volatile("cp.async.commit_group;" ::: "memory");
    stage<128>(qs, q + kt * 128, valid);
    stage<64>(ps, p + vt * 64, valid);
    asm volatile("cp.async.commit_group;" ::: "memory");

    // Match the original eight-column scale and saturation boundaries.
    float peak = 0.f;
#pragma unroll
    for (int i = 0; i < 8; ++i)
      peak = fmaxf(peak, fmaxf(fmaxf(fabsf(s[i].x), fabsf(s[i].y)),
                               fmaxf(fabsf(s[i].z), fabsf(s[i].w))));
#pragma unroll
    for (int step = 16; step; step >>= 1)
      peak = fmaxf(peak, __shfl_xor_sync(0xffffffffu, peak, step));
    const float scale = peak > 1e-30f ? peak / 64.f : 0.f;
    const float inv = peak > 1e-30f ? 64.f / peak : 0.f;
    const float last = g[vt + valid - 1], decay = fast_exp(last);
    uint2 hs[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) hs[i] = as_b(s[i], inv, inv);
    asm volatile("cp.async.wait_group 0;" ::: "memory");
    __syncthreads();
    uint2 u[4]{}, vn[4]{}, vd[4]{};
#pragma unroll 1
    for (int i = 0; i < 4; ++i) {
      float4 dot{};
#pragma unroll
      for (int j = 0; j < 8; ++j) mma(dot, tile<128>(ks, i, j), hs[j].x, hs[j].y);
      auto residual = [&](int r, float x, float y) {
        const int safe = min(r, valid - 1);
        const float ge = scale * fast_exp(g[vt + safe]);
        const float2 val = __half22float2(*reinterpret_cast<const half2*>(v + (vt + safe) * 128 + col));
        return transpose_pair(r < valid ? clip(val.x - ge*x) : 0.f,
                              r < valid ? clip(val.y - ge*y) : 0.f);
      };
      const int r = i * 16 + row;
      // Shift four register pairs to avoid a dynamically indexed local array.
#pragma unroll
      for (int l = 0; l < 3; ++l) u[l] = u[l+1];
      u[3] = make_uint2(residual(r, dot.x, dot.y), residual(r + 8, dot.z, dot.w));
    }
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      float4 delta{};
#pragma unroll
      for (int j = 0; j < 4; ++j) mma(delta, tile<64>(as, i, j), u[j].x, u[j].y);
      auto rev = [&](int r) { return r < valid ? fast_exp(last - g[vt + r]) : 0.f; };
      vd[i] = as_b(delta, 1.f, 1.f);
      vn[i] = as_b(delta, rev(i * 16 + row), rev(i * 16 + row + 8));
    }
#pragma unroll 1
    for (int i = 0; i < 4; ++i) {
      float4 y{};
#pragma unroll
      for (int j = 0; j < 8; ++j) mma(y, tile<128>(qs, i, j), hs[j].x, hs[j].y);
      const int r = i * 16 + row;
      const float lo = scale * fast_exp(g[vt + min(r, valid - 1)]);
      const float hi = scale * fast_exp(g[vt + min(r + 8, valid - 1)]);
      y.x *= lo; y.y *= lo; y.z *= hi; y.w *= hi;
#pragma unroll
      for (int j = 0; j < 4; ++j) mma(y, tile<64>(ps, i, j), vd[j].x, vd[j].y);
      if (r < valid) *reinterpret_cast<float2*>(out + (vt + r) * 128 + col) = make_float2(y.x,y.y);
      if (r + 8 < valid) *reinterpret_cast<float2*>(out + (vt + r+8) * 128 + col) = make_float2(y.z,y.w);
    }
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      s[i].x *= decay; s[i].y *= decay; s[i].z *= decay; s[i].w *= decay;
#pragma unroll
      for (int j = 0; j < 4; ++j) mma(s[i], tile<128, true>(ks, j, i), vn[j].x, vn[j].y);
    }
    __syncthreads();
  }
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    const int r = i * 16 + row;
    h[index(r,col)] = s[i].x; h[index(r,col+1)] = s[i].y;
    h[index(r+8,col)] = s[i].z; h[index(r+8,col+1)] = s[i].w;
  }
}
}  // namespace onecat::sm86::wy
