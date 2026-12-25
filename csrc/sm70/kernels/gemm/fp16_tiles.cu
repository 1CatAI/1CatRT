// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// Dense FP16 products of some dozen to a thousand rows (SM70), see
// fp16_tiles.h.
//
// cuBLASLt cuts a product into tiles of 128 x 128 or 64 x 64, whatever its
// size. The prompt of a follow-up turn has a few hundred rows, and then the
// last wave of those tiles is mostly empty, or all of them fill a few SMs. Here
// the tile follows the product, so that one block an SM or a few waves of them
// do it, and a narrow product is cut along its columns too, with a second
// launch that adds up the parts.

// Volta only: a block of Turing has less shared memory than these take.
#if !defined(ONECAT_TARGET_SM75)

#include "fp16_tiles.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <mutex>

#include "../common/sm70_common.cuh"
#include "runtime/internal.hpp"

namespace onecat::sm70::fp16_tiles {

namespace {

using half = __half;

constexpr int kSms = 80;
constexpr int kStep = 64;  // Columns that go to shared memory at once
constexpr int kHalf = 32;  // Columns between two of them, and the unit of a cut
constexpr int kMostRows = 1024;  // Longer products fill cuBLASLt's tiles
constexpr int kMostCuts = 40;    // of the columns

struct Args {
  const half* a;    // [m, k]
  const half* w;    // [n, k]
  void* c;          // [m, n]
  float* sums;      // [cuts, m, n] with more than one cut
  int m, n, k;      // n: a multiple of 8
  int tiles, cuts;  // of the rows, of the columns
  float alpha;
  bool fp32;  // `c`
};

// Eight neighbouring outputs of a row.
__device__ __forceinline__ void store8(const Args& d, int row, int out,
                                       float4 lo, float4 hi) {
  const size_t at = static_cast<size_t>(row) * d.n + out;
  lo = make_float4(lo.x * d.alpha, lo.y * d.alpha, lo.z * d.alpha,
                   lo.w * d.alpha);
  hi = make_float4(hi.x * d.alpha, hi.y * d.alpha, hi.z * d.alpha,
                   hi.w * d.alpha);
  if (d.fp32) {
    auto* to = reinterpret_cast<float4*>(static_cast<float*>(d.c) + at);
    to[0] = lo;
    to[1] = hi;
    return;
  }
  const half2 h[4] = {
      __floats2half2_rn(lo.x, lo.y), __floats2half2_rn(lo.z, lo.w),
      __floats2half2_rn(hi.x, hi.y), __floats2half2_rn(hi.z, hi.w)};
  *reinterpret_cast<uint4*>(static_cast<half*>(d.c) + at) =
      *reinterpret_cast<const uint4*>(h);
}

// Blocks: x cuts the outputs, y the rows and z the columns of both matrices. A
// block keeps two steps of its rows in shared memory. While it multiplies one,
// the next arrives; the one after that is on its way in registers.
//
// A warp multiplies kP groups of eight rows of the weights by kQ groups of
// eight rows of `a`, its quads eight columns each. kWarpsW by kWarpsA warps
// make up a block. For whole warps a load has to cover a multiple of eight
// rows.
template <int kP, int kQ, int kWarpsW, int kWarpsA>
__global__ __launch_bounds__(kWarpsW* kWarpsA * 32,
                             1) void fp16_tiles_kernel(const Args d) {
  constexpr int kThreads = kWarpsW * kWarpsA * 32;
  constexpr int kOuts = 8 * kP * kWarpsW;
  constexpr int kTile = 8 * kQ * kWarpsA;
  constexpr int kRows = kTile + kOuts;  // Of `a`, and of the weights below them
  constexpr int kStepWords = kRows * (kStep / 8);
  // A thread reads 16 bytes a load, eight threads a row of a step.
  constexpr int kRowsPerLoad = kThreads / 8;
  constexpr int kLoads = (kRows + kRowsPerLoad - 1) / kRowsPerLoad;
  static_assert(kRowsPerLoad % 8 == 0, "loads of whole groups of rows");
  extern __shared__ __align__(16) uint8_t smem[];
  // [step & 1][eight columns][row]. An SM serves the lanes of a warp eight at a
  // time, so the rows of eight columns are turned to let any eight lanes hit
  // all banks, in the loads of the products (four rows of two quads) as in the
  // stores (a row of eight times eight columns).
  uint4* const s_steps = reinterpret_cast<uint4*>(smem);
  const auto turn = [](int c8) {
    return ((c8 & 1) << 2) | (c8 & 2) | (c8 >> 2);
  };

  const int tid = static_cast<int>(threadIdx.x);
  const int lane = tid & 31;
  const int warp = tid >> 5;
  const int quad = (lane >> 2) & 3;
  const int row8 = (lane & 3) + ((lane >> 4) & 1) * 4;
  const int warp_w = warp % kWarpsW;
  const int warp_a = warp / kWarpsW;

  const int out0 = static_cast<int>(blockIdx.x) * kOuts;
  const int row0 = static_cast<int>(blockIdx.y) * d.m / d.tiles;
  const int rows = (static_cast<int>(blockIdx.y) + 1) * d.m / d.tiles - row0;
  const int all_halves = d.k / kHalf;
  const int from = static_cast<int>(blockIdx.z) * all_halves / d.cuts;
  const int halves =
      (static_cast<int>(blockIdx.z) + 1) * all_halves / d.cuts - from;
  const int steps = (halves + 1) / 2;

  // Where this thread's loads begin. Worked out once: between two halves of a
  // step the tensor cores have nothing else to do than to wait for this. Rows
  // past the last one repeat it.
  const int load_row = tid >> 3;
  const int load_c8 = tid & 7;
  const uint4* source[kLoads];
#pragma unroll
  for (int i = 0; i < kLoads; ++i) {
    const int r = i * kRowsPerLoad + load_row;
    const half* line =
        r < kTile
            ? d.a + static_cast<int64_t>(row0 + min(r, rows - 1)) * d.k
            : d.w + static_cast<int64_t>(min(out0 + r - kTile, d.n - 1)) * d.k;
    source[i] = reinterpret_cast<const uint4*>(line + from * kHalf) + load_c8;
  }
  const bool last_load = (kLoads - 1) * kRowsPerLoad + load_row < kRows;
  const int slot =
      load_c8 * kRows + (load_row & ~7) + ((load_row ^ turn(load_c8)) & 7);

  uint4 coming[kLoads] = {};
  const auto fetch = [&](int step) {
    if (step * 8 + load_c8 >= halves * (kHalf / 8)) return;
#pragma unroll
    for (int i = 0; i < kLoads; ++i) {
      if (i + 1 == kLoads && !last_load) continue;
      const uint4* p = source[i] + step * 8;
      coming[i] = (i + 1) * kRowsPerLoad <= kTile ? __ldg(p) : __ldcs(p);
    }
  };
  const auto keep = [&](int step) {
    uint4* const to = s_steps + (step & 1) * kStepWords + slot;
#pragma unroll
    for (int i = 0; i < kLoads; ++i) {
      if (i + 1 < kLoads || last_load) to[i * kRowsPerLoad] = coming[i];
    }
  };
  fetch(0);
  keep(0);
  if (steps > 1) fetch(1);

  MmaAcc8 acc[kP][kQ];
#pragma unroll
  for (int i = 0; i < kP * kQ; ++i) acc[i / kQ][i % kQ].zero();
  const auto multiply = [&](int step, int half_of_step) {
    const int c8 = half_of_step * 4 + quad;
    const uint4* const at =
        s_steps + (step & 1) * kStepWords + c8 * kRows + (row8 ^ turn(c8));
    uint4 w[kP];
#pragma unroll
    for (int p = 0; p < kP; ++p) w[p] = at[kTile + (warp_w * kP + p) * 8];
#pragma unroll
    for (int q = 0; q < kQ; ++q) {
      const uint4 x = at[(warp_a * kQ + q) * 8];
#pragma unroll
      for (int p = 0; p < kP; ++p) acc[p][q].mma(w[p].x, w[p].y, x.x, x.y);
#pragma unroll
      for (int p = 0; p < kP; ++p) acc[p][q].mma(w[p].z, w[p].w, x.z, x.w);
    }
  };
  __syncthreads();
#pragma unroll 1
  for (int step = 0; step < steps; ++step) {
    multiply(step, 0);
    if (step + 1 < steps) {
      keep(step + 1);
      if (step + 2 < steps) fetch(step + 2);
    }
    if (step * 2 + 1 < halves) multiply(step, 1);
    __syncthreads();
  }

  // The quads hold sums over columns of their own. Each hands the half of its
  // eight values that it does not keep to its partner, twice: six exchanges
  // instead of sixteen, and then all lanes store. An SM exchanges between lanes
  // at the rate of half a warp per clock.
  float* const s_sums = reinterpret_cast<float*>(smem);  // [row][output]
  const auto spot = [](int row, int out) {
    const int turned = out + 8 * ((row >> 1) & 3);
    return row * kOuts + (turned >= kOuts ? turned - kOuts : turned);
  };
  const auto exchange = [](float first, float second, int keeps, int partner) {
    return (keeps ? second : first) +
           __shfl_xor_sync(0xFFFFFFFFu, keeps ? first : second, partner);
  };
  const int q0 = quad & 1, q1 = quad >> 1;
  const int out8 = (lane & 1) + 2 * q1 + ((lane >> 4) & 1) * 4;
  const int row_in_8 = 2 * ((lane >> 1) & 1) + 4 * q0;
#pragma unroll
  for (int p = 0; p < kP; ++p) {
#pragma unroll
    for (int q = 0; q < kQ; ++q) {
      const MmaAcc8& v = acc[p][q];
      const float v0 = exchange(v.v0, v.v4, q0, 4);
      const float v1 = exchange(v.v1, v.v5, q0, 4);
      const float v2 = exchange(v.v2, v.v6, q0, 4);
      const float v3 = exchange(v.v3, v.v7, q0, 4);
      const int row = (warp_a * kQ + q) * 8 + row_in_8;
      const int out = (warp_w * kP + p) * 8 + out8;
      s_sums[spot(row, out)] = exchange(v0, v2, q1, 8);
      s_sums[spot(row + 1, out)] = exchange(v1, v3, q1, 8);
    }
  }
  __syncthreads();
  // A thread keeps to its eight outputs and goes down the rows.
  constexpr int kVecs = kOuts / 8, kRowsAtOnce = kThreads / kVecs;
  const int out = tid % kVecs * 8;
  if (tid >= kVecs * kRowsAtOnce || out0 + out >= d.n) return;
  const auto sums4 = [&](int row, int o) {
    return *reinterpret_cast<const float4*>(s_sums + spot(row, o));
  };
  auto* const part = d.cuts > 1
                         ? d.sums + static_cast<int64_t>(blockIdx.z) * d.m * d.n
                         : nullptr;
  for (int row = tid / kVecs; row < rows; row += kRowsAtOnce) {
    const float4 lo = sums4(row, out), hi = sums4(row, out + 4);
    if (part == nullptr) {
      store8(d, row0 + row, out0 + out, lo, hi);
    } else {
      auto* const to = reinterpret_cast<float4*>(
          part + static_cast<int64_t>(row0 + row) * d.n + out0 + out);
      to[0] = lo;
      to[1] = hi;
    }
  }
}

// Adds up the cuts. A block takes the values of kSumThreads times eight outputs
// that follow each other, so that every SM has some.
constexpr int kSumThreads = 32;
__global__ __launch_bounds__(kSumThreads) void fp16_tiles_sum_kernel(
    const Args d) {
  const int eights = d.n / 8;  // of a row
  const int i = static_cast<int>(blockIdx.x) * kSumThreads +
                static_cast<int>(threadIdx.x);
  if (i >= d.m * eights) return;
  const int row = i / eights;
  const int64_t count = static_cast<int64_t>(d.m) * d.n;
  float4 lo = make_float4(0.f, 0.f, 0.f, 0.f), hi = lo;
  for (int c = 0; c < d.cuts; ++c) {
    const auto* v = reinterpret_cast<const float4*>(d.sums + c * count) + 2 * i;
    const float4 x = __ldg(v), y = __ldg(v + 1);
    lo = make_float4(lo.x + x.x, lo.y + x.y, lo.z + x.z, lo.w + x.w);
    hi = make_float4(hi.x + y.x, hi.y + y.y, hi.z + y.z, hi.w + y.w);
  }
  store8(d, row, (i - row * eights) * 8, lo, hi);
}

int ceil_div(int a, int b) { return (a + b - 1) / b; }

template <int kP, int kQ, int kWarpsW, int kWarpsA>
void launch_tiles(const Args& d, cudaStream_t stream) {
  constexpr int kOuts = 8 * kP * kWarpsW, kTile = 8 * kQ * kWarpsA;
  constexpr size_t kSteps = 2u * (kTile + kOuts) * kStep * sizeof(half);
  constexpr size_t kSums = sizeof(float) * kTile * kOuts;
  constexpr size_t kBytes = kSteps > kSums ? kSteps : kSums;
  static_assert(kBytes <= 96 * 1024, "shared memory of an SM");
  const auto kernel = fp16_tiles_kernel<kP, kQ, kWarpsW, kWarpsA>;
  // Once for every device of the process.
  static std::once_flag configured[64];
  int device = 0;
  cudaGetDevice(&device);
  std::call_once(configured[device & 63], [&] {
    cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize,
                         static_cast<int>(kBytes));
  });
  const dim3 grid(ceil_div(d.n, kOuts), d.tiles, d.cuts);
  kernel<<<grid, kWarpsW * kWarpsA * 32, kBytes, stream>>>(d);
}

struct Shape {
  int tile, outs;  // Rows of `a` and of the weights in a block
  void (*launch)(const Args&, cudaStream_t);
};
template <int kP, int kQ, int kWarpsW, int kWarpsA>
constexpr Shape kShape{8 * kQ * kWarpsA, 8 * kP* kWarpsW,
                       launch_tiles<kP, kQ, kWarpsW, kWarpsA>};
constexpr Shape kShapes[] = {
    kShape<2, 2, 4, 2>, kShape<4, 2, 2, 4>, kShape<4, 3, 2, 4>,
    kShape<4, 4, 2, 4>, kShape<4, 5, 2, 4>, kShape<5, 3, 2, 4>,
    kShape<5, 4, 2, 4>, kShape<6, 3, 2, 4>, kShape<4, 2, 4, 3>,
};

struct Plan {
  const Shape* shape = nullptr;
  int tiles = 0, cuts = 0;
  float us = -1.0f;
};

// The shape with the shortest estimate. The clocks of a block and the time that
// the memory needs for the weights are fitted to 6,900 timings of 690 products
// with 256 to 16,384 outputs, 128 to 10,240 columns and 16 to 1,024 rows on a
// V100-SXM2 at 1530 MHz. It is off by 9%, and what it prefers is 1% slower than
// the fastest shape.
Plan plan(int m, int n, int k, size_t sums_bytes) {
  Plan best;
  for (const Shape& s : kShapes) {
    const int tiles = ceil_div(m, s.tile), outs = ceil_div(n, s.outs);
    const size_t bytes = sizeof(float) * m * n;
    const int room =
        static_cast<int>(std::min<size_t>(sums_bytes / bytes, kMostCuts));
    const int cuts =
        std::max(1, std::min({kSms / (tiles * outs), k / kHalf, room}));
    const int blocks = tiles * outs * cuts;
    const int waves = ceil_div(blocks, kSms);
    const int halves = ceil_div(k / kHalf, cuts);
    const float area = static_cast<float>(s.tile * s.outs) / 64.0f;
    const float block = halves * (2.56f * area + 3.03f * (s.tile + s.outs)) +
                        418.0f + 41.3f * area;
    // A wave takes 86% of its time with hardly any blocks.
    const float last = static_cast<float>(blocks - (waves - 1) * kSms) / kSms;
    const float in_waves = waves == 1 ? 1.0f : waves - 0.14f + 0.14f * last;
    // Tiles of the same outputs share the weights in the L2 cache if they run
    // at the same time. Neither limit hides behind the other one entirely.
    const int reads = outs * cuts >= kSms ? tiles : waves;
    const float work = in_waves * block / 1530.0f;
    const float memory = 2e-3f * n * k * reads / 928.0f;
    float us = std::pow(std::pow(work, 2.65f) + std::pow(memory, 2.65f),
                        1.0f / 2.65f) +
               2.1f;
    if (cuts > 1) us += 2.8f + 0.49e-6f * cuts * bytes;
    if (best.shape == nullptr || us < best.us) best = {&s, tiles, cuts, us};
  }
  return best;
}

bool possible(const Product& p) {
  const auto aligned = [](const void* q) {
    return q != nullptr && reinterpret_cast<uintptr_t>(q) % 16 == 0;
  };
  return p.m > 0 && p.m <= kMostRows && p.n > 0 && p.n % 8 == 0 &&
         p.k >= kStep && p.k % kHalf == 0 && aligned(p.a) && aligned(p.w) &&
         aligned(p.c);
}

size_t room_of(const Product& p) {
  return p.sums != nullptr ? p.sums_bytes : 0;
}

// Tiles of 128 x 128, 160 at a time, two an SM. Up to 64 of them have an SM for
// themselves and take little more than half as long; a further wave that is not
// full takes half its time at once. Fitted to 690 timings, off by 11%.
float library_estimate(int m, int n, int k) {
  const int blocks = ceil_div(n, 128) * ceil_div(m, 128);
  const int full = blocks / 160;
  const float rest = static_cast<float>(blocks % 160);
  float part = 0.0f;
  if (rest > 0.0f) {
    part = full > 0        ? std::min(1.0f, 0.550f + 0.0049f * rest)
           : rest <= 64.0f ? 0.239f + 0.0061f * rest
                           : 0.712f + 0.0030f * (rest - 64.0f);
  }
  return (static_cast<float>(full) + part) *
             (0.0596f * static_cast<float>(k) + 4.77f) +
         5.5f;
}

}  // namespace

// Both are estimates, so it has to be 5% less.
bool faster_than_library(const Product& p) {
  return possible(p) && plan(p.m, p.n, p.k, room_of(p)).us <
                            0.95f * library_estimate(p.m, p.n, p.k);
}

OnecatStatus launch(const Product& p, cudaStream_t stream, const char* name) {
  if (!possible(p)) {
    onecat::detail::set_last_error("%s: not a product for fp16_tiles", name);
    return ONECAT_ERR_UNSUPPORTED;
  }
  const Plan best = plan(p.m, p.n, p.k, room_of(p));
  Args d{};
  d.a = p.a;
  d.w = p.w;
  d.c = p.c;
  d.sums = static_cast<float*>(p.sums);
  d.m = p.m;
  d.n = p.n;
  d.k = p.k;
  d.tiles = best.tiles;
  d.cuts = best.cuts;
  d.alpha = p.alpha;
  d.fp32 = p.fp32;
  best.shape->launch(d, stream);
  if (d.cuts > 1) {
    const int blocks = ceil_div(d.m * (d.n / 8), kSumThreads);
    fp16_tiles_sum_kernel<<<static_cast<unsigned>(blocks), kSumThreads, 0,
                            stream>>>(d);
  }
  return onecat::detail::check_cuda(cudaGetLastError(), name);
}

}  // namespace onecat::sm70::fp16_tiles

#endif  // !ONECAT_TARGET_SM75
