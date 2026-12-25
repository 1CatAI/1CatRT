// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// onecat_gemm_fp16 with 17 to 1,024 rows against exact sums in FP64, for the
// products that fp16_tiles.cu takes over and for those it leaves to cuBLASLt:
// narrow ones that it cuts along their columns and wide ones, FP16 and FP32
// outputs, all numbers of rows that change the tiles, on the session's stream
// and on another one, which has no room for partial sums. With an argument it
// prints times instead.

#include "onecat/ops.h"
#include "onecat/runtime.h"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <thread>
#include <vector>

namespace {

using half = __half;
constexpr uint8_t kUntouched = 0x5a;
constexpr size_t kBehind = 4096;
constexpr int kMost = 1024;
int failed = 0, passed = 0;

#define OK(x)                                                 \
  do {                                                        \
    if (cudaError_t e = (x); e != cudaSuccess) {              \
      std::fprintf(stderr, "%s:%d: %s\n", __FILE__, __LINE__, \
                   cudaGetErrorString(e));                    \
      std::exit(2);                                           \
    }                                                         \
  } while (0)
#define ST(x)                                                 \
  do {                                                        \
    if ((x) != ONECAT_OK) {                                   \
      std::fprintf(stderr, "%s:%d: %s\n", __FILE__, __LINE__, \
                   onecat_last_error());                      \
      std::exit(2);                                           \
    }                                                         \
  } while (0)

void expect(bool ok, const char* what, int m, int n, int k) {
  ++(ok ? passed : failed);
  if (!ok) std::fprintf(stderr, "[FAIL] %s (%d, %d, %d)\n", what, m, n, k);
}

// Sums in FP32 of up to 10,240 products of this size are off by up to 2.1e-5.
constexpr double kSumsOff = 5e-5;

// How far `got` is from the exact value beyond what rounding to FP16 allows.
double off(half got, double exact) {
  const double size = std::max(std::fabs(exact), std::ldexp(1.0, -14));
  const double ulp = std::ldexp(1.0, std::ilogb(size) - 10);
  return std::fabs(static_cast<double>(__half2float(got)) - exact) - 0.51 * ulp;
}

// Rows and a matrix, and their exact product. A row of it does not depend on
// how many others there are.
struct Problem {
  int n, k;
  half *a = nullptr, *w = nullptr;
  std::vector<double> exact;  // [kMost, n]

  Problem(int outputs, int columns, std::mt19937& rng)
      : n(outputs), k(columns) {
    std::normal_distribution<float> nd(0.0f, 1.0f);
    const auto numbers = [&](size_t count, float scale) {
      std::vector<half> h(count);
      for (half& v : h) v = __float2half_rn(nd(rng) * scale);
      return h;
    };
    const auto upload = [](const std::vector<half>& h) {
      half* p = nullptr;
      OK(cudaMalloc(&p, h.size() * 2));
      OK(cudaMemcpy(p, h.data(), h.size() * 2, cudaMemcpyHostToDevice));
      return p;
    };
    const std::vector<half> ha = numbers(size_t(kMost) * k, 1.0f);
    const std::vector<half> hw =
        numbers(size_t(n) * k, 2.0f / std::sqrt(static_cast<float>(k)));
    a = upload(ha);
    w = upload(hw);
    std::vector<float> fa(ha.size()), fw(hw.size());
    for (size_t i = 0; i < ha.size(); ++i) fa[i] = __half2float(ha[i]);
    for (size_t i = 0; i < hw.size(); ++i) fw[i] = __half2float(hw[i]);
    exact.resize(size_t(kMost) * n);
    std::vector<std::thread> workers;
    for (int t = 0; t < 12; ++t) {
      workers.emplace_back([&, t] {
        for (int r = t; r < kMost; r += 12) {
          for (int j = 0; j < n; ++j) {
            const float *x = &fa[size_t(r) * k], *y = &fw[size_t(j) * k];
            double sum[4] = {};
            for (int i = 0; i < k; ++i) sum[i & 3] += double(x[i]) * y[i];
            exact[size_t(r) * n + j] = sum[0] + sum[1] + sum[2] + sum[3];
          }
        }
      });
    }
    for (std::thread& t : workers) t.join();
  }
  ~Problem() {
    OK(cudaFree(a));
    OK(cudaFree(w));
  }
};

OnecatGemmFp16Desc describe(const Problem& p, void* c, int m, float alpha,
                            bool fp32) {
  OnecatGemmFp16Desc g{};
  g.a = p.a;
  g.b = p.w;
  g.c = c;
  g.m = m;
  g.n = p.n;
  g.k = p.k;
  g.alpha = alpha;
  g.out_fp32 = fp32;
  g.accumulate_fp32 = true;
  return g;
}

template <typename Run>
float microseconds(cudaStream_t s, const Run& run) {
  cudaEvent_t from, to;
  OK(cudaEventCreate(&from));
  OK(cudaEventCreate(&to));
  std::vector<float> all;
  for (int i = 0; i < 12; ++i) {
    OK(cudaEventRecord(from, s));
    for (int j = 0; j < 4; ++j) run();
    OK(cudaEventRecord(to, s));
    OK(cudaStreamSynchronize(s));
    float ms = 0;
    OK(cudaEventElapsedTime(&ms, from, to));
    if (i > 1) all.push_back(ms * 250);
  }
  OK(cudaEventDestroy(from));
  OK(cudaEventDestroy(to));
  std::sort(all.begin(), all.end());
  return all[all.size() / 2];
}

}  // namespace

int main(int argc, char**) {
  OnecatSession sess;
  ST(onecat_session_create(0, &sess));
  const OnecatStream own = onecat_session_compute_stream(sess);
  const cudaStream_t cs = *reinterpret_cast<cudaStream_t*>(own);
  const OnecatStream second = onecat_session_comm_stream(sess);
  std::mt19937 rng(11);
  const int cases[][2] = {
      {256, 8192},  {320, 10240}, {1024, 2560}, {2048, 1024}, {3088, 2048},
      {4120, 2560}, {1536, 1536}, {712, 1056},  {8192, 512},  {136, 224}};
  for (const auto& c : cases) {
    const Problem p(c[0], c[1], rng);
    const size_t bytes = size_t(kMost) * p.n * 4 + kBehind;
    uint8_t* out = nullptr;
    OK(cudaMalloc(&out, bytes));
    if (argc > 1) {
      for (const int m : {32, 64, 96, 139, 160, 200, 256, 300, 384, 450, 512,
                          556, 640, 800, 1024}) {
        const OnecatGemmFp16Desc g = describe(p, out, m, 1.0f, false);
        const float us =
            microseconds(cs, [&] { ST(onecat_gemm_fp16(sess, &g, own)); });
        std::printf("%d outputs, %d columns, %4d rows: %6.1f us\n", p.n, p.k, m,
                    us);
      }
      OK(cudaFree(out));
      continue;
    }
    for (const int m :
         {17,  31,  32,  33,  48,  49,  64,  65,  80,  95,   96,
          97,  112, 128, 129, 139, 144, 145, 160, 161, 192,  193,
          224, 255, 256, 257, 288, 289, 300, 320, 321, 384,  385,
          448, 480, 481, 512, 556, 640, 641, 768, 900, 1023, 1024}) {
      for (int way = 0; way < 3; ++way) {
        const bool fp32 = way == 1;
        const float alpha = way == 1 ? 0.5f : 1.0f;
        const OnecatStream stream = way == 2 ? second : own;
        OK(cudaMemset(out, kUntouched, bytes));
        OK(cudaDeviceSynchronize());  // the session has a stream of its own
        const OnecatGemmFp16Desc g = describe(p, out, m, alpha, fp32);
        ST(onecat_gemm_fp16(sess, &g, stream));
        OK(cudaStreamSynchronize(*reinterpret_cast<cudaStream_t*>(stream)));
        const size_t count = size_t(m) * p.n, size = fp32 ? 4 : 2;
        std::vector<uint8_t> h(count * size + kBehind);
        OK(cudaMemcpy(h.data(), out, h.size(), cudaMemcpyDeviceToHost));
        double worst = -1.0;
        for (size_t e = 0; e < count; ++e) {
          const double want = alpha * p.exact[e];
          double d;
          if (fp32) {
            float v;
            std::memcpy(&v, &h[e * 4], 4);
            d = std::fabs(v - want);
          } else {
            half v;
            std::memcpy(&v, &h[e * 2], 2);
            d = off(v, want);
          }
          worst = std::isfinite(d) ? std::max(worst, d) : 1e9;
        }
        if (worst > kSumsOff) std::fprintf(stderr, "off by %g\n", worst);
        expect(worst <= kSumsOff,
               fp32       ? "FP32"
               : way == 2 ? "another stream"
                          : "FP16",
               m, p.n, p.k);
        expect(std::all_of(h.begin() + count * size, h.end(),
                           [](uint8_t v) { return v == kUntouched; }),
               "written behind the output", m, p.n, p.k);
      }
    }
    std::printf("%d outputs, %d columns\n", p.n, p.k);
    OK(cudaFree(out));
  }
  std::printf("%d passed, %d failed\n", passed, failed);
  return failed == 0 ? 0 : 1;
}
