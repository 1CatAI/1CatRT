// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2026 1CatAI and contributors
#include "onecat/ops_gemm.h"
#include "onecat/runtime.h"
#include <cuda_fp8.h>
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <vector>

#define REQUIRE(expr) do { if (!(expr)) { \
  std::fprintf(stderr, "line %d: %s: %s\n", __LINE__, #expr, onecat_last_error()); \
  std::exit(1); } } while (0)

namespace {
template <typename T>
struct Buffer {
  T* ptr = nullptr;
  explicit Buffer(size_t n) { REQUIRE(cudaMalloc(&ptr, n * sizeof(T)) == cudaSuccess); }
  Buffer(const Buffer&) = delete;
  Buffer& operator=(const Buffer&) = delete;
  ~Buffer() { cudaFree(ptr); }
  void set(const std::vector<T>& src) {
    REQUIRE(cudaMemcpy(ptr, src.data(), src.size() * sizeof(T), cudaMemcpyHostToDevice) == cudaSuccess);
  }
};

void check(OnecatSession session, int n, int k, const std::vector<int>& rows) {
  const auto stream = onecat_session_compute_stream(session);
  const int capacity = *std::max_element(rows.begin(), rows.end());
  std::mt19937 rng(764);
  std::vector<half> a(capacity * k);
  std::vector<uint8_t> b(n * k);
  std::vector<float> s((n / 128) * (k / 128));
  for (auto& x : a) x = __float2half(float(int(rng() % 257) - 128) / 128.f);
  for (auto& x : b) x = (rng() % 127) | (rng() & 128);
  for (auto& x : s) x = (1 + rng() % 91) * 0.000019f;
  Buffer<half> da(a.size()), dc(capacity * n + 8);
  Buffer<uint8_t> db(b.size()), packed(b.size());
  Buffer<float> ds(s.size());
  Buffer<half> bias(n);
  bias.set(std::vector<half>(n, __float2half(0.125f)));
  constexpr size_t bytes = 16u << 20;
  Buffer<uint8_t> ws(bytes);
  da.set(a);
  db.set(b);
  ds.set(s);
  REQUIRE(onecat_fp8_marlin_pack(db.ptr, packed.ptr, n - 1, k, stream) == ONECAT_ERR_INVALID_ARG);
  REQUIRE(onecat_fp8_marlin_pack(db.ptr, packed.ptr, n, k, stream) == ONECAT_OK);
  REQUIRE(onecat_stream_sync(stream) == ONECAT_OK);
  OnecatGemmFp8Desc d{};
  d.input = da.ptr;
  d.weight_codes = packed.ptr;
  d.weight_scales = ds.ptr;
  d.output = dc.ptr;
  d.workspace = ws.ptr;
  d.n = n;
  d.k = k;
  d.block_n = d.block_k = 128;
  d.layout = ONECAT_LAYOUT_FP8_MARLIN;
  REQUIRE(onecat_gemm_fp8(session, &d, stream) == ONECAT_OK);
  d.m = 1;
  REQUIRE(onecat_gemm_fp8(session, &d, stream) == ONECAT_ERR_INVALID_ARG);
  d.workspace_bytes = bytes;
  for (int m : rows) {
    std::vector<half> c(m * n + 8, __float2half(1234.f));
    dc.set(c);
    d.m = m;
    d.bias = (m == 2 || m == 17) ? bias.ptr : nullptr;
    REQUIRE(onecat_gemm_fp8(session, &d, stream) == ONECAT_OK);
    REQUIRE(onecat_stream_sync(stream) == ONECAT_OK);
    REQUIRE(cudaMemcpy(c.data(), dc.ptr, c.size() * sizeof(half), cudaMemcpyDeviceToHost) == cudaSuccess);
    double sq = 0, ref_sq = 0, largest = 0;
    int count = 0;
    for (int i = 0; i < m; ++i) {
      // Cover the head, middle, tile boundaries and last row of long calls.
      for (int j = 0; j < n; ++j) {
        REQUIRE(std::isfinite(float(c[i * n + j])));
        if (m > 65 && i != 0 && i != m / 2 && i % 64 != 63 && i != m - 1) continue;
        if (n > 512 && j % 127 && j != n - 1) continue;
        double ref = d.bias ? 0.125 : 0;
        for (int l = 0; l < k; ++l) {
          __nv_fp8_e4m3 w;
          w.__x = b[j * k + l];
          ref += double(float(a[i * k + l])) * float(w) * s[(j / 128) * (k / 128) + l / 128];
        }
        const double err = float(c[i * n + j]) - ref;
        largest = std::max(largest, std::abs(err));
        sq += err * err;
        ref_sq += ref * ref;
        ++count;
      }
    }
    for (int i = 0; i < 8; ++i) REQUIRE(float(c[m * n + i]) == 1234.f);
    std::printf("M=%d N=%d K=%d rel_l2=%.7f max_abs=%.6f\n", m,n,k,std::sqrt(sq/ref_sq),largest);
    REQUIRE(std::sqrt(sq / ref_sq) <= 0.002);
    REQUIRE(largest <= 0.02 * std::sqrt(ref_sq / count) + 0.002);
  }
}

void projections(OnecatSession session, int parts) {
  constexpr int k = 512, rows = 257, n = 1152;
  const int widths[] = {384, 512, 128, 128};
  const auto stream = onecat_session_compute_stream(session);
  std::mt19937 gen(2881);
  std::vector<half> x(rows * k);
  std::vector<uint8_t> b(n * k);
  std::vector<float> s(n / 128 * (k / 128));
  for (auto& v : x) v = __float2half((int(gen() % 257) - 128) / 128.f);
  for (auto& v : b) v = (gen() % 127) | (gen() & 128);
  for (auto& v : s) v = (1 + gen() % 91) * 0.000019f;
  Buffer<half> input(x.size()), actual(rows*n), expected(rows*n);
  Buffer<uint8_t> raw(b.size()), packed(b.size()), ws(8u << 20);
  Buffer<float> scales(s.size());
  input.set(x);
  raw.set(b);
  scales.set(s);
  const void* codes[4]{};
  const void* gains[4]{};
  void* outputs[4]{};
  int base = 0;
  for (int i = 0; i < parts; ++i) {
    codes[i] = packed.ptr + base*k;
    gains[i] = scales.ptr + (base/128)*(k/128);
    outputs[i] = actual.ptr + base*rows;
    REQUIRE(onecat_fp8_marlin_pack(raw.ptr + base*k, packed.ptr + base*k,
                                   widths[i], k, stream) == ONECAT_OK);
    base += widths[i];
  }
  OnecatDenseLinearExDesc d{};
  d.a_fp16 = input.ptr;
  d.w_codes = codes;
  d.w_scales = gains;
  d.outputs = outputs;
  d.w_n_list = d.out_n_list = widths;
  d.num_weights = d.num_outs = parts;
  d.weight_dtype = ONECAT_DTYPE_FP8_E4M3;
  d.layout = ONECAT_LAYOUT_FP8_MARLIN;
  d.block_k = d.block_n = 128;
  d.workspace = ws.ptr;
  d.k = k;
  for (int m : {1, 8, 9, 16, 17, 255, 256, 257}) {
    d.m = m;
    d.workspace_bytes = 64;
    REQUIRE(onecat_dense_linear_ex(session, &d, stream) == ONECAT_ERR_UNSUPPORTED);
    d.workspace_bytes = 8u << 20;
    const auto st = onecat_dense_linear_ex(session, &d, stream);
    if (m > 16 && (m < 256 || parts == 2)) {
      REQUIRE(st == ONECAT_ERR_UNSUPPORTED);
      continue;
    }
    REQUIRE(st == ONECAT_OK);
    int off = 0;
    for (int i = 0; i < parts; ++i) {
      OnecatGemmFp8Desc ref{};
      ref.input = d.a_fp16;
      ref.weight_codes = codes[i];
      ref.weight_scales = gains[i];
      ref.output = expected.ptr + off;
      ref.workspace = ws.ptr;
      ref.workspace_bytes = d.workspace_bytes;
      ref.m = m;
      ref.k = k;
      ref.n = widths[i];
      ref.block_n = ref.block_k = 128;
      ref.layout = d.layout;
      REQUIRE(onecat_gemm_fp8(session, &ref, stream) == ONECAT_OK);
      REQUIRE(onecat_stream_sync(stream) == ONECAT_OK);
      const int count = m*widths[i];
      std::vector<half> lhs(count), rhs(count);
      REQUIRE(cudaMemcpy(lhs.data(), outputs[i], count*2, cudaMemcpyDeviceToHost) == cudaSuccess);
      REQUIRE(cudaMemcpy(rhs.data(), ref.output, count*2, cudaMemcpyDeviceToHost) == cudaSuccess);
      double diff = 0, norm = 0;
      for (int j = 0; j < count; ++j) {
        if (m <= 16) REQUIRE(__half_as_ushort(lhs[j]) == __half_as_ushort(rhs[j]));
        const double err = double(float(lhs[j])) - float(rhs[j]);
        diff += err*err;
        norm += double(float(rhs[j]))*float(rhs[j]);
      }
      REQUIRE(std::sqrt(diff/norm) <= 0.002);
      off += rows*widths[i];
    }
    std::printf("Grouped projections parts=%d m=%d matched separate GEMMs\n", parts, m);
  }
}
}  // namespace

int main() {
  OnecatSession session = nullptr;
  REQUIRE(onecat_session_create(0, &session) == ONECAT_OK);
  check(session, 128, 128, {1, 2, 17});
  check(session, 384, 512, {1,2,7,8,9,15,16,17,31,32,33,47,48,49,63,64,65,1025});
  check(session, 17408, 5120, {1, 128});
  check(session, 5120, 8704, {1, 64});
  for (int parts : {2, 3, 4}) projections(session, parts);
  onecat_session_destroy(session);
  return 0;
}
