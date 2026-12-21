// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2026 1CatAI and contributors
#include "onecat/ops_attention.h"
#include "onecat/runtime.h"
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#include <cstdio>
#include <cstdlib>
#include <numeric>
#include <random>
#include <vector>

namespace {
#define REQUIRE(x) do { if (!(x)) { \
  std::fprintf(stderr, "%s:%d: %s: %s\n", __FILE__, __LINE__, #x, onecat_last_error()); \
  std::exit(1); } } while (0)

template <class T>
struct Device {
  T* data = nullptr;
  explicit Device(const std::vector<T>& h) {
    REQUIRE(cudaMalloc(&data, h.size() * sizeof(T)) == cudaSuccess);
    REQUIRE(cudaMemcpy(data, h.data(), h.size() * sizeof(T), cudaMemcpyHostToDevice) == cudaSuccess);
  }
  Device(const Device&) = delete;
  Device& operator=(const Device&) = delete;
  ~Device() { cudaFree(data); }
};

void run(OnecatSession session, bool gated, bool fallback, bool bench) {
  constexpr int pages = 2049, size = 12 * 256;
  std::mt19937 rng(86);
  std::vector<int> table(pages), seq{1}, offsets{0, 1};
  std::iota(table.begin(), table.end(), 0);
  std::shuffle(table.begin(), table.end(), rng);
  std::vector<half> q(size), gate(size), k(pages * 16 * 512), v(k.size());
  std::vector<half> output(size + 8, __float2half(42.f));
  for (auto* a : {&q, &gate, &k, &v}) {
    for (auto& x : *a) x = __float2half((int(rng() % 2001) - 1000) / 512.f);
  }
  Device<half> dq(q), dg(gate), dk(k), dv(v), out(output);
  Device<int> blocks(table), lens(seq), loc(offsets);
  constexpr int bytes = 2 << 20;
  Device<unsigned char> ws(std::vector<unsigned char>(bytes + 16, 0xff));
  OnecatPagedAttnDesc d{};
  d.q = dq.data;
  d.k_cache = dk.data;
  d.v_cache = dv.data;
  d.block_table = blocks.data;
  d.seq_lens = lens.data;
  d.query_start_loc = loc.data;
  d.output = out.data;
  d.workspace = ws.data;
  d.workspace_bytes = fallback ? 65536 : bytes;
  d.num_seqs = d.num_tokens = d.max_q_len = 1;
  d.max_kv_len = pages * 16;
  d.max_blocks_per_seq = pages;
  d.num_q_heads = 12;
  d.num_kv_heads = 2;
  d.head_dim = 256;
  d.block_size = 16;
  d.kv_codec = ONECAT_KV_FP16;
  d.softmax_scale = 0.0625f;
  d.is_causal = true;
  auto stream = onecat_session_compute_stream(session);
  OnecatGraphCache graph = nullptr;
  REQUIRE(onecat_graph_cache_create(session, &graph) == ONECAT_OK);
  REQUIRE(onecat_graph_begin_capture(graph, stream) == ONECAT_OK);
  if (gated) {
    REQUIRE(onecat_paged_attention_gated_fp16(session, &d, dg.data, stream) == ONECAT_OK);
  } else {
    REQUIRE(onecat_paged_attention(session, &d, stream) == ONECAT_OK);
  }
  REQUIRE(onecat_graph_end_capture(graph, 1, stream) == ONECAT_OK);
  for (int n : {1, 15, 16, 17, 255, 256, 257, 1024, 1311, 1312, 1313, 4096,
                16384, 16385, 32768, 32769, 63}) {
    if (fallback && n != 257) continue;
    REQUIRE(cudaMemcpy(lens.data, &n, sizeof(int), cudaMemcpyHostToDevice) == cudaSuccess);
    REQUIRE(onecat_graph_launch(graph, 1, stream) == ONECAT_OK);
    REQUIRE(onecat_stream_sync(stream) == ONECAT_OK);
    if (bench) {
      constexpr int reps = 200;
      const auto start = std::chrono::steady_clock::now();
      for (int i = 0; i < reps; ++i) REQUIRE(onecat_graph_launch(graph, 1, stream) == ONECAT_OK);
      REQUIRE(onecat_stream_sync(stream) == ONECAT_OK);
      const std::chrono::duration<double, std::micro> us = std::chrono::steady_clock::now() - start;
      std::printf("%d %.3f us\n", n, us.count() / reps);
      continue;
    }
    REQUIRE(cudaMemcpy(output.data(), out.data, output.size() * sizeof(half),
                       cudaMemcpyDeviceToHost) == cudaSuccess);
    for (int i = 0; i < size; ++i) REQUIRE(std::isfinite(float(output[i])));
    for (int i = size; i < size + 8; ++i) REQUIRE(float(output[i]) == 42.f);
    double delta = 0, ref2 = 0, worst = 0;
    for (int h = 0; h < 12; ++h) {
      double ref[256] = {}, norm = 0;
      for (int p = 0; p < n; ++p) {
        const int base = ((table[p / 16] * 16 + p % 16) * 2 + h / 6) * 256;
        double score = 0;
        for (int j = 0; j < 256; ++j) score += double(float(k[base+j])) * float(q[h*256+j]);
        const double weight = std::exp(score * d.softmax_scale);
        norm += weight;
        for (int j = 0; j < 256; ++j) ref[j] += weight * float(v[base+j]);
      }
      for (int j = 0; j < 256; ++j) {
        const int i = h * 256 + j;
        double target = ref[j] / norm;
        if (gated) target /= 1.0 + std::exp(-double(float(gate[i])));
        const double error = target - float(output[i]);
        delta += error * error;
        worst = std::max(worst, std::abs(error));
        ref2 += target * target;
      }
    }
    unsigned char canary[16];
    REQUIRE(cudaMemcpy(canary, ws.data + d.workspace_bytes, 16, cudaMemcpyDeviceToHost) == cudaSuccess);
    for (auto x : canary) REQUIRE(x == 0xff);
    std::printf("n=%d gate=%d fallback=%d relative=%.7g max=%.7g\n",
                n, gated, fallback, std::sqrt(delta / ref2), worst);
    REQUIRE(std::sqrt(delta / ref2) < 0.002 && worst < 0.003);
  }
  onecat_graph_cache_destroy(graph);
}
}  // namespace

int main(int argc, char** argv) {
  OnecatSession session = nullptr;
  REQUIRE(onecat_session_create(0, &session) == ONECAT_OK);
  const bool bench = argc == 2 && std::strcmp(argv[1], "--bench") == 0;
  run(session, true, false, bench);
  if (!bench) {
    run(session, false, false, false);
    run(session, true, true, false);
  }
  onecat_session_destroy(session);
  return 0;
}
