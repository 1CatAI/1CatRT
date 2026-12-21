// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2026 1CatAI and contributors
#include "onecat/ops_attention.h"
#include "onecat/runtime.h"
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <algorithm>
#include <cmath>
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

void run(OnecatSession session, void* ws, int tokens, int prefix, int heads, int kv_heads) {
  std::mt19937 rng(414 + prefix);
  const int length = prefix + tokens;
  const int pages = (length + 15) / 16;
  std::vector<int> table(pages), seq{length}, offsets{0, tokens};
  std::iota(table.begin(), table.end(), 0);
  std::shuffle(table.begin(), table.end(), rng);
  const int size = tokens * heads * 256;
  std::vector<half> q(size), k(pages * 16 * kv_heads * 256), v(k.size());
  std::vector<half> output(size + 8, __float2half(42.f));
  for (auto* a : {&q, &k, &v}) {
    for (auto& x : *a) x = __float2half((int(rng() % 2001) - 1000) / 512.f);
  }
  Device<half> dq(q), dk(k), dv(v), out(output);
  Device<int> blocks(table), lens(seq), loc(offsets);
  OnecatPagedAttnDesc d{};
  d.q = dq.data;
  d.k_cache = dk.data;
  d.v_cache = dv.data;
  d.block_table = blocks.data;
  d.seq_lens = lens.data;
  d.query_start_loc = loc.data;
  d.output = out.data;
  d.workspace = ws;
  d.workspace_bytes = 32u << 20;
  d.num_seqs = 1;
  d.num_tokens = d.max_q_len = tokens;
  d.max_kv_len = length;
  d.max_blocks_per_seq = pages;
  d.num_q_heads = heads;
  d.num_kv_heads = kv_heads;
  d.head_dim = 256;
  d.block_size = 16;
  d.kv_codec = ONECAT_KV_FP16;
  d.softmax_scale = 0.0625f;
  d.is_causal = true;
  auto stream = onecat_session_compute_stream(session);
  REQUIRE(onecat_paged_attention(session, &d, stream) == ONECAT_OK);
  REQUIRE(onecat_stream_sync(stream) == ONECAT_OK);
  REQUIRE(cudaMemcpy(output.data(), out.data, output.size() * sizeof(half),
                     cudaMemcpyDeviceToHost) == cudaSuccess);
  for (int i = 0; i < size; ++i) REQUIRE(std::isfinite(float(output[i])));
  for (int i = size; i < size + 8; ++i) REQUIRE(float(output[i]) == 42.f);
  double delta = 0, ref2 = 0, worst = 0;
  for (int t = 0; t < tokens; ++t) {
    if (length > 512 && t != 0 && t != tokens / 2 && t != tokens - 1) continue;
    for (int h = 0; h < heads; ++h) {
      const int qidx = (t * heads + h) * 256;
      double ref[256] = {}, norm = 0;
      for (int p = 0; p <= prefix + t; ++p) {
        const int base = ((table[p / 16] * 16 + p % 16) * kv_heads + h / (heads / kv_heads)) * 256;
        double score = 0;
        for (int j = 0; j < 256; ++j) score += double(float(k[base+j])) * float(q[qidx+j]);
        const double weight = std::exp(score * d.softmax_scale);
        norm += weight;
        for (int j = 0; j < 256; ++j) ref[j] += weight * float(v[base+j]);
      }
      for (int j = 0; j < 256; ++j) {
        double target = ref[j] / norm;
        double error = target - float(output[qidx+j]);
        delta += error * error;
        worst = std::max(worst, std::abs(error));
        ref2 += target * target;
      }
    }
  }
  std::printf("q=%d prefix=%d heads=%d/%d relative=%.7g max=%.7g\n",
              tokens, prefix, heads, kv_heads, std::sqrt(delta / ref2), worst);
  REQUIRE(std::sqrt(delta / ref2) < 0.002 && worst < 0.003);
}
}  // namespace

int main() {
  OnecatSession session = nullptr;
  REQUIRE(onecat_session_create(0, &session) == ONECAT_OK);
  void* ws = nullptr;
  REQUIRE(cudaMalloc(&ws, 32u << 20) == cudaSuccess);
  for (int q : {63, 64, 65, 127, 128, 129}) run(session, ws, q, 0, 4, 2);
  run(session, ws, 67, 49, 6, 1);
  run(session, ws, 193, 631, 12, 2);
  run(session, ws, 2048, 14336, 12, 2);
  run(session, ws, 129, 32639, 12, 2);
  REQUIRE(cudaFree(ws) == cudaSuccess);
  onecat_session_destroy(session);
  return 0;
}
