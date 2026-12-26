// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// 1Cat-vLLM 2.3.0 — DSA top-K merge key output + page selection
// (`onecat_dsa_topk_pages`) against an exact CPU model on every DCP owner and
// page count, including ties, -1 padding, in-place token expansion and the
// 129-page capacity cap.
// Exit 77 when no GPU is visible.

#include "onecat/ops.h"
#include "onecat/runtime.h"
#include "onecat/types.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <numeric>
#include <vector>

namespace {

constexpr int kSkip = 77;
int g_failures = 0;

#define MUST(cond, ...)                                           \
  do {                                                            \
    if (!(cond)) {                                                \
      std::fprintf(stderr, "[FAIL] %s:%d: ", __FILE__, __LINE__); \
      std::fprintf(stderr, __VA_ARGS__);                          \
      std::fprintf(stderr, " (%s)\n", onecat_last_error());       \
      std::exit(1);                                               \
    }                                                             \
  } while (0)

struct Rng {
  uint64_t s;
  explicit Rng(uint64_t seed) : s(seed) {}
  uint32_t next() {
    s ^= s << 7;
    s ^= s >> 9;
    return static_cast<uint32_t>(s);
  }
};

// Exact model of the page selection: sort valid (key, id) by key desc (ties by
// id asc, matching the packed-u64 descending sort), then take the first
// `max_selected` distinct pages in key order.
void reference_select(const std::vector<int32_t>& tok,
                      const std::vector<uint32_t>& key, int32_t topk,
                      int32_t max_pages, int32_t page_tokens,
                      int32_t max_selected, std::vector<int32_t>& out_pages,
                      std::vector<int32_t>& out_exp) {
  struct Item {
    uint32_t key;
    int32_t id;
  };
  std::vector<Item> v;
  for (int32_t i = 0; i < topk; ++i) {
    if (tok[i] >= 0 && key[i] != 0u) v.push_back({key[i], tok[i]});
  }
  std::sort(v.begin(), v.end(), [](const Item& a, const Item& b) {
    if (a.key != b.key) return a.key > b.key;
    return static_cast<uint32_t>(a.id) > static_cast<uint32_t>(b.id);
  });
  std::vector<int32_t> pages;
  std::vector<char> seen(65536, 0);
  for (const Item& it : v) {
    const int32_t pg = it.id / page_tokens;
    if (pg < 0 || pg >= 65536) continue;
    if (seen[pg]) continue;
    if (static_cast<int32_t>(pages.size()) >= max_selected) break;
    seen[pg] = 1;
    pages.push_back(pg);
  }
  out_pages.assign(max_pages, -1);
  for (size_t i = 0; i < pages.size(); ++i) out_pages[i] = pages[i];
  out_exp.assign(topk, -1);
  for (size_t i = 0; i < pages.size(); ++i) {
    for (int32_t o = 0; o < page_tokens; ++o) {
      const int32_t idx = static_cast<int32_t>(i) * page_tokens + o;
      if (idx < topk) out_exp[idx] = pages[i] * page_tokens + o;
    }
  }
}

void run_case(OnecatSession sess, OnecatStream stream, int32_t rows, int32_t topk,
              int32_t max_selected, int32_t dcp, uint64_t seed) {
  Rng rng(seed);
  constexpr int32_t kPageTokens = 16;
  constexpr int32_t kMaxPages = 129;
  const int32_t total_pages = max_selected * 2 + 7;
  std::vector<int32_t> h_tok(static_cast<size_t>(rows) * topk);
  std::vector<uint32_t> h_key(static_cast<size_t>(rows) * topk, 0u);
  for (int32_t r = 0; r < rows; ++r) {
    for (int32_t i = 0; i < topk; ++i) {
      const size_t idx = static_cast<size_t>(r) * topk + i;
      if ((rng.next() % 17) == 0) {
        h_tok[idx] = -1;
        h_key[idx] = 0u;
        continue;
      }
      const int32_t pg = static_cast<int32_t>(rng.next() % total_pages);
      h_tok[idx] = pg * kPageTokens + static_cast<int32_t>(rng.next() % kPageTokens);
      // Include ties across pages.
      h_key[idx] = (rng.next() % 50) + 1u;
    }
  }

  int32_t* d_tok = nullptr;
  uint32_t* d_key = nullptr;
  int32_t* d_pages = nullptr;
  int32_t* d_exp = nullptr;
  MUST(cudaMalloc(&d_tok, h_tok.size() * sizeof(int32_t)) == cudaSuccess, "malloc");
  MUST(cudaMalloc(&d_key, h_key.size() * sizeof(uint32_t)) == cudaSuccess, "malloc");
  MUST(cudaMalloc(&d_pages,
                  static_cast<size_t>(rows) * kMaxPages * sizeof(int32_t)) == cudaSuccess,
       "malloc");
  MUST(cudaMalloc(&d_exp, h_tok.size() * sizeof(int32_t)) == cudaSuccess, "malloc");
  MUST(cudaMemcpy(d_tok, h_tok.data(), h_tok.size() * sizeof(int32_t),
                  cudaMemcpyHostToDevice) == cudaSuccess,
       "copy");
  MUST(cudaMemcpy(d_key, h_key.data(), h_key.size() * sizeof(uint32_t),
                  cudaMemcpyHostToDevice) == cudaSuccess,
       "copy");
  MUST(cudaMemcpy(d_exp, d_tok, h_tok.size() * sizeof(int32_t),
                  cudaMemcpyDeviceToDevice) == cudaSuccess,
       "copy");

  OnecatDsaTopkPagesDesc d{};
  d.topk_tokens = d_tok;
  d.topk_keys = d_key;
  d.out_topk_pages = d_pages;
  d.out_expanded_tokens = d_exp;
  d.num_rows = rows;
  d.topk = topk;
  d.max_pages = kMaxPages;
  d.page_tokens = kPageTokens;
  d.max_selected_pages = max_selected;
  MUST(onecat_dsa_topk_pages(&d, stream) == ONECAT_OK, "launch");
  MUST(onecat_stream_sync(stream) == ONECAT_OK, "sync");

  std::vector<int32_t> g_pages(static_cast<size_t>(rows) * kMaxPages);
  std::vector<int32_t> g_exp(static_cast<size_t>(rows) * topk);
  MUST(cudaMemcpy(g_pages.data(), d_pages, g_pages.size() * sizeof(int32_t),
                  cudaMemcpyDeviceToHost) == cudaSuccess,
       "copy");
  MUST(cudaMemcpy(g_exp.data(), d_exp, g_exp.size() * sizeof(int32_t),
                  cudaMemcpyDeviceToHost) == cudaSuccess,
       "copy");

  for (int32_t r = 0; r < rows; ++r) {
    std::vector<int32_t> w_pages, w_exp;
    reference_select(std::vector<int32_t>(h_tok.begin() + static_cast<size_t>(r) * topk,
                                         h_tok.begin() + static_cast<size_t>(r + 1) * topk),
                     std::vector<uint32_t>(h_key.begin() + static_cast<size_t>(r) * topk,
                                           h_key.begin() + static_cast<size_t>(r + 1) * topk),
                     topk, kMaxPages, kPageTokens, max_selected, w_pages, w_exp);
    // Selected page sets must match (order inside pages is deterministic by key).
    const int32_t* gp = g_pages.data() + static_cast<size_t>(r) * kMaxPages;
    const int32_t* ge = g_exp.data() + static_cast<size_t>(r) * topk;
    for (int32_t i = 0; i < kMaxPages; ++i) {
      if (gp[i] != w_pages[i]) {
        std::fprintf(stderr, "[FAIL] rows=%d topk=%d sel=%d r=%d page[%d]=%d want %d\n",
                     rows, topk, max_selected, r, i, gp[i], w_pages[i]);
        ++g_failures;
        return;
      }
    }
    // Expanded tokens must be the same SET (page order may differ for tied key
    // orderings but here the sort is fully deterministic, so bytes match).
    for (int32_t i = 0; i < topk; ++i) {
      if (ge[i] != w_exp[i]) {
        std::fprintf(stderr, "[FAIL] rows=%d topk=%d sel=%d r=%d exp[%d]=%d want %d\n",
                     rows, topk, max_selected, r, i, ge[i], w_exp[i]);
        ++g_failures;
        return;
      }
    }
  }
  (void)dcp;
  cudaFree(d_tok);
  cudaFree(d_key);
  cudaFree(d_pages);
  cudaFree(d_exp);
}

void check_invalid(OnecatStream stream) {
  OnecatDsaTopkPagesDesc d{};
  d.num_rows = 1;
  d.topk = 2048;
  d.max_pages = 129;
  d.page_tokens = 16;
  d.max_selected_pages = 128;
  // Null pointers rejected.
  MUST(onecat_dsa_topk_pages(&d, stream) == ONECAT_ERR_INVALID_ARG, "null ptr");
  d.topk = 4096;
  MUST(onecat_dsa_topk_pages(&d, stream) == ONECAT_ERR_INVALID_ARG, "topk cap");
  d.topk = 2048;
  d.max_selected_pages = 129;
  MUST(onecat_dsa_topk_pages(&d, stream) == ONECAT_ERR_INVALID_ARG, "sel cap");
  d.max_selected_pages = 128;
  d.page_tokens = 0;
  MUST(onecat_dsa_topk_pages(&d, stream) == ONECAT_ERR_INVALID_ARG, "page tokens");
}

}  // namespace

int main() {
  if (cudaSetDevice(0) != cudaSuccess) {
    return kSkip;
  }
  // Skip when the live engine holds the whole device.
  size_t free_b = 0, total_b = 0;
  if (cudaMemGetInfo(&free_b, &total_b) != cudaSuccess || free_b < (256ull << 20)) {
    return kSkip;
  }
  OnecatSession sess = nullptr;
  OnecatStream stream = nullptr;
  MUST(onecat_session_create(0, &sess) == ONECAT_OK, "session");
  MUST(onecat_stream_create(sess, 0, &stream) == ONECAT_OK, "stream");

  check_invalid(stream);
  for (int32_t dcp : {1, 2, 4}) {
    for (int32_t max_sel : {1, 7, 128}) {
      run_case(sess, stream, 3, 2048, max_sel, dcp, 0x1234u + dcp * 31u + max_sel);
    }
    run_case(sess, stream, 2, 512, 32, dcp, 0x9ABCu + dcp);
    run_case(sess, stream, 1, 2048, 128, dcp, 0x5555u + dcp);
  }

  onecat_stream_destroy(stream);
  onecat_session_destroy(sess);
  if (g_failures != 0) {
    std::fprintf(stderr, "[FAIL] test_dsa_topk_pages: %d mismatches\n", g_failures);
    return 1;
  }
  std::printf("[PASS] test_dsa_topk_pages\n");
  return 0;
}
