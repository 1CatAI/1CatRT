// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// 1Cat-vLLM 2.3.0 — L2 Attention: DSA Top-K token -> logical page selection
// for host KV (and any page-granular KV backend). Each CTA owns one query row:
// bitonic-sorts the row's (ordered key, token id) pairs in shared memory,
// greps the highest-key pages (deduplicated) up to `max_selected_pages`, and
// expands them back into the token-list shape the sparse attention consumes.
// STRICT HYGIENE: Zero Torch / Python / getenv. lmem == 0B.

#include "kernels/common/core_common.cuh"

#include <cstdint>

namespace {

using onecat::sm70::check_kernel_launch;

constexpr int kThreads = 256;
constexpr int kMaxTopk = 2048;
// Covers token ids < 1 << 20 (1,048,576), i.e. 65,536 pages of 16 tokens.
constexpr int kPageBitWords = 2048;
constexpr int kMaxPagesBits = kPageBitWords * 32;
constexpr int kMaxPages = 129;

// 2048-wide bitonic sort in shared memory (descending). 256 threads.
__device__ __forceinline__ void bitonic_sort_desc_u64(uint64_t* s, int tid) {
  constexpr int kN = kMaxTopk;
  for (int k = 2; k <= kN; k <<= 1) {
    for (int j = k >> 1; j > 0; j >>= 1) {
      for (int idx = tid; idx < kN; idx += kThreads) {
        const int partner = idx ^ j;
        if (partner > idx) {
          const bool desc = ((idx & k) == 0);
          const uint64_t a = s[idx];
          const uint64_t b = s[partner];
          if (desc ? (a < b) : (a > b)) {
            s[idx] = b;
            s[partner] = a;
          }
        }
      }
      __syncthreads();
    }
  }
}

__global__ __launch_bounds__(kThreads) void dsa_topk_pages_kernel(
    const int32_t* __restrict__ topk_tokens,
    const uint32_t* __restrict__ topk_keys,
    int32_t* __restrict__ out_topk_pages,
    int32_t* __restrict__ out_expanded_tokens, int32_t num_rows, int32_t topk,
    int32_t max_pages, int32_t page_tokens, int32_t max_selected_pages) {
  __shared__ uint64_t s_sort[kMaxTopk];
  __shared__ uint32_t s_bitset[kPageBitWords];
  __shared__ int32_t s_pages[kMaxPages];
  __shared__ int32_t s_sel;

  const int32_t row = static_cast<int32_t>(blockIdx.x);
  if (row >= num_rows) return;
  const int tid = static_cast<int>(threadIdx.x);
  const int64_t row_off = static_cast<int64_t>(row) * topk;
  const int32_t* tok_row = topk_tokens + row_off;
  const uint32_t* key_row = topk_keys + row_off;

  for (int i = tid; i < kMaxTopk; i += kThreads) {
    uint64_t packed = 0ull;
    if (i < topk) {
      const int32_t id = __ldg(tok_row + i);
      const uint32_t key = __ldg(key_row + i);
      if (id >= 0 && key != 0u) {
        packed = (static_cast<uint64_t>(key) << 32) |
                 static_cast<uint32_t>(id);
      }
    }
    s_sort[i] = packed;
  }
  for (int i = tid; i < kPageBitWords; i += kThreads) s_bitset[i] = 0u;
  if (tid == 0) s_sel = 0;
  __syncthreads();

  bitonic_sort_desc_u64(s_sort, tid);

  if (tid == 0) {
    int32_t n_sel = 0;
    for (int i = 0; i < topk; ++i) {
      const uint64_t p = s_sort[i];
      const uint32_t key = static_cast<uint32_t>(p >> 32);
      if (key == 0u) break;
      const int32_t id = static_cast<int32_t>(p & 0xFFFFFFFFu);
      const int32_t pg = id / page_tokens;
      if (pg < 0 || pg >= kMaxPagesBits) continue;
      const uint32_t bit = 1u << (pg & 31);
      const int32_t w = pg >> 5;
      if ((s_bitset[w] & bit) != 0u) continue;
      if (n_sel >= max_selected_pages) break;
      s_bitset[w] |= bit;
      s_pages[n_sel++] = pg;
    }
    s_sel = n_sel;
  }
  __syncthreads();

  const int32_t n_sel = s_sel;
  const int32_t n_exp = n_sel * page_tokens;
  int32_t* pages_row =
      out_topk_pages + static_cast<int64_t>(row) * max_pages;
  int32_t* exp_row = out_expanded_tokens + row_off;

  for (int i = tid; i < max_pages; i += kThreads) {
    pages_row[i] = (i < n_sel) ? s_pages[i] : -1;
  }
  for (int i = tid; i < topk; i += kThreads) {
    int32_t v = -1;
    if (i < n_exp) {
      const int32_t sel = i / page_tokens;
      const int32_t off = i - sel * page_tokens;
      v = s_pages[sel] * page_tokens + off;
    }
    exp_row[i] = v;
  }
}

}  // namespace

extern "C" {

OnecatStatus onecat_dsa_topk_pages(const OnecatDsaTopkPagesDesc* desc,
                                   OnecatStream stream) {
  if (desc == nullptr) {
    onecat::detail::set_last_error("onecat_dsa_topk_pages: null descriptor");
    return ONECAT_ERR_INVALID_ARG;
  }
  if (desc->num_rows <= 0) return ONECAT_OK;
  const int32_t max_by_topk = (desc->page_tokens > 0 && desc->topk > 0)
                                  ? (desc->topk / desc->page_tokens)
                                  : 0;
  if (desc->topk <= 0 || desc->topk > kMaxTopk || desc->max_pages <= 0 ||
      desc->max_pages > kMaxPages || desc->page_tokens <= 0 ||
      desc->max_selected_pages <= 0 ||
      desc->max_selected_pages > desc->max_pages ||
      desc->max_selected_pages > max_by_topk || desc->topk_tokens == nullptr ||
      desc->topk_keys == nullptr || desc->out_topk_pages == nullptr ||
      desc->out_expanded_tokens == nullptr) {
    onecat::detail::set_last_error("onecat_dsa_topk_pages: invalid arguments");
    return ONECAT_ERR_INVALID_ARG;
  }
  onecat::detail::ScopedDevice dev_guard(
      onecat::detail::unwrap_stream_device(stream));
  if (dev_guard.err != cudaSuccess) {
    return onecat::detail::check_cuda(dev_guard.err, "onecat_dsa_topk_pages");
  }
  cudaStream_t cu_stream = onecat::detail::unwrap_stream(stream);
  dsa_topk_pages_kernel<<<static_cast<unsigned int>(desc->num_rows), kThreads,
                          0, cu_stream>>>(
      desc->topk_tokens, desc->topk_keys, desc->out_topk_pages,
      desc->out_expanded_tokens, desc->num_rows, desc->topk, desc->max_pages,
      desc->page_tokens, desc->max_selected_pages);
  return check_kernel_launch("onecat_dsa_topk_pages");
}

}  // extern "C"
