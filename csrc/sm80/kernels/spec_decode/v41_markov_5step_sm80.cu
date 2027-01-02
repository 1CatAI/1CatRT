// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// 1CatRT V2 — Native Ampere SM80 Speculative Greedy Draft-Meta Packer &
// Multi-Step BF16 Markov Transition Kernels.
// STRICT HYGIENE: Zero Torch / Python / getenv. Zero SM70 deps. lmem == 0B.

#include "onecat/ops_spec_decode.h"

#include "kernels/common/core_common.cuh"
#include "runtime/internal.hpp"

#include <cstdint>

namespace {

using onecat::sm70::check_kernel_launch;

__global__ __launch_bounds__(32, 4) void spec_greedy_pack_draft_meta_sm80_kernel(
    const int32_t* __restrict__ verify_tokens,
    const int32_t* __restrict__ input_tokens,
    const int32_t* __restrict__ positions,
    const int32_t* __restrict__ state_slots, int32_t* __restrict__ out_meta,
    int32_t actual_b, int32_t run_b, int32_t verify_k, int32_t block_size,
    int32_t max_db, int32_t dummy_slot, int32_t noise_tok) {
  const int32_t s = static_cast<int32_t>(threadIdx.x);
  if (s >= run_b) return;
  const int32_t max_dt = max_db * block_size;
  const int32_t off_tokens = 0;
  const int32_t off_positions = max_dt;
  const int32_t off_slots = 2 * max_dt;
  const int32_t off_anchors = 2 * max_dt + max_db;
  const int32_t off_markov_prev = 2 * max_dt + 2 * max_db;

  int32_t tok = 0;
  int32_t pos = 1;
  int32_t slot = dummy_slot;
  if (s < actual_b) {
    const int32_t base = s * verify_k;
    int32_t acc = 1;
    while (acc < verify_k &&
           verify_tokens[base + acc - 1] == input_tokens[base + acc]) {
      ++acc;
    }
    tok = verify_tokens[base + acc - 1];
    pos = positions[base] + acc;
    slot = state_slots[s];
  }
  out_meta[off_slots + s] = slot;
  out_meta[off_anchors + s] = pos;
  out_meta[off_markov_prev + s] = tok;
  const int32_t row_off = s * block_size;
  for (int32_t j = 0; j < block_size; ++j) {
    out_meta[off_tokens + row_off + j] = (j == 0) ? tok : noise_tok;
    out_meta[off_positions + row_off + j] = pos + j;
  }
}

}  // namespace

extern "C" OnecatStatus onecat_spec_greedy_pack_draft_meta(
    const int32_t* verify_tokens, const int32_t* input_tokens,
    const int32_t* positions, const int32_t* state_slots,
    int32_t* out_draft_meta, int32_t actual_b, int32_t run_b, int32_t verify_k,
    int32_t draft_block_size, int32_t max_draft_batch, int32_t dummy_state_slot,
    int32_t noise_token_id, OnecatStream stream) {
  if (!verify_tokens || !input_tokens || !positions || !state_slots ||
      !out_draft_meta || run_b <= 0 || run_b > 32) {
    onecat::detail::set_last_error("onecat_spec_greedy_pack_draft_meta: invalid");
    return ONECAT_ERR_INVALID_ARG;
  }
  onecat::detail::ScopedDevice dg(onecat::detail::unwrap_stream_device(stream));
  if (dg.err != cudaSuccess) {
    return onecat::detail::check_cuda(dg.err, "spec_greedy_pack_draft_meta");
  }
  spec_greedy_pack_draft_meta_sm80_kernel<<<
      1, 32, 0, onecat::detail::unwrap_stream(stream)>>>(
      verify_tokens, input_tokens, positions, state_slots, out_draft_meta,
      actual_b, run_b, verify_k, draft_block_size, max_draft_batch,
      dummy_state_slot, noise_token_id);
  return check_kernel_launch("spec_greedy_pack_draft_meta_sm80");
}

extern "C" OnecatStatus onecat_spec_markov_multi_step_bf16(
    const OnecatSpecMarkovDesc* desc, OnecatStream stream) {
  if (!desc || desc->num_seqs <= 0) return ONECAT_OK;
  if (desc->p2p_ll_handle != nullptr) {
    onecat::detail::set_last_error(
        "onecat_spec_markov_multi_step_bf16: TP4/8 P2P-LL multi-step only");
    return ONECAT_ERR_UNSUPPORTED;
  }
  // TP1 fallback: run step-by-step using portable core local_argmax + pick_global
  const int32_t steps = (desc->block_size > 1) ? (desc->block_size - 1) : 1;
  for (int32_t s = 0; s < steps; ++s) {
    OnecatSpecMarkovDesc sd = *desc;
    sd.step = s;
    OnecatStatus st = onecat_spec_markov_step_local_argmax_bf16(&sd, stream);
    if (st != ONECAT_OK) return st;
    st = onecat_spec_markov_pick_global_argmax(&sd, stream);
    if (st != ONECAT_OK) return st;
  }
  return ONECAT_OK;
}

namespace {
__global__ __launch_bounds__(32, 4) void spec_tree8_greedy_pack_meta_kernel(
    const int32_t* __restrict__ verify_tokens,
    const int32_t* __restrict__ input_tokens,
    const int32_t* __restrict__ positions,
    const int32_t* __restrict__ state_slots,
    int32_t* __restrict__ out_ctx_slots,
    int32_t* __restrict__ out_ctx_positions,
    int32_t* __restrict__ out_meta,
    int32_t actual_b, int32_t run_b, int32_t block_size,
    int32_t max_db, int32_t dummy_slot, int32_t noise_tok) {
  const int32_t s = static_cast<int32_t>(threadIdx.x);
  if (s >= run_b) return;
  const int32_t max_dt = max_db * block_size;
  const int32_t off_tokens = 0;
  const int32_t off_positions = max_dt;
  const int32_t off_slots = 2 * max_dt;
  const int32_t off_anchors = 2 * max_dt + max_db;
  const int32_t off_markov_prev = 2 * max_dt + 2 * max_db;

  int32_t tok = 0;
  int32_t pos = 1;
  int32_t slot = dummy_slot;
  if (s < actual_b) {
    const int32_t base = s * 8;
    const int32_t pos0 = positions[base];
    slot = state_slots[s];
    for (int32_t j = 0; j < 8; ++j) {
      out_ctx_slots[base + j] = -1;
      out_ctx_positions[base + j] = 0;
    }
    const int32_t v0 = verify_tokens[base + 0];
    int32_t acc = 1;
    tok = v0;
    out_ctx_slots[base + 0] = slot;
    out_ctx_positions[base + 0] = pos0;
    if (v0 == input_tokens[base + 1]) {
      out_ctx_slots[base + 1] = slot;
      out_ctx_positions[base + 1] = pos0 + 1;
      tok = verify_tokens[base + 1];
      acc = 2;
      for (int32_t j = 1; j < 5; ++j) {
        if (verify_tokens[base + j] == input_tokens[base + j + 1]) {
          out_ctx_slots[base + j + 1] = slot;
          out_ctx_positions[base + j + 1] = pos0 + j + 1;
          tok = verify_tokens[base + j + 1];
          acc = j + 2;
        } else {
          break;
        }
      }
    } else if (v0 == input_tokens[base + 6]) {
      out_ctx_slots[base + 6] = slot;
      out_ctx_positions[base + 6] = pos0 + 1;
      tok = verify_tokens[base + 6];
      acc = 2;
      if (verify_tokens[base + 6] == input_tokens[base + 7]) {
        out_ctx_slots[base + 7] = slot;
        out_ctx_positions[base + 7] = pos0 + 2;
        tok = verify_tokens[base + 7];
        acc = 3;
      }
    }
    pos = pos0 + acc;
  }
  out_meta[off_slots + s] = slot;
  out_meta[off_anchors + s] = pos;
  out_meta[off_markov_prev + s] = tok;
  const int32_t row_off = s * block_size;
  for (int32_t j = 0; j < block_size; ++j) {
    out_meta[off_tokens + row_off + j] = (j == 0) ? tok : noise_tok;
    out_meta[off_positions + row_off + j] = pos + j;
  }
}
}  // namespace

extern "C" OnecatStatus onecat_spec_tree8_greedy_pack_meta(
    const int32_t* verify_tokens, const int32_t* input_tokens,
    const int32_t* positions, const int32_t* state_slots,
    int32_t* out_ctx_slots, int32_t* out_ctx_positions,
    int32_t* out_draft_meta, int32_t actual_b, int32_t run_b,
    int32_t draft_block_size, int32_t max_draft_batch,
    int32_t dummy_state_slot, int32_t noise_token_id, OnecatStream stream) {
  if (!verify_tokens || !input_tokens || !positions || !state_slots ||
      !out_ctx_slots || !out_ctx_positions || !out_draft_meta ||
      actual_b < 0 || run_b <= 0 || actual_b > run_b || run_b > 32 ||
      run_b > max_draft_batch || draft_block_size <= 0 ||
      max_draft_batch <= 0) {
    onecat::detail::set_last_error(
        "onecat_spec_tree8_greedy_pack_meta: invalid arg");
    return ONECAT_ERR_INVALID_ARG;
  }
  onecat::detail::ScopedDevice dev_guard(
      onecat::detail::unwrap_stream_device(stream));
  if (dev_guard.err != cudaSuccess) {
    return onecat::detail::check_cuda(dev_guard.err,
                                      "onecat_spec_tree8_greedy_pack_meta");
  }
  cudaStream_t cu_stream = onecat::detail::unwrap_stream(stream);
  spec_tree8_greedy_pack_meta_kernel<<<1, 32, 0, cu_stream>>>(
      verify_tokens, input_tokens, positions, state_slots, out_ctx_slots,
      out_ctx_positions, out_draft_meta, actual_b, run_b, draft_block_size,
      max_draft_batch, dummy_state_slot, noise_token_id);
  return onecat::detail::check_cuda(cudaGetLastError(),
                                    "onecat_spec_tree8_greedy_pack_meta");
}
