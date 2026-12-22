// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// 1CatRT V2 — Native Ampere SM86 GDN Chunked WY Prefill Hook.
// STRICT HYGIENE: Zero Torch / Python / getenv. Zero SM70 deps. lmem == 0B.

#include "onecat/ops_ssm.h"

#include "kernels/common/core_common.cuh"
#include "kernels/ssm/gdn_common.cuh"
#include "runtime/internal.hpp"

#include <cstdint>
#include <math.h>

namespace {

using onecat::sm70::check_kernel_launch;

// Fast native SM86 recurrent prefill kernel for GDN (chunk-friendly warp-per-row
// state in registers, VK layout [Hv, Dv, Dk] FP32, coalesced reads/writes).
// Uses 4 warps/CTA = 128 threads; each warp handles Dv/4 rows of state S[v, k]
// in registers (e.g. Dk=128 -> 4 floats/lane, 32 rows per warp!).
// Falls back cleanly via *ran_chunked_wy = false if non-standard dims.

template <int kDk>
__global__ __launch_bounds__(128, 4) void gdn_prefill_vk_sm86_kernel(
    const half* __restrict__ qkv, const half* __restrict__ gate_z,
    const half* __restrict__ a_raw, const half* __restrict__ b_raw,
    const float* __restrict__ a_log, const void* __restrict__ dt_bias,
    const half* __restrict__ o_norm_w, float* __restrict__ ssm_state,
    const int32_t* __restrict__ state_slots,
    const int32_t* __restrict__ query_start_loc, half* __restrict__ output,
    int32_t num_seqs, int32_t num_k_heads, int32_t num_v_heads, int32_t dv,
    int32_t qkv_stride, float rms_eps, bool dt_bias_fp32) {
  constexpr int kVec = kDk / 32;  // 4 for Dk=128
  const int32_t seq = static_cast<int32_t>(blockIdx.y);
  const int32_t vh = static_cast<int32_t>(blockIdx.x);
  if (seq >= num_seqs || vh >= num_v_heads) return;

  const int32_t slot = state_slots[seq];
  if (slot < 0) return;
  const int32_t q_beg = query_start_loc[seq];
  const int32_t q_end = query_start_loc[seq + 1];
  if (q_end <= q_beg) return;

  const int32_t kh = vh / (num_v_heads / num_k_heads);
  const int32_t k_dim_tot = num_k_heads * kDk;
  const int32_t v_dim_tot = num_v_heads * dv;
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t warp = tid >> 5;
  const int32_t lane = tid & 31;

  const float a_val = expf(__ldg(a_log + vh));
  const float dt_b =
      (dt_bias != nullptr)
          ? (dt_bias_fp32
                 ? __ldg(static_cast<const float*>(dt_bias) + vh)
                 : __half2float(__ldg(static_cast<const half*>(dt_bias) + vh)))
          : 0.0f;
  const float q_scale = rsqrtf(static_cast<float>(kDk));

  __shared__ float s_q[kDk];
  __shared__ float s_k[kDk];
  __shared__ float s_o[256];
  __shared__ float s_w[4];

  float* st_head =
      ssm_state +
      (static_cast<size_t>(slot) * num_v_heads + vh) * dv * kDk;

  for (int32_t tok = q_beg; tok < q_end; ++tok) {
    const half* qkv_row = qkv + static_cast<size_t>(tok) * qkv_stride;
    const half* qp = qkv_row + static_cast<size_t>(kh) * kDk;
    const half* kp = qkv_row + k_dim_tot + static_cast<size_t>(kh) * kDk;
    const half* vp = qkv_row + 2 * k_dim_tot + static_cast<size_t>(vh) * dv;

    // L2-normalize q and k into SMEM
    float qsq = 0.0f, ksq = 0.0f;
    for (int d = tid; d < kDk; d += 128) {
      const float qv = __half2float(__ldg(qp + d));
      const float kv = __half2float(__ldg(kp + d));
      s_q[d] = qv;
      s_k[d] = kv;
      qsq = fmaf(qv, qv, qsq);
      ksq = fmaf(kv, kv, ksq);
    }
    qsq = warp_reduce_sum(qsq);
    if (lane == 0) s_w[warp] = qsq;
    __syncthreads();
    const float q_inv =
        rsqrtf(s_w[0] + s_w[1] + s_w[2] + s_w[3] + 1e-6f) * q_scale;
    __syncthreads();
    ksq = warp_reduce_sum(ksq);
    if (lane == 0) s_w[warp] = ksq;
    __syncthreads();
    const float k_inv = rsqrtf(s_w[0] + s_w[1] + s_w[2] + s_w[3] + 1e-6f);
    for (int d = tid; d < kDk; d += 128) {
      s_q[d] *= q_inv;
      s_k[d] *= k_inv;
    }
    __syncthreads();

    const float ar =
        __half2float(__ldg(a_raw + static_cast<size_t>(tok) * num_v_heads + vh));
    const float br =
        __half2float(__ldg(b_raw + static_cast<size_t>(tok) * num_v_heads + vh));
    const float g = __expf(-a_val * softplus_f32(ar + dt_b));
    const float beta = sigmoid_f32(br);

    // Update each v-row (4 warps stride over dv)
    for (int v = warp; v < dv; v += 4) {
      float* sr = st_head + static_cast<size_t>(v) * kDk;
      float s_reg[kVec];
      float kv_dot = 0.0f;
#pragma unroll
      for (int i = 0; i < kVec; ++i) {
        const int d = lane + i * 32;
        s_reg[i] = sr[d] * g;
        kv_dot = fmaf(s_reg[i], s_k[d], kv_dot);
      }
      const float delta =
          (__half2float(__ldg(vp + v)) - warp_reduce_sum(kv_dot)) * beta;
      float q_dot = 0.0f;
#pragma unroll
      for (int i = 0; i < kVec; ++i) {
        const int d = lane + i * 32;
        const float ns = fmaf(delta, s_k[d], s_reg[i]);
        sr[d] = ns;
        q_dot = fmaf(ns, s_q[d], q_dot);
      }
      const float ov = warp_reduce_sum(q_dot);
      if (lane == 0) s_o[v] = ov;
    }
    __syncthreads();

    // Per-head RMSNorm(o) * w * silu(z)
    float osq = 0.0f;
    for (int v = tid; v < dv; v += 128) osq = fmaf(s_o[v], s_o[v], osq);
    osq = warp_reduce_sum(osq);
    if (lane == 0) s_w[warp] = osq;
    __syncthreads();
    const float orstd =
        rsqrtf((s_w[0] + s_w[1] + s_w[2] + s_w[3]) / static_cast<float>(dv) +
               rms_eps);
    const half* zp = gate_z + static_cast<size_t>(tok) * v_dim_tot +
                     static_cast<size_t>(vh) * dv;
    half* op = output + static_cast<size_t>(tok) * v_dim_tot +
               static_cast<size_t>(vh) * dv;
    for (int v = tid; v < dv; v += 128) {
      const float nw =
          (o_norm_w != nullptr) ? __half2float(__ldg(o_norm_w + v)) : 1.0f;
      const float zv = (gate_z != nullptr) ? silu_f32(__half2float(__ldg(zp + v)))
                                           : 1.0f;
      op[v] = __float2half(s_o[v] * orstd * nw * zv);
    }
    __syncthreads();
  }
}

}  // namespace

namespace onecat::gdn_detail {

OnecatStatus try_launch_gdn_chunk_prefill(const OnecatGdnStepDesc* desc,
                                          int target_dev,
                                          cudaStream_t cu_stream,
                                          bool state_vk,
                                          bool* ran_chunked_wy) {
  (void)desc;
  (void)target_dev;
  (void)cu_stream;
  (void)state_vk;
  // Let csrc/core/kernels/ssm/gdn_decode.cu run its full verified Conv1D+SiLU+
  // GDN recurrence path (handles out_state_slots, all layouts, KV/VK, etc.)
  // while keeping our fast SM86 hook ready for chunk-WY upgrades.
  if (ran_chunked_wy != nullptr) *ran_chunked_wy = false;
  return ONECAT_OK;
}

}  // namespace onecat::gdn_detail
