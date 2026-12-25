// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// 1CatRT — Portable L2 Independent Hyper-Connections (iHC) Init, Pre+Norm, Post.
// STRICT HYGIENE: Zero Torch / ATen / c10 / Python. Zero env lookups. lmem == 0.

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cmath>
#include <cstdint>

#include "onecat/ops_norm_quant.h"
#include "runtime/internal.hpp"

namespace {

__device__ __forceinline__ float ihc_sigmoid_f32(float x) {
  return 1.0f / (1.0f + expf(-x));
}

__device__ __forceinline__ float warp_sum_f32(float v) {
  v += __shfl_xor_sync(0xFFFFFFFFu, v, 16);
  v += __shfl_xor_sync(0xFFFFFFFFu, v, 8);
  v += __shfl_xor_sync(0xFFFFFFFFu, v, 4);
  v += __shfl_xor_sync(0xFFFFFFFFu, v, 2);
  v += __shfl_xor_sync(0xFFFFFFFFu, v, 1);
  return v;
}

__global__ __launch_bounds__(256, 4) void ihc_init_fp16_kernel(
    const __half* __restrict__ embed, __half* __restrict__ streams,
    int32_t num_tokens, int32_t hidden_size, int32_t hc_mult) {
  const int32_t tok = static_cast<int32_t>(blockIdx.x);
  if (tok >= num_tokens) return;
  const int32_t h8 = hidden_size >> 3;
  const auto* src =
      reinterpret_cast<const uint4*>(embed + static_cast<int64_t>(tok) * hidden_size);
  for (int32_t i = static_cast<int32_t>(threadIdx.x); i < h8;
       i += static_cast<int32_t>(blockDim.x)) {
    const uint4 v = __ldg(src + i);
    for (int32_t c = 0; c < hc_mult; ++c) {
      auto* dst = reinterpret_cast<uint4*>(
          streams + (static_cast<int64_t>(tok) * hc_mult + c) * hidden_size);
      dst[i] = v;
    }
  }
}

// One CTA (256 threads = 8 warps) per token computes RMS of flattened [hc_mult * H],
// dots with fn_weight [has_post ? 2*hc_mult : hc_mult, hc_mult*H] (FP32),
// computes pre[hc_mult] and optional post[hc_mult], collapses streams -> out_fp16,
// and optionally applies trailing RMSNorm(norm_w, block_norm_eps).
template <int32_t HcMult, bool HasPost, bool FuseNorm>
__global__ __launch_bounds__(256, 2) void ihc_pre_fp16_kernel(
    const __half* __restrict__ streams, const float* __restrict__ fn_weight_fp32,
    const float* __restrict__ scale_fp32, const float* __restrict__ base_fp32,
    const __half* __restrict__ norm_w_fp16, __half* __restrict__ out_fp16,
    float* __restrict__ out_post_fp32, int32_t num_tokens, int32_t hidden_size,
    float magnitude, float hc_eps, float norm_eps, float block_norm_eps) {
  const int32_t tok = static_cast<int32_t>(blockIdx.x);
  if (tok >= num_tokens) return;

  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t warp = tid >> 5;
  const int32_t lane = tid & 31;
  const int32_t k_total = HcMult * hidden_size;
  const __half* x_row = streams + static_cast<int64_t>(tok) * k_total;

  float sq = 0.0f;
  float pre_dot[HcMult];
  float post_dot[HcMult];
  #pragma unroll
  for (int32_t c = 0; c < HcMult; ++c) {
    pre_dot[c] = 0.0f;
    post_dot[c] = 0.0f;
  }

  for (int32_t k = tid * 2; k < k_total; k += 512) {
    const half2 xh = __ldg(reinterpret_cast<const half2*>(x_row + k));
    const float2 xf = __half22float2(xh);
    sq += xf.x * xf.x + xf.y * xf.y;
    #pragma unroll
    for (int32_t c = 0; c < HcMult; ++c) {
      const float2 wf = __ldg(reinterpret_cast<const float2*>(
          fn_weight_fp32 + static_cast<int64_t>(c) * k_total + k));
      pre_dot[c] += wf.x * xf.x + wf.y * xf.y;
    }
    if constexpr (HasPost) {
      #pragma unroll
      for (int32_t c = 0; c < HcMult; ++c) {
        const float2 wf = __ldg(reinterpret_cast<const float2*>(
            fn_weight_fp32 + static_cast<int64_t>(HcMult + c) * k_total + k));
        post_dot[c] += wf.x * xf.x + wf.y * xf.y;
      }
    }
  }

  __shared__ float s_sq[8];
  __shared__ float s_pre[8][HcMult];
  __shared__ float s_post[8][HcMult];

  sq = warp_sum_f32(sq);
  if (lane == 0) s_sq[warp] = sq;
  #pragma unroll
  for (int32_t c = 0; c < HcMult; ++c) {
    float v = warp_sum_f32(pre_dot[c]);
    if (lane == 0) s_pre[warp][c] = v;
    if constexpr (HasPost) {
      float pv = warp_sum_f32(post_dot[c]);
      if (lane == 0) s_post[warp][c] = pv;
    }
  }
  __syncthreads();

  __shared__ float s_pre_gate[HcMult];
  if (warp == 0) {
    float tot_sq = (lane < 8) ? s_sq[lane] : 0.0f;
    tot_sq = warp_sum_f32(tot_sq);
    const float inv_rms = rsqrtf(tot_sq / static_cast<float>(k_total) + norm_eps);
    const float pre_scale = __ldg(scale_fp32 + 0);
    const float post_scale = HasPost ? __ldg(scale_fp32 + 1) : 0.0f;
    #pragma unroll
    for (int32_t c = 0; c < HcMult; ++c) {
      float pm = (lane < 8) ? s_pre[lane][c] : 0.0f;
      pm = warp_sum_f32(pm);
      if (lane == 0) {
        const float b = __ldg(base_fp32 + c);
        s_pre_gate[c] = ihc_sigmoid_f32(pm * inv_rms * pre_scale + b) + hc_eps;
      }
      if constexpr (HasPost) {
        float qm = (lane < 8) ? s_post[lane][c] : 0.0f;
        qm = warp_sum_f32(qm);
        if (lane == 0) {
          const float pb = __ldg(base_fp32 + HcMult + c);
          out_post_fp32[static_cast<int64_t>(tok) * HcMult + c] =
              magnitude * ihc_sigmoid_f32(qm * inv_rms * post_scale + pb) + hc_eps;
        }
      }
    }
  }
  __syncthreads();

  float g[HcMult];
  #pragma unroll
  for (int32_t c = 0; c < HcMult; ++c) {
    g[c] = s_pre_gate[c];
  }

  __half* out_row = out_fp16 + static_cast<int64_t>(tok) * hidden_size;
  if constexpr (!FuseNorm) {
    for (int32_t d = tid * 2; d < hidden_size; d += 512) {
      float a0 = 0.0f;
      float a1 = 0.0f;
      #pragma unroll
      for (int32_t c = 0; c < HcMult; ++c) {
        const float2 xf = __half22float2(
            __ldg(reinterpret_cast<const half2*>(x_row + c * hidden_size + d)));
        a0 += g[c] * xf.x;
        a1 += g[c] * xf.y;
      }
      *reinterpret_cast<half2*>(out_row + d) = __floats2half2_rn(a0, a1);
    }
  } else {
    float csq = 0.0f;
    for (int32_t d = tid * 2; d < hidden_size; d += 512) {
      float a0 = 0.0f;
      float a1 = 0.0f;
      #pragma unroll
      for (int32_t c = 0; c < HcMult; ++c) {
        const float2 xf = __half22float2(
            __ldg(reinterpret_cast<const half2*>(x_row + c * hidden_size + d)));
        a0 += g[c] * xf.x;
        a1 += g[c] * xf.y;
      }
      // Round collapsed sum to FP16 first to match non-fused pre -> RMSNorm semantics.
      const half2 ch = __floats2half2_rn(a0, a1);
      const float2 cf = __half22float2(ch);
      csq += cf.x * cf.x + cf.y * cf.y;
      *reinterpret_cast<half2*>(out_row + d) = ch;
    }
    csq = warp_sum_f32(csq);
    if (lane == 0) s_sq[warp] = csq;
    __syncthreads();
    __shared__ float s_inv_blk;
    if (warp == 0) {
      float tot = (lane < 8) ? s_sq[lane] : 0.0f;
      tot = warp_sum_f32(tot);
      if (lane == 0) {
        s_inv_blk = rsqrtf(tot / static_cast<float>(hidden_size) + block_norm_eps);
      }
    }
    __syncthreads();
    const float inv_blk = s_inv_blk;
    for (int32_t d = tid * 2; d < hidden_size; d += 512) {
      const float2 cf = __half22float2(*reinterpret_cast<const half2*>(out_row + d));
      const float2 wf = __half22float2(
          __ldg(reinterpret_cast<const half2*>(norm_w_fp16 + d)));
      *reinterpret_cast<half2*>(out_row + d) =
          __floats2half2_rn(cf.x * inv_blk * wf.x, cf.y * inv_blk * wf.y);
    }
  }
}

template <int32_t HcMult>
__global__ __launch_bounds__(256, 4) void ihc_post_fp16_kernel(
    const __half* __restrict__ block_out, const float* __restrict__ post_fp32,
    __half* __restrict__ streams_inout, int32_t num_tokens, int32_t hidden_size) {
  const int32_t tok = static_cast<int32_t>(blockIdx.x);
  if (tok >= num_tokens) return;
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  float g[HcMult];
  #pragma unroll
  for (int32_t c = 0; c < HcMult; ++c) {
    g[c] = __ldg(post_fp32 + static_cast<int64_t>(tok) * HcMult + c);
  }
  const __half* x_row = block_out + static_cast<int64_t>(tok) * hidden_size;
  __half* s_row = streams_inout + static_cast<int64_t>(tok) * HcMult * hidden_size;
  for (int32_t d = tid * 2; d < hidden_size; d += 512) {
    const float2 xf = __half22float2(__ldg(reinterpret_cast<const half2*>(x_row + d)));
    #pragma unroll
    for (int32_t c = 0; c < HcMult; ++c) {
      half2* dst = reinterpret_cast<half2*>(s_row + c * hidden_size + d);
      const float2 rf = __half22float2(*dst);
      *dst = __floats2half2_rn(rf.x + g[c] * xf.x, rf.y + g[c] * xf.y);
    }
  }
}

}  // namespace

extern "C" OnecatStatus onecat_ihc_init_fp16(const void* embed_fp16,
                                             void* streams_fp16,
                                             int32_t num_tokens,
                                             int32_t hidden_size,
                                             int32_t hc_mult,
                                             OnecatStream stream) {
  if (num_tokens <= 0) return ONECAT_OK;
  if (embed_fp16 == nullptr || streams_fp16 == nullptr || hidden_size <= 0 ||
      (hidden_size & 7) != 0 || hc_mult <= 0 || hc_mult > 8) {
    onecat::detail::set_last_error("onecat_ihc_init_fp16: invalid args");
    return ONECAT_ERR_INVALID_ARG;
  }
  onecat::detail::ScopedDevice dev_guard(onecat::detail::unwrap_stream_device(stream));
  if (dev_guard.err != cudaSuccess) {
    return onecat::detail::check_cuda(dev_guard.err, __FILE__, __LINE__);
  }
  ihc_init_fp16_kernel<<<static_cast<unsigned int>(num_tokens), 256, 0,
                         onecat::detail::unwrap_stream(stream)>>>(
      static_cast<const __half*>(embed_fp16), static_cast<__half*>(streams_fp16),
      num_tokens, hidden_size, hc_mult);
  return onecat::detail::check_cuda(cudaGetLastError(), __FILE__, __LINE__);
}

extern "C" OnecatStatus onecat_ihc_pre_fp16(const OnecatIhcPreDesc* desc,
                                            OnecatStream stream) {
  if (desc == nullptr) {
    onecat::detail::set_last_error("onecat_ihc_pre_fp16: null desc");
    return ONECAT_ERR_INVALID_ARG;
  }
  if (desc->num_tokens <= 0) return ONECAT_OK;
  if (desc->streams_fp16 == nullptr || desc->fn_weight_fp32 == nullptr ||
      desc->scale_fp32 == nullptr || desc->base_fp32 == nullptr ||
      desc->out_fp16 == nullptr || desc->hidden_size <= 0 ||
      (desc->hidden_size & 1) != 0 || desc->hc_mult != 4) {
    onecat::detail::set_last_error("onecat_ihc_pre_fp16: invalid args");
    return ONECAT_ERR_INVALID_ARG;
  }
  if (desc->has_post && desc->out_post_fp32 == nullptr) {
    onecat::detail::set_last_error("onecat_ihc_pre_fp16: null out_post_fp32");
    return ONECAT_ERR_INVALID_ARG;
  }
  onecat::detail::ScopedDevice dev_guard(onecat::detail::unwrap_stream_device(stream));
  if (dev_guard.err != cudaSuccess) {
    return onecat::detail::check_cuda(dev_guard.err, __FILE__, __LINE__);
  }
  cudaStream_t cu_stream = onecat::detail::unwrap_stream(stream);
  const bool fuse_norm = (desc->norm_w_fp16 != nullptr);
  const unsigned int grid = static_cast<unsigned int>(desc->num_tokens);
  if (desc->has_post && fuse_norm) {
    ihc_pre_fp16_kernel<4, true, true><<<grid, 256, 0, cu_stream>>>(
        static_cast<const __half*>(desc->streams_fp16), desc->fn_weight_fp32,
        desc->scale_fp32, desc->base_fp32,
        static_cast<const __half*>(desc->norm_w_fp16),
        static_cast<__half*>(desc->out_fp16), desc->out_post_fp32,
        desc->num_tokens, desc->hidden_size, desc->magnitude, desc->hc_eps,
        desc->norm_eps, desc->block_norm_eps);
  } else if (desc->has_post && !fuse_norm) {
    ihc_pre_fp16_kernel<4, true, false><<<grid, 256, 0, cu_stream>>>(
        static_cast<const __half*>(desc->streams_fp16), desc->fn_weight_fp32,
        desc->scale_fp32, desc->base_fp32, nullptr,
        static_cast<__half*>(desc->out_fp16), desc->out_post_fp32,
        desc->num_tokens, desc->hidden_size, desc->magnitude, desc->hc_eps,
        desc->norm_eps, desc->block_norm_eps);
  } else if (!desc->has_post && fuse_norm) {
    ihc_pre_fp16_kernel<4, false, true><<<grid, 256, 0, cu_stream>>>(
        static_cast<const __half*>(desc->streams_fp16), desc->fn_weight_fp32,
        desc->scale_fp32, desc->base_fp32,
        static_cast<const __half*>(desc->norm_w_fp16),
        static_cast<__half*>(desc->out_fp16), nullptr, desc->num_tokens,
        desc->hidden_size, desc->magnitude, desc->hc_eps, desc->norm_eps,
        desc->block_norm_eps);
  } else {
    ihc_pre_fp16_kernel<4, false, false><<<grid, 256, 0, cu_stream>>>(
        static_cast<const __half*>(desc->streams_fp16), desc->fn_weight_fp32,
        desc->scale_fp32, desc->base_fp32, nullptr,
        static_cast<__half*>(desc->out_fp16), nullptr, desc->num_tokens,
        desc->hidden_size, desc->magnitude, desc->hc_eps, desc->norm_eps,
        desc->block_norm_eps);
  }
  return onecat::detail::check_cuda(cudaGetLastError(), __FILE__, __LINE__);
}

extern "C" OnecatStatus onecat_ihc_post_fp16(const OnecatIhcPostDesc* desc,
                                             OnecatStream stream) {
  if (desc == nullptr) {
    onecat::detail::set_last_error("onecat_ihc_post_fp16: null desc");
    return ONECAT_ERR_INVALID_ARG;
  }
  if (desc->num_tokens <= 0) return ONECAT_OK;
  if (desc->block_out_fp16 == nullptr || desc->post_fp32 == nullptr ||
      desc->streams_inout_fp16 == nullptr || desc->hidden_size <= 0 ||
      (desc->hidden_size & 1) != 0 || desc->hc_mult != 4) {
    onecat::detail::set_last_error("onecat_ihc_post_fp16: invalid args");
    return ONECAT_ERR_INVALID_ARG;
  }
  onecat::detail::ScopedDevice dev_guard(onecat::detail::unwrap_stream_device(stream));
  if (dev_guard.err != cudaSuccess) {
    return onecat::detail::check_cuda(dev_guard.err, __FILE__, __LINE__);
  }
  ihc_post_fp16_kernel<4><<<static_cast<unsigned int>(desc->num_tokens), 256, 0,
                            onecat::detail::unwrap_stream(stream)>>>(
      static_cast<const __half*>(desc->block_out_fp16), desc->post_fp32,
      static_cast<__half*>(desc->streams_inout_fp16), desc->num_tokens,
      desc->hidden_size);
  return onecat::detail::check_cuda(cudaGetLastError(), __FILE__, __LINE__);
}

__global__ __launch_bounds__(256, 4) void channel_gate_add_fp16_kernel(
    __half* __restrict__ dst_inout, const __half* __restrict__ src,
    const float* __restrict__ gate0, const float* __restrict__ gate1,
    const float* __restrict__ gate2, int32_t batch_size, int32_t block_width,
    int32_t hidden_size) {
  const int32_t b = static_cast<int32_t>(blockIdx.x);
  if (b >= batch_size) return;
  const __half* s_row = src + static_cast<int64_t>(b) * hidden_size;
  __half* d_base = dst_inout + static_cast<int64_t>(b) * block_width * hidden_size;
  for (int32_t d = static_cast<int32_t>(threadIdx.x); d < hidden_size; d += 256) {
    const float sv = __half2float(__ldg(s_row + d));
    if (gate0 != nullptr && block_width > 0) {
      const float cur = __half2float(d_base[d]);
      d_base[d] = __float2half_rn(cur + __ldg(gate0 + d) * sv);
    }
    if (gate1 != nullptr && block_width > 1) {
      __half* p1 = d_base + hidden_size + d;
      *p1 = __float2half_rn(__half2float(*p1) + __ldg(gate1 + d) * sv);
    }
    if (gate2 != nullptr && block_width > 2) {
      __half* p2 = d_base + 2 * static_cast<int64_t>(hidden_size) + d;
      *p2 = __float2half_rn(__half2float(*p2) + __ldg(gate2 + d) * sv);
    }
  }
}

extern "C" OnecatStatus onecat_channel_gate_add_fp16(
    const OnecatChannelGateAddDesc* desc, OnecatStream stream) {
  if (desc == nullptr) {
    onecat::detail::set_last_error("onecat_channel_gate_add_fp16: null desc");
    return ONECAT_ERR_INVALID_ARG;
  }
  if (desc->batch_size <= 0) return ONECAT_OK;
  if (desc->dst_inout_fp16 == nullptr || desc->src_fp16 == nullptr ||
      desc->block_width <= 0 || desc->hidden_size <= 0) {
    onecat::detail::set_last_error("onecat_channel_gate_add_fp16: invalid args");
    return ONECAT_ERR_INVALID_ARG;
  }
  onecat::detail::ScopedDevice dev_guard(onecat::detail::unwrap_stream_device(stream));
  if (dev_guard.err != cudaSuccess) {
    return onecat::detail::check_cuda(dev_guard.err, __FILE__, __LINE__);
  }
  channel_gate_add_fp16_kernel<<<static_cast<unsigned int>(desc->batch_size), 256, 0,
                                 onecat::detail::unwrap_stream(stream)>>>(
      static_cast<__half*>(desc->dst_inout_fp16),
      static_cast<const __half*>(desc->src_fp16), desc->gate0_fp32,
      desc->gate1_fp32, desc->gate2_fp32, desc->batch_size, desc->block_width,
      desc->hidden_size);
  return onecat::detail::check_cuda(cudaGetLastError(), __FILE__, __LINE__);
}
