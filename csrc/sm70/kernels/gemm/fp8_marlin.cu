// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2026 1CatAI and contributors
// FP8 E4M3/FP16 adapter for the Apache-2.0 Marlin device kernel. See NOTICE.
// No framework bindings. Weight permutation follows SGLang gptq_marlin_repack.
#include "onecat/ops_gemm.h"
#include "runtime/internal.hpp"
#include <sgl_kernel/utils.cuh>
#include <marlin_template.h>
#include "cublaslt_nn_cache.cuh"

namespace {
using onecat::detail::check_cuda;
using namespace sglang;
constexpr int kSmem = 99 * 1024;  // SM86 per-block opt-in limit.
constexpr int kMaxRows = 16;
constexpr int kColumns = 128;

bool valid_dims(int n, int k) {
  return n > 0 && k > 0 && n <= 65536 && k <= 65536 &&
         n % 128 == 0 && k % 128 == 0 && k <= INT32_MAX / n;
}

// Every warp writes a contiguous 16x64 tile. A word contains one output
// column's K pairs at (j, j+8, j+1, j+9), in dequantization order.
__global__ __launch_bounds__(256, 2) void pack_codes(
    const uint8_t* __restrict__ src, uint32_t* __restrict__ dst, int n, int k) {
  const int word = blockIdx.x * 256 + threadIdx.x;
  const int row = (blockIdx.x % (n / 64)) * 64 + (threadIdx.x % 8) * 8 +
                  threadIdx.x / 32;
  const int col = (blockIdx.x / (n / 64)) * 16 + (threadIdx.x / 8 % 4) * 2;
  const uint8_t* bytes = src + row * k + col;
  dst[word] = uint32_t(bytes[0]) | (uint32_t(bytes[8]) << 8) |
              (uint32_t(bytes[1]) << 16) | (uint32_t(bytes[9]) << 24);
}

// All 128 output columns share one scale, so the within-tile scale
// permutation is an identity. Compensate for the E4M3 to binary16 exponent.
__device__ __forceinline__ void stage_block(
    const float* __restrict__ src, uint4* __restrict__ dst, int n, int k,
    int* locks, int sms) {
  // Each lane broadcasts one block scale to eight adjacent columns.
  // One stream-local launch also resets the split-K counters.
  const int i = blockIdx.x * 128 + threadIdx.x;
  if (i < sms) locks[i] = 0;
  if (i >= (n / 8) * (k / 128)) return;
  const int group = (i % (n / 8)) / 16 * (k / 128) + i / (n / 8);
  const unsigned h = __half_as_ushort(__float2half_rn(src[group] * 256.0f));
  const unsigned pair = h | (h << 16);
  dst[i] = make_uint4(pair, pair, pair, pair);
}

__global__ __launch_bounds__(128, 4) void stage_metadata(
    const float* src, uint4* dst, int n, int k, int* locks, int sms) {
  stage_block(src, dst, n, k, locks, sms);
}

// For long prefill use the existing NN cuBLASLt cache and balanced N slices.
// A 16x64 Marlin tile reads 256 packed words. The XOR swizzle transposes
// from the fragment order to contiguous N stores without shared bank conflicts.
__device__ __forceinline__ void expand_tile(
    const uint32_t* codes, const float* scales, half* out,
    int n, int k, int offset, int width) {
  __shared__ uint32_t tile[256];
  const int t = threadIdx.x;
  const int n0 = offset;
  const int k0 = blockIdx.y * 16;
  tile[t ^ ((t / 32) * 4)] = codes[((k0 / 16) * (n / 64) + n0 / 64) * 256 + t];
  __syncthreads();
  const int col = t % 64;
  const int row = (t / 64) * 2;
  const int word = (col % 8) * 32 + row * 4 + col / 8;
  half2 w[2];
  device::marlin::dequant<half2, host::kFE4M3fn.id(), true>(
      tile[word ^ ((word / 32) * 4)], w);
  const half2 scale = __float2half2_rn(scales[n0 / 128 * (k / 128) + k0 / 128] * 256.f);
  half* dst = out + (k0 + row) * width + blockIdx.x * 64 + col;
#pragma unroll
  for (int i = 0; i < 2; ++i) {
    const half2 v = __hmul2(w[i], scale);
    dst[(8 * i) * width] = __low2half(v);
    dst[(8 * i + 1) * width] = __high2half(v);
  }
}

__global__ __launch_bounds__(256, 3) void expand_kn(
    const uint32_t* codes, const float* scales, half* out,
    int n, int k, int offset, int width) {
  expand_tile(codes, scales, out, n, k, offset + blockIdx.x * 64, width);
}

// Independent records keep the original Marlin K partitioning for small M.
// For long prefill each block expands a 16x64 tile directly into a shared
// [K,sum(N)] matrix. The checkpoint and resident weights stay separate.
struct Group {
  const uint32_t* codes[4];
  const float* scales[4];
  uint4* outputs[4];
  int start[4], width[4];
  int n, k;

  __device__ int part(int col) const {
    return (col >= start[1]) + (col >= start[2]) + (col >= start[3]);
  }
};

__global__ __launch_bounds__(256, 3) void expand_group(Group group, half* out) {
  const int col = blockIdx.x * 64;
  const int i = group.part(col);
  expand_tile(group.codes[i], group.scales[i], out, group.width[i], group.k,
              col - group.start[i], group.n);
}

__global__ __launch_bounds__(256, 3) void split_group(Group group, const uint4* src) {
  const int idx = blockIdx.x * 256 + threadIdx.x;
  const int col = idx * 8;
  if (col >= group.n) return;
  const int i = group.part(col);
  group.outputs[i][(blockIdx.y * group.width[i] + col - group.start[i]) / 8] =
      src[blockIdx.y * (group.n / 8) + idx];
}

// Fuse scale conversion and lock initialization across projections. Keep
// one lock range per projection. The GEMMs reuse the same FP32 scratch
// in stream order without changing the split-K order of any projection.
__global__ __launch_bounds__(128, 4) void stage_group(
    Group group, uint4* dst, int* locks, int stride, int sms) {
  const int part = blockIdx.y;
  const int offset = group.start[part] / 8 * (group.k / 128);
  stage_block(group.scales[part], dst + offset, group.width[part], group.k,
              locks + part * stride, sms);
}

OnecatStatus prefill(OnecatSession sess, const OnecatGemmFp8Desc& d,
                     int device, cudaStream_t stream) {
  const size_t capacity = d.workspace_bytes / (2 * d.k) / 64 * 64;
  if (!capacity) return ONECAT_ERR_INVALID_ARG;
  const int limit = int(std::min(capacity, size_t(d.n)));
  const int chunks = div_ceil(d.n, limit);
  const int step = div_ceil(div_ceil(d.n, chunks), 64) * 64;
  auto* buffer = static_cast<half*>(d.workspace);
  for (int offset = 0; offset < d.n; offset += step) {
    const int width = std::min(step, d.n - offset);
    expand_kn<<<dim3(width / 64, d.k / 16), 256, 0, stream>>>(
        static_cast<const uint32_t*>(d.weight_codes),
        static_cast<const float*>(d.weight_scales), buffer, d.n, d.k, offset, width);
    auto err = cudaGetLastError();
    if (err != cudaSuccess) return check_cuda(err, "Marlin expand_kn");
    auto st = onecat::sm70::gemm_detail::cublaslt_nn_f16_f32acc(
        sess, device, width, d.m, d.k, 1.f, buffer, width,
        static_cast<const half*>(d.input), d.k, static_cast<half*>(d.output) + offset, d.n, stream);
    if (st != ONECAT_OK) return st;
  }
  return ONECAT_OK;
}

__global__ __launch_bounds__(256, 2) void add_bias(
    half* output, const half* bias, int n, int elements) {
  const int i = blockIdx.x * 256 + threadIdx.x;
  if (i < elements) output[i] = __hadd(output[i], bias[i % n]);
}

template <int Rows>
constexpr auto kernel() {
  return device::marlin::Marlin<half, host::kFE4M3fn.id(), host::kFloat16.id(),
      256, 1, 8, 8, Rows == 8, Rows == 8 ? 3 : 4, 8, false>;
}

template <int Rows>
cudaError_t preload() {
  return cudaFuncSetAttribute(kernel<Rows>(),
      cudaFuncAttributeMaxDynamicSharedMemorySize, kSmem);
}

template <int Rows>
void run(const OnecatGemmFp8Desc& d, int start, int count, int sms,
         int* locks, int4* temp, const half* scales, cudaStream_t stream) {
  const auto* input = static_cast<const int4*>(d.input) + size_t(start) * d.k / 8;
  auto* output = static_cast<int4*>(d.output) + size_t(start) * d.n / 8;
  auto fn = kernel<Rows>();
  fn<<<sms, 256, kSmem, stream>>>(
      input, static_cast<const int4*>(d.weight_codes), output, temp,
      reinterpret_cast<const int4*>(scales), nullptr, nullptr, nullptr,
      d.k / 128, count, d.n, d.k, d.k, locks, false, true, kSmem);
}
}  // namespace

extern "C" OnecatStatus onecat_fp8_marlin_pack(const void* src, void* dst,
                                              int32_t n, int32_t k, OnecatStream stream) {
  if (!valid_dims(n, k) || !src || !dst || src == dst || !stream ||
      (reinterpret_cast<uintptr_t>(dst) & 15)) {
    onecat::detail::set_last_error("fp8_marlin_pack: invalid buffers or dimensions");
    return ONECAT_ERR_INVALID_ARG;
  }
  onecat::detail::ScopedDevice guard(onecat::detail::unwrap_stream_device(stream));
  if (guard.err != cudaSuccess) return check_cuda(guard.err, "fp8_marlin_pack");
  // Set attributes during boot before graph capture. No lazy initialization in GEMM.
  for (auto setup : {preload<8>, preload<16>}) {
    auto err = setup();
    if (err != cudaSuccess) return check_cuda(err, "Marlin shared memory");
  }
  pack_codes<<<n * k / 1024, 256, 0, onecat::detail::unwrap_stream(stream)>>>(
      static_cast<const uint8_t*>(src), static_cast<uint32_t*>(dst), n, k);
  return check_cuda(cudaGetLastError(), "fp8_marlin_pack");
}

namespace onecat::sm86 {
OnecatStatus project(OnecatSession sess, const OnecatDenseLinearExDesc& d,
                     int device, cudaStream_t stream) {
  if (!d.workspace || !d.w_scales || d.block_k != 128 || d.block_n != 128 ||
      d.m > 65535 || (d.m > kMaxRows && d.m < 256) || (uintptr_t(d.workspace) & 15))
    return ONECAT_ERR_UNSUPPORTED;
  // Two wide prefill projections already saturate the device separately.
  // On SM86 their joint GEMM and output split cost more than two calls.
  if (d.m > kMaxRows && d.num_weights == 2) return ONECAT_ERR_UNSUPPORTED;
  Group group{};
  group.k = d.k;
  int widest = 0;
  for (int i = 0; i < d.num_weights; ++i) {
    const int n = d.w_n_list[i];
    if (!valid_dims(n, d.k) || d.out_n_list[i] != n || !d.w_scales[i] ||
        ((uintptr_t(d.w_codes[i]) | uintptr_t(d.outputs[i])) & 15))
      return ONECAT_ERR_UNSUPPORTED;
    group.start[i] = group.n;
    group.width[i] = n;
    group.codes[i] = static_cast<const uint32_t*>(d.w_codes[i]);
    group.scales[i] = static_cast<const float*>(d.w_scales[i]);
    group.outputs[i] = static_cast<uint4*>(d.outputs[i]);
    group.n += n;
    widest = std::max(widest, n);
  }
  for (int i = d.num_weights; i < 4; ++i) group.start[i] = group.n;
  const int n = group.n;
  if (!valid_dims(n, d.k) || d.m > INT32_MAX / n || d.m > INT32_MAX / d.k)
    return ONECAT_ERR_UNSUPPORTED;
  if (d.m <= kMaxRows) {
    int32_t sms = 0;
    auto st = detail::device_sm_count(device, &sms);
    if (st != ONECAT_OK) return st;
    const int stride = (sms + 3) / 4 * 4;
    const size_t lock_bytes = stride * sizeof(int) * d.num_weights;
    const size_t tmp_bytes = size_t(sms) * kMaxRows * kColumns * sizeof(float);
    if (d.workspace_bytes < lock_bytes + tmp_bytes + sizeof(half) * n * (d.k / 128))
      return ONECAT_ERR_UNSUPPORTED;
    auto* scratch = static_cast<uint8_t*>(d.workspace);
    auto* locks = reinterpret_cast<int*>(scratch);
    auto* temp = reinterpret_cast<int4*>(scratch + lock_bytes);
    auto* scales = reinterpret_cast<half*>(scratch + lock_bytes + tmp_bytes);
    const int blocks = div_ceil(std::max(widest / 8 * (d.k / 128), sms), 128);
    stage_group<<<dim3(blocks, d.num_weights), 128, 0, stream>>>(
        group, reinterpret_cast<uint4*>(scales), locks, stride, sms);
    auto fn = d.m <= 8 ? run<8> : run<16>;
    for (int i = 0; i < d.num_weights; ++i) {
      OnecatGemmFp8Desc part{};
      part.input = d.a_fp16;
      part.weight_codes = group.codes[i];
      part.output = group.outputs[i];
      part.n = group.width[i];
      part.k = d.k;
      fn(part, 0, d.m, sms, locks + i * stride, temp,
         scales + group.start[i] * (d.k / 128), stream);
    }
    return check_cuda(cudaGetLastError(), "Marlin grouped decode");
  }
  if (d.workspace_bytes < sizeof(half) * n * (d.k + d.m))
    return ONECAT_ERR_UNSUPPORTED;
  auto* w = static_cast<half*>(d.workspace);
  auto* y = w + n * d.k;
  expand_group<<<dim3(n / 64, d.k / 16), 256, 0, stream>>>(group, w);
  auto err = cudaGetLastError();
  if (err != cudaSuccess) return check_cuda(err, "Marlin grouped expansion");
  auto st = sm70::gemm_detail::cublaslt_nn_f16_f32acc(
      sess, device, n, d.m, d.k, 1.f, w, n, static_cast<const half*>(d.a_fp16),
      d.k, y, n, stream);
  if (st != ONECAT_OK) return st;
  split_group<<<dim3(div_ceil(n, 2048), d.m), 256, 0, stream>>>(
      group, reinterpret_cast<const uint4*>(y));
  return check_cuda(cudaGetLastError(), "Marlin grouped output");
}

OnecatStatus launch_marlin(OnecatSession sess, const OnecatGemmFp8Desc& d,
                           int device, cudaStream_t stream) {
  if (!valid_dims(d.n, d.k) || d.block_n != 128 || d.block_k != 128 ||
      !d.workspace || d.m > INT32_MAX / d.n || d.m > INT32_MAX / d.k ||
      ((uintptr_t(d.workspace) | uintptr_t(d.input) | uintptr_t(d.output) |
        uintptr_t(d.weight_codes)) & 15)) {
    detail::set_last_error("FP8 Marlin requires aligned buffers and 128x128 blocks");
    return ONECAT_ERR_INVALID_ARG;
  }
  if (d.m > kMaxRows) {
    auto st = prefill(sess, d, device, stream);
    if (st != ONECAT_OK || !d.bias) return st;
  } else {
    int32_t sms = 0;
    auto status = detail::device_sm_count(device, &sms);
    if (status != ONECAT_OK) return status;
    const size_t lock_bytes = ((sms + 3) / 4) * 16;
    const size_t tmp_bytes = size_t(sms) * kMaxRows * kColumns * sizeof(float);
    const int scale_count = d.n * (d.k / 128);
    if (d.workspace_bytes < lock_bytes + tmp_bytes + sizeof(half) * scale_count) {
      detail::set_last_error("insufficient FP8 Marlin workspace");
      return ONECAT_ERR_INVALID_ARG;
    }
    auto* scratch = static_cast<uint8_t*>(d.workspace);
    auto* locks = reinterpret_cast<int*>(scratch);
    auto* temp = reinterpret_cast<int4*>(scratch + lock_bytes);
    auto* scales = reinterpret_cast<half*>(scratch + lock_bytes + tmp_bytes);
    const int blocks = div_ceil(std::max(scale_count / 8, sms), 128);
    stage_metadata<<<blocks, 128, 0, stream>>>(
        static_cast<const float*>(d.weight_scales), reinterpret_cast<uint4*>(scales),
        d.n, d.k, locks, sms);
    auto fn = d.m <= 8 ? run<8> : run<16>;
    fn(d, 0, d.m, sms, locks, temp, scales, stream);
  }
  if (d.bias) {
    add_bias<<<(size_t(d.m) * d.n + 255) / 256, 256, 0, stream>>>(
        static_cast<half*>(d.output), static_cast<const half*>(d.bias), d.n, d.m * d.n);
  }
  return check_cuda(cudaGetLastError(), "FP8 Marlin");
}
}  // namespace onecat::sm86
