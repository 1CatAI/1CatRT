// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2026 1CatAI and contributors
#pragma once

// Only the CUDA types needed by the pinned Marlin device headers.
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>
#include <cstdint>
#include <type_traits>
namespace sglang {
__host__ __device__ constexpr int div_ceil(int x, int y) { return (x + y - 1) / y; }
using fp16_t = half;
using fp16x2_t = half2;
using bf16_t = nv_bfloat16;
using bf16x2_t = nv_bfloat162;
}  // namespace sglang
