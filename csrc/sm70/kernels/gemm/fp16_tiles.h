// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// Dense FP16 products of some dozen to a thousand rows (fp16_tiles.cu), which
// onecat_gemm_fp16 takes where they are faster than cuBLASLt's.
#pragma once

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstddef>

#include "onecat/runtime.h"

namespace onecat::sm70::fp16_tiles {

// c [m, n] = alpha * a [m, k] * w [n, k]^T, summed in FP32.
struct Product {
  const __half* a = nullptr;
  const __half* w = nullptr;
  void* c = nullptr;
  int m = 0, n = 0, k = 0;
  bool fp32 = false;  // `c`, FP16 if not
  float alpha = 1.0f;
  void* sums = nullptr;  // room for partial sums, which narrow products need
  size_t sums_bytes = 0;
};

// By estimates for a V100-SXM2. False for what the kernel does not take.
bool faster_than_library(const Product& p);
OnecatStatus launch(const Product& p, cudaStream_t stream, const char* name);

}  // namespace onecat::sm70::fp16_tiles
