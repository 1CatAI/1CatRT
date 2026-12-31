// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// 1CatRT — Portable L2 Strided-Batched FP16 GEMM (cuBLAS TensorCore, FP32 accumulate).
// STRICT HYGIENE: Zero Torch / ATen / c10 / Python. Zero env lookups. lmem == 0.

#include <cublas_v2.h>
#include <cuda_fp16.h>

#include "onecat/ops_gemm.h"
#include "runtime/internal.hpp"

extern "C" OnecatStatus onecat_gemm_fp16_strided_batched_ex(
    OnecatSession sess, const OnecatGemmFp16StridedBatchedExDesc* desc,
    OnecatStream stream) {
  if (sess == nullptr || desc == nullptr) {
    onecat::detail::set_last_error(
        "onecat_gemm_fp16_strided_batched_ex: null session or desc");
    return ONECAT_ERR_INVALID_ARG;
  }
  if (desc->batch_count <= 0 || desc->m <= 0 || desc->n <= 0 || desc->k <= 0) {
    return ONECAT_OK;
  }
  if (desc->a == nullptr || desc->b == nullptr || desc->c == nullptr) {
    onecat::detail::set_last_error(
        "onecat_gemm_fp16_strided_batched_ex: null tensor pointer");
    return ONECAT_ERR_INVALID_ARG;
  }
  onecat::detail::ScopedDevice dev_guard(onecat::detail::unwrap_device(sess));
  if (dev_guard.err != cudaSuccess) {
    return onecat::detail::check_cuda(dev_guard.err, __FILE__, __LINE__);
  }

  cublasHandle_t handle = onecat::detail::unwrap_cublas(sess);
  cudaStream_t cu_stream = onecat::detail::unwrap_stream(stream);
  ONECAT_CUBLAS_CHECK(cublasSetStream(handle, cu_stream));

  // Row-major C[m, n] = alpha * op(A)[m, k] * op(B)[k, n] + beta * C[m, n]
  // maps to column-major C^T[n, m] = alpha * op(B)^T[n, k] * op(A)^T[k, m] + beta * C^T.
  const cublasOperation_t op_b = desc->trans_b ? CUBLAS_OP_T : CUBLAS_OP_N;
  const cublasOperation_t op_a = desc->trans_a ? CUBLAS_OP_T : CUBLAS_OP_N;
  const int32_t ldb = (desc->ldb > 0) ? desc->ldb : (desc->trans_b ? desc->k : desc->n);
  const int32_t lda = (desc->lda > 0) ? desc->lda : (desc->trans_a ? desc->m : desc->k);
  const int32_t ldc = (desc->ldc > 0) ? desc->ldc : desc->n;

  const float alpha = desc->alpha;
  const float beta = desc->beta;
  const cudaDataType_t c_type = desc->out_fp32 ? CUDA_R_32F : CUDA_R_16F;

  ONECAT_CUBLAS_CHECK(cublasGemmStridedBatchedEx(
      handle, op_b, op_a, desc->n, desc->m, desc->k, &alpha, desc->b,
      CUDA_R_16F, ldb, static_cast<long long>(desc->stride_b), desc->a,
      CUDA_R_16F, lda, static_cast<long long>(desc->stride_a), &beta, desc->c,
      c_type, ldc, static_cast<long long>(desc->stride_c), desc->batch_count,
      CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
  return ONECAT_OK;
}
