// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2026 1CatAI and contributors
#pragma once

#include <cuda_fp16.h>

namespace onecat::sm86::tc {
using Word = unsigned;
__device__ __forceinline__ Word addr(const void* p) {
  return static_cast<Word>(__cvta_generic_to_shared(p));
}

__device__ __forceinline__ void copy16(Word dst, const void* src, int bytes) {
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;"
               :: "r"(dst), "l"(src), "r"(bytes) : "memory");
}

template <bool Transpose>
__device__ __forceinline__ uint4 load4(Word p) {
  uint4 x;
  if constexpr (Transpose) {
    asm volatile("ldmatrix.sync.aligned.x4.trans.m8n8.shared.b16 {%0,%1,%2,%3}, [%4];"
                 : "=r"(x.x), "=r"(x.y), "=r"(x.z), "=r"(x.w) : "r"(p));
  } else {
    asm volatile("ldmatrix.sync.aligned.x4.m8n8.shared.b16 {%0,%1,%2,%3}, [%4];"
                 : "=r"(x.x), "=r"(x.y), "=r"(x.z), "=r"(x.w) : "r"(p));
  }
  return x;
}

__device__ __forceinline__ void mma(float4& acc, uint4 a, Word b0, Word b1) {
  asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
               "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
               : "+f"(acc.x), "+f"(acc.y), "+f"(acc.z), "+f"(acc.w)
               : "r"(a.x), "r"(a.y), "r"(a.z), "r"(a.w), "r"(b0), "r"(b1));
}

__device__ __forceinline__ Word transpose_pair(float a, float b) {
  const half2 h = __floats2half2_rn(a, b);
  Word r;
  asm("movmatrix.sync.aligned.m8n8.trans.b16 %0, %1;"
      : "=r"(r) : "r"(__half_as_ushort(h.x) | (Word(__half_as_ushort(h.y)) << 16)));
  return r;
}
}  // namespace onecat::sm86::tc
