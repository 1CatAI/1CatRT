// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// 1CatRT V2 — SM86 Native Kernel Numerical Parity & Bandwidth Roofline CTest.

#include "onecat/ops_attention.h"
#include "onecat/ops_gemm.h"
#include "onecat/ops_moe.h"
#include "onecat/ops_norm_quant.h"
#include "onecat/ops_ssm.h"
#include "onecat/runtime.h"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <chrono>
#include <vector>

#define CHECK_OK(expr)                                                    \
  do {                                                                    \
    OnecatStatus _st = (expr);                                            \
    if (_st != ONECAT_OK) {                                               \
      std::fprintf(stderr, "FAIL %s:%d: %s -> %d (%s)\n", __FILE__,       \
                   __LINE__, #expr, int(_st), onecat_last_error()); \
      std::exit(1);                                                       \
    }                                                                     \
  } while (0)

#define CHECK_CUDA(expr)                                            \
  do {                                                              \
    cudaError_t _e = (expr);                                        \
    if (_e != cudaSuccess) {                                        \
      std::fprintf(stderr, "CUDA FAIL %s:%d: %s -> %s\n", __FILE__, \
                   __LINE__, #expr, cudaGetErrorString(_e));        \
      std::exit(1);                                                 \
    }                                                               \
  } while (0)

static uint8_t f32_to_fp8_e4m3(float x) {
  // Exact simple encoder for small test values (powers/halves in [-8, 8])
  if (x == 0.0f) return 0;
  uint8_t s = (x < 0.0f) ? 0x80u : 0u;
  float ax = std::fabs(x);
  int exp = 0;
  float m = std::frexp(ax, &exp);  // ax = m * 2^exp, m in [0.5, 1)
  int e_bias = (exp - 1) + 7;
  if (e_bias <= 0) return 0;
  if (e_bias > 14) e_bias = 14;
  int mant = static_cast<int>(std::round((m * 2.0f - 1.0f) * 8.0f));
  if (mant >= 8) {
    mant = 0;
    e_bias++;
  }
  return static_cast<uint8_t>(s | ((e_bias & 0xF) << 3) | (mant & 0x7));
}

static float fp8_e4m3_ref(uint8_t b) {
  int s = (b >> 7) & 1;
  int e = (b >> 3) & 0xF;
  int m = b & 0x7;
  float val = (e == 0) ? (m * std::ldexp(1.0f, -9))
                       : ((1.0f + m / 8.0f) * std::ldexp(1.0f, e - 7));
  return s ? -val : val;
}

static void test_backend_info() {
  OnecatBackendInfo bi{};
  CHECK_OK(onecat_query_backend_info(&bi));
  if (bi.min_sm != 86 || bi.max_sm != 86 ||
      std::strcmp(bi.arch_name, "sm86") != 0 ||
      (bi.caps_mask & ONECAT_CAP_BF16_NATIVE) == 0) {
    std::fprintf(stderr, "Unexpected backend info: arch=%s sm=%d..%d caps=%llu\n",
                 bi.arch_name, bi.min_sm, bi.max_sm,
                 static_cast<unsigned long long>(bi.caps_mask));
    std::exit(1);
  }
  std::printf("[PASS] backend_info: arch=%s lib=%s abi=%u\n", bi.arch_name,
              bi.backend_lib, bi.abi_version);
}

static void test_fp8_gemm_and_roofline(OnecatSession sess, OnecatStream stream) {
  // 1. Numerical parity on M=8, N=256, K=512
  const int M = 8, N = 256, K = 512;
  const int bn = 128, bk = 128;
  std::vector<__half> h_a(M * K);
  std::vector<uint8_t> h_w(N * K);
  std::vector<float> h_s((N / bn) * (K / bk));
  for (int i = 0; i < M * K; ++i)
    h_a[i] = __float2half(((i * 37 % 19) - 9) * 0.05f);
  for (int i = 0; i < N * K; ++i)
    h_w[i] = f32_to_fp8_e4m3((((i * 13 % 11) - 5) * 0.25f));
  for (size_t i = 0; i < h_s.size(); ++i) h_s[i] = 0.5f + 0.1f * (i % 5);

  std::vector<float> ref(M * N, 0.0f);
  for (int m = 0; m < M; ++m)
    for (int n = 0; n < N; ++n) {
      float acc = 0.0f;
      for (int k = 0; k < K; ++k) {
        float sc = h_s[(n / bn) * (K / bk) + (k / bk)];
        acc += __half2float(h_a[m * K + k]) * fp8_e4m3_ref(h_w[n * K + k]) * sc;
      }
      ref[m * N + n] = acc;
    }

  void *d_a, *d_wraw, *d_wqpn, *d_s, *d_out, *d_ws;
  CHECK_CUDA(cudaMalloc(&d_a, M * K * sizeof(__half)));
  CHECK_CUDA(cudaMalloc(&d_wraw, N * K));
  CHECK_CUDA(cudaMalloc(&d_wqpn, N * K));
  CHECK_CUDA(cudaMalloc(&d_s, h_s.size() * sizeof(float)));
  CHECK_CUDA(cudaMalloc(&d_out, M * N * sizeof(__half)));
  CHECK_CUDA(cudaMalloc(&d_ws, 16 * 1024 * 1024));
  CHECK_CUDA(cudaMemcpy(d_a, h_a.data(), M * K * sizeof(__half), cudaMemcpyHostToDevice));
  CHECK_CUDA(cudaMemcpy(d_wraw, h_w.data(), N * K, cudaMemcpyHostToDevice));
  CHECK_CUDA(cudaMemcpy(d_s, h_s.data(), h_s.size() * sizeof(float), cudaMemcpyHostToDevice));

  CHECK_OK(onecat_moe_fp8_qpn8_prepack(d_wraw, d_wqpn, 1, N, K, stream));
  OnecatGemmFp8Desc gd{};
  gd.input = d_a;
  gd.weight_codes = d_wqpn;
  gd.weight_scales = d_s;
  gd.output = d_out;
  gd.workspace = d_ws;
  gd.workspace_bytes = 16 * 1024 * 1024;
  gd.m = M;
  gd.n = N;
  gd.k = K;
  gd.block_n = bn;
  gd.block_k = bk;
  gd.layout = ONECAT_LAYOUT_FP8_QPN8;
  CHECK_OK(onecat_gemm_fp8(sess, &gd, stream));
  CHECK_OK(onecat_stream_sync(stream));

  std::vector<__half> h_out(M * N);
  CHECK_CUDA(cudaMemcpy(h_out.data(), d_out, M * N * sizeof(__half), cudaMemcpyDeviceToHost));
  float max_err = 0.0f;
  for (int i = 0; i < M * N; ++i) {
    max_err = std::fmax(max_err, std::fabs(__half2float(h_out[i]) - ref[i]));
  }
  if (max_err > 5e-2f) {
    std::fprintf(stderr, "FP8 QPN8 parity FAIL: max_err=%f\n", max_err);
    std::exit(1);
  }
  std::printf("[PASS] fp8_qpn8 M=%d N=%d K=%d max_err=%.5f\n", M, N, K, max_err);

  // 2. Bandwidth roofline microbench: M=1, N=17408, K=5120 (89 MB weight)
  const int BN = 17408, BK = 5120;
  void *ba, *bw, *bs, *bo;
  CHECK_CUDA(cudaMalloc(&ba, BK * sizeof(__half)));
  CHECK_CUDA(cudaMalloc(&bw, size_t(BN) * BK));
  CHECK_CUDA(cudaMalloc(&bs, size_t(BN / 128) * (BK / 128) * sizeof(float)));
  CHECK_CUDA(cudaMalloc(&bo, BN * sizeof(__half)));
  CHECK_CUDA(cudaMemset(ba, 0, BK * sizeof(__half)));
  CHECK_CUDA(cudaMemset(bw, 0, size_t(BN) * BK));
  CHECK_CUDA(cudaMemset(bs, 0, size_t(BN / 128) * (BK / 128) * sizeof(float)));
  OnecatGemmFp8Desc bd{};
  bd.input = ba;
  bd.weight_codes = bw;
  bd.weight_scales = bs;
  bd.output = bo;
  bd.workspace = d_ws;
  bd.workspace_bytes = 16 * 1024 * 1024;
  bd.m = 1;
  bd.n = BN;
  bd.k = BK;
  bd.block_n = 128;
  bd.block_k = 128;
  bd.layout = ONECAT_LAYOUT_FP8_QPN8;
  for (int i = 0; i < 10; ++i) CHECK_OK(onecat_gemm_fp8(sess, &bd, stream));
  CHECK_OK(onecat_stream_sync(stream));
  auto t0 = std::chrono::steady_clock::now();
  for (int i = 0; i < 100; ++i) CHECK_OK(onecat_gemm_fp8(sess, &bd, stream));
  CHECK_OK(onecat_stream_sync(stream));
  double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
  double gb_s = (double(BN) * BK * 100.0) / (ms * 1e6);
  std::printf("[BENCH] FP8 QPN8 M=1 (17408x5120): %.3f ms/call -> %.1f GB/s (%.1f%% of 936 GB/s)\n",
              ms / 100.0f, gb_s, 100.0 * gb_s / 936.0);

  
  cudaFree(ba); cudaFree(bw); cudaFree(bs); cudaFree(bo);
  cudaFree(d_a); cudaFree(d_wraw); cudaFree(d_wqpn); cudaFree(d_s); cudaFree(d_out); cudaFree(d_ws);
}

static void test_nvfp4_and_roofline(OnecatSession sess, OnecatStream stream) {
  // 1. Parity M=8, N=256, K=512
  const int M = 8, N = 256, K = 512;
  std::vector<__half> h_a(M * K);
  std::vector<uint8_t> h_c(N * (K / 2));
  std::vector<uint8_t> h_s(N * (K / 16));
  for (int i = 0; i < M * K; ++i) h_a[i] = __float2half(((i * 17 % 11) - 5) * 0.1f);
  for (size_t i = 0; i < h_c.size(); ++i) h_c[i] = static_cast<uint8_t>(((i * 7) & 0xF) | (((i * 11) & 0xF) << 4));
  for (size_t i = 0; i < h_s.size(); ++i) h_s[i] = f32_to_fp8_e4m3(0.5f + 0.25f * (i % 4));

  void *d_a, *d_craw, *d_sraw, *d_cqpn, *d_sqpn, *d_fp16, *d_out, *d_ref, *d_ws;
  CHECK_CUDA(cudaMalloc(&d_a, M * K * sizeof(__half)));
  CHECK_CUDA(cudaMalloc(&d_craw, h_c.size()));
  CHECK_CUDA(cudaMalloc(&d_sraw, h_s.size()));
  CHECK_CUDA(cudaMalloc(&d_cqpn, h_c.size()));
  CHECK_CUDA(cudaMalloc(&d_sqpn, h_s.size()));
  CHECK_CUDA(cudaMalloc(&d_fp16, N * K * sizeof(__half)));
  CHECK_CUDA(cudaMalloc(&d_out, M * N * sizeof(__half)));
  CHECK_CUDA(cudaMalloc(&d_ref, M * N * sizeof(__half)));
  CHECK_CUDA(cudaMalloc(&d_ws, 16 * 1024 * 1024));
  CHECK_CUDA(cudaMemcpy(d_a, h_a.data(), M * K * sizeof(__half), cudaMemcpyHostToDevice));
  CHECK_CUDA(cudaMemcpy(d_craw, h_c.data(), h_c.size(), cudaMemcpyHostToDevice));
  CHECK_CUDA(cudaMemcpy(d_sraw, h_s.data(), h_s.size(), cudaMemcpyHostToDevice));

  CHECK_OK(onecat_repack_nvfp4_to_qpn2(sess, d_craw, d_sraw, d_cqpn, d_sqpn, N, K, stream));
  OnecatDequantNvfp4Desc dq{};
  dq.weight_codes = d_cqpn;
  dq.weight_scales = d_sqpn;
  dq.out_fp16 = d_fp16;
  dq.global_scale = 0.25f;
  dq.n = N;
  dq.k = K;
  dq.layout = ONECAT_LAYOUT_NVFP4_QPN2;
  CHECK_OK(onecat_dequant_nvfp4_to_fp16(sess, &dq, stream));

  OnecatGemmFp16Desc fg{};
  fg.a = d_a; fg.b = d_fp16; fg.c = d_ref; fg.m = M; fg.n = N; fg.k = K;
  fg.alpha = 1.0f; fg.beta = 0.0f; fg.accumulate_fp32 = true;
  CHECK_OK(onecat_gemm_fp16(sess, &fg, stream));

  OnecatNvfp4Qpn2ExDesc nd{};
  nd.a_fp16 = d_a; nd.w_codes = d_cqpn; nd.w_scales = d_sqpn;
  nd.global_scale = 0.25f; nd.out_fp16 = d_out;
  nd.workspace = d_ws; nd.workspace_bytes = 16 * 1024 * 1024;
  nd.m = M; nd.n = N; nd.k = K; nd.fuse_silu_mul = false;
  CHECK_OK(onecat_nvfp4_gemm_qpn2_ex(sess, &nd, stream));
  CHECK_OK(onecat_stream_sync(stream));

  std::vector<__half> ho(M * N), hr(M * N);
  CHECK_CUDA(cudaMemcpy(ho.data(), d_out, M * N * sizeof(__half), cudaMemcpyDeviceToHost));
  CHECK_CUDA(cudaMemcpy(hr.data(), d_ref, M * N * sizeof(__half), cudaMemcpyDeviceToHost));
  float max_err = 0.0f;
  for (int i = 0; i < M * N; ++i)
    max_err = std::fmax(max_err, std::fabs(__half2float(ho[i]) - __half2float(hr[i])));
  if (max_err > 5e-2f) {
    std::fprintf(stderr, "NVFP4 QPN2 parity FAIL: max_err=%f\n", max_err);
    std::exit(1);
  }
  std::printf("[PASS] nvfp4_qpn2 M=%d N=%d K=%d max_err=%.5f\n", M, N, K, max_err);

  // 2. Bandwidth roofline: M=1, N=17408, K=5120 (50.1 MB weight+scales)
  const int BN = 17408, BK = 5120;
  void *ba, *bc, *bs, *bo;
  const size_t cbytes = size_t(BN) * (BK / 2);
  const size_t sbytes = size_t(BN) * (BK / 16);
  CHECK_CUDA(cudaMalloc(&ba, BK * sizeof(__half)));
  CHECK_CUDA(cudaMalloc(&bc, cbytes));
  CHECK_CUDA(cudaMalloc(&bs, sbytes));
  CHECK_CUDA(cudaMalloc(&bo, BN * sizeof(__half)));
  CHECK_CUDA(cudaMemset(ba, 0, BK * sizeof(__half)));
  CHECK_CUDA(cudaMemset(bc, 0, cbytes));
  CHECK_CUDA(cudaMemset(bs, 0, sbytes));
  OnecatNvfp4Qpn2ExDesc bnd{};
  bnd.a_fp16 = ba; bnd.w_codes = bc; bnd.w_scales = bs;
  bnd.global_scale = 1.0f; bnd.out_fp16 = bo;
  bnd.workspace = d_ws; bnd.workspace_bytes = 16 * 1024 * 1024;
  bnd.m = 1; bnd.n = BN; bnd.k = BK;
  for (int i = 0; i < 10; ++i) CHECK_OK(onecat_nvfp4_gemm_qpn2_ex(sess, &bnd, stream));
  CHECK_OK(onecat_stream_sync(stream));
  auto t0 = std::chrono::steady_clock::now();
  for (int i = 0; i < 100; ++i) CHECK_OK(onecat_nvfp4_gemm_qpn2_ex(sess, &bnd, stream));
  CHECK_OK(onecat_stream_sync(stream));
  double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
  double gb_s = (double(cbytes + sbytes) * 100.0) / (ms * 1e6);
  std::printf("[BENCH] NVFP4 QPN2 M=1 (17408x5120): %.3f ms/call -> %.1f GB/s (%.1f%% of 936 GB/s)\n",
              ms / 100.0f, gb_s, 100.0 * gb_s / 936.0);

  
  cudaFree(ba); cudaFree(bc); cudaFree(bs); cudaFree(bo);
  cudaFree(d_a); cudaFree(d_craw); cudaFree(d_sraw); cudaFree(d_cqpn);
  cudaFree(d_sqpn); cudaFree(d_fp16); cudaFree(d_out); cudaFree(d_ref); cudaFree(d_ws);
}

static void test_paged_attn(OnecatSession sess, OnecatStream stream) {
  // Verify FlashAttention-2 m16n8k16 Prefill (q_len=32, D=256) vs CPU reference
  const int S = 1, Q = 32, Hq = 4, Hkv = 2, D = 256, BS = 16, NB = 4;
  std::vector<__half> hq(Q * Hq * D), hk(NB * BS * Hkv * D), hv(NB * BS * Hkv * D);
  for (size_t i = 0; i < hq.size(); ++i) hq[i] = __float2half(((i * 19 % 13) - 6) * 0.1f);
  for (size_t i = 0; i < hk.size(); ++i) hk[i] = __float2half(((i * 23 % 11) - 5) * 0.1f);
  for (size_t i = 0; i < hv.size(); ++i) hv[i] = __float2half(((i * 29 % 17) - 8) * 0.1f);
  std::vector<int32_t> bt = {0, 1, 2, 3}, sl = {32}, qsl = {0, 32};

  void *dq, *dk, *dv, *dout, *dws;
  int32_t *dbt, *dsl, *dqsl;
  CHECK_CUDA(cudaMalloc(&dq, hq.size() * 2));
  CHECK_CUDA(cudaMalloc(&dk, hk.size() * 2));
  CHECK_CUDA(cudaMalloc(&dv, hv.size() * 2));
  CHECK_CUDA(cudaMalloc(&dout, hq.size() * 2));
  CHECK_CUDA(cudaMalloc(&dws, 4 * 1024 * 1024));
  CHECK_CUDA(cudaMalloc(&dbt, bt.size() * 4));
  CHECK_CUDA(cudaMalloc(&dsl, sl.size() * 4));
  CHECK_CUDA(cudaMalloc(&dqsl, qsl.size() * 4));
  CHECK_CUDA(cudaMemcpy(dq, hq.data(), hq.size() * 2, cudaMemcpyHostToDevice));
  CHECK_CUDA(cudaMemcpy(dk, hk.data(), hk.size() * 2, cudaMemcpyHostToDevice));
  CHECK_CUDA(cudaMemcpy(dv, hv.data(), hv.size() * 2, cudaMemcpyHostToDevice));
  CHECK_CUDA(cudaMemcpy(dbt, bt.data(), bt.size() * 4, cudaMemcpyHostToDevice));
  CHECK_CUDA(cudaMemcpy(dsl, sl.data(), sl.size() * 4, cudaMemcpyHostToDevice));
  CHECK_CUDA(cudaMemcpy(dqsl, qsl.data(), qsl.size() * 4, cudaMemcpyHostToDevice));

  const float scale = 1.0f / std::sqrt(float(D));
  OnecatPagedAttnDesc ad{};
  ad.q = dq; ad.k_cache = dk; ad.v_cache = dv;
  ad.block_table = dbt; ad.seq_lens = dsl; ad.query_start_loc = dqsl;
  ad.output = dout; ad.workspace = dws; ad.workspace_bytes = 4 * 1024 * 1024;
  ad.num_seqs = S; ad.num_tokens = Q; ad.max_q_len = Q; ad.max_kv_len = Q;
  ad.max_blocks_per_seq = NB; ad.num_q_heads = Hq; ad.num_kv_heads = Hkv;
  ad.head_dim = D; ad.block_size = BS; ad.softmax_scale = scale;
  ad.kv_codec = ONECAT_KV_FP16; ad.is_causal = true;
  CHECK_OK(onecat_paged_attention(sess, &ad, stream));
  CHECK_OK(onecat_stream_sync(stream));

  std::vector<__half> ho(hq.size());
  CHECK_CUDA(cudaMemcpy(ho.data(), dout, ho.size() * 2, cudaMemcpyDeviceToHost));
  float max_err = 0.0f;
  for (int t = 0; t < Q; ++t) {
    for (int h = 0; h < Hq; ++h) {
      int kvh = h / (Hq / Hkv);
      std::vector<float> sc(t + 1);
      float mx = -1e30f;
      for (int p = 0; p <= t; ++p) {
        float dot = 0.0f;
        for (int d = 0; d < D; ++d) {
          dot += __half2float(hq[(t * Hq + h) * D + d]) *
                 __half2float(hk[(p * Hkv + kvh) * D + d]);
        }
        sc[p] = dot * scale;
        mx = std::fmax(mx, sc[p]);
      }
      float sm = 0.0f;
      for (int p = 0; p <= t; ++p) { sc[p] = std::exp(sc[p] - mx); sm += sc[p]; }
      for (int d = 0; d < D; ++d) {
        float ref = 0.0f;
        for (int p = 0; p <= t; ++p) {
          ref += (sc[p] / sm) * __half2float(hv[(p * Hkv + kvh) * D + d]);
        }
        max_err = std::fmax(max_err, std::fabs(__half2float(ho[(t * Hq + h) * D + d]) - ref));
      }
    }
  }
  if (max_err > 1e-2f) {
    std::fprintf(stderr, "PagedAttn Flash Prefill D256 FAIL: max_err=%f\n", max_err);
    std::exit(1);
  }
  std::printf("[PASS] paged_attn flash_prefill m16n8k16 D=256 Q=32 max_err=%.5f\n", max_err);

  cudaFree(dq); cudaFree(dk); cudaFree(dv); cudaFree(dout); cudaFree(dws);
  cudaFree(dbt); cudaFree(dsl); cudaFree(dqsl);
}

int main() {
  test_backend_info();
  OnecatSession sess = nullptr;
  OnecatStream stream = nullptr;
  CHECK_OK(onecat_session_create(0, &sess));
  CHECK_OK(onecat_stream_create(sess, 0, &stream));
  test_fp8_gemm_and_roofline(sess, stream);
  test_nvfp4_and_roofline(sess, stream);
  test_paged_attn(sess, stream);
  onecat_stream_destroy(stream);
  onecat_session_destroy(sess);
  std::printf("[ALL SM86 KERNEL PARITY & ROOFLINE TESTS PASSED]\n");
  return 0;
}
