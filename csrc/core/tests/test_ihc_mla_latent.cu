// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// Unit tests for strided-batched GEMM, iHC, multi-head FP8 N-gram, absorbed MLA-576,
// and gated ratio-4 compressed indexer.

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <vector>

#include "onecat/ops_attention_mla.h"
#include "onecat/ops_gemm.h"
#include "onecat/ops_norm_quant.h"
#include "onecat/runtime.h"

#define CHECK(expr)                                                            \
  do {                                                                         \
    OnecatStatus _st = (expr);                                                 \
    if (_st != ONECAT_OK) {                                                    \
      std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__,             \
                   onecat_last_error());                                       \
      std::exit(1);                                                            \
    }                                                                          \
  } while (0)

#define CHECK_CUDA(expr)                                                       \
  do {                                                                         \
    cudaError_t _e = (expr);                                                   \
    if (_e != cudaSuccess) {                                                   \
      std::fprintf(stderr, "CUDA FAIL %s:%d: %s\n", __FILE__, __LINE__,        \
                   cudaGetErrorString(_e));                                    \
      std::exit(1);                                                            \
    }                                                                          \
  } while (0)

static float det_val(int i) {
  uint32_t x = static_cast<uint32_t>(i) * 2654435761u + 1013904223u;
  x ^= x >> 16;
  return (static_cast<float>(x & 0xFFFFu) / 32768.0f - 1.0f) * 0.5f;
}

static void test_strided_batched(OnecatSession sess, OnecatStream stream) {
  const int B = 4, M = 3, N = 16, K = 32;
  std::vector<__half> ha(B * M * K), hb(B * K * N), hc(B * M * N);
  for (int i = 0; i < B * M * K; ++i) ha[i] = __float2half(det_val(i + 1));
  for (int i = 0; i < B * K * N; ++i) hb[i] = __float2half(det_val(i + 777));
  void *da, *db, *dc;
  CHECK_CUDA(cudaMalloc(&da, ha.size() * 2));
  CHECK_CUDA(cudaMalloc(&db, hb.size() * 2));
  CHECK_CUDA(cudaMalloc(&dc, hc.size() * 2));
  CHECK_CUDA(cudaMemcpy(da, ha.data(), ha.size() * 2, cudaMemcpyHostToDevice));
  CHECK_CUDA(cudaMemcpy(db, hb.data(), hb.size() * 2, cudaMemcpyHostToDevice));

  OnecatGemmFp16StridedBatchedExDesc desc{};
  desc.a = da;
  desc.b = db;
  desc.c = dc;
  desc.stride_a = M * K;
  desc.stride_b = K * N;
  desc.stride_c = M * N;
  desc.batch_count = B;
  desc.m = M;
  desc.n = N;
  desc.k = K;
  desc.alpha = 1.0f;
  desc.beta = 0.0f;
  CHECK(onecat_gemm_fp16_strided_batched_ex(sess, &desc, stream));
  CHECK_CUDA(cudaDeviceSynchronize());
  CHECK_CUDA(cudaMemcpy(hc.data(), dc, hc.size() * 2, cudaMemcpyDeviceToHost));

  float max_err = 0.0f;
  for (int b = 0; b < B; ++b) {
    for (int m = 0; m < M; ++m) {
      for (int n = 0; n < N; ++n) {
        float acc = 0.0f;
        for (int k = 0; k < K; ++k) {
          acc += __half2float(ha[(b * M + m) * K + k]) *
                 __half2float(hb[(b * K + k) * N + n]);
        }
        max_err = std::max(max_err, std::fabs(__half2float(hc[(b * M + m) * N + n]) - acc));
      }
    }
  }
  if (max_err > 5e-3f) {
    std::fprintf(stderr, "FAIL strided_batched max_err=%g\n", max_err);
    std::exit(1);
  }
  cudaFree(da);
  cudaFree(db);
  cudaFree(dc);
  std::printf("[PASS] strided_batched (max_err=%.2e)\n", max_err);
}

static void test_ihc(OnecatStream stream) {
  const int T = 3, H = 64, C = 4;
  std::vector<__half> h_emb(T * H), h_norm_w(H), h_blk(T * H);
  std::vector<float> h_fn(2 * C * C * H), h_scale = {0.1f, 0.2f}, h_base(2 * C);
  for (int i = 0; i < T * H; ++i) {
    h_emb[i] = __float2half(det_val(i + 11));
    h_blk[i] = __float2half(det_val(i + 99));
  }
  for (int i = 0; i < H; ++i) h_norm_w[i] = __float2half(0.8f + 0.2f * det_val(i));
  for (int i = 0; i < 2 * C * C * H; ++i) h_fn[i] = det_val(i + 300) * 0.1f;
  for (int i = 0; i < 2 * C; ++i) h_base[i] = det_val(i + 500);

  void *d_emb, *d_streams, *d_out, *d_norm_w, *d_blk;
  float *d_fn, *d_scale, *d_base, *d_post;
  CHECK_CUDA(cudaMalloc(&d_emb, T * H * 2));
  CHECK_CUDA(cudaMalloc(&d_streams, T * C * H * 2));
  CHECK_CUDA(cudaMalloc(&d_out, T * H * 2));
  CHECK_CUDA(cudaMalloc(&d_norm_w, H * 2));
  CHECK_CUDA(cudaMalloc(&d_blk, T * H * 2));
  CHECK_CUDA(cudaMalloc(&d_fn, h_fn.size() * 4));
  CHECK_CUDA(cudaMalloc(&d_scale, 8));
  CHECK_CUDA(cudaMalloc(&d_base, h_base.size() * 4));
  CHECK_CUDA(cudaMalloc(&d_post, T * C * 4));

  CHECK_CUDA(cudaMemcpy(d_emb, h_emb.data(), T * H * 2, cudaMemcpyHostToDevice));
  CHECK_CUDA(cudaMemcpy(d_norm_w, h_norm_w.data(), H * 2, cudaMemcpyHostToDevice));
  CHECK_CUDA(cudaMemcpy(d_blk, h_blk.data(), T * H * 2, cudaMemcpyHostToDevice));
  CHECK_CUDA(cudaMemcpy(d_fn, h_fn.data(), h_fn.size() * 4, cudaMemcpyHostToDevice));
  CHECK_CUDA(cudaMemcpy(d_scale, h_scale.data(), 8, cudaMemcpyHostToDevice));
  CHECK_CUDA(cudaMemcpy(d_base, h_base.data(), h_base.size() * 4, cudaMemcpyHostToDevice));

  CHECK(onecat_ihc_init_fp16(d_emb, d_streams, T, H, C, stream));
  OnecatIhcPreDesc pdesc{};
  pdesc.streams_fp16 = d_streams;
  pdesc.fn_weight_fp32 = d_fn;
  pdesc.scale_fp32 = d_scale;
  pdesc.base_fp32 = d_base;
  pdesc.norm_w_fp16 = d_norm_w;
  pdesc.out_fp16 = d_out;
  pdesc.out_post_fp32 = d_post;
  pdesc.num_tokens = T;
  pdesc.hidden_size = H;
  pdesc.hc_mult = C;
  pdesc.magnitude = 2.0f;
  pdesc.hc_eps = 1e-6f;
  pdesc.norm_eps = 1e-5f;
  pdesc.block_norm_eps = 1e-5f;
  pdesc.has_post = true;
  CHECK(onecat_ihc_pre_fp16(&pdesc, stream));

  OnecatIhcPostDesc postd{};
  postd.block_out_fp16 = d_blk;
  postd.post_fp32 = d_post;
  postd.streams_inout_fp16 = d_streams;
  postd.num_tokens = T;
  postd.hidden_size = H;
  postd.hc_mult = C;
  CHECK(onecat_ihc_post_fp16(&postd, stream));
  CHECK_CUDA(cudaDeviceSynchronize());

  std::vector<__half> got_out(T * H), got_streams(T * C * H);
  std::vector<float> got_post(T * C);
  CHECK_CUDA(cudaMemcpy(got_out.data(), d_out, T * H * 2, cudaMemcpyDeviceToHost));
  CHECK_CUDA(cudaMemcpy(got_post.data(), d_post, T * C * 4, cudaMemcpyDeviceToHost));
  CHECK_CUDA(cudaMemcpy(got_streams.data(), d_streams, T * C * H * 2, cudaMemcpyDeviceToHost));

  float max_err = 0.0f;
  for (int t = 0; t < T; ++t) {
    float sq = 0.0f;
    for (int c = 0; c < C; ++c)
      for (int d = 0; d < H; ++d) {
        float x = __half2float(h_emb[t * H + d]);
        sq += x * x;
      }
    float inv_rms = 1.0f / std::sqrt(sq / (C * H) + 1e-5f);
    float pre[4], post[4];
    for (int c = 0; c < C; ++c) {
      float pm = 0.0f, qm = 0.0f;
      for (int k = 0; k < C * H; ++k) {
        float x = __half2float(h_emb[t * H + (k % H)]);
        pm += h_fn[c * C * H + k] * x;
        qm += h_fn[(C + c) * C * H + k] * x;
      }
      pre[c] = 1.0f / (1.0f + std::exp(-(pm * inv_rms * h_scale[0] + h_base[c]))) + 1e-6f;
      post[c] = 2.0f / (1.0f + std::exp(-(qm * inv_rms * h_scale[1] + h_base[C + c]))) + 1e-6f;
      max_err = std::max(max_err, std::fabs(got_post[t * C + c] - post[c]));
    }
    std::vector<float> col(H);
    float csq = 0.0f;
    for (int d = 0; d < H; ++d) {
      float s = 0.0f;
      for (int c = 0; c < C; ++c) s += pre[c] * __half2float(h_emb[t * H + d]);
      col[d] = __half2float(__float2half(s));
      csq += col[d] * col[d];
    }
    float inv_b = 1.0f / std::sqrt(csq / H + 1e-5f);
    for (int d = 0; d < H; ++d) {
      float ref_o = col[d] * inv_b * __half2float(h_norm_w[d]);
      max_err = std::max(max_err, std::fabs(__half2float(got_out[t * H + d]) - ref_o));
      for (int c = 0; c < C; ++c) {
        float ref_s = __half2float(h_emb[t * H + d]) + post[c] * __half2float(h_blk[t * H + d]);
        max_err = std::max(max_err, std::fabs(__half2float(got_streams[(t * C + c) * H + d]) - ref_s));
      }
    }
  }
  if (max_err > 5e-3f) {
    std::fprintf(stderr, "FAIL ihc max_err=%g\n", max_err);
    std::exit(1);
  }
  cudaFree(d_emb); cudaFree(d_streams); cudaFree(d_out); cudaFree(d_norm_w);
  cudaFree(d_blk); cudaFree(d_fn); cudaFree(d_scale); cudaFree(d_base); cudaFree(d_post);
  std::printf("[PASS] ihc (max_err=%.2e)\n", max_err);
}

static void test_mla_latent_and_indexer(OnecatStream stream) {
  const int H = 8, seq_len = 24, block_size = 16, max_blocks = 4, ratio = 4;
  std::vector<__half> h_q(seq_len * H * 576), h_kv(max_blocks * block_size * 576);
  std::vector<float> h_sink(H);
  for (int i = 0; i < (int)h_q.size(); ++i) h_q[i] = __float2half(det_val(i + 3) * 0.25f);
  for (int i = 0; i < (int)h_kv.size(); ++i) h_kv[i] = __float2half(det_val(i + 51) * 0.25f);
  for (int h = 0; h < H; ++h) h_sink[h] = -0.5f + 0.1f * h;

  std::vector<int32_t> h_bt = {0, 1, -1, -1};
  std::vector<int32_t> h_t2s(seq_len, 0), h_pos(seq_len);
  for (int t = 0; t < seq_len; ++t) h_pos[t] = t;

  void *d_q, *d_kv, *d_out_nosplit, *d_out_split, *d_ws;
  float* d_sink;
  int32_t *d_bt, *d_t2s, *d_pos;
  CHECK_CUDA(cudaMalloc(&d_q, h_q.size() * 2));
  CHECK_CUDA(cudaMalloc(&d_kv, h_kv.size() * 2));
  CHECK_CUDA(cudaMalloc(&d_out_nosplit, seq_len * H * 512 * 2));
  CHECK_CUDA(cudaMalloc(&d_out_split, seq_len * H * 512 * 2));
  CHECK_CUDA(cudaMalloc(&d_ws, 32 * 1024 * 1024));
  CHECK_CUDA(cudaMalloc(&d_sink, H * 4));
  CHECK_CUDA(cudaMalloc(&d_bt, h_bt.size() * 4));
  CHECK_CUDA(cudaMalloc(&d_t2s, seq_len * 4));
  CHECK_CUDA(cudaMalloc(&d_pos, seq_len * 4));

  CHECK_CUDA(cudaMemcpy(d_q, h_q.data(), h_q.size() * 2, cudaMemcpyHostToDevice));
  CHECK_CUDA(cudaMemcpy(d_kv, h_kv.data(), h_kv.size() * 2, cudaMemcpyHostToDevice));
  CHECK_CUDA(cudaMemcpy(d_sink, h_sink.data(), H * 4, cudaMemcpyHostToDevice));
  CHECK_CUDA(cudaMemcpy(d_bt, h_bt.data(), h_bt.size() * 4, cudaMemcpyHostToDevice));
  CHECK_CUDA(cudaMemcpy(d_t2s, h_t2s.data(), seq_len * 4, cudaMemcpyHostToDevice));
  CHECK_CUDA(cudaMemcpy(d_pos, h_pos.data(), seq_len * 4, cudaMemcpyHostToDevice));

  const float scale = 1.0f / std::sqrt(256.0f);
  OnecatMlaLatentAttnDesc ad{};
  ad.q_fp16 = d_q;
  ad.kv_cache_fp16 = d_kv;
  ad.block_table = d_bt;
  ad.token_to_seq = d_t2s;
  ad.positions = d_pos;
  ad.attn_sink_fp32 = d_sink;
  ad.out_fp16 = d_out_nosplit;
  ad.num_tokens = seq_len;
  ad.num_q_heads = H;
  ad.max_blocks_per_seq = max_blocks;
  ad.block_size = block_size;
  ad.window_size = 12;
  ad.softmax_scale = scale;
  CHECK(onecat_attn_mla_latent_fp16(&ad, stream));

  ad.out_fp16 = d_out_split;
  ad.workspace = d_ws;
  ad.workspace_bytes = 32 * 1024 * 1024;
  CHECK(onecat_attn_mla_latent_fp16(&ad, stream));
  CHECK_CUDA(cudaDeviceSynchronize());

  std::vector<__half> o1(seq_len * H * 512), o2(seq_len * H * 512);
  CHECK_CUDA(cudaMemcpy(o1.data(), d_out_nosplit, o1.size() * 2, cudaMemcpyDeviceToHost));
  CHECK_CUDA(cudaMemcpy(o2.data(), d_out_split, o2.size() * 2, cudaMemcpyDeviceToHost));

  float max_ref_err = 0.0f, max_split_err = 0.0f;
  for (int t = 0; t < seq_len; ++t) {
    int start = std::max(0, t - 12 + 1);
    for (int h = 0; h < H; ++h) {
      float m = h_sink[h];
      std::vector<float> scores(t - start + 1);
      for (int p = start; p <= t; ++p) {
        float s = 0.0f;
        for (int d = 0; d < 576; ++d) {
          s += __half2float(h_q[(t * H + h) * 576 + d]) *
               __half2float(h_kv[p * 576 + d]);
        }
        scores[p - start] = s * scale;
        m = std::max(m, scores[p - start]);
      }
      float l = std::exp(h_sink[h] - m);
      std::vector<float> acc(512, 0.0f);
      for (int p = start; p <= t; ++p) {
        float w = std::exp(scores[p - start] - m);
        l += w;
        for (int d = 0; d < 512; ++d) acc[d] += w * __half2float(h_kv[p * 576 + d]);
      }
      for (int d = 0; d < 512; ++d) {
        float ref = acc[d] / l;
        float v1 = __half2float(o1[(t * H + h) * 512 + d]);
        float v2 = __half2float(o2[(t * H + h) * 512 + d]);
        max_ref_err = std::max(max_ref_err, std::fabs(v1 - ref));
        max_split_err = std::max(max_split_err, std::fabs(v1 - v2));
      }
    }
  }
  if (max_ref_err > 2e-3f || max_split_err > 1e-3f) {
    std::fprintf(stderr, "FAIL mla_latent ref=%g split=%g\n", max_ref_err, max_split_err);
    std::exit(1);
  }
  cudaFree(d_q); cudaFree(d_kv); cudaFree(d_out_nosplit); cudaFree(d_out_split);
  cudaFree(d_ws); cudaFree(d_sink); cudaFree(d_bt); cudaFree(d_t2s); cudaFree(d_pos);
  std::printf("[PASS] mla_latent576 (ref_err=%.2e, split_err=%.2e)\n", max_ref_err, max_split_err);
  (void)ratio;
}


static void test_mla_latent_fp8_ds(OnecatStream stream) {
  const int H = 8, seq_len = 24, block_size = 16, max_blocks = 4;
  std::vector<__half> h_ql(seq_len * H * 512), h_qp(seq_len * H * 64);
  std::vector<__half> h_kvc(seq_len * 512), h_kpe(seq_len * 64);
  std::vector<float> h_inv(32), h_sink(H);
  for (int i = 0; i < (int)h_ql.size(); ++i) h_ql[i] = __float2half(det_val(i + 13) * 0.3f);
  for (int i = 0; i < (int)h_qp.size(); ++i) h_qp[i] = __float2half(det_val(i + 37) * 0.3f);
  for (int i = 0; i < (int)h_kvc.size(); ++i) h_kvc[i] = __float2half(det_val(i + 71) * 0.5f);
  for (int i = 0; i < (int)h_kpe.size(); ++i) h_kpe[i] = __float2half(det_val(i + 109) * 0.4f);
  for (int i = 0; i < 32; ++i) h_inv[i] = std::pow(10000.0f, -2.0f * i / 64.0f);
  for (int h = 0; h < H; ++h) h_sink[h] = -0.3f + 0.05f * h;

  std::vector<int32_t> h_bt = {0, 1, -1, -1};
  std::vector<int32_t> h_t2s(seq_len, 0), h_pos(seq_len), h_slots(seq_len);
  for (int t = 0; t < seq_len; ++t) {
    h_pos[t] = t;
    h_slots[t] = t;
  }

  void *d_ql, *d_qp, *d_kvc, *d_kpe, *d_qout, *d_kv_fp16, *d_out_fp16, *d_out_fp8, *d_out_split, *d_ws;
  uint8_t* d_kv_fp8;
  float *d_inv, *d_sink;
  int32_t *d_bt, *d_t2s, *d_pos, *d_slots;
  CHECK_CUDA(cudaMalloc(&d_ql, h_ql.size() * 2));
  CHECK_CUDA(cudaMalloc(&d_qp, h_qp.size() * 2));
  CHECK_CUDA(cudaMalloc(&d_kvc, h_kvc.size() * 2));
  CHECK_CUDA(cudaMalloc(&d_kpe, h_kpe.size() * 2));
  CHECK_CUDA(cudaMalloc(&d_qout, seq_len * H * 576 * 2));
  CHECK_CUDA(cudaMalloc(&d_kv_fp16, max_blocks * block_size * 576 * 2));
  CHECK_CUDA(cudaMalloc(&d_kv_fp8, max_blocks * block_size * 656));
  CHECK_CUDA(cudaMalloc(&d_out_fp16, seq_len * H * 512 * 2));
  CHECK_CUDA(cudaMalloc(&d_out_fp8, seq_len * H * 512 * 2));
  CHECK_CUDA(cudaMalloc(&d_out_split, seq_len * H * 512 * 2));
  CHECK_CUDA(cudaMalloc(&d_ws, 32 * 1024 * 1024));
  CHECK_CUDA(cudaMalloc(&d_inv, 32 * 4));
  CHECK_CUDA(cudaMalloc(&d_sink, H * 4));
  CHECK_CUDA(cudaMalloc(&d_bt, h_bt.size() * 4));
  CHECK_CUDA(cudaMalloc(&d_t2s, seq_len * 4));
  CHECK_CUDA(cudaMalloc(&d_pos, seq_len * 4));
  CHECK_CUDA(cudaMalloc(&d_slots, seq_len * 4));

  CHECK_CUDA(cudaMemcpy(d_ql, h_ql.data(), h_ql.size() * 2, cudaMemcpyHostToDevice));
  CHECK_CUDA(cudaMemcpy(d_qp, h_qp.data(), h_qp.size() * 2, cudaMemcpyHostToDevice));
  CHECK_CUDA(cudaMemcpy(d_kvc, h_kvc.data(), h_kvc.size() * 2, cudaMemcpyHostToDevice));
  CHECK_CUDA(cudaMemcpy(d_kpe, h_kpe.data(), h_kpe.size() * 2, cudaMemcpyHostToDevice));
  CHECK_CUDA(cudaMemcpy(d_inv, h_inv.data(), 32 * 4, cudaMemcpyHostToDevice));
  CHECK_CUDA(cudaMemcpy(d_sink, h_sink.data(), H * 4, cudaMemcpyHostToDevice));
  CHECK_CUDA(cudaMemcpy(d_bt, h_bt.data(), h_bt.size() * 4, cudaMemcpyHostToDevice));
  CHECK_CUDA(cudaMemcpy(d_t2s, h_t2s.data(), seq_len * 4, cudaMemcpyHostToDevice));
  CHECK_CUDA(cudaMemcpy(d_pos, h_pos.data(), seq_len * 4, cudaMemcpyHostToDevice));
  CHECK_CUDA(cudaMemcpy(d_slots, h_slots.data(), seq_len * 4, cudaMemcpyHostToDevice));

  OnecatInterleavedRopeJoinDesc r16{};
  r16.q_latent_fp16 = d_ql; r16.q_pe_fp16 = d_qp; r16.kv_c_fp16 = d_kvc; r16.k_pe_fp16 = d_kpe;
  r16.inv_freq_fp32 = d_inv; r16.positions = d_pos; r16.slot_mapping = d_slots;
  r16.q_out_fp16 = d_qout; r16.kv_cache_fp16 = d_kv_fp16;
  r16.num_tokens = seq_len; r16.num_heads = H; r16.kv_lora_rank = 512; r16.rope_dim = 64;
  CHECK(onecat_mla_interleaved_rope_join_fp16(&r16, stream));

  OnecatInterleavedRopeJoinFp8DsDesc r8{};
  r8.q_latent_fp16 = d_ql; r8.q_pe_fp16 = d_qp; r8.kv_c_fp16 = d_kvc; r8.k_pe_fp16 = d_kpe;
  r8.inv_freq_fp32 = d_inv; r8.positions = d_pos; r8.slot_mapping = d_slots;
  r8.q_out_fp16 = d_qout; r8.kv_cache_fp8_ds = d_kv_fp8;
  r8.num_tokens = seq_len; r8.num_heads = H; r8.kv_lora_rank = 512; r8.rope_dim = 64;
  CHECK(onecat_mla_interleaved_rope_join_fp8_ds(&r8, stream));

  const float scale = 1.0f / std::sqrt(256.0f);
  OnecatMlaLatentAttnDesc a16{};
  a16.q_fp16 = d_qout; a16.kv_cache_fp16 = d_kv_fp16;
  a16.block_table = d_bt; a16.token_to_seq = d_t2s; a16.positions = d_pos;
  a16.attn_sink_fp32 = d_sink; a16.out_fp16 = d_out_fp16;
  a16.num_tokens = seq_len; a16.num_q_heads = H;
  a16.max_blocks_per_seq = max_blocks; a16.block_size = block_size;
  a16.softmax_scale = scale;
  CHECK(onecat_attn_mla_latent_fp16(&a16, stream));

  OnecatMlaLatentAttnFp8DsDesc a8{};
  a8.q_fp16 = d_qout; a8.kv_cache_fp8_ds = d_kv_fp8;
  a8.block_table = d_bt; a8.token_to_seq = d_t2s; a8.positions = d_pos;
  a8.attn_sink_fp32 = d_sink; a8.out_fp16 = d_out_fp8;
  a8.num_tokens = seq_len; a8.num_q_heads = H;
  a8.max_blocks_per_seq = max_blocks; a8.block_size = block_size;
  a8.softmax_scale = scale;
  CHECK(onecat_attn_mla_latent_fp8_ds(&a8, stream));

  a8.out_fp16 = d_out_split; a8.workspace = d_ws; a8.workspace_bytes = 32 * 1024 * 1024;
  CHECK(onecat_attn_mla_latent_fp8_ds(&a8, stream));
  CHECK_CUDA(cudaDeviceSynchronize());

  std::vector<uint8_t> h_fp8_raw(seq_len * 656);
  std::vector<__half> h_fp16_raw(seq_len * 576);
  std::vector<__half> o16(seq_len * H * 512), o8(seq_len * H * 512), o8s(seq_len * H * 512);
  CHECK_CUDA(cudaMemcpy(h_fp8_raw.data(), d_kv_fp8, h_fp8_raw.size(), cudaMemcpyDeviceToHost));
  CHECK_CUDA(cudaMemcpy(h_fp16_raw.data(), d_kv_fp16, h_fp16_raw.size() * 2, cudaMemcpyDeviceToHost));
  CHECK_CUDA(cudaMemcpy(o16.data(), d_out_fp16, o16.size() * 2, cudaMemcpyDeviceToHost));
  CHECK_CUDA(cudaMemcpy(o8.data(), d_out_fp8, o8.size() * 2, cudaMemcpyDeviceToHost));
  CHECK_CUDA(cudaMemcpy(o8s.data(), d_out_split, o8s.size() * 2, cudaMemcpyDeviceToHost));

  // Verify RoPE tail [528..656) is bit-identical to FP16 k_pe tail [512..576).
  for (int t = 0; t < seq_len; ++t) {
    const uint16_t* r_fp8 = reinterpret_cast<const uint16_t*>(h_fp8_raw.data() + t * 656 + 528);
    const uint16_t* r_fp16 = reinterpret_cast<const uint16_t*>(h_fp16_raw.data() + t * 576 + 512);
    for (int d = 0; d < 64; ++d) {
      if (r_fp8[d] != r_fp16[d]) {
        std::fprintf(stderr, "FAIL fp8_ds_mla RoPE tail mismatch at t=%d d=%d\n", t, d);
        std::exit(1);
      }
    }
  }
  float max_err = 0.0f, max_split = 0.0f;
  for (size_t i = 0; i < o16.size(); ++i) {
    max_err = std::max(max_err, std::fabs(__half2float(o16[i]) - __half2float(o8[i])));
    max_split = std::max(max_split, std::fabs(__half2float(o8[i]) - __half2float(o8s[i])));
  }
  if (max_err > 1.5e-2f || max_split > 1e-3f) {
    std::fprintf(stderr, "FAIL fp8_ds_mla attn err=%g split=%g\n", max_err, max_split);
    std::exit(1);
  }
  cudaFree(d_ql); cudaFree(d_qp); cudaFree(d_kvc); cudaFree(d_kpe); cudaFree(d_qout);
  cudaFree(d_kv_fp16); cudaFree(d_kv_fp8); cudaFree(d_out_fp16); cudaFree(d_out_fp8);
  cudaFree(d_out_split); cudaFree(d_ws); cudaFree(d_inv); cudaFree(d_sink);
  cudaFree(d_bt); cudaFree(d_t2s); cudaFree(d_pos); cudaFree(d_slots);
  std::printf("[PASS] mla_latent576_fp8_ds (vs_fp16=%.2e, split_err=%.2e, rope_exact=1)\n",
              max_err, max_split);
}


static void test_mla_latent_hmma_prefill(OnecatStream stream) {
  // seq_len = 48 (>= 32) exercises both tok16 (SWA) and head16 (sparse TopK) WMMA kernels
  // for FP16 and fp8_ds_mla against exact CPU reference.
  const int H = 16, seq_len = 128, block_size = 16, max_blocks = 8, topk = 20, win = 24;
  std::vector<__half> h_ql(seq_len * H * 512), h_qp(seq_len * H * 64);
  std::vector<__half> h_kvc(seq_len * 512), h_kpe(seq_len * 64);
  std::vector<float> h_inv(32), h_sink(H);
  for (int i = 0; i < (int)h_ql.size(); ++i) h_ql[i] = __float2half(det_val(i + 17) * 0.25f);
  for (int i = 0; i < (int)h_qp.size(); ++i) h_qp[i] = __float2half(det_val(i + 41) * 0.25f);
  for (int i = 0; i < (int)h_kvc.size(); ++i) h_kvc[i] = __float2half(det_val(i + 83) * 0.35f);
  for (int i = 0; i < (int)h_kpe.size(); ++i) h_kpe[i] = __float2half(det_val(i + 127) * 0.30f);
  for (int i = 0; i < 32; ++i) h_inv[i] = std::pow(10000.0f, -2.0f * i / 64.0f);
  for (int h = 0; h < H; ++h) h_sink[h] = -0.4f + 0.03f * h;

  std::vector<int32_t> h_bt = {0, 1, 2, 3, 4, 5, 6, 7};
  std::vector<int32_t> h_t2s(seq_len, 0), h_pos(seq_len), h_slots(seq_len);
  std::vector<int32_t> h_topk(seq_len * topk, -1);
  for (int t = 0; t < seq_len; ++t) {
    h_pos[t] = t;
    h_slots[t] = t;
    for (int j = 0; j < topk; ++j) {
      int p = t - j * 2;
      h_topk[t * topk + j] = (p >= 0) ? p : -1;
    }
  }

  void *d_ql, *d_qp, *d_kvc, *d_kpe, *d_qout, *d_kv_fp16;
  void *d_out_swa16, *d_out_swa8, *d_out_sp16, *d_out_sp8;
  uint8_t* d_kv_fp8;
  float *d_inv, *d_sink;
  int32_t *d_bt, *d_t2s, *d_pos, *d_slots, *d_topk;
  CHECK_CUDA(cudaMalloc(&d_ql, h_ql.size() * 2));
  CHECK_CUDA(cudaMalloc(&d_qp, h_qp.size() * 2));
  CHECK_CUDA(cudaMalloc(&d_kvc, h_kvc.size() * 2));
  CHECK_CUDA(cudaMalloc(&d_kpe, h_kpe.size() * 2));
  CHECK_CUDA(cudaMalloc(&d_qout, seq_len * H * 576 * 2));
  CHECK_CUDA(cudaMalloc(&d_kv_fp16, max_blocks * block_size * 576 * 2));
  CHECK_CUDA(cudaMalloc(&d_kv_fp8, max_blocks * block_size * 656));
  CHECK_CUDA(cudaMalloc(&d_out_swa16, seq_len * H * 512 * 2));
  CHECK_CUDA(cudaMalloc(&d_out_swa8, seq_len * H * 512 * 2));
  CHECK_CUDA(cudaMalloc(&d_out_sp16, seq_len * H * 512 * 2));
  CHECK_CUDA(cudaMalloc(&d_out_sp8, seq_len * H * 512 * 2));
  CHECK_CUDA(cudaMalloc(&d_inv, 32 * 4));
  CHECK_CUDA(cudaMalloc(&d_sink, H * 4));
  CHECK_CUDA(cudaMalloc(&d_bt, h_bt.size() * 4));
  CHECK_CUDA(cudaMalloc(&d_t2s, seq_len * 4));
  CHECK_CUDA(cudaMalloc(&d_pos, seq_len * 4));
  CHECK_CUDA(cudaMalloc(&d_slots, seq_len * 4));
  CHECK_CUDA(cudaMalloc(&d_topk, h_topk.size() * 4));

  CHECK_CUDA(cudaMemcpy(d_ql, h_ql.data(), h_ql.size() * 2, cudaMemcpyHostToDevice));
  CHECK_CUDA(cudaMemcpy(d_qp, h_qp.data(), h_qp.size() * 2, cudaMemcpyHostToDevice));
  CHECK_CUDA(cudaMemcpy(d_kvc, h_kvc.data(), h_kvc.size() * 2, cudaMemcpyHostToDevice));
  CHECK_CUDA(cudaMemcpy(d_kpe, h_kpe.data(), h_kpe.size() * 2, cudaMemcpyHostToDevice));
  CHECK_CUDA(cudaMemcpy(d_inv, h_inv.data(), 32 * 4, cudaMemcpyHostToDevice));
  CHECK_CUDA(cudaMemcpy(d_sink, h_sink.data(), H * 4, cudaMemcpyHostToDevice));
  CHECK_CUDA(cudaMemcpy(d_bt, h_bt.data(), h_bt.size() * 4, cudaMemcpyHostToDevice));
  CHECK_CUDA(cudaMemcpy(d_t2s, h_t2s.data(), seq_len * 4, cudaMemcpyHostToDevice));
  CHECK_CUDA(cudaMemcpy(d_pos, h_pos.data(), seq_len * 4, cudaMemcpyHostToDevice));
  CHECK_CUDA(cudaMemcpy(d_slots, h_slots.data(), seq_len * 4, cudaMemcpyHostToDevice));
  CHECK_CUDA(cudaMemcpy(d_topk, h_topk.data(), h_topk.size() * 4, cudaMemcpyHostToDevice));

  OnecatInterleavedRopeJoinDesc r16{};
  r16.q_latent_fp16 = d_ql; r16.q_pe_fp16 = d_qp; r16.kv_c_fp16 = d_kvc; r16.k_pe_fp16 = d_kpe;
  r16.inv_freq_fp32 = d_inv; r16.positions = d_pos; r16.slot_mapping = d_slots;
  r16.q_out_fp16 = d_qout; r16.kv_cache_fp16 = d_kv_fp16;
  r16.num_tokens = seq_len; r16.num_heads = H; r16.kv_lora_rank = 512; r16.rope_dim = 64;
  CHECK(onecat_mla_interleaved_rope_join_fp16(&r16, stream));

  OnecatInterleavedRopeJoinFp8DsDesc r8{};
  r8.q_latent_fp16 = d_ql; r8.q_pe_fp16 = d_qp; r8.kv_c_fp16 = d_kvc; r8.k_pe_fp16 = d_kpe;
  r8.inv_freq_fp32 = d_inv; r8.positions = d_pos; r8.slot_mapping = d_slots;
  r8.q_out_fp16 = d_qout; r8.kv_cache_fp8_ds = d_kv_fp8;
  r8.num_tokens = seq_len; r8.num_heads = H; r8.kv_lora_rank = 512; r8.rope_dim = 64;
  CHECK(onecat_mla_interleaved_rope_join_fp8_ds(&r8, stream));

  const float scale = 1.0f / std::sqrt(256.0f);
  OnecatMlaLatentAttnDesc a16{};
  a16.q_fp16 = d_qout; a16.kv_cache_fp16 = d_kv_fp16;
  a16.block_table = d_bt; a16.token_to_seq = d_t2s; a16.positions = d_pos;
  a16.attn_sink_fp32 = d_sink; a16.out_fp16 = d_out_swa16;
  a16.num_tokens = seq_len; a16.num_q_heads = H;
  a16.max_blocks_per_seq = max_blocks; a16.block_size = block_size;
  a16.window_size = win; a16.softmax_scale = scale;
  CHECK(onecat_attn_mla_latent_fp16(&a16, stream));

  a16.window_size = 0; a16.topk_indices = d_topk; a16.topk = topk; a16.out_fp16 = d_out_sp16;
  CHECK(onecat_attn_mla_latent_fp16(&a16, stream));

  OnecatMlaLatentAttnFp8DsDesc a8{};
  a8.q_fp16 = d_qout; a8.kv_cache_fp8_ds = d_kv_fp8;
  a8.block_table = d_bt; a8.token_to_seq = d_t2s; a8.positions = d_pos;
  a8.attn_sink_fp32 = d_sink; a8.out_fp16 = d_out_swa8;
  a8.num_tokens = seq_len; a8.num_q_heads = H;
  a8.max_blocks_per_seq = max_blocks; a8.block_size = block_size;
  a8.window_size = win; a8.softmax_scale = scale;
  CHECK(onecat_attn_mla_latent_fp8_ds(&a8, stream));

  a8.window_size = 0; a8.topk_indices = d_topk; a8.topk = topk; a8.out_fp16 = d_out_sp8;
  CHECK(onecat_attn_mla_latent_fp8_ds(&a8, stream));
  CHECK_CUDA(cudaDeviceSynchronize());

  std::vector<__half> h_q(seq_len * H * 576), h_kv(seq_len * 576);
  std::vector<__half> swa16(seq_len * H * 512), swa8(seq_len * H * 512);
  std::vector<__half> sp16(seq_len * H * 512), sp8(seq_len * H * 512);
  CHECK_CUDA(cudaMemcpy(h_q.data(), d_qout, h_q.size() * 2, cudaMemcpyDeviceToHost));
  CHECK_CUDA(cudaMemcpy(h_kv.data(), d_kv_fp16, h_kv.size() * 2, cudaMemcpyDeviceToHost));
  CHECK_CUDA(cudaMemcpy(swa16.data(), d_out_swa16, swa16.size() * 2, cudaMemcpyDeviceToHost));
  CHECK_CUDA(cudaMemcpy(swa8.data(), d_out_swa8, swa8.size() * 2, cudaMemcpyDeviceToHost));
  CHECK_CUDA(cudaMemcpy(sp16.data(), d_out_sp16, sp16.size() * 2, cudaMemcpyDeviceToHost));
  CHECK_CUDA(cudaMemcpy(sp8.data(), d_out_sp8, sp8.size() * 2, cudaMemcpyDeviceToHost));

  float err_swa_ref = 0.0f, err_swa_fp8 = 0.0f, err_sp_ref = 0.0f, err_sp_fp8 = 0.0f;
  for (int t = 0; t < seq_len; ++t) {
    int start = std::max(0, t - win + 1);
    for (int h = 0; h < H; ++h) {
      float m = h_sink[h];
      std::vector<float> scores(t - start + 1);
      for (int p = start; p <= t; ++p) {
        float s = 0.0f;
        for (int d = 0; d < 576; ++d)
          s += __half2float(h_q[(t * H + h) * 576 + d]) * __half2float(h_kv[p * 576 + d]);
        scores[p - start] = s * scale;
        m = std::max(m, scores[p - start]);
      }
      float l = std::exp(h_sink[h] - m);
      std::vector<float> acc(512, 0.0f);
      for (int p = start; p <= t; ++p) {
        float w = std::exp(scores[p - start] - m);
        l += w;
        for (int d = 0; d < 512; ++d) acc[d] += w * __half2float(h_kv[p * 576 + d]);
      }
      for (int d = 0; d < 512; ++d) {
        size_t idx = (size_t)(t * H + h) * 512 + d;
        err_swa_ref = std::max(err_swa_ref, std::fabs(__half2float(swa16[idx]) - acc[d] / l));
        err_swa_fp8 = std::max(err_swa_fp8, std::fabs(__half2float(swa16[idx]) - __half2float(swa8[idx])));
      }
      // Sparse TopK ref
      float ms = h_sink[h];
      std::vector<float> sscores(topk, -1e30f);
      for (int j = 0; j < topk; ++j) {
        int p = h_topk[t * topk + j];
        if (p < 0) continue;
        float s = 0.0f;
        for (int d = 0; d < 576; ++d)
          s += __half2float(h_q[(t * H + h) * 576 + d]) * __half2float(h_kv[p * 576 + d]);
        sscores[j] = s * scale;
        ms = std::max(ms, sscores[j]);
      }
      float ls = std::exp(h_sink[h] - ms);
      std::vector<float> sacc(512, 0.0f);
      for (int j = 0; j < topk; ++j) {
        int p = h_topk[t * topk + j];
        if (p < 0) continue;
        float w = std::exp(sscores[j] - ms);
        ls += w;
        for (int d = 0; d < 512; ++d) sacc[d] += w * __half2float(h_kv[p * 576 + d]);
      }
      for (int d = 0; d < 512; ++d) {
        size_t idx = (size_t)(t * H + h) * 512 + d;
        err_sp_ref = std::max(err_sp_ref, std::fabs(__half2float(sp16[idx]) - sacc[d] / ls));
        err_sp_fp8 = std::max(err_sp_fp8, std::fabs(__half2float(sp16[idx]) - __half2float(sp8[idx])));
      }
    }
  }
  if (err_swa_ref > 2e-3f || err_sp_ref > 2e-3f || err_swa_fp8 > 1.5e-2f || err_sp_fp8 > 1.5e-2f) {
    std::fprintf(stderr, "FAIL hmma prefill swa_ref=%g sp_ref=%g swa_fp8=%g sp_fp8=%g\n",
                 err_swa_ref, err_sp_ref, err_swa_fp8, err_sp_fp8);
    std::exit(1);
  }
  cudaFree(d_ql); cudaFree(d_qp); cudaFree(d_kvc); cudaFree(d_kpe); cudaFree(d_qout);
  cudaFree(d_kv_fp16); cudaFree(d_kv_fp8); cudaFree(d_out_swa16); cudaFree(d_out_swa8);
  cudaFree(d_out_sp16); cudaFree(d_out_sp8); cudaFree(d_inv); cudaFree(d_sink);
  cudaFree(d_bt); cudaFree(d_t2s); cudaFree(d_pos); cudaFree(d_slots); cudaFree(d_topk);
  std::printf("[PASS] mla_latent576_hmma (swa_ref=%.2e, sp_ref=%.2e, swa_fp8=%.2e, sp_fp8=%.2e)\n",
              err_swa_ref, err_sp_ref, err_swa_fp8, err_sp_fp8);
}

static void test_compressed_indexer_pool_parallel(OnecatStream stream) {
  // Compare chunked multi-CTA parallel pool (chunk1=67 toks -> 16 full + 3 tail,
  // chunk2=35 toks -> 1 head + 8 full + 2 tail) against token-by-token sequential
  // tail-ring path (102 single-token calls).
  const int D = 128, rope_dim = 64, ratio = 4, block_size = 16, max_blocks = 8, total_toks = 102;
  const int n1 = 67, n2 = total_toks - n1;
  std::vector<__half> h_k(total_toks * D);
  std::vector<float> h_val_w(D * D), h_gate_w(D * D), h_ape(ratio * D), h_norm(D), h_inv(rope_dim / 2);
  for (int i = 0; i < (int)h_k.size(); ++i) h_k[i] = __float2half(det_val(i + 211) * 0.4f);
  for (int i = 0; i < D * D; ++i) { h_val_w[i] = det_val(i + 313) * 0.12f; h_gate_w[i] = det_val(i + 419) * 0.15f; }
  for (int i = 0; i < D; ++i) {
    h_norm[i] = 0.9f + 0.002f * i;
  }
  for (int i = 0; i < ratio * D; ++i) h_ape[i] = det_val(i + 521) * 0.15f;
  for (int i = 0; i < rope_dim / 2; ++i) h_inv[i] = std::pow(10000.0f, -2.0f * i / rope_dim);

  std::vector<int32_t> h_bt = {0, 1, 2, 3, 4, 5, 6, 7};
  std::vector<int32_t> h_pos(total_toks), h_slots(1, 0);
  for (int t = 0; t < total_toks; ++t) h_pos[t] = t;

  void *d_k, *d_cache_par, *d_cache_seq;
  float *d_val_w, *d_gate_w, *d_ape, *d_norm, *d_inv, *d_tail_par, *d_tail_seq;
  int32_t *d_bt, *d_pos, *d_slots, *d_qsl, *d_tpos_par, *d_tpos_seq;
  const size_t cache_bytes = max_blocks * (block_size / ratio) * D * 2;
  CHECK_CUDA(cudaMalloc(&d_k, h_k.size() * 2));
  CHECK_CUDA(cudaMalloc(&d_cache_par, cache_bytes));
  CHECK_CUDA(cudaMalloc(&d_cache_seq, cache_bytes));
  CHECK_CUDA(cudaMalloc(&d_val_w, h_val_w.size() * 4));
  CHECK_CUDA(cudaMalloc(&d_gate_w, h_gate_w.size() * 4));
  CHECK_CUDA(cudaMalloc(&d_ape, h_ape.size() * 4));
  CHECK_CUDA(cudaMalloc(&d_norm, h_norm.size() * 4));
  CHECK_CUDA(cudaMalloc(&d_inv, h_inv.size() * 4));
  CHECK_CUDA(cudaMalloc(&d_tail_par, ratio * D * 4));
  CHECK_CUDA(cudaMalloc(&d_tail_seq, ratio * D * 4));
  CHECK_CUDA(cudaMalloc(&d_tpos_par, 3 * 4));
  CHECK_CUDA(cudaMalloc(&d_tpos_seq, 3 * 4));
  CHECK_CUDA(cudaMalloc(&d_bt, max_blocks * 4));
  CHECK_CUDA(cudaMalloc(&d_pos, total_toks * 4));
  CHECK_CUDA(cudaMalloc(&d_slots, 4));
  CHECK_CUDA(cudaMalloc(&d_qsl, 8));

  CHECK_CUDA(cudaMemset(d_cache_par, 0, cache_bytes));
  CHECK_CUDA(cudaMemset(d_cache_seq, 0, cache_bytes));
  CHECK_CUDA(cudaMemset(d_tail_par, 0, ratio * D * 4));
  CHECK_CUDA(cudaMemset(d_tail_seq, 0, ratio * D * 4));
  CHECK_CUDA(cudaMemset(d_tpos_par, 0, 3 * 4));
  CHECK_CUDA(cudaMemset(d_tpos_seq, 0, 3 * 4));
  CHECK_CUDA(cudaMemcpy(d_k, h_k.data(), h_k.size() * 2, cudaMemcpyHostToDevice));
  CHECK_CUDA(cudaMemcpy(d_val_w, h_val_w.data(), h_val_w.size() * 4, cudaMemcpyHostToDevice));
  CHECK_CUDA(cudaMemcpy(d_gate_w, h_gate_w.data(), h_gate_w.size() * 4, cudaMemcpyHostToDevice));
  CHECK_CUDA(cudaMemcpy(d_ape, h_ape.data(), h_ape.size() * 4, cudaMemcpyHostToDevice));
  CHECK_CUDA(cudaMemcpy(d_norm, h_norm.data(), h_norm.size() * 4, cudaMemcpyHostToDevice));
  CHECK_CUDA(cudaMemcpy(d_inv, h_inv.data(), h_inv.size() * 4, cudaMemcpyHostToDevice));
  CHECK_CUDA(cudaMemcpy(d_bt, h_bt.data(), max_blocks * 4, cudaMemcpyHostToDevice));
  CHECK_CUDA(cudaMemcpy(d_pos, h_pos.data(), total_toks * 4, cudaMemcpyHostToDevice));
  CHECK_CUDA(cudaMemcpy(d_slots, h_slots.data(), 4, cudaMemcpyHostToDevice));

  OnecatCompressedIndexPoolDesc desc{};
  desc.key_val_w_fp32 = d_val_w; desc.key_gate_w_fp32 = d_gate_w;
  desc.intra_group_ape_fp32 = d_ape; desc.key_norm_w_fp32 = d_norm;
  desc.inv_freq_fp32 = d_inv; desc.query_start_loc = d_qsl; desc.state_slots = d_slots;
  desc.block_table = d_bt; desc.num_seqs = 1; desc.max_blocks_per_seq = max_blocks;
  desc.block_size = block_size; desc.ratio = ratio; desc.dim = D; desc.rope_dim = rope_dim;
  desc.eps = 1e-6f;

  // 1. Parallel chunked run (n1=67, then n2=35)
  desc.tail_ring_fp32 = d_tail_par; desc.tail_pos_ring_i32 = d_tpos_par;
  desc.index_cache_fp16 = d_cache_par;
  int32_t q1[2] = {0, n1};
  CHECK_CUDA(cudaMemcpy(d_qsl, q1, 8, cudaMemcpyHostToDevice));
  desc.k_tok_fp16 = d_k; desc.positions = d_pos;
  CHECK(onecat_compressed_indexer_pool_fp16(&desc, stream));
  CHECK_CUDA(cudaDeviceSynchronize());

  int32_t q2[2] = {0, n2};
  CHECK_CUDA(cudaMemcpy(d_qsl, q2, 8, cudaMemcpyHostToDevice));
  desc.k_tok_fp16 = static_cast<const __half*>(d_k) + n1 * D; desc.positions = d_pos + n1;
  CHECK(onecat_compressed_indexer_pool_fp16(&desc, stream));
  CHECK_CUDA(cudaDeviceSynchronize());

  // 2. Sequential 1-token-at-a-time reference run
  desc.tail_ring_fp32 = d_tail_seq; desc.tail_pos_ring_i32 = d_tpos_seq;
  desc.index_cache_fp16 = d_cache_seq;
  int32_t q_one[2] = {0, 1};
  CHECK_CUDA(cudaMemcpy(d_qsl, q_one, 8, cudaMemcpyHostToDevice));
  for (int t = 0; t < total_toks; ++t) {
    desc.k_tok_fp16 = static_cast<const __half*>(d_k) + t * D;
    desc.positions = d_pos + t;
    CHECK(onecat_compressed_indexer_pool_fp16(&desc, stream));
  }
  CHECK_CUDA(cudaDeviceSynchronize());

  const int total_groups = total_toks / ratio;
  std::vector<__half> par(total_groups * D), seq(total_groups * D);
  CHECK_CUDA(cudaMemcpy(par.data(), d_cache_par, par.size() * 2, cudaMemcpyDeviceToHost));
  CHECK_CUDA(cudaMemcpy(seq.data(), d_cache_seq, seq.size() * 2, cudaMemcpyDeviceToHost));
  float max_err = 0.0f;
  for (size_t i = 0; i < par.size(); ++i) {
    max_err = std::max(max_err, std::fabs(__half2float(par[i]) - __half2float(seq[i])));
  }
  if (max_err > 1e-3f) {
    std::fprintf(stderr, "FAIL compressed_indexer_pool_parallel max_err=%g\n", max_err);
    std::exit(1);
  }
  cudaFree(d_k); cudaFree(d_cache_par); cudaFree(d_cache_seq); cudaFree(d_val_w);
  cudaFree(d_gate_w); cudaFree(d_ape); cudaFree(d_norm); cudaFree(d_inv);
  cudaFree(d_tail_par); cudaFree(d_tail_seq); cudaFree(d_tpos_par); cudaFree(d_tpos_seq);
  cudaFree(d_bt); cudaFree(d_pos); cudaFree(d_slots); cudaFree(d_qsl);
  std::printf("[PASS] compressed_indexer_pool_parallel (groups=%d, max_err=%.2e)\n",
              total_groups, max_err);
}


static void test_compressed_indexer_topk(OnecatStream stream) {
  // Verify SM70 WMMA compressed_indexer_score (both T=1 and T=10 multi-seq) + 4-pass 8-bit radix
  // select_expand against exact CPU FP32 scores across 260 groups (group_topk=64).
  const int H = 16, D = 128, rope_dim = 64, ratio = 4, block_size = 16;
  const int max_groups = 260, group_topk = 64;
  const int max_blocks = (max_groups * ratio + block_size - 1) / block_size;
  const int groups_per_block = block_size / ratio;
  const float w_scale = 1.0f / std::sqrt(static_cast<float>(H * D));

  for (int T : {1, 10}) {
    const int num_seqs = (T > 1) ? 2 : 1;
    std::vector<__half> h_q(T * H * D), h_hw(T * H), h_ic(num_seqs * max_blocks * groups_per_block * D);
    std::vector<float> h_inv(rope_dim / 2);
    for (int i = 0; i < (int)h_q.size(); ++i) h_q[i] = __float2half(det_val(i + 19 + T) * 0.35f);
    for (int i = 0; i < (int)h_hw.size(); ++i) h_hw[i] = __float2half(det_val(i + 73 + T) * 0.5f + 0.25f);
    for (int i = 0; i < (int)h_ic.size(); ++i) h_ic[i] = __float2half(det_val(i + 131 + T) * 0.35f);
    for (int i = 0; i < rope_dim / 2; ++i) h_inv[i] = std::pow(10000.0f, -2.0f * i / rope_dim);

    std::vector<int32_t> h_bt(num_seqs * max_blocks);
    for (int s = 0; s < num_seqs; ++s) {
      for (int b = 0; b < max_blocks; ++b) h_bt[s * max_blocks + b] = s * max_blocks + b;
    }
    std::vector<int32_t> h_t2s(T), h_pos(T);
    for (int t = 0; t < T; ++t) {
      h_t2s[t] = (T > 1 && t >= 6) ? 1 : 0;
      h_pos[t] = (h_t2s[t] == 0) ? (1000 + t) : (300 + (t - 6));
    }

    void *d_q, *d_hw, *d_ic;
    float *d_inv, *d_sc;
    int32_t *d_bt, *d_t2s, *d_pos, *d_out;
    CHECK_CUDA(cudaMalloc(&d_q, h_q.size() * 2));
    CHECK_CUDA(cudaMalloc(&d_hw, h_hw.size() * 2));
    CHECK_CUDA(cudaMalloc(&d_ic, h_ic.size() * 2));
    CHECK_CUDA(cudaMalloc(&d_inv, h_inv.size() * 4));
    CHECK_CUDA(cudaMalloc(&d_sc, T * max_groups * 4));
    CHECK_CUDA(cudaMalloc(&d_bt, h_bt.size() * 4));
    CHECK_CUDA(cudaMalloc(&d_t2s, T * 4));
    CHECK_CUDA(cudaMalloc(&d_pos, T * 4));
    CHECK_CUDA(cudaMalloc(&d_out, T * group_topk * ratio * 4));

    CHECK_CUDA(cudaMemcpy(d_q, h_q.data(), h_q.size() * 2, cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_hw, h_hw.data(), h_hw.size() * 2, cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_ic, h_ic.data(), h_ic.size() * 2, cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_inv, h_inv.data(), h_inv.size() * 4, cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_bt, h_bt.data(), h_bt.size() * 4, cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_t2s, h_t2s.data(), T * 4, cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_pos, h_pos.data(), T * 4, cudaMemcpyHostToDevice));

    OnecatCompressedIndexTopkDesc td{};
    td.q_raw_fp16 = d_q; td.head_w_fp16 = d_hw; td.index_cache_fp16 = d_ic;
    td.inv_freq_fp32 = d_inv; td.block_table = d_bt; td.token_to_seq = d_t2s;
    td.positions = d_pos; td.scores_scratch_fp32 = d_sc; td.out_topk_indices = d_out;
    td.num_tokens = T; td.num_heads = H; td.dim = D; td.rope_dim = rope_dim;
    td.max_blocks_per_seq = max_blocks; td.block_size = block_size; td.ratio = ratio;
    td.group_topk = group_topk; td.max_groups = max_groups; td.weight_scale = w_scale;
    CHECK(onecat_compressed_indexer_topk_fp16(&td, stream));
    CHECK_CUDA(cudaDeviceSynchronize());

    std::vector<float> h_sc(T * max_groups);
    std::vector<int32_t> h_out(T * group_topk * ratio);
    CHECK_CUDA(cudaMemcpy(h_sc.data(), d_sc, h_sc.size() * 4, cudaMemcpyDeviceToHost));
    CHECK_CUDA(cudaMemcpy(h_out.data(), d_out, h_out.size() * 4, cudaMemcpyDeviceToHost));

    // Exact CPU FP32 reference check for WMMA scores + causal masking + radix Top-K
    float max_sc_err = 0.0f;
    const int history = group_topk - 1;
    for (int t = 0; t < T; ++t) {
      const int sq = h_t2s[t];
      const int pos = h_pos[t];
      const int cur_g = pos / ratio;
      std::vector<float> q_rot(H * D);
      for (int h = 0; h < H; ++h) {
        for (int d = 0; d < 64; ++d) {
          q_rot[h * D + d] = __half2float(h_q[(t * H + h) * D + d]);
        }
        for (int p = 0; p < 32; ++p) {
          float ang = static_cast<float>(pos) * h_inv[p];
          float c = std::cos(ang), s = std::sin(ang);
          float x = __half2float(h_q[(t * H + h) * D + 64 + p * 2]);
          float y = __half2float(h_q[(t * H + h) * D + 64 + p * 2 + 1]);
          q_rot[h * D + 64 + p * 2] = __half2float(__float2half(x * c - y * s));
          q_rot[h * D + 64 + p * 2 + 1] = __half2float(__float2half(y * c + x * s));
        }
      }
      for (int g = 0; g < max_groups; ++g) {
        const float got = h_sc[t * max_groups + g];
        if (g >= cur_g) {
          if (got > -1e29f) {
            std::fprintf(stderr, "FAIL wmma causal mask T=%d tok=%d g=%d got=%g\n", T, t, g, got);
            std::exit(1);
          }
          continue;
        }
        const int pb = h_bt[sq * max_blocks + (g / groups_per_block)];
        const int off = g % groups_per_block;
        const __half* kptr = h_ic.data() + (pb * groups_per_block + off) * D;
        float ref = 0.0f;
        for (int h = 0; h < H; ++h) {
          float dot = 0.0f;
          for (int d = 0; d < D; ++d) dot += q_rot[h * D + d] * __half2float(kptr[d]);
          if (dot > 0.0f) ref += (__half2float(h_hw[t * H + h]) * w_scale) * dot;
        }
        max_sc_err = std::max(max_sc_err, std::fabs(got - ref));
      }
      std::vector<std::pair<float, int>> ranked;
      for (int g = 0; g < cur_g; ++g) ranked.push_back({h_sc[t * max_groups + g], g});
      std::sort(ranked.begin(), ranked.end(), [](auto a, auto b) { return a.first > b.first; });
      const float kth_score = ranked[history - 1].first;
      for (int i = 0; i < history; ++i) {
        int p0 = h_out[t * group_topk * ratio + i * ratio];
        int g = p0 / ratio;
        if (g < 0 || g >= cur_g || h_sc[t * max_groups + g] < kth_score - 1e-6f) {
          std::fprintf(stderr, "FAIL topk radix T=%d tok=%d slot=%d g=%d sc=%g kth=%g\n",
                       T, t, i, g, (g >= 0 ? h_sc[t * max_groups + g] : -999.0f), kth_score);
          std::exit(1);
        }
      }
    }
    if (max_sc_err > 2e-3f) {
      std::fprintf(stderr, "FAIL wmma indexer score T=%d max_err=%g\n", T, max_sc_err);
      std::exit(1);
    }
    cudaFree(d_q); cudaFree(d_hw); cudaFree(d_ic); cudaFree(d_inv);
    cudaFree(d_sc); cudaFree(d_bt); cudaFree(d_t2s); cudaFree(d_pos); cudaFree(d_out);
    std::printf("[PASS] compressed_indexer_wmma_topk (T=%d, groups=%d, topk=%d, max_err=%.2e)\n",
                T, max_groups, group_topk, max_sc_err);
  }
}

int main() {
  OnecatSession sess = nullptr;
  CHECK(onecat_session_create(0, &sess));
  OnecatStream stream = nullptr;
  CHECK(onecat_stream_create(sess, 0, &stream));
  test_strided_batched(sess, stream);
  test_ihc(stream);
  test_mla_latent_and_indexer(stream);
  test_mla_latent_fp8_ds(stream);
  test_mla_latent_hmma_prefill(stream);
  test_compressed_indexer_pool_parallel(stream);
  test_compressed_indexer_topk(stream);
  onecat_stream_destroy(stream);
  onecat_session_destroy(sess);
  return 0;
}
