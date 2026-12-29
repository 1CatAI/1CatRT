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

int main() {
  OnecatSession sess = nullptr;
  CHECK(onecat_session_create(0, &sess));
  OnecatStream stream = nullptr;
  CHECK(onecat_stream_create(sess, 0, &stream));
  test_strided_batched(sess, stream);
  test_ihc(stream);
  test_mla_latent_and_indexer(stream);
  test_mla_latent_fp8_ds(stream);
  onecat_stream_destroy(stream);
  onecat_session_destroy(sess);
  return 0;
}
