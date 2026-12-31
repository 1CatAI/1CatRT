// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// 1CatRT — Absorbed Latent MLA (FP16 / INT8 / fp8_ds_mla) & Gated Compressed Indexer C ABI.
#pragma once

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#include "onecat/types.h"

#ifdef __cplusplus
extern "C" {
#endif

// ---- Absorbed Latent MLA (K=576=512+64, V=512) & Gated Compressed Indexer ----
typedef struct OnecatInterleavedRopeJoinDesc {
  const void* q_latent_fp16;
  const void* q_pe_fp16;
  const void* kv_c_fp16;
  const void* k_pe_fp16;
  const float* inv_freq_fp32;
  const int32_t* positions;
  const int32_t* mrope_pos3;
  const int32_t* slot_mapping;
  void* q_out_fp16;
  void* kv_cache_fp16;
  int32_t num_tokens;
  int32_t num_heads;
  int32_t kv_lora_rank;
  int32_t rope_dim;
  int32_t mrope_s0;
  int32_t mrope_s1;
  int32_t mrope_s2;
} OnecatInterleavedRopeJoinDesc;

OnecatStatus onecat_mla_interleaved_rope_join_fp16(
    const OnecatInterleavedRopeJoinDesc* desc, OnecatStream stream);

typedef struct OnecatMlaLatentAttnDesc {
  const void* q_fp16;
  const void* kv_cache_fp16;
  const void* extra_kv_fp16;
  const int32_t* block_table;
  const int32_t* token_to_seq;
  const int32_t* positions;
  const int32_t* topk_indices;
  const float* attn_sink_fp32;
  void* out_fp16;
  void* workspace;
  size_t workspace_bytes;
  int32_t num_tokens;
  int32_t num_q_heads;
  int32_t max_blocks_per_seq;
  int32_t block_size;
  int32_t window_size;
  int32_t topk;
  int32_t extra_kv_width;
  float softmax_scale;
} OnecatMlaLatentAttnDesc;

OnecatStatus onecat_attn_mla_latent_fp16(const OnecatMlaLatentAttnDesc* desc,
                                         OnecatStream stream);

typedef struct OnecatInterleavedRopeJoinI8Desc {
  const void* q_latent_fp16;
  const void* q_pe_fp16;
  const void* kv_c_fp16;
  const void* k_pe_fp16;
  const float* inv_freq_fp32;
  const int32_t* positions;
  const int32_t* mrope_pos3;
  const int32_t* slot_mapping;
  void* q_out_fp16;
  int8_t* kv_cache_i8;
  float* kv_scales_fp32;
  int32_t num_tokens;
  int32_t num_heads;
  int32_t kv_lora_rank;
  int32_t rope_dim;
  int32_t mrope_s0;
  int32_t mrope_s1;
  int32_t mrope_s2;
} OnecatInterleavedRopeJoinI8Desc;

OnecatStatus onecat_mla_interleaved_rope_join_i8(
    const OnecatInterleavedRopeJoinI8Desc* desc, OnecatStream stream);

typedef struct OnecatMlaLatentAttnI8Desc {
  const void* q_fp16;
  const int8_t* kv_cache_i8;
  const float* kv_scales_fp32;
  const void* extra_kv_fp16;
  const int32_t* block_table;
  const int32_t* token_to_seq;
  const int32_t* positions;
  const int32_t* topk_indices;
  const float* attn_sink_fp32;
  void* out_fp16;
  void* workspace;
  size_t workspace_bytes;
  int32_t num_tokens;
  int32_t num_q_heads;
  int32_t max_blocks_per_seq;
  int32_t block_size;
  int32_t window_size;
  int32_t topk;
  int32_t extra_kv_width;
  float softmax_scale;
} OnecatMlaLatentAttnI8Desc;

OnecatStatus onecat_attn_mla_latent_i8(const OnecatMlaLatentAttnI8Desc* desc,
                                       OnecatStream stream);

typedef struct OnecatInterleavedRopeJoinFp8DsDesc {
  const void* q_latent_fp16;
  const void* q_pe_fp16;
  const void* kv_c_fp16;
  const void* k_pe_fp16;
  const float* inv_freq_fp32;
  const int32_t* positions;
  const int32_t* mrope_pos3;
  const int32_t* slot_mapping;
  void* q_out_fp16;
  uint8_t* kv_cache_fp8_ds;  // [num_slots, 656]: 512B FP8 E4M3FN + 16B 4xFP32 scales + 128B FP16 RoPE
  int32_t num_tokens;
  int32_t num_heads;
  int32_t kv_lora_rank;
  int32_t rope_dim;
  int32_t mrope_s0;
  int32_t mrope_s1;
  int32_t mrope_s2;
} OnecatInterleavedRopeJoinFp8DsDesc;

OnecatStatus onecat_mla_interleaved_rope_join_fp8_ds(
    const OnecatInterleavedRopeJoinFp8DsDesc* desc, OnecatStream stream);

typedef struct OnecatMlaLatentAttnFp8DsDesc {
  const void* q_fp16;
  const uint8_t* kv_cache_fp8_ds;  // [num_slots, 656] fp8_ds_mla layout
  const void* extra_kv_fp16;
  const int32_t* block_table;
  const int32_t* token_to_seq;
  const int32_t* positions;
  const int32_t* topk_indices;
  const float* attn_sink_fp32;
  void* out_fp16;
  void* workspace;
  size_t workspace_bytes;
  int32_t num_tokens;
  int32_t num_q_heads;
  int32_t max_blocks_per_seq;
  int32_t block_size;
  int32_t window_size;
  int32_t topk;
  int32_t extra_kv_width;
  float softmax_scale;
} OnecatMlaLatentAttnFp8DsDesc;

OnecatStatus onecat_attn_mla_latent_fp8_ds(
    const OnecatMlaLatentAttnFp8DsDesc* desc, OnecatStream stream);

typedef struct OnecatCompressedIndexPoolDesc {
  const void* k_tok_fp16;
  const float* key_val_w_fp32;
  const float* key_gate_w_fp32;
  const float* intra_group_ape_fp32;
  const float* key_norm_w_fp32;
  const float* inv_freq_fp32;
  const int32_t* query_start_loc;
  const int32_t* state_slots;
  const int32_t* positions;
  const int32_t* mrope_pos3;
  const int32_t* block_table;
  float* tail_ring_fp32;
  int32_t* tail_pos_ring_i32;
  void* index_cache_fp16;
  int32_t num_seqs;
  int32_t max_blocks_per_seq;
  int32_t block_size;
  int32_t ratio;
  int32_t dim;
  int32_t rope_dim;
  float eps;
  int32_t mrope_s1;
  int32_t mrope_s2;
} OnecatCompressedIndexPoolDesc;

OnecatStatus onecat_compressed_indexer_pool_fp16(
    const OnecatCompressedIndexPoolDesc* desc, OnecatStream stream);

typedef struct OnecatCompressedIndexTopkDesc {
  const void* q_raw_fp16;
  const void* head_w_fp16;
  const void* index_cache_fp16;
  const float* inv_freq_fp32;
  const int32_t* block_table;
  const int32_t* token_to_seq;
  const int32_t* positions;
  const int32_t* mrope_pos3;
  float* scores_scratch_fp32;
  int32_t* out_topk_indices;
  int32_t num_tokens;
  int32_t num_heads;
  int32_t dim;
  int32_t rope_dim;
  int32_t max_blocks_per_seq;
  int32_t block_size;
  int32_t ratio;
  int32_t group_topk;
  int32_t max_groups;
  float weight_scale;
  int32_t mrope_s1;
  int32_t mrope_s2;
} OnecatCompressedIndexTopkDesc;

OnecatStatus onecat_compressed_indexer_topk_fp16(
    const OnecatCompressedIndexTopkDesc* desc, OnecatStream stream);

#ifdef __cplusplus
}
#endif
