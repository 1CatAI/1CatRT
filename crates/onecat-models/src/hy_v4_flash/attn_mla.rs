// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// Zero unsafe. Zero production `.unwrap()/.expect()`.

use std::ptr;

use anyhow::Result;
use onecat_ops::comm as ops_comm;
use onecat_ops::linear as ops_linear;
use onecat_ops::mla as ops_mla;
use onecat_ops::norm_hc as ops_norm;
use onecat_ops::tensor as ops_tensor;
use onecat_ops::{
    Comm, DeviceMutPtr, DevicePtr, OnecatCompressedIndexPoolDesc, OnecatCompressedIndexTopkDesc,
    OnecatDtype, OnecatGemmFp16StridedBatchedExDesc, OnecatInterleavedRopeJoinDesc,
    OnecatInterleavedRopeJoinFp8DsDesc, OnecatInterleavedRopeJoinI8Desc, OnecatMlaLatentAttnDesc,
    OnecatMlaLatentAttnFp8DsDesc, OnecatMlaLatentAttnI8Desc, OnecatRmsNormDesc,
    OnecatSplit4WayDesc, OnecatStream, Session,
};

use super::mlp_moe::gemm_fp16_simple;
use super::types::{Hy4LayerWeights, SparseKvStorage};
use super::{HyV4FlashRank, IDX_SCORE_TILE};
use crate::blocks::require_comm;

impl HyV4FlashRank {
    #[allow(clippy::too_many_arguments)]
    pub(super) fn run_mla_layer(
        &self,
        sess: &Session,
        comm: Option<&Comm>,
        layer_idx: usize,
        num_seqs: i32,
        num_tokens: i32,
        max_kv_len: i32,
        max_blocks_per_seq: i32,
        stream: OnecatStream,
    ) -> Result<()> {
        let layer: &Hy4LayerWeights = &self.layers[layer_idx];
        let attn = &layer.attn;
        let h = self.hidden_size;
        let h_loc = layer.num_local_heads;
        let q_rank = self.hy4.q_lora_rank as i32;
        let kv_rank = self.hy4.kv_lora_rank as i32;
        let qk_nope = self.hy4.qk_nope_head_dim as i32;
        let qk_rope = self.hy4.qk_rope_head_dim as i32;
        let qk_dim = qk_nope + qk_rope;
        let v_dim = self.hy4.v_head_dim as i32;
        let _kv_dim = kv_rank + qk_rope;

        attn.q_a_proj.forward(
            sess,
            self.scratch.d_block_in.as_ptr(),
            self.scratch.d_q_c.as_mut_ptr(),
            num_tokens,
            self.scratch.d_workspace.as_mut_ptr(),
            self.scratch.d_workspace.len(),
            stream,
        )?;
        ops_norm::rms_norm_fp16(
            &OnecatRmsNormDesc {
                input: self.scratch.d_q_c.as_ptr(),
                weight: attn.q_a_norm.as_ptr(),
                output: self.scratch.d_q_c.as_mut_ptr(),
                num_tokens,
                hidden_size: q_rank,
                eps: self.rms_eps,
                gemma_style: false,
                ..Default::default()
            },
            stream,
        )?;
        attn.q_b_proj.forward(
            sess,
            self.scratch.d_q_c.as_ptr(),
            self.scratch.d_q_b.as_mut_ptr(),
            num_tokens,
            self.scratch.d_workspace.as_mut_ptr(),
            self.scratch.d_workspace.len(),
            stream,
        )?;
        ops_tensor::split_4way_fp16(
            &OnecatSplit4WayDesc {
                src: self.scratch.d_q_b.as_ptr(),
                out0: self.scratch.d_q_nope_t.as_mut_ptr(),
                out1: self.scratch.d_q_pe.as_mut_ptr(),
                out2: ptr::null_mut(),
                out3: ptr::null_mut(),
                num_tokens: num_tokens * h_loc,
                d0: qk_nope,
                d1: qk_rope,
                d2: 0,
                d3: 0,
            },
            stream,
        )?;

        ops_linear::gemm_fp16_strided_batched_ex(
            sess,
            &OnecatGemmFp16StridedBatchedExDesc {
                a: self.scratch.d_q_nope_t.as_ptr(),
                b: attn.w_uk.as_ptr(),
                c: self.scratch.d_q_latent.as_mut_ptr(),
                stride_a: qk_nope as i64,
                stride_b: (qk_nope as i64) * (kv_rank as i64),
                stride_c: kv_rank as i64,
                batch_count: h_loc,
                m: num_tokens,
                n: kv_rank,
                k: qk_nope,
                lda: h_loc * qk_nope,
                ldb: kv_rank,
                ldc: h_loc * kv_rank,
                alpha: 1.0,
                beta: 0.0,
                trans_a: false,
                trans_b: false,
                out_fp32: false,
            },
            stream,
        )?;

        attn.kv_a_proj.forward(
            sess,
            self.scratch.d_block_in.as_ptr(),
            self.scratch.d_kv_a.as_mut_ptr(),
            num_tokens,
            self.scratch.d_workspace.as_mut_ptr(),
            self.scratch.d_workspace.len(),
            stream,
        )?;
        ops_tensor::split_4way_fp16(
            &OnecatSplit4WayDesc {
                src: self.scratch.d_kv_a.as_ptr(),
                out0: self.scratch.d_kv_c.as_mut_ptr(),
                out1: self.scratch.d_k_pe.as_mut_ptr(),
                out2: ptr::null_mut(),
                out3: ptr::null_mut(),
                num_tokens,
                d0: kv_rank,
                d1: qk_rope,
                d2: 0,
                d3: 0,
            },
            stream,
        )?;
        ops_norm::rms_norm_fp16(
            &OnecatRmsNormDesc {
                input: self.scratch.d_kv_c.as_ptr(),
                weight: attn.kv_a_norm.as_ptr(),
                output: self.scratch.d_kv_c.as_mut_ptr(),
                num_tokens,
                hidden_size: kv_rank,
                eps: self.rms_eps,
                gemma_style: false,
                ..Default::default()
            },
            stream,
        )?;

        let inv_freq = if layer.is_swa {
            self.d_inv_freq_swa.as_ptr().cast::<f32>()
        } else {
            self.d_inv_freq_sparse.as_ptr().cast::<f32>()
        };
        let mrope_pos3 = if self.step_io.has_active_mrope {
            self.step_io
                .d_mrope_positions
                .as_ref()
                .map_or(ptr::null(), |b| b.as_ptr().cast::<i32>())
        } else {
            ptr::null()
        };
        let [ms0, ms1, ms2] = self.mrope_section;

        let softmax_scale = 1.0f32 / (qk_dim as f32).sqrt();
        if let Some(swa_idx) = layer.swa_slot {
            let swa = self.swa_ring.as_ref().ok_or_else(|| {
                anyhow::anyhow!("Hy4 SWA layer {layer_idx} missing SwaRingManager")
            })?;
            let pair = &swa.arena.layers[swa_idx / 2];
            let kv_buf = if swa_idx % 2 == 0 {
                &pair.k_cache
            } else {
                &pair.v_cache
            };
            ops_mla::mla_interleaved_rope_join_fp16(
                &OnecatInterleavedRopeJoinDesc {
                    q_latent_fp16: self.scratch.d_q_latent.as_ptr(),
                    q_pe_fp16: self.scratch.d_q_pe.as_ptr(),
                    kv_c_fp16: self.scratch.d_kv_c.as_ptr(),
                    k_pe_fp16: self.scratch.d_k_pe.as_ptr(),
                    inv_freq_fp32: inv_freq,
                    positions: self.step_io.d_positions.as_ptr().cast::<i32>(),
                    mrope_pos3,
                    slot_mapping: swa.d_slot_mapping_ptr(),
                    q_out_fp16: self.scratch.d_q_full.as_mut_ptr(),
                    kv_cache_fp16: kv_buf.as_mut_ptr(),
                    num_tokens,
                    num_heads: h_loc,
                    kv_lora_rank: kv_rank,
                    rope_dim: qk_rope,
                    mrope_s0: ms0,
                    mrope_s1: ms1,
                    mrope_s2: ms2,
                },
                stream,
            )?;
            ops_mla::attn_mla_latent_fp16(
                &OnecatMlaLatentAttnDesc {
                    q_fp16: self.scratch.d_q_full.as_ptr(),
                    kv_cache_fp16: kv_buf.as_ptr(),
                    extra_kv_fp16: ptr::null(),
                    block_table: swa.d_block_table_ptr(),
                    token_to_seq: self.step_io.d_token_to_seq.as_ptr().cast::<i32>(),
                    positions: self.step_io.d_positions.as_ptr().cast::<i32>(),
                    topk_indices: ptr::null(),
                    attn_sink_fp32: attn.sink.as_typed_ptr::<f32>(),
                    out_fp16: self.scratch.d_attn_latent.as_mut_ptr(),
                    workspace: self.scratch.d_workspace.as_mut_ptr(),
                    workspace_bytes: self.scratch.d_workspace.len(),
                    num_tokens,
                    num_q_heads: h_loc,
                    max_blocks_per_seq,
                    block_size: self.block_size,
                    window_size: self.hy4.sliding_window as i32,
                    topk: 0,
                    extra_kv_width: 0,
                    softmax_scale,
                },
                stream,
            )?;
        } else {
            let s_slot = layer.sparse_slot.ok_or_else(|| {
                anyhow::anyhow!("Hy4 sparse layer {layer_idx} missing sparse_slot")
            })?;
            match &self.sparse_kv {
                SparseKvStorage::Fp16(caches) => ops_mla::mla_interleaved_rope_join_fp16(
                    &OnecatInterleavedRopeJoinDesc {
                        q_latent_fp16: self.scratch.d_q_latent.as_ptr(),
                        q_pe_fp16: self.scratch.d_q_pe.as_ptr(),
                        kv_c_fp16: self.scratch.d_kv_c.as_ptr(),
                        k_pe_fp16: self.scratch.d_k_pe.as_ptr(),
                        inv_freq_fp32: inv_freq,
                        positions: self.step_io.d_positions.as_ptr().cast::<i32>(),
                        mrope_pos3,
                        slot_mapping: self.step_io.d_slot_mapping.as_ptr().cast::<i32>(),
                        q_out_fp16: self.scratch.d_q_full.as_mut_ptr(),
                        kv_cache_fp16: caches[s_slot].as_mut_ptr(),
                        num_tokens,
                        num_heads: h_loc,
                        kv_lora_rank: kv_rank,
                        rope_dim: qk_rope,
                        mrope_s0: ms0,
                        mrope_s1: ms1,
                        mrope_s2: ms2,
                    },
                    stream,
                )?,
                SparseKvStorage::Int8 { codes, scales } => ops_mla::mla_interleaved_rope_join_i8(
                    &OnecatInterleavedRopeJoinI8Desc {
                        q_latent_fp16: self.scratch.d_q_latent.as_ptr(),
                        q_pe_fp16: self.scratch.d_q_pe.as_ptr(),
                        kv_c_fp16: self.scratch.d_kv_c.as_ptr(),
                        k_pe_fp16: self.scratch.d_k_pe.as_ptr(),
                        inv_freq_fp32: inv_freq,
                        positions: self.step_io.d_positions.as_ptr().cast::<i32>(),
                        mrope_pos3,
                        slot_mapping: self.step_io.d_slot_mapping.as_ptr().cast::<i32>(),
                        q_out_fp16: self.scratch.d_q_full.as_mut_ptr(),
                        kv_cache_i8: codes[s_slot].as_mut_ptr().cast::<i8>(),
                        kv_scales_fp32: scales[s_slot].as_mut_ptr().cast::<f32>(),
                        num_tokens,
                        num_heads: h_loc,
                        kv_lora_rank: kv_rank,
                        rope_dim: qk_rope,
                        mrope_s0: ms0,
                        mrope_s1: ms1,
                        mrope_s2: ms2,
                    },
                    stream,
                )?,
                SparseKvStorage::Fp8DsMla(caches) => ops_mla::mla_interleaved_rope_join_fp8_ds(
                    &OnecatInterleavedRopeJoinFp8DsDesc {
                        q_latent_fp16: self.scratch.d_q_latent.as_ptr(),
                        q_pe_fp16: self.scratch.d_q_pe.as_ptr(),
                        kv_c_fp16: self.scratch.d_kv_c.as_ptr(),
                        k_pe_fp16: self.scratch.d_k_pe.as_ptr(),
                        inv_freq_fp32: inv_freq,
                        positions: self.step_io.d_positions.as_ptr().cast::<i32>(),
                        mrope_pos3,
                        slot_mapping: self.step_io.d_slot_mapping.as_ptr().cast::<i32>(),
                        q_out_fp16: self.scratch.d_q_full.as_mut_ptr(),
                        kv_cache_fp8_ds: caches[s_slot].as_mut_ptr().cast::<u8>(),
                        num_tokens,
                        num_heads: h_loc,
                        kv_lora_rank: kv_rank,
                        rope_dim: qk_rope,
                        mrope_s0: ms0,
                        mrope_s1: ms1,
                        mrope_s2: ms2,
                    },
                    stream,
                )?,
            }

            let (topk_ptr, topk_width) = if let Some(idx_w) = attn.indexer.as_ref() {
                let idx_heads = self.hy4.compressed_indexer_num_heads as i32;
                let idx_dim = self.hy4.compressed_indexer_head_dim as i32;
                let ratio = self.hy4.compressed_indexer_ratio as i32;
                let group_topk = self.hy4.compressed_indexer_group_topk as i32;

                gemm_fp16_simple(
                    sess,
                    self.scratch.d_block_in.as_ptr(),
                    idx_w.tok_k_proj.as_ptr(),
                    self.scratch.d_idx_ktok.as_mut_ptr(),
                    num_tokens,
                    idx_dim,
                    h,
                    0.0,
                    stream,
                )?;
                ops_norm::rms_norm_fp16(
                    &OnecatRmsNormDesc {
                        input: self.scratch.d_idx_ktok.as_ptr(),
                        weight: idx_w.tok_k_norm.as_ptr(),
                        output: self.scratch.d_idx_ktok.as_mut_ptr(),
                        num_tokens,
                        hidden_size: idx_dim,
                        eps: self.rms_eps,
                        gemma_style: false,
                        ..Default::default()
                    },
                    stream,
                )?;
                ops_mla::compressed_indexer_pool_fp16(
                    &OnecatCompressedIndexPoolDesc {
                        k_tok_fp16: self.scratch.d_idx_ktok.as_ptr(),
                        key_val_w_fp32: idx_w.k_val.as_typed_ptr::<f32>(),
                        key_gate_w_fp32: idx_w.k_gate.as_typed_ptr::<f32>(),
                        intra_group_ape_fp32: idx_w.ape.as_typed_ptr::<f32>(),
                        key_norm_w_fp32: idx_w.k_norm.as_typed_ptr::<f32>(),
                        inv_freq_fp32: inv_freq,
                        query_start_loc: self.step_io.d_query_start_loc.as_ptr().cast::<i32>(),
                        state_slots: self.step_io.d_state_slots.as_ptr().cast::<i32>(),
                        positions: self.step_io.d_positions.as_ptr().cast::<i32>(),
                        mrope_pos3,
                        block_table: self.step_io.d_block_table.as_ptr().cast::<i32>(),
                        tail_ring_fp32: self.idx_tail_rings[s_slot].as_mut_ptr().cast::<f32>(),
                        tail_pos_ring_i32: self.idx_tail_pos_rings[s_slot]
                            .as_mut_ptr()
                            .cast::<i32>(),
                        index_cache_fp16: self.idx_caches[s_slot].as_mut_ptr(),
                        num_seqs,
                        max_blocks_per_seq,
                        block_size: self.block_size,
                        ratio,
                        dim: idx_dim,
                        rope_dim: qk_rope,
                        eps: self.rms_eps,
                        mrope_s1: ms1,
                        mrope_s2: ms2,
                    },
                    stream,
                )?;

                let max_groups = (max_kv_len / ratio).clamp(1, self.max_idx_groups);
                if max_kv_len > group_topk * ratio {
                    gemm_fp16_simple(
                        sess,
                        self.scratch.d_q_c.as_ptr(),
                        idx_w.q_proj.as_ptr(),
                        self.scratch.d_idx_q.as_mut_ptr(),
                        num_tokens,
                        idx_heads * idx_dim,
                        q_rank,
                        0.0,
                        stream,
                    )?;
                    gemm_fp16_simple(
                        sess,
                        self.scratch.d_block_in.as_ptr(),
                        idx_w.head_w.as_ptr(),
                        self.scratch.d_idx_hw.as_mut_ptr(),
                        num_tokens,
                        idx_heads,
                        h,
                        0.0,
                        stream,
                    )?;
                    let w_scale = 1.0f32 / ((idx_heads * idx_dim) as f32).sqrt();
                    let topk_w = (group_topk * ratio) as usize;
                    let q_row_bytes = (idx_heads * idx_dim) as usize * 2;
                    let hw_row_bytes = idx_heads as usize * 2;
                    let mut t0 = 0usize;
                    let total_t = num_tokens as usize;
                    while t0 < total_t {
                        let tile = (total_t - t0).min(IDX_SCORE_TILE);
                        let tile_mrope = if self.step_io.has_active_mrope {
                            self.step_io
                                .d_mrope_positions
                                .as_ref()
                                .map_or(ptr::null(), |b| {
                                    DevicePtr::from_buf_offset(b, t0 * 3 * 4).as_typed_ptr::<i32>()
                                })
                        } else {
                            ptr::null()
                        };
                        ops_mla::compressed_indexer_topk_fp16(
                            &OnecatCompressedIndexTopkDesc {
                                q_raw_fp16: DevicePtr::from_buf_offset(
                                    &self.scratch.d_idx_q,
                                    t0 * q_row_bytes,
                                )
                                .as_ptr(),
                                head_w_fp16: DevicePtr::from_buf_offset(
                                    &self.scratch.d_idx_hw,
                                    t0 * hw_row_bytes,
                                )
                                .as_ptr(),
                                index_cache_fp16: self.idx_caches[s_slot].as_ptr(),
                                inv_freq_fp32: inv_freq,
                                block_table: self.step_io.d_block_table.as_ptr().cast::<i32>(),
                                token_to_seq: DevicePtr::from_buf_offset(
                                    &self.step_io.d_token_to_seq,
                                    t0 * 4,
                                )
                                .as_typed_ptr::<i32>(),
                                positions: DevicePtr::from_buf_offset(
                                    &self.step_io.d_positions,
                                    t0 * 4,
                                )
                                .as_typed_ptr::<i32>(),
                                mrope_pos3: tile_mrope,
                                scores_scratch_fp32: self
                                    .scratch
                                    .d_idx_scores
                                    .as_mut_ptr()
                                    .cast::<f32>(),
                                out_topk_indices: DeviceMutPtr::from_buf_offset(
                                    &self.scratch.d_topk_indices,
                                    t0 * topk_w * 4,
                                )
                                .as_typed_mut_ptr::<i32>(),
                                num_tokens: tile as i32,
                                num_heads: idx_heads,
                                dim: idx_dim,
                                rope_dim: qk_rope,
                                max_blocks_per_seq,
                                block_size: self.block_size,
                                ratio,
                                group_topk,
                                max_groups,
                                weight_scale: w_scale,
                                mrope_s1: ms1,
                                mrope_s2: ms2,
                            },
                            stream,
                        )?;
                        t0 += tile;
                    }
                    (
                        self.scratch.d_topk_indices.as_ptr().cast::<i32>(),
                        group_topk * ratio,
                    )
                } else {
                    (ptr::null(), 0i32)
                }
            } else {
                (ptr::null(), 0i32)
            };

            match &self.sparse_kv {
                SparseKvStorage::Fp16(caches) => ops_mla::attn_mla_latent_fp16(
                    &OnecatMlaLatentAttnDesc {
                        q_fp16: self.scratch.d_q_full.as_ptr(),
                        kv_cache_fp16: caches[s_slot].as_ptr(),
                        extra_kv_fp16: ptr::null(),
                        block_table: self.step_io.d_block_table.as_ptr().cast::<i32>(),
                        token_to_seq: self.step_io.d_token_to_seq.as_ptr().cast::<i32>(),
                        positions: self.step_io.d_positions.as_ptr().cast::<i32>(),
                        topk_indices: topk_ptr,
                        attn_sink_fp32: attn.sink.as_typed_ptr::<f32>(),
                        out_fp16: self.scratch.d_attn_latent.as_mut_ptr(),
                        workspace: self.scratch.d_workspace.as_mut_ptr(),
                        workspace_bytes: self.scratch.d_workspace.len(),
                        num_tokens,
                        num_q_heads: h_loc,
                        max_blocks_per_seq,
                        block_size: self.block_size,
                        window_size: 0,
                        topk: topk_width,
                        extra_kv_width: 0,
                        softmax_scale,
                    },
                    stream,
                )?,
                SparseKvStorage::Int8 { codes, scales } => ops_mla::attn_mla_latent_i8(
                    &OnecatMlaLatentAttnI8Desc {
                        q_fp16: self.scratch.d_q_full.as_ptr(),
                        kv_cache_i8: codes[s_slot].as_ptr().cast::<i8>(),
                        kv_scales_fp32: scales[s_slot].as_ptr().cast::<f32>(),
                        extra_kv_fp16: ptr::null(),
                        block_table: self.step_io.d_block_table.as_ptr().cast::<i32>(),
                        token_to_seq: self.step_io.d_token_to_seq.as_ptr().cast::<i32>(),
                        positions: self.step_io.d_positions.as_ptr().cast::<i32>(),
                        topk_indices: topk_ptr,
                        attn_sink_fp32: attn.sink.as_typed_ptr::<f32>(),
                        out_fp16: self.scratch.d_attn_latent.as_mut_ptr(),
                        workspace: self.scratch.d_workspace.as_mut_ptr(),
                        workspace_bytes: self.scratch.d_workspace.len(),
                        num_tokens,
                        num_q_heads: h_loc,
                        max_blocks_per_seq,
                        block_size: self.block_size,
                        window_size: 0,
                        topk: topk_width,
                        extra_kv_width: 0,
                        softmax_scale,
                    },
                    stream,
                )?,
                SparseKvStorage::Fp8DsMla(caches) => ops_mla::attn_mla_latent_fp8_ds(
                    &OnecatMlaLatentAttnFp8DsDesc {
                        q_fp16: self.scratch.d_q_full.as_ptr(),
                        kv_cache_fp8_ds: caches[s_slot].as_ptr().cast::<u8>(),
                        extra_kv_fp16: ptr::null(),
                        block_table: self.step_io.d_block_table.as_ptr().cast::<i32>(),
                        token_to_seq: self.step_io.d_token_to_seq.as_ptr().cast::<i32>(),
                        positions: self.step_io.d_positions.as_ptr().cast::<i32>(),
                        topk_indices: topk_ptr,
                        attn_sink_fp32: attn.sink.as_typed_ptr::<f32>(),
                        out_fp16: self.scratch.d_attn_latent.as_mut_ptr(),
                        workspace: self.scratch.d_workspace.as_mut_ptr(),
                        workspace_bytes: self.scratch.d_workspace.len(),
                        num_tokens,
                        num_q_heads: h_loc,
                        max_blocks_per_seq,
                        block_size: self.block_size,
                        window_size: 0,
                        topk: topk_width,
                        extra_kv_width: 0,
                        softmax_scale,
                    },
                    stream,
                )?,
            }
        }

        ops_linear::gemm_fp16_strided_batched_ex(
            sess,
            &OnecatGemmFp16StridedBatchedExDesc {
                a: self.scratch.d_attn_latent.as_ptr(),
                b: attn.w_uv.as_ptr(),
                c: self.scratch.d_attn_v.as_mut_ptr(),
                stride_a: kv_rank as i64,
                stride_b: (kv_rank as i64) * (v_dim as i64),
                stride_c: v_dim as i64,
                batch_count: h_loc,
                m: num_tokens,
                n: v_dim,
                k: kv_rank,
                lda: h_loc * kv_rank,
                ldb: v_dim,
                ldc: h_loc * v_dim,
                alpha: 1.0,
                beta: 0.0,
                trans_a: false,
                trans_b: false,
                out_fp32: false,
            },
            stream,
        )?;

        attn.linear_gate.forward(
            sess,
            self.scratch.d_block_in.as_ptr(),
            self.scratch.d_attn_gate.as_mut_ptr(),
            num_tokens,
            self.scratch.d_workspace.as_mut_ptr(),
            self.scratch.d_workspace.len(),
            stream,
        )?;
        let gate_numel = (num_tokens as i64) * (h_loc as i64) * (v_dim as i64);
        ops_norm::sigmoid_mul_fp16(
            DevicePtr::from_buf(&self.scratch.d_attn_v),
            DevicePtr::from_buf(&self.scratch.d_attn_gate),
            DeviceMutPtr::from_buf(&self.scratch.d_attn_v),
            gate_numel,
            stream,
        )?;

        attn.o_proj.forward(
            sess,
            self.scratch.d_attn_v.as_ptr(),
            self.scratch.d_block_out.as_mut_ptr(),
            num_tokens,
            self.scratch.d_workspace.as_mut_ptr(),
            self.scratch.d_workspace.len(),
            stream,
        )?;
        if self.tp_size > 1 {
            let c = require_comm(comm, "Hy4 attention o_proj AllReduce")?;
            ops_comm::all_reduce(
                c,
                DevicePtr::from_buf(&self.scratch.d_block_out),
                DeviceMutPtr::from_buf(&self.scratch.d_block_out),
                (num_tokens as usize) * (h as usize),
                OnecatDtype::ONECAT_DTYPE_FP16,
                stream,
            )?;
        }
        ops_norm::rms_norm_fp16(
            &OnecatRmsNormDesc {
                input: self.scratch.d_block_out.as_ptr(),
                weight: attn.post_proj_norm.as_ptr(),
                output: self.scratch.d_block_out.as_mut_ptr(),
                num_tokens,
                hidden_size: h,
                eps: self.rms_eps,
                gemma_style: false,
                ..Default::default()
            },
            stream,
        )
    }
}
