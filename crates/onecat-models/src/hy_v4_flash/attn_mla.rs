// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// Zero unsafe. Zero production `.unwrap()/.expect()`.

use std::ptr;

use anyhow::Result;
use onecat_ops::comm as ops_comm;
use onecat_ops::linear as ops_linear;
use onecat_ops::mem as ops_mem;
use onecat_ops::mla as ops_mla;
use onecat_ops::norm_hc as ops_norm;
use onecat_ops::tensor as ops_tensor;
use onecat_ops::{
    Comm, DeviceMutPtr, DevicePtr, OnecatCompressedIndexPoolDesc, OnecatCompressedIndexTopkDesc,
    OnecatDtype, OnecatGemmFp16StridedBatchedExDesc, OnecatInterleavedRopeJoinDesc,
    OnecatInterleavedRopeJoinFp8DsDesc, OnecatInterleavedRopeJoinI8Desc, OnecatMlaLatentAttnDesc,
    OnecatRmsNormDesc, OnecatSplit4WayDesc, OnecatStream, Session,
};

use super::HyV4FlashRank;
use super::mlp_moe::gemm_fp16_simple;
use super::tiered_kv::prefill_sub_queries;
use super::types::{Hy4LayerWeights, SparseKvStorage};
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
        logit_token_indices: Option<&[i32]>,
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
        let kv_dim = (kv_rank + qk_rope) as usize;

        attn.q_a_proj.forward(
            sess,
            self.scratch.d_block_in.as_ptr(),
            self.scratch.q_c_mut().as_mut_ptr(),
            num_tokens,
            self.scratch.d_workspace.as_mut_ptr(),
            self.scratch.d_workspace.len(),
            stream,
        )?;
        ops_norm::rms_norm_fp16(
            &OnecatRmsNormDesc {
                input: self.scratch.q_c().as_ptr(),
                weight: attn.q_a_norm.as_ptr(),
                output: self.scratch.q_c_mut().as_mut_ptr(),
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
            self.scratch.q_c().as_ptr(),
            self.scratch.q_b_mut().as_mut_ptr(),
            num_tokens,
            self.scratch.d_workspace.as_mut_ptr(),
            self.scratch.d_workspace.len(),
            stream,
        )?;
        ops_tensor::split_4way_fp16(
            &OnecatSplit4WayDesc {
                src: self.scratch.q_b().as_ptr(),
                out0: self.scratch.q_nope_t_mut().as_mut_ptr(),
                out1: self.scratch.q_pe_mut().as_mut_ptr(),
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
                a: self.scratch.q_nope_t().as_ptr(),
                b: attn.w_uk.as_ptr(),
                c: self.scratch.q_latent_mut().as_mut_ptr(),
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
            self.scratch.kv_a_mut().as_mut_ptr(),
            num_tokens,
            self.scratch.d_workspace.as_mut_ptr(),
            self.scratch.d_workspace.len(),
            stream,
        )?;
        ops_tensor::split_4way_fp16(
            &OnecatSplit4WayDesc {
                src: self.scratch.kv_a().as_ptr(),
                out0: self.scratch.kv_c_mut().as_mut_ptr(),
                out1: self.scratch.k_pe_mut().as_mut_ptr(),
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
                input: self.scratch.kv_c().as_ptr(),
                weight: attn.kv_a_norm.as_ptr(),
                output: self.scratch.kv_c_mut().as_mut_ptr(),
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
                    q_latent_fp16: self.scratch.q_latent().as_ptr(),
                    q_pe_fp16: self.scratch.q_pe().as_ptr(),
                    kv_c_fp16: self.scratch.kv_c().as_ptr(),
                    k_pe_fp16: self.scratch.k_pe().as_ptr(),
                    inv_freq_fp32: inv_freq,
                    positions: self.step_io.d_positions.as_ptr().cast::<i32>(),
                    mrope_pos3,
                    slot_mapping: swa.d_slot_mapping_ptr(),
                    q_out_fp16: self.scratch.q_full_mut().as_mut_ptr(),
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
                    q_fp16: self.scratch.q_full().as_ptr(),
                    kv_cache_fp16: kv_buf.as_ptr(),
                    extra_kv_fp16: ptr::null(),
                    block_table: swa.d_block_table_ptr(),
                    token_to_seq: self.step_io.d_token_to_seq.as_ptr().cast::<i32>(),
                    positions: self.step_io.d_positions.as_ptr().cast::<i32>(),
                    topk_indices: ptr::null(),
                    attn_sink_fp32: attn.sink.as_typed_ptr::<f32>(),
                    out_fp16: self.scratch.attn_latent_mut().as_mut_ptr(),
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
            let virt_slots = DevicePtr::from_buf(&self.step_io.d_slot_mapping);
            let (write_slot_ptr, tiered_overflow) = match self.tiered_kv.as_ref() {
                Some(tkv) if tkv.is_overflow_active() => (
                    tkv.prepare_layer_writes(
                        &self.sparse_kv,
                        s_slot,
                        virt_slots,
                        num_tokens,
                        stream,
                    )?
                    .as_typed_ptr::<i32>(),
                    true,
                ),
                _ => (virt_slots.as_typed_ptr::<i32>(), false),
            };
            match &self.sparse_kv {
                SparseKvStorage::Fp16(caches) => ops_mla::mla_interleaved_rope_join_fp16(
                    &OnecatInterleavedRopeJoinDesc {
                        q_latent_fp16: self.scratch.q_latent().as_ptr(),
                        q_pe_fp16: self.scratch.q_pe().as_ptr(),
                        kv_c_fp16: self.scratch.kv_c().as_ptr(),
                        k_pe_fp16: self.scratch.k_pe().as_ptr(),
                        inv_freq_fp32: inv_freq,
                        positions: self.step_io.d_positions.as_ptr().cast::<i32>(),
                        mrope_pos3,
                        slot_mapping: write_slot_ptr,
                        q_out_fp16: self.scratch.q_full_mut().as_mut_ptr(),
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
                        q_latent_fp16: self.scratch.q_latent().as_ptr(),
                        q_pe_fp16: self.scratch.q_pe().as_ptr(),
                        kv_c_fp16: self.scratch.kv_c().as_ptr(),
                        k_pe_fp16: self.scratch.k_pe().as_ptr(),
                        inv_freq_fp32: inv_freq,
                        positions: self.step_io.d_positions.as_ptr().cast::<i32>(),
                        mrope_pos3,
                        slot_mapping: write_slot_ptr,
                        q_out_fp16: self.scratch.q_full_mut().as_mut_ptr(),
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
                        q_latent_fp16: self.scratch.q_latent().as_ptr(),
                        q_pe_fp16: self.scratch.q_pe().as_ptr(),
                        kv_c_fp16: self.scratch.kv_c().as_ptr(),
                        k_pe_fp16: self.scratch.k_pe().as_ptr(),
                        inv_freq_fp32: inv_freq,
                        positions: self.step_io.d_positions.as_ptr().cast::<i32>(),
                        mrope_pos3,
                        slot_mapping: write_slot_ptr,
                        q_out_fp16: self.scratch.q_full_mut().as_mut_ptr(),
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
            if tiered_overflow && let Some(ref tkv) = self.tiered_kv {
                tkv.flush_layer_writes(&self.sparse_kv, s_slot, virt_slots, num_tokens, stream)?;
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
                    self.scratch.idx_ktok_mut().as_mut_ptr(),
                    num_tokens,
                    idx_dim,
                    h,
                    0.0,
                    stream,
                )?;
                ops_norm::rms_norm_fp16(
                    &OnecatRmsNormDesc {
                        input: self.scratch.idx_ktok().as_ptr(),
                        weight: idx_w.tok_k_norm.as_ptr(),
                        output: self.scratch.idx_ktok_mut().as_mut_ptr(),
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
                        k_tok_fp16: self.scratch.idx_ktok().as_ptr(),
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
                        self.scratch.q_c().as_ptr(),
                        idx_w.q_proj.as_ptr(),
                        self.scratch.idx_q_mut().as_mut_ptr(),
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
                        self.scratch.idx_hw_mut().as_mut_ptr(),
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
                    let tile_cap = self.scratch.idx_score_tile_for_groups(max_groups);
                    let mut t0 = 0usize;
                    let total_t = num_tokens as usize;
                    while t0 < total_t {
                        let tile = (total_t - t0).min(tile_cap);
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
                                q_raw_fp16: self.scratch.idx_q_at(t0 * q_row_bytes).as_ptr(),
                                head_w_fp16: self.scratch.idx_hw_at(t0 * hw_row_bytes).as_ptr(),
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
                                    .idx_scores_mut()
                                    .as_typed_mut_ptr::<f32>(),
                                out_topk_indices: self
                                    .scratch
                                    .topk_indices_mut_at(t0 * topk_w * 4)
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
                    self.capture_dfly_topk(layer_idx, num_tokens, topk_w, logit_token_indices, stream)?;
                    (
                        self.scratch.topk_indices().as_typed_ptr::<i32>(),
                        group_topk * ratio,
                    )
                } else {
                    (ptr::null(), 0i32)
                }
            } else {
                (ptr::null(), 0i32)
            };

            if tiered_overflow && let Some(ref tkv) = self.tiered_kv {
                let topk_groups = if topk_width > 0 {
                    self.hy4.compressed_indexer_group_topk as i32
                } else {
                    0
                };
                let write_pages =
                    (num_tokens as usize).div_ceil(self.block_size as usize) + (num_seqs as usize);
                let avail_read = tkv.avail_read_slots(write_pages);
                let sub_q = if topk_groups > 0 {
                    prefill_sub_queries(
                        avail_read,
                        topk_groups as usize,
                        num_tokens as usize,
                        tkv.seq_pages(),
                    )
                } else {
                    None
                };
                if let Some(sq) = sub_q {
                    let q_locs = tkv.query_start_loc();
                    let topk_w = topk_width as usize;
                    for s in 0..(num_seqs as usize) {
                        let q_start = q_locs.get(s).copied().unwrap_or(0).max(0) as usize;
                        let q_end = q_locs
                            .get(s + 1)
                            .copied()
                            .unwrap_or(num_tokens)
                            .clamp(q_start as i32, num_tokens) as usize;
                        let seq_bt = DevicePtr::from_buf_offset(
                            &self.step_io.d_block_table,
                            s * (max_blocks_per_seq as usize) * 4,
                        );
                        let seq_len_ptr = DevicePtr::from_buf_offset(&self.step_io.d_seq_lens, s * 4);
                        let mut q_off = q_start;
                        while q_off < q_end {
                            let cur_q = (q_end - q_off).min(sq);
                            let sub_topk = self.scratch.topk_indices_at(q_off * topk_w * 4);
                            let sub_pos =
                                DevicePtr::from_buf_offset(&self.step_io.d_positions, q_off * 4);
                            let resolved_bt = tkv.resolve_layer_read(
                                &self.sparse_kv,
                                s_slot,
                                seq_bt,
                                sub_topk,
                                seq_len_ptr,
                                tkv.sub_q_start_ptr(cur_q),
                                sub_pos,
                                1,
                                cur_q as i32,
                                max_blocks_per_seq,
                                topk_groups,
                                true,
                                stream,
                            )?;
                            self.sparse_kv.run_mla_attn(
                                s_slot,
                                self.scratch.q_full_at(q_off * (h_loc as usize) * kv_dim * 2),
                                resolved_bt.as_typed_ptr::<i32>(),
                                tkv.sub_zero_t2s_ptr().as_typed_ptr::<i32>(),
                                sub_pos.as_typed_ptr::<i32>(),
                                sub_topk.as_typed_ptr::<i32>(),
                                attn.sink.as_typed_ptr::<f32>(),
                                self.scratch
                                    .attn_latent_mut_at(q_off * (h_loc as usize) * (kv_rank as usize) * 2),
                                &self.scratch.d_workspace,
                                cur_q as i32,
                                h_loc,
                                max_blocks_per_seq,
                                self.block_size,
                                topk_width,
                                softmax_scale,
                                stream,
                            )?;
                            q_off += cur_q;
                        }
                    }
                } else {
                    let resolved_bt = tkv.resolve_layer_read(
                        &self.sparse_kv,
                        s_slot,
                        DevicePtr::from_buf(&self.step_io.d_block_table),
                        if topk_groups > 0 {
                            self.scratch.topk_indices()
                        } else {
                            DevicePtr::null()
                        },
                        DevicePtr::from_buf(&self.step_io.d_seq_lens),
                        DevicePtr::from_buf(&self.step_io.d_query_start_loc),
                        DevicePtr::from_buf(&self.step_io.d_positions),
                        num_seqs,
                        num_tokens,
                        max_blocks_per_seq,
                        topk_groups,
                        true,
                        stream,
                    )?;
                    self.sparse_kv.run_mla_attn(
                        s_slot,
                        self.scratch.q_full(),
                        resolved_bt.as_typed_ptr::<i32>(),
                        self.step_io.d_token_to_seq.as_ptr().cast::<i32>(),
                        self.step_io.d_positions.as_ptr().cast::<i32>(),
                        topk_ptr,
                        attn.sink.as_typed_ptr::<f32>(),
                        self.scratch.attn_latent_mut(),
                        &self.scratch.d_workspace,
                        num_tokens,
                        h_loc,
                        max_blocks_per_seq,
                        self.block_size,
                        topk_width,
                        softmax_scale,
                        stream,
                    )?;
                }
            } else {
                self.sparse_kv.run_mla_attn(
                    s_slot,
                    self.scratch.q_full(),
                    self.step_io.d_block_table.as_ptr().cast::<i32>(),
                    self.step_io.d_token_to_seq.as_ptr().cast::<i32>(),
                    self.step_io.d_positions.as_ptr().cast::<i32>(),
                    topk_ptr,
                    attn.sink.as_typed_ptr::<f32>(),
                    self.scratch.attn_latent_mut(),
                    &self.scratch.d_workspace,
                    num_tokens,
                    h_loc,
                    max_blocks_per_seq,
                    self.block_size,
                    topk_width,
                    softmax_scale,
                    stream,
                )?;
            }
        }

        ops_linear::gemm_fp16_strided_batched_ex(
            sess,
            &OnecatGemmFp16StridedBatchedExDesc {
                a: self.scratch.attn_latent().as_ptr(),
                b: attn.w_uv.as_ptr(),
                c: self.scratch.attn_v_mut().as_mut_ptr(),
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
            self.scratch.attn_gate_mut().as_mut_ptr(),
            num_tokens,
            self.scratch.d_workspace.as_mut_ptr(),
            self.scratch.d_workspace.len(),
            stream,
        )?;
        let gate_numel = (num_tokens as i64) * (h_loc as i64) * (v_dim as i64);
        ops_norm::sigmoid_mul_fp16(
            self.scratch.attn_v(),
            self.scratch.attn_gate(),
            self.scratch.attn_v_mut(),
            gate_numel,
            stream,
        )?;

        attn.o_proj.forward(
            sess,
            self.scratch.attn_v().as_ptr(),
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

    fn capture_dfly_topk(
        &self,
        layer_idx: usize,
        num_tokens: i32,
        topk_w: usize,
        logit_token_indices: Option<&[i32]>,
        stream: OnecatStream,
    ) -> Result<()> {
        let Some(ref dfly) = self.dfly else {
            return Ok(());
        };
        let copy_w = dfly.target_index_topk.min(topk_w);
        let row_bytes = copy_w * 4;
        for (d, dl) in dfly.layers.iter().enumerate() {
            if dl.target_index_layer != layer_idx {
                continue;
            }
            if let Some(indices) = logit_token_indices {
                for (s, &src_tok) in indices.iter().enumerate() {
                    if src_tok >= 0 && src_tok < num_tokens && s < dfly.max_batch {
                        ops_mem::memcpy_d2d_async(
                            DeviceMutPtr::from_buf_offset(&dfly.d_cand_topk[d], s * row_bytes),
                            self.scratch.topk_indices_at((src_tok as usize) * topk_w * 4),
                            row_bytes,
                            stream,
                        )?;
                    }
                }
            } else if (num_tokens as usize) <= dfly.max_batch * (dfly.steps + 1) {
                if copy_w == topk_w {
                    ops_mem::memcpy_d2d_async(
                        DeviceMutPtr::from_buf(&dfly.d_cand_topk[d]),
                        self.scratch.topk_indices(),
                        (num_tokens as usize) * row_bytes,
                        stream,
                    )?;
                } else {
                    for t in 0..(num_tokens as usize) {
                        ops_mem::memcpy_d2d_async(
                            DeviceMutPtr::from_buf_offset(&dfly.d_cand_topk[d], t * row_bytes),
                            self.scratch.topk_indices_at(t * topk_w * 4),
                            row_bytes,
                            stream,
                        )?;
                    }
                }
            }
        }
        Ok(())
    }
}
