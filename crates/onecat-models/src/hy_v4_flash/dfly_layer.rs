// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// 1CatRT — Hy4 / Hy4.1-Flash DFly2.1 Transformer Layer (Borrowed Backbone KV + Private Extra KV).
// Zero unsafe. Zero production `.unwrap()/.expect()`.

use std::ptr;

use anyhow::Result;
use onecat_ops::comm as ops_comm;
use onecat_ops::linear as ops_linear;
use onecat_ops::mla as ops_mla;
use onecat_ops::norm_hc as ops_norm;
use onecat_ops::tensor as ops_tensor;
use onecat_ops::{
    Comm, DeviceMutPtr, DevicePtr, OnecatDtype, OnecatGemmFp16StridedBatchedExDesc,
    OnecatInterleavedRopeJoinDesc, OnecatMlaLatentAttnDesc, OnecatMlaLatentAttnFp8DsDesc,
    OnecatMlaLatentAttnI8Desc, OnecatRmsNormDesc, OnecatSplit4WayDesc, OnecatStream, Session,
};

use crate::blocks::require_comm;

use super::HyV4FlashRank;
use super::types::SparseKvStorage;

impl HyV4FlashRank {
    #[allow(clippy::too_many_arguments)]
    pub(super) fn run_dfly_layer(
        &self,
        sess: &Session,
        comm: Option<&Comm>,
        d: usize,
        num_seqs: i32,
        bw: i32,
        w: i32,
        max_blocks_per_seq: i32,
        max_kv_len: i32,
        use_sparse_dfly: bool,
        stream: OnecatStream,
    ) -> Result<()> {
        let dfly = self
            .dfly
            .as_ref()
            .ok_or_else(|| anyhow::anyhow!("Hy4 DFly2.1 missing"))?;
        let layer = &dfly.layers[d];
        let attn = &layer.attn;
        let h = self.hidden_size;
        let h_loc = layer.num_local_heads;
        let q_rank = self.hy4.q_lora_rank as i32;
        let kv_rank = self.hy4.kv_lora_rank as i32;
        let nope = self.hy4.qk_nope_head_dim as i32;
        let rope = self.hy4.qk_rope_head_dim as i32;
        let v_dim = self.hy4.v_head_dim as i32;
        let _kv_dim = kv_rank + rope;

        // 1. Pre-attention RMSNorm (`d_blocks` -> `d_norm`)
        ops_norm::rms_norm_fp16(
            &OnecatRmsNormDesc {
                input: dfly.d_blocks.as_ptr(),
                weight: layer.input_layernorm.as_ptr(),
                output: dfly.d_norm.as_mut_ptr(),
                num_tokens: bw,
                hidden_size: h,
                eps: self.rms_eps,
                gemma_style: false,
                ..Default::default()
            },
            stream,
        )?;

        // 2. MLA Q + private KV projection
        attn.q_a_proj.forward(
            sess,
            dfly.d_norm.as_ptr(),
            self.scratch.q_c_mut().as_mut_ptr(),
            bw,
            self.scratch.d_workspace.as_mut_ptr(),
            self.scratch.d_workspace.len(),
            stream,
        )?;
        ops_norm::rms_norm_fp16(
            &OnecatRmsNormDesc {
                input: self.scratch.q_c().as_ptr(),
                weight: attn.q_a_norm.as_ptr(),
                output: self.scratch.q_c_mut().as_mut_ptr(),
                num_tokens: bw,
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
            bw,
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
                num_tokens: bw * h_loc,
                d0: nope,
                d1: rope,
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
                m: bw,
                n: kv_rank,
                k: nope,
                lda: h_loc * nope,
                stride_a: nope as i64,
                ldb: kv_rank,
                stride_b: (nope * kv_rank) as i64,
                ldc: h_loc * kv_rank,
                stride_c: kv_rank as i64,
                batch_count: h_loc,
                trans_a: false,
                trans_b: false,
                alpha: 1.0,
                beta: 0.0,
                out_fp32: false,
            },
            stream,
        )?;
        attn.kv_a_proj.forward(
            sess,
            dfly.d_norm.as_ptr(),
            self.scratch.kv_a_mut().as_mut_ptr(),
            bw,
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
                num_tokens: bw,
                d0: kv_rank,
                d1: rope,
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
                num_tokens: bw,
                hidden_size: kv_rank,
                eps: self.rms_eps,
                gemma_style: false,
                ..Default::default()
            },
            stream,
        )?;
        // Interleaved RoPE + write private DFly KV directly into `dfly.d_extra_kv`
        ops_mla::mla_interleaved_rope_join_fp16(
            &OnecatInterleavedRopeJoinDesc {
                q_latent_fp16: self.scratch.q_latent().as_ptr(),
                q_pe_fp16: self.scratch.q_pe().as_ptr(),
                kv_c_fp16: self.scratch.kv_c().as_ptr(),
                k_pe_fp16: self.scratch.k_pe().as_ptr(),
                inv_freq_fp32: self.d_inv_freq_sparse.as_ptr().cast::<f32>(),
                positions: dfly.d_positions.as_ptr().cast::<i32>(),
                mrope_pos3: ptr::null(),
                slot_mapping: dfly.d_slot_map.as_ptr().cast::<i32>(),
                q_out_fp16: self.scratch.q_full_mut().as_mut_ptr(),
                kv_cache_fp16: dfly.d_extra_kv.as_mut_ptr(),
                num_tokens: bw,
                num_heads: h_loc,
                kv_lora_rank: kv_rank,
                rope_dim: rope,
                mrope_s0: 0,
                mrope_s1: 0,
                mrope_s2: 0,
            },
            stream,
        )?;

        // 3. Absorbed MLA reading backbone KV of `target_kv_layer` + causal private `d_extra_kv`
        let softmax_scale = 1.0f32 / ((nope + rope) as f32).sqrt();
        let _ = max_kv_len;
        let target_sparse_slot =
            self.layers[layer.target_kv_layer]
                .sparse_slot
                .ok_or_else(|| {
                    anyhow::anyhow!(
                        "DFly target_kv_layer {} is not a sparse layer",
                        layer.target_kv_layer
                    )
                })?;
        let (topk_ptr, topk_width, topk_groups) = if use_sparse_dfly {
            let ratio = self.hy4.compressed_indexer_ratio.max(1);
            let groups = (dfly.target_index_topk / ratio).max(1) as i32;
            (
                dfly.d_step_topk[d].as_ptr().cast::<i32>(),
                dfly.target_index_topk as i32,
                groups,
            )
        } else {
            (ptr::null(), 0i32, 0i32)
        };
        let bt_ptr = if let Some(ref tkv) = self.tiered_kv
            && tkv.is_overflow_active()
        {
            tkv.resolve_layer_read(
                &self.sparse_kv,
                target_sparse_slot,
                DevicePtr::from_buf(&self.step_io.d_block_table),
                if use_sparse_dfly {
                    DevicePtr::from_buf(&dfly.d_step_topk[d])
                } else {
                    DevicePtr::null()
                },
                DevicePtr::from_buf(&dfly.d_seq_lens),
                DevicePtr::from_buf(&dfly.d_q_start),
                DevicePtr::from_buf(&dfly.d_kv_lens),
                num_seqs,
                bw,
                max_blocks_per_seq,
                topk_groups,
                false,
                stream,
            )?
            .as_typed_ptr::<i32>()
        } else {
            self.step_io.d_block_table.as_ptr().cast::<i32>()
        };
        match &self.sparse_kv {
            SparseKvStorage::Fp16(caches) => ops_mla::attn_mla_latent_fp16(
                &OnecatMlaLatentAttnDesc {
                    q_fp16: self.scratch.q_full().as_ptr(),
                    kv_cache_fp16: caches[target_sparse_slot].as_ptr(),
                    extra_kv_fp16: dfly.d_extra_kv.as_ptr(),
                    block_table: bt_ptr,
                    token_to_seq: dfly.d_t2s.as_ptr().cast::<i32>(),
                    positions: dfly.d_kv_lens.as_ptr().cast::<i32>(),
                    topk_indices: topk_ptr,
                    attn_sink_fp32: attn.sink.as_typed_ptr::<f32>(),
                    out_fp16: self.scratch.attn_latent_mut().as_mut_ptr(),
                    workspace: self.scratch.d_workspace.as_mut_ptr(),
                    workspace_bytes: self.scratch.d_workspace.len(),
                    num_tokens: bw,
                    num_q_heads: h_loc,
                    max_blocks_per_seq,
                    block_size: self.block_size,
                    window_size: 0,
                    topk: topk_width,
                    extra_kv_width: w,
                    softmax_scale,
                },
                stream,
            )?,
            SparseKvStorage::Int8 { codes, scales } => ops_mla::attn_mla_latent_i8(
                &OnecatMlaLatentAttnI8Desc {
                    q_fp16: self.scratch.q_full().as_ptr(),
                    kv_cache_i8: codes[target_sparse_slot].as_ptr().cast::<i8>(),
                    kv_scales_fp32: scales[target_sparse_slot].as_ptr().cast::<f32>(),
                    extra_kv_fp16: dfly.d_extra_kv.as_ptr(),
                    block_table: bt_ptr,
                    token_to_seq: dfly.d_t2s.as_ptr().cast::<i32>(),
                    positions: dfly.d_kv_lens.as_ptr().cast::<i32>(),
                    topk_indices: topk_ptr,
                    attn_sink_fp32: attn.sink.as_typed_ptr::<f32>(),
                    out_fp16: self.scratch.attn_latent_mut().as_mut_ptr(),
                    workspace: self.scratch.d_workspace.as_mut_ptr(),
                    workspace_bytes: self.scratch.d_workspace.len(),
                    num_tokens: bw,
                    num_q_heads: h_loc,
                    max_blocks_per_seq,
                    block_size: self.block_size,
                    window_size: 0,
                    topk: topk_width,
                    extra_kv_width: w,
                    softmax_scale,
                },
                stream,
            )?,
            SparseKvStorage::Fp8DsMla(caches) => ops_mla::attn_mla_latent_fp8_ds(
                &OnecatMlaLatentAttnFp8DsDesc {
                    q_fp16: self.scratch.q_full().as_ptr(),
                    kv_cache_fp8_ds: caches[target_sparse_slot].as_ptr().cast::<u8>(),
                    extra_kv_fp16: dfly.d_extra_kv.as_ptr(),
                    block_table: bt_ptr,
                    token_to_seq: dfly.d_t2s.as_ptr().cast::<i32>(),
                    positions: dfly.d_kv_lens.as_ptr().cast::<i32>(),
                    topk_indices: topk_ptr,
                    attn_sink_fp32: attn.sink.as_typed_ptr::<f32>(),
                    out_fp16: self.scratch.attn_latent_mut().as_mut_ptr(),
                    workspace: self.scratch.d_workspace.as_mut_ptr(),
                    workspace_bytes: self.scratch.d_workspace.len(),
                    num_tokens: bw,
                    num_q_heads: h_loc,
                    max_blocks_per_seq,
                    block_size: self.block_size,
                    window_size: 0,
                    topk: topk_width,
                    extra_kv_width: w,
                    softmax_scale,
                },
                stream,
            )?,
        }

        // 4. Value projection + linear_gate + o_proj + AllReduce + post_proj_norm + residual add
        ops_linear::gemm_fp16_strided_batched_ex(
            sess,
            &OnecatGemmFp16StridedBatchedExDesc {
                a: self.scratch.attn_latent().as_ptr(),
                b: attn.w_uv.as_ptr(),
                c: self.scratch.attn_v_mut().as_mut_ptr(),
                m: bw,
                n: v_dim,
                k: kv_rank,
                lda: h_loc * kv_rank,
                stride_a: kv_rank as i64,
                ldb: v_dim,
                stride_b: (kv_rank * v_dim) as i64,
                ldc: h_loc * v_dim,
                stride_c: v_dim as i64,
                batch_count: h_loc,
                trans_a: false,
                trans_b: false,
                alpha: 1.0,
                beta: 0.0,
                out_fp32: false,
            },
            stream,
        )?;
        attn.linear_gate.forward(
            sess,
            dfly.d_norm.as_ptr(),
            self.scratch.attn_gate_mut().as_mut_ptr(),
            bw,
            self.scratch.d_workspace.as_mut_ptr(),
            self.scratch.d_workspace.len(),
            stream,
        )?;
        ops_norm::sigmoid_mul_fp16(
            self.scratch.attn_v(),
            self.scratch.attn_gate(),
            self.scratch.attn_v_mut(),
            i64::from(bw) * i64::from(h_loc) * i64::from(v_dim),
            stream,
        )?;
        attn.o_proj.forward(
            sess,
            self.scratch.attn_v().as_ptr(),
            dfly.d_out.as_mut_ptr(),
            bw,
            self.scratch.d_workspace.as_mut_ptr(),
            self.scratch.d_workspace.len(),
            stream,
        )?;
        if self.tp_size > 1 {
            let c = require_comm(comm, "Hy4 DFly attn AllReduce")?;
            ops_comm::all_reduce(
                c,
                DevicePtr::from_buf(&dfly.d_out),
                DeviceMutPtr::from_buf(&dfly.d_out),
                (bw * h) as usize,
                OnecatDtype::ONECAT_DTYPE_FP16,
                stream,
            )?;
        }
        if !attn.post_proj_norm.is_null() {
            let ppn = attn.post_proj_norm;
            ops_norm::rms_norm_fp16(
                &OnecatRmsNormDesc {
                    input: dfly.d_out.as_ptr(),
                    weight: ppn.as_ptr(),
                    output: dfly.d_out.as_mut_ptr(),
                    num_tokens: bw,
                    hidden_size: h,
                    eps: self.rms_eps,
                    gemma_style: false,
                    ..Default::default()
                },
                stream,
            )?;
        }
        ops_norm::add_fp16(
            DevicePtr::from_buf(&dfly.d_blocks),
            DevicePtr::from_buf(&dfly.d_out),
            DeviceMutPtr::from_buf(&dfly.d_blocks),
            i64::from(bw) * i64::from(h),
            stream,
        )?;

        // 5. Pre-MLP RMSNorm + Dense SwiGLU MLP + AllReduce + residual add
        ops_norm::rms_norm_fp16(
            &OnecatRmsNormDesc {
                input: dfly.d_blocks.as_ptr(),
                weight: layer.post_attention_layernorm.as_ptr(),
                output: dfly.d_norm.as_mut_ptr(),
                num_tokens: bw,
                hidden_size: h,
                eps: self.rms_eps,
                gemma_style: false,
                ..Default::default()
            },
            stream,
        )?;
        let inter_loc = layer.mlp_inter_local;
        layer.mlp_gate_up.forward(
            sess,
            dfly.d_norm.as_ptr(),
            dfly.d_mlp_gu.as_mut_ptr(),
            bw,
            self.scratch.d_workspace.as_mut_ptr(),
            self.scratch.d_workspace.len(),
            stream,
        )?;
        ops_norm::silu_and_mul_fp16(
            DevicePtr::from_buf(&dfly.d_mlp_gu),
            DeviceMutPtr::from_buf(&dfly.d_mlp_act),
            bw,
            inter_loc,
            0.0,
            stream,
        )?;
        layer.mlp_down.forward(
            sess,
            dfly.d_mlp_act.as_ptr(),
            dfly.d_out.as_mut_ptr(),
            bw,
            self.scratch.d_workspace.as_mut_ptr(),
            self.scratch.d_workspace.len(),
            stream,
        )?;
        if self.tp_size > 1 {
            let c = require_comm(comm, "Hy4 DFly MLP AllReduce")?;
            ops_comm::all_reduce(
                c,
                DevicePtr::from_buf(&dfly.d_out),
                DeviceMutPtr::from_buf(&dfly.d_out),
                (bw * h) as usize,
                OnecatDtype::ONECAT_DTYPE_FP16,
                stream,
            )?;
        }
        ops_norm::add_fp16(
            DevicePtr::from_buf(&dfly.d_blocks),
            DevicePtr::from_buf(&dfly.d_out),
            DeviceMutPtr::from_buf(&dfly.d_blocks),
            i64::from(bw) * i64::from(h),
            stream,
        )?;
        Ok(())
    }
}
