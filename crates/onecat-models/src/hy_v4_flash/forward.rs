// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// 1CatRT — Hy4 / Hy4.1-Flash Forward Execution (iHC + Engram + MLA + LatentMoE).
// Zero unsafe. Zero production `.unwrap()/.expect()`.

use std::ptr;

use anyhow::Result;
use onecat_ops::comm as ops_comm;
use onecat_ops::linear as ops_linear;
use onecat_ops::norm_hc as ops_norm;
use onecat_ops::tensor as ops_tensor;
use onecat_ops::{
    Comm, DeviceMutPtr, DevicePtr, OnecatDtype, OnecatGemmFp16Desc, OnecatIhcPostDesc,
    OnecatIhcPreDesc, OnecatNgramFp8DequantNormDesc, OnecatNgramMultiheadGateAddDesc,
    OnecatSplit4WayDesc, OnecatStream, Session,
};

use super::HyV4FlashRank;
use super::types::Hy4EngramGpuWeights;
use crate::ForwardOutcome;
use crate::blocks::require_comm;

const ENGRAM_RMS_EPS: f32 = f32::EPSILON;

impl HyV4FlashRank {
    #[allow(clippy::too_many_arguments)]
    pub(super) fn forward_prepared_impl(
        &mut self,
        sess: &Session,
        comm: Option<&Comm>,
        num_seqs: i32,
        num_tokens: i32,
        _max_q_len: i32,
        max_kv_len: i32,
        max_blocks_per_seq: i32,
        logit_token_indices: Option<&[i32]>,
        stream: OnecatStream,
    ) -> Result<ForwardOutcome> {
        if num_tokens <= 0 {
            return Ok(ForwardOutcome::Completed(self.lm_head.logits_ptr()));
        }
        self.forward_backbone_to_hidden(
            sess,
            comm,
            num_seqs,
            num_tokens,
            max_kv_len,
            max_blocks_per_seq,
            false,
            logit_token_indices,
            stream,
        )?;
        let (lm_in, lm_rows) = self.lm_head.select_lm_input(
            &self.scratch.d_block_in,
            num_seqs,
            num_tokens,
            logit_token_indices,
            false,
            stream,
        )?;
        self.lm_head.project_and_local_argmax(
            sess,
            lm_in,
            lm_rows,
            DeviceMutPtr::from_buf(&self.scratch.d_workspace),
            self.scratch.d_workspace.len(),
            0,
            0,
            stream,
        )?;
        Ok(ForwardOutcome::Completed(self.lm_head.logits_ptr()))
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn forward_backbone_to_hidden(
        &self,
        sess: &Session,
        comm: Option<&Comm>,
        num_seqs: i32,
        num_tokens: i32,
        max_kv_len: i32,
        max_blocks_per_seq: i32,
        _is_pure_decode: bool,
        logit_token_indices: Option<&[i32]>,
        stream: OnecatStream,
    ) -> Result<()> {
        if num_tokens <= 0 {
            return Ok(());
        }

        let h = self.hidden_size;
        let hc_mult = self.hy4.hc_mult as i32;

        // 1. Token embedding lookup -> [T, H] FP16 -> broadcast into 4 iHC streams [T, 4, H] FP16
        ops_tensor::embedding_lookup_fp16(
            DevicePtr::from_buf(&self.step_io.d_token_ids),
            self.embed_tokens,
            DeviceMutPtr::from_buf(&self.scratch.d_block_in),
            num_tokens,
            h,
            self.vocab_size,
            stream,
        )?;
        ops_norm::ihc_init_fp16(
            DevicePtr::from_buf(&self.scratch.d_block_in),
            DeviceMutPtr::from_buf(&self.scratch.d_streams),
            num_tokens,
            h,
            hc_mult,
            stream,
        )?;

        // 2. 42 Decoder layers
        for idx in 0..self.layers.len() {
            if self.layers[idx].engram.is_some() {
                self.run_engram_layer(sess, comm, idx, num_tokens, stream)?;
            }

            {
                let layer = &self.layers[idx];
                ops_norm::ihc_pre_fp16(
                    &OnecatIhcPreDesc {
                        streams_fp16: self.scratch.d_streams.as_ptr(),
                        fn_weight_fp32: layer.hc_attn.fn_w.as_typed_ptr::<f32>(),
                        scale_fp32: layer.hc_attn.scale.as_typed_ptr::<f32>(),
                        base_fp32: layer.hc_attn.base.as_typed_ptr::<f32>(),
                        norm_w_fp16: layer.input_layernorm.as_ptr(),
                        out_fp16: self.scratch.d_block_in.as_mut_ptr(),
                        out_post_fp32: self.scratch.d_post_gates.as_mut_ptr().cast::<f32>(),
                        num_tokens,
                        hidden_size: h,
                        hc_mult,
                        magnitude: self.hy4.hc_magnitude,
                        hc_eps: self.hy4.hc_eps,
                        norm_eps: self.rms_eps,
                        block_norm_eps: self.rms_eps,
                        has_post: true,
                    },
                    stream,
                )?;
            }

            self.run_mla_layer(
                sess,
                comm,
                idx,
                num_seqs,
                num_tokens,
                max_kv_len,
                max_blocks_per_seq,
                logit_token_indices,
                stream,
            )?;

            ops_norm::ihc_post_fp16(
                &OnecatIhcPostDesc {
                    block_out_fp16: self.scratch.d_block_out.as_ptr(),
                    post_fp32: self.scratch.d_post_gates.as_ptr().cast::<f32>(),
                    streams_inout_fp16: self.scratch.d_streams.as_mut_ptr(),
                    num_tokens,
                    hidden_size: h,
                    hc_mult,
                },
                stream,
            )?;

            {
                let layer = &self.layers[idx];
                ops_norm::ihc_pre_fp16(
                    &OnecatIhcPreDesc {
                        streams_fp16: self.scratch.d_streams.as_ptr(),
                        fn_weight_fp32: layer.hc_mlp.fn_w.as_typed_ptr::<f32>(),
                        scale_fp32: layer.hc_mlp.scale.as_typed_ptr::<f32>(),
                        base_fp32: layer.hc_mlp.base.as_typed_ptr::<f32>(),
                        norm_w_fp16: layer.post_attention_layernorm.as_ptr(),
                        out_fp16: self.scratch.d_block_in.as_mut_ptr(),
                        out_post_fp32: self.scratch.d_post_gates.as_mut_ptr().cast::<f32>(),
                        num_tokens,
                        hidden_size: h,
                        hc_mult,
                        magnitude: self.hy4.hc_magnitude,
                        hc_eps: self.hy4.hc_eps,
                        norm_eps: self.rms_eps,
                        block_norm_eps: self.rms_eps,
                        has_post: true,
                    },
                    stream,
                )?;
            }

            self.run_mlp_layer(sess, comm, idx, num_tokens, stream)?;

            ops_norm::ihc_post_fp16(
                &OnecatIhcPostDesc {
                    block_out_fp16: self.scratch.d_block_out.as_ptr(),
                    post_fp32: self.scratch.d_post_gates.as_ptr().cast::<f32>(),
                    streams_inout_fp16: self.scratch.d_streams.as_mut_ptr(),
                    num_tokens,
                    hidden_size: h,
                    hc_mult,
                },
                stream,
            )?;
        }

        if let Some(ref tkv) = self.tiered_kv {
            tkv.join_write_behind(stream)?;
        }

        // 3. Final iHC head collapse + fused model.norm -> [T, H] FP16 in d_block_in
        ops_norm::ihc_pre_fp16(
            &OnecatIhcPreDesc {
                streams_fp16: self.scratch.d_streams.as_ptr(),
                fn_weight_fp32: self.hc_head.fn_w.as_typed_ptr::<f32>(),
                scale_fp32: self.hc_head.scale.as_typed_ptr::<f32>(),
                base_fp32: self.hc_head.base.as_typed_ptr::<f32>(),
                norm_w_fp16: self.final_norm.as_ptr(),
                out_fp16: self.scratch.d_block_in.as_mut_ptr(),
                out_post_fp32: ptr::null_mut(),
                num_tokens,
                hidden_size: h,
                hc_mult,
                magnitude: self.hy4.hc_magnitude,
                hc_eps: self.hy4.hc_eps,
                norm_eps: self.rms_eps,
                block_norm_eps: self.rms_eps,
                has_post: false,
            },
            stream,
        )?;

        Ok(())
    }

    fn run_engram_layer(
        &self,
        sess: &Session,
        comm: Option<&Comm>,
        layer_idx: usize,
        num_tokens: i32,
        stream: OnecatStream,
    ) -> Result<()> {
        let eng: &Hy4EngramGpuWeights = self.layers[layer_idx]
            .engram
            .as_ref()
            .ok_or_else(|| anyhow::anyhow!("missing engram weights on layer {layer_idx}"))?;
        let ch = eng.channel_idx;
        let h = self.hidden_size;
        let hc_mult = self.hy4.hc_mult as i32;
        let local_in = eng.local_heads * eng.head_dim;

        ops_norm::ngram_fp8_dequant_norm_fp16(
            &OnecatNgramFp8DequantNormDesc {
                raw_fp8: self.engram_d_raw[ch].as_ptr().cast::<u8>(),
                scales_bf16: self.engram_d_scales[ch].as_ptr(),
                owned_mask: self.engram_d_owned[ch].as_ptr().cast::<u8>(),
                head_norm_w_fp16: eng.lookup_per_head_norms.as_ptr(),
                out_fp16: self.scratch.eng_embed_mut().as_mut_ptr(),
                num_tokens,
                local_heads: eng.local_heads,
                head_dim: eng.head_dim,
                eps: ENGRAM_RMS_EPS,
            },
            stream,
        )?;

        let bias_ptr = if self.rank == 0 {
            eng.kv_proj_bias.as_ptr()
        } else {
            ptr::null()
        };
        ops_linear::gemm_fp16(
            sess,
            &OnecatGemmFp16Desc {
                a: self.scratch.eng_embed().as_ptr(),
                b: eng.kv_proj.as_ptr(),
                bias: bias_ptr,
                c: self.scratch.eng_kv_mut().as_mut_ptr(),
                m: num_tokens,
                n: (hc_mult + 1) * h,
                k: local_in,
                alpha: 1.0,
                beta: 0.0,
                out_fp32: false,
                accumulate_fp32: true,
            },
            stream,
        )?;

        if self.tp_size > 1 {
            let c = require_comm(comm, "Hy4 Engram kv_proj AllReduce")?;
            let count = (num_tokens as usize) * ((hc_mult + 1) as usize) * (h as usize);
            ops_comm::all_reduce(
                c,
                self.scratch.eng_kv(),
                self.scratch.eng_kv_mut(),
                count,
                OnecatDtype::ONECAT_DTYPE_FP16,
                stream,
            )?;
        }

        ops_tensor::split_4way_fp16(
            &OnecatSplit4WayDesc {
                src: self.scratch.eng_kv().as_ptr(),
                out0: self.scratch.eng_keys_mut().as_mut_ptr(),
                out1: self.scratch.eng_val_mut().as_mut_ptr(),
                out2: ptr::null_mut(),
                out3: ptr::null_mut(),
                num_tokens,
                d0: hc_mult * h,
                d1: h,
                d2: 0,
                d3: 0,
            },
            stream,
        )?;

        ops_norm::ngram_multihead_gate_add_fp16(
            &OnecatNgramMultiheadGateAddDesc {
                streams_inout_fp16: self.scratch.d_streams.as_mut_ptr(),
                valid_mask: self.engram_d_valid[ch].as_ptr().cast::<u8>(),
                keys_fp16: self.scratch.eng_keys().as_ptr(),
                value_fp16: self.scratch.eng_val().as_ptr(),
                norm_key_w_fp16: eng.norm_key.as_ptr(),
                norm_query_w_fp16: eng.norm_query.as_ptr(),
                pre_gamma_fp16: eng.pre_gamma.as_ptr(),
                per_hc_scales_fp16: eng.per_hc_scales.as_ptr(),
                num_tokens,
                hc_mult,
                hidden_size: h,
                eps: ENGRAM_RMS_EPS,
            },
            stream,
        )
    }
}
