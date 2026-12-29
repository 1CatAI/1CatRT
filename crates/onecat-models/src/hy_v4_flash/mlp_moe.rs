// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// Zero unsafe. Zero production `.unwrap()/.expect()`.

use std::ptr;

use anyhow::Result;
use onecat_ops::comm as ops_comm;
use onecat_ops::linear as ops_linear;
use onecat_ops::moe as ops_moe;
use onecat_ops::norm_hc as ops_norm;
use onecat_ops::{
    Comm, DeviceMutPtr, DevicePtr, OnecatDtype, OnecatGemmFp16Desc, OnecatGemmWna16Desc,
    OnecatMoeActivation, OnecatMoeSigmoidTopkDesc, OnecatMoeWna16Desc, OnecatRmsNormDesc,
    OnecatStream, Session,
};

use super::HyV4FlashRank;
use super::types::{Hy4MlpWeights, Hy4SharedExpertWeights};
use crate::blocks::require_comm;

impl HyV4FlashRank {
    pub(super) fn run_mlp_layer(
        &self,
        sess: &Session,
        comm: Option<&Comm>,
        layer_idx: usize,
        num_tokens: i32,
        stream: OnecatStream,
    ) -> Result<()> {
        let h = self.hidden_size;
        match &self.layers[layer_idx].mlp {
            Hy4MlpWeights::Dense {
                gate_up,
                down,
                post_fc2_norm,
                inter_local,
            } => {
                gemm_fp16_simple(
                    sess,
                    self.scratch.d_block_in.as_ptr(),
                    gate_up.as_ptr(),
                    self.scratch.d_dense_gu.as_mut_ptr(),
                    num_tokens,
                    2 * *inter_local,
                    h,
                    0.0,
                    stream,
                )?;
                ops_norm::silu_and_mul_fp16(
                    DevicePtr::from_buf(&self.scratch.d_dense_gu),
                    DeviceMutPtr::from_buf(&self.scratch.d_dense_act),
                    num_tokens,
                    *inter_local,
                    0.0,
                    stream,
                )?;
                gemm_fp16_simple(
                    sess,
                    self.scratch.d_dense_act.as_ptr(),
                    down.as_ptr(),
                    self.scratch.d_block_out.as_mut_ptr(),
                    num_tokens,
                    h,
                    *inter_local,
                    0.0,
                    stream,
                )?;
                if self.tp_size > 1 {
                    let c = require_comm(comm, "Hy4 dense MLP AllReduce")?;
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
                        weight: post_fc2_norm.as_ptr(),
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
            Hy4MlpWeights::LatentMoe(moe) => {
                let latent = self.moe_latent_dim;
                ops_norm::moe_gate_sigmoid_bias_topk_fp16(
                    &OnecatMoeSigmoidTopkDesc {
                        hidden_fp16: self.scratch.d_block_in.as_ptr(),
                        gate_weight_fp16: moe.gate.as_ptr(),
                        logits_fp32: ptr::null(),
                        router_biases: moe.router_bias.as_typed_ptr::<f32>(),
                        logits_scratch: self.scratch.d_workspace.as_mut_ptr().cast::<f32>(),
                        out_topk_ids: self.scratch.d_topk_ids.as_mut_ptr().cast::<i32>(),
                        out_topk_weights: self.scratch.d_topk_weights.as_mut_ptr().cast::<f32>(),
                        num_tokens,
                        hidden_size: h,
                        num_experts: self.num_experts,
                        top_k: self.top_k,
                        routed_scale: self.moe_routed_scale,
                        bias_on_logits: false,
                    },
                    stream,
                )?;

                gemm_fp16_simple(
                    sess,
                    self.scratch.d_block_in.as_ptr(),
                    moe.down_proj.as_ptr(),
                    self.scratch.d_moe_latent_in.as_mut_ptr(),
                    num_tokens,
                    latent,
                    h,
                    0.0,
                    stream,
                )?;

                ops_moe::moe_wna16_forward(
                    sess,
                    &OnecatMoeWna16Desc {
                        hidden_states: self.scratch.d_moe_latent_in.as_ptr(),
                        w13_qweight: moe.w13_qweight.as_ptr(),
                        w13_scales: moe.w13_scales.as_ptr(),
                        w13_qzeros: moe.w13_qzeros.map_or(ptr::null(), DevicePtr::as_ptr),
                        w2_qweight: moe.w2_qweight.as_ptr(),
                        w2_scales: moe.w2_scales.as_ptr(),
                        w2_qzeros: moe.w2_qzeros.map_or(ptr::null(), DevicePtr::as_ptr),
                        expert_ids: self.scratch.d_topk_ids.as_ptr().cast::<i32>(),
                        expert_weights: self.scratch.d_topk_weights.as_ptr().cast::<f32>(),
                        output: self.scratch.d_moe_latent_out.as_mut_ptr(),
                        workspace: self.scratch.d_workspace.as_mut_ptr(),
                        workspace_bytes: self.scratch.d_workspace.len(),
                        num_tokens,
                        num_experts: self.num_experts,
                        top_k: self.top_k,
                        hidden_size: latent,
                        intermediate_size: moe.inter_local,
                        bits: moe.bits,
                        group_size: moe.group_size,
                        has_zero_point: moe.has_zp,
                        zeros_are_fp16: moe.zeros_are_fp16,
                        swiglu_limit: self.hy4.swiglu_limit,
                        layout: moe.wna16_layout,
                        per_expert_scale: ptr::null(),
                        activation: OnecatMoeActivation::ONECAT_MOE_ACT_SWIGLU,
                    },
                    stream,
                )?;

                gemm_fp16_simple(
                    sess,
                    self.scratch.d_moe_latent_out.as_ptr(),
                    moe.up_proj.as_ptr(),
                    self.scratch.d_block_out.as_mut_ptr(),
                    num_tokens,
                    h,
                    latent,
                    0.0,
                    stream,
                )?;

                match &moe.shared {
                    Hy4SharedExpertWeights::Fp16 { gate_up, down } => {
                        gemm_fp16_simple(
                            sess,
                            self.scratch.d_block_in.as_ptr(),
                            gate_up.as_ptr(),
                            self.scratch.d_dense_gu.as_mut_ptr(),
                            num_tokens,
                            2 * moe.inter_local,
                            h,
                            0.0,
                            stream,
                        )?;
                        ops_norm::silu_and_mul_fp16(
                            DevicePtr::from_buf(&self.scratch.d_dense_gu),
                            DeviceMutPtr::from_buf(&self.scratch.d_dense_act),
                            num_tokens,
                            moe.inter_local,
                            0.0,
                            stream,
                        )?;
                        gemm_fp16_simple(
                            sess,
                            self.scratch.d_dense_act.as_ptr(),
                            down.as_ptr(),
                            self.scratch.d_block_out.as_mut_ptr(),
                            num_tokens,
                            h,
                            moe.inter_local,
                            1.0,
                            stream,
                        )?;
                    }
                    Hy4SharedExpertWeights::W8A16 {
                        gate_up_qweight,
                        gate_up_scales,
                        gate_up_layout,
                        gate_up_group_size,
                        down_qweight,
                        down_scales,
                        down_layout,
                        down_group_size,
                    } => {
                        ops_linear::gemm_wna16(
                            sess,
                            &OnecatGemmWna16Desc {
                                input: self.scratch.d_block_in.as_ptr(),
                                qweight: gate_up_qweight.as_ptr(),
                                scales: gate_up_scales.as_ptr(),
                                qzeros: ptr::null(),
                                bias: ptr::null(),
                                output: self.scratch.d_dense_act.as_mut_ptr(),
                                workspace: self.scratch.d_workspace.as_mut_ptr(),
                                workspace_bytes: self.scratch.d_workspace.len(),
                                m: num_tokens,
                                n: 2 * moe.inter_local,
                                k: h,
                                bits: 8,
                                group_size: *gate_up_group_size,
                                has_zero_point: false,
                                zeros_are_fp16: false,
                                fuse_silu_mul: true,
                                layout: *gate_up_layout,
                            },
                            stream,
                        )?;
                        // `d_block_in` is dead after `gate_up_proj`; reuse it to stage `down_proj`
                        // before accumulating into `d_block_out` (zero extra VRAM).
                        ops_linear::gemm_wna16(
                            sess,
                            &OnecatGemmWna16Desc {
                                input: self.scratch.d_dense_act.as_ptr(),
                                qweight: down_qweight.as_ptr(),
                                scales: down_scales.as_ptr(),
                                qzeros: ptr::null(),
                                bias: ptr::null(),
                                output: self.scratch.d_block_in.as_mut_ptr(),
                                workspace: self.scratch.d_workspace.as_mut_ptr(),
                                workspace_bytes: self.scratch.d_workspace.len(),
                                m: num_tokens,
                                n: h,
                                k: moe.inter_local,
                                bits: 8,
                                group_size: *down_group_size,
                                has_zero_point: false,
                                zeros_are_fp16: false,
                                fuse_silu_mul: false,
                                layout: *down_layout,
                            },
                            stream,
                        )?;
                        ops_norm::add_fp16(
                            DevicePtr::from_buf(&self.scratch.d_block_in),
                            DevicePtr::from_buf(&self.scratch.d_block_out),
                            DeviceMutPtr::from_buf(&self.scratch.d_block_out),
                            (num_tokens as i64) * (h as i64),
                            stream,
                        )?;
                    }
                }

                if self.tp_size > 1 {
                    let c = require_comm(comm, "Hy4 LatentMoE AllReduce")?;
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
                        weight: moe.combine_output_norm.as_ptr(),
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
    }
}

#[allow(clippy::too_many_arguments)]
pub(super) fn gemm_fp16_simple(
    sess: &Session,
    a: *const std::ffi::c_void,
    b: *const std::ffi::c_void,
    c: *mut std::ffi::c_void,
    m: i32,
    n: i32,
    k: i32,
    beta: f32,
    stream: OnecatStream,
) -> Result<()> {
    ops_linear::gemm_fp16(
        sess,
        &OnecatGemmFp16Desc {
            a,
            b,
            bias: ptr::null(),
            c,
            m,
            n,
            k,
            alpha: 1.0,
            beta,
            out_fp32: false,
            accumulate_fp32: true,
        },
        stream,
    )
}
