// SPDX-License-Identifier: LicenseRef-MITNC-1.0
//! High-concurrency (`25 <= M <= 48`, `S <= 288`) SM70 Planned MoE direct-out fast path.
//!
//! Activates the existing SM70 `v41_router_sk5_topk_plan_m48` and
//! `moe_qpn_w2_route_zb_kernel<16,64,384>` direct-out path (with inline shared-expert fold)
//! for 6-12 stream speculative verify batches (`25 <= M <= 48`).

use std::ptr;

use anyhow::Result;
use onecat_ops::comm as ops_comm;
use onecat_ops::moe as ops_moe;
use onecat_ops::{
    Comm, DeviceMutPtr, DevicePtr, OnecatDtype, OnecatMoeMxfp4ForwardDesc,
    OnecatMoeRouterSqrtSpDesc, OnecatStream, Session,
};

use super::DeepseekV41Rank;
use super::moe::{
    FUSED_MOE_ACT_OFF, FUSED_MOE_GIDS_OFF, FUSED_MOE_GOFF_OFF, FUSED_MOE_PERM_OFF, MoeDeferMode,
};
use super::types::{DSV41_ROUTED_SCALING_FACTOR, DSV41_SWIGLU_LIMIT, MoeWeights};

pub(super) struct PlannedMoeM48Args<'a> {
    pub sess: &'a Session,
    pub comm: Option<&'a Comm>,
    pub moe: &'a MoeWeights,
    pub use_bias_vl: bool,
    pub is_fast_v41_router: bool,
    pub num_experts: i32,
    pub top_k: i32,
    pub num_tokens: i32,
    pub hidden_elems: usize,
    pub router_ws_bytes: usize,
    pub ws_bytes: usize,
    pub skip_output_ar: bool,
    pub overlap_shared: bool,
    pub stream: OnecatStream,
}

impl DeepseekV41Rank {
    pub(super) fn try_run_planned_moe_m48(
        &self,
        a: PlannedMoeM48Args<'_>,
    ) -> Result<Option<MoeDeferMode>> {
        if !self.can_run_planned_moe_m48(
            a.use_bias_vl,
            a.is_fast_v41_router,
            a.moe,
            a.num_tokens,
            a.top_k,
            a.router_ws_bytes,
            a.ws_bytes,
        ) {
            return Ok(None);
        }
        self.run_planned_moe_m48(
            a.sess,
            a.comm,
            a.moe,
            a.num_experts,
            a.top_k,
            a.num_tokens,
            a.hidden_elems,
            a.ws_bytes,
            a.skip_output_ar,
            a.overlap_shared,
            a.stream,
        )
        .map(Some)
    }

    #[inline]
    #[allow(clippy::too_many_arguments)]
    pub(super) fn can_run_planned_moe_m48(
        &self,
        use_bias_vl: bool,
        is_fast_v41_router: bool,
        moe: &MoeWeights,
        num_tokens: i32,
        top_k: i32,
        router_ws_bytes: usize,
        ws_bytes: usize,
    ) -> bool {
        !use_bias_vl
            && is_fast_v41_router
            && moe.qpn_prepacked
            && (25..=48).contains(&num_tokens)
            && num_tokens * top_k <= 288
            && self.hidden_size == 5120
            && matches!(self.moe_inter_local, 288 | 576)
            && router_ws_bytes <= self.d_router_logits.len()
            && ws_bytes >= super::moe::FUSED_MOE_W2_PART_OFF
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn run_planned_moe_m48(
        &self,
        sess: &Session,
        comm: Option<&Comm>,
        moe: &MoeWeights,
        num_experts: i32,
        top_k: i32,
        num_tokens: i32,
        hidden_elems: usize,
        ws_bytes: usize,
        skip_output_ar: bool,
        overlap_shared: bool,
        stream: OnecatStream,
    ) -> Result<MoeDeferMode> {
        ops_moe::moe_router_gemv_topk_plan_sqrtsoftplus_fp32(
            &OnecatMoeRouterSqrtSpDesc {
                x_fp16: self.d_block_in.as_ptr(),
                w_fp16: moe.gate_weight.as_ptr(),
                bias_fp32: moe.gate_bias.as_typed_ptr::<f32>(),
                ws_scores_fp32: DeviceMutPtr::from_buf(&self.d_router_logits)
                    .as_typed_mut_ptr::<f32>(),
                out_ids: DeviceMutPtr::from_buf(&self.d_expert_ids).as_typed_mut_ptr::<i32>(),
                out_weights: DeviceMutPtr::from_buf(&self.d_expert_weights)
                    .as_typed_mut_ptr::<f32>(),
                num_tokens,
                num_experts,
                hidden_size: self.hidden_size,
                top_k,
                routed_scaling_factor: DSV41_ROUTED_SCALING_FACTOR,
                norm_topk_prob: true,
                ..Default::default()
            },
            DeviceMutPtr::from_buf_offset(&self.d_workspace, FUSED_MOE_PERM_OFF),
            DeviceMutPtr::from_buf_offset(&self.d_workspace, FUSED_MOE_GIDS_OFF),
            DeviceMutPtr::from_buf_offset(&self.d_workspace, FUSED_MOE_GOFF_OFF),
            stream,
        )?;
        let mxfp4_desc = OnecatMoeMxfp4ForwardDesc {
            hidden_states: self.d_block_in.as_ptr(),
            w13_qcodes: moe.w13_codes.as_ptr(),
            w13_qscales: moe.w13_scales.as_ptr(),
            w13_gscales: DevicePtr::from_buf(&moe.w13_gscales).as_typed_ptr::<f32>(),
            w2_qcodes: moe.w2_codes.as_ptr(),
            w2_qscales: moe.w2_scales.as_ptr(),
            w2_gscales: DevicePtr::from_buf(&moe.w2_gscales).as_typed_ptr::<f32>(),
            expert_ids: DevicePtr::from_buf(&self.d_expert_ids).as_typed_ptr::<i32>(),
            expert_weights: DevicePtr::from_buf(&self.d_expert_weights).as_typed_ptr::<f32>(),
            shared_out_fp16: self.d_shared_out_fp16.as_ptr(),
            shared_done_event: if overlap_shared {
                self.ev_shared_done.raw()
            } else {
                ptr::null_mut()
            },
            output_fp32: DeviceMutPtr::from_buf(&self.d_block_out_fp32).as_typed_mut_ptr::<f32>(),
            workspace: DeviceMutPtr::from_buf_offset(&self.d_workspace, FUSED_MOE_ACT_OFF)
                .as_mut_ptr(),
            workspace_bytes: ws_bytes.saturating_sub(FUSED_MOE_ACT_OFF),
            num_tokens,
            num_experts,
            top_k,
            hidden_size: self.hidden_size,
            intermediate_size: self.moe_inter_local,
            swiglu_limit: DSV41_SWIGLU_LIMIT,
        };
        ops_moe::moe_mxfp4_qpn_forward_sg4_planned_fp32(
            sess,
            &mxfp4_desc,
            DevicePtr::from_buf_offset(&self.d_workspace, FUSED_MOE_PERM_OFF),
            DevicePtr::from_buf_offset(&self.d_workspace, FUSED_MOE_GIDS_OFF),
            DevicePtr::from_buf_offset(&self.d_workspace, FUSED_MOE_GOFF_OFF),
            DeviceMutPtr::null(),
            stream,
        )?;
        if !skip_output_ar && self.tp_size > 1 {
            let c = comm
                .ok_or_else(|| anyhow::anyhow!("DeepSeek-V4.1 MoE all_reduce requires TP comm"))?;
            ops_comm::all_reduce(
                c,
                DevicePtr::from_buf(&self.d_block_out_fp32),
                DeviceMutPtr::from_buf(&self.d_block_out_fp32),
                hidden_elems,
                OnecatDtype::ONECAT_DTYPE_FP32,
                stream,
            )?;
        }
        Ok(MoeDeferMode::None)
    }
}
