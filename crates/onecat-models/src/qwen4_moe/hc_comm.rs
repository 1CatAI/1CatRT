// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// 1Cat-vLLM 2.0.0 — Qwen4-MoE multi-GPU HC collectives (PCIe fused AR+HC combine, SP-TP4, residual norm).

use anyhow::Result;
use onecat_ops::comm as ops_comm;
use onecat_ops::norm_hc as ops_hc;
use onecat_ops::{
    Comm, DeviceMutPtr, DevicePtr, HcPeerPool, OnecatCommHcCombineDesc, OnecatCommRmsNormDesc,
    OnecatDtype, OnecatHcPeerReduceDesc, OnecatHcPeerUpMixDesc, OnecatRmsNormDesc, OnecatStream,
    Session,
};

use crate::blocks::require_comm;

use super::shared::Qwen4ExecView;
use super::types::HcWeights;

impl Qwen4ExecView<'_> {
    #[inline]
    pub(super) fn all_reduce_and_hc_combine_from(
        &self,
        comm: Option<&Comm>,
        src_ptr: DevicePtr,
        next_hc: Option<&HcWeights>,
        num_tokens: i32,
        stream: OnecatStream,
    ) -> Result<(bool, bool)> {
        let sh = self.shared;
        if sh.tp_size > 1
            && sh.hc_count == 4
            && sh.hidden_size == 2048
            && num_tokens > 0
            && (num_tokens <= 8
                || (num_tokens >= sh.tp_size as i32 && (num_tokens % (sh.tp_size as i32)) == 0))
            && let Some(c) = comm
            && !c.has_nvlink_p2p()
        {
            let (norm_w, out_normed, per_branch_w, next_w_inj, out_next_inj, norm_done, inj_done) =
                if let Some(nhc) = next_hc {
                    let down_fuses_inj = (self.hc_m8_packed_eligible(nhc, num_tokens)
                        && nhc.m8_down_has_inj)
                        || (self.hc_unpacked_down_silu_eligible(nhc, num_tokens)
                            && self.fp16_inject_ptr(nhc).is_some());
                    let next_inj = if !down_fuses_inj && sh.hc_count <= 32 {
                        self.fp16_inject_ptr(nhc)
                    } else {
                        None
                    };
                    match next_inj {
                        Some(wi) => (
                            nhc.hc_norm.as_ptr(),
                            self.hc_normed().as_mut_ptr(),
                            nhc.per_branch_norm,
                            wi.as_ptr(),
                            self.hc_inj().as_mut_ptr(),
                            true,
                            true,
                        ),
                        None => (
                            nhc.hc_norm.as_ptr(),
                            self.hc_normed().as_mut_ptr(),
                            nhc.per_branch_norm,
                            std::ptr::null(),
                            std::ptr::null_mut(),
                            true,
                            false,
                        ),
                    }
                } else {
                    (
                        std::ptr::null(),
                        std::ptr::null_mut(),
                        false,
                        std::ptr::null(),
                        std::ptr::null_mut(),
                        false,
                        false,
                    )
                };
            let fused_desc = OnecatCommHcCombineDesc {
                partial_in: src_ptr.as_ptr(),
                x_residual: self.hyper().as_ptr(),
                inj_logits: self.hc_inj().as_ptr(),
                norm_w,
                next_w_inj,
                out_hyper: self.hyper().as_mut_ptr(),
                out_normed,
                out_next_inj,
                num_tokens,
                hc_count: sh.hc_count,
                hidden_size: sh.hidden_size,
                eps: sh.rms_eps,
                per_branch_weight: per_branch_w,
            };
            if ops_comm::try_all_reduce_hc_combine_rms_norm_fp16(c, &fused_desc, stream)? {
                return Ok((norm_done, inj_done));
            }
        }
        let reduced_ptr = if sh.tp_size > 1 {
            ops_comm::all_reduce(
                require_comm(comm, "HC all_reduce_and_hc_combine")?,
                src_ptr,
                self.hidden(),
                (num_tokens as usize) * (sh.hidden_size as usize),
                OnecatDtype::ONECAT_DTYPE_FP16,
                stream,
            )?;
            self.hidden().as_const()
        } else {
            src_ptr
        };
        self.run_hc_combine_step(
            self.hyper().as_const(),
            self.hyper(),
            reduced_ptr,
            next_hc,
            num_tokens,
            false,
            stream,
        )
    }

    /// Lazily initializes the lockless 4-GPU NVLink P2P HyperConnection prefill peer pool
    /// (called in lockstep by all 4 TP ranks on first eligible SP-HC prefill).
    pub(super) fn ensure_hc_peer_pool(
        &self,
        sess: &Session,
        comm: &Comm,
        stream: OnecatStream,
    ) -> Option<&HcPeerPool> {
        if !matches!(self.shared.hidden_size, 2048 | 2560) {
            return None;
        }
        self.hc_peer_pool
            .get_or_init(|| {
                let max_rows = self.max_step_tokens.min(8192) as i32;
                HcPeerPool::try_create(sess, comm, max_rows, self.shared.hidden_size, stream)
                    .ok()
                    .flatten()
            })
            .as_ref()
    }

    /// TP4 Sequence-Parallel HyperConnection mix for prefill (general `H % 8 == 0`, `HC = 4`):
    /// each rank operates only on its local `[sp_my_rows, hyper_dim]` slice of `d_hyper`.
    /// For `H=2048, LORA=256` with `hc_peer`, uses zero-local-copy NVLink P2P `hc_up_all4_gate_mix`
    /// + 3-peer RX pull; for other shapes (e.g. Flash-Next 48L `H=2560, LORA=320`), runs `hc.up`
    /// + `hc_mix_epilogue_fp16` + in-place NVLink P2P `all_gather` on `d_hidden`.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn hc_mix_sp_tp4(
        &self,
        sess: &Session,
        comm: &Comm,
        hc_peer: Option<&HcPeerPool>,
        hc: &HcWeights,
        num_tokens: i32,
        sp_row_start: usize,
        sp_my_rows: i32,
        sp_lt: usize,
        compute_inject: bool,
        norm_already_done: bool,
        inj_already_done: bool,
        write_to_d_hidden: bool,
        ws_ptr: DeviceMutPtr,
        ws_bytes: usize,
        stream: OnecatStream,
    ) -> Result<DevicePtr> {
        let sh = self.shared;
        let sc = self.scratch;
        let h = sh.hidden_size as usize;
        let hyper_bytes = (sh.hyper_dim as usize) * 2;
        let mut inj_done = inj_already_done;
        let hyper_slice = self.hyper().as_const().byte_add(sp_row_start * hyper_bytes);
        if !norm_already_done {
            inj_done |= self.run_hc_norm_step(
                hc,
                hyper_slice,
                sp_my_rows,
                compute_inject && !inj_done,
                stream,
            )?;
        }
        self.run_hc_down_silu(sess, hc, sp_my_rows, ws_ptr, ws_bytes, stream)?;
        if compute_inject && !inj_done {
            self.run_hc_inject_fallback(sess, hc, sp_my_rows, ws_ptr, ws_bytes, stream)?;
        }
        if let (Some(peer), Some(w_up)) = (hc_peer, self.fp16_up_ptr(hc, true)) {
            let out_hidden = if write_to_d_hidden {
                self.hidden().as_mut_ptr()
            } else {
                std::ptr::null_mut()
            };
            return peer.up_mix_allgather(
                &OnecatHcPeerUpMixDesc {
                    x_normed: self.hc_normed().as_ptr(),
                    lora: sc.d_hc_lora.as_ptr(),
                    w_up: w_up.as_ptr(),
                    out_hidden,
                    stride_rows: sp_lt as i32,
                    local_rows: sp_my_rows,
                    out_rows: num_tokens,
                },
                stream,
            );
        }
        if let Some(w_up) = self.fp16_up_ptr(hc, false) {
            ops_hc::hc_up_mix(
                DevicePtr::from_buf(&sc.d_hc_lora),
                w_up,
                self.hc_normed().as_const(),
                DeviceMutPtr::from_buf(&sc.d_hc_gate_logits),
                sp_my_rows,
                stream,
            )?;
            ops_comm::all_gather(
                comm,
                DevicePtr::from_buf(&sc.d_hc_gate_logits),
                self.hidden(),
                sp_lt * h,
                OnecatDtype::ONECAT_DTYPE_FP16,
                stream,
            )?;
            return Ok(self.hidden().as_const());
        }
        let hidden_off = sp_row_start * h * 2;
        self.run_hc_up_epilogue(
            sess,
            hc,
            self.hidden().byte_add(hidden_off),
            sp_my_rows,
            ws_ptr,
            ws_bytes,
            stream,
        )?;
        ops_comm::all_gather(
            comm,
            self.hidden().as_const().byte_add(hidden_off),
            self.hidden(),
            sp_lt * h,
            OnecatDtype::ONECAT_DTYPE_FP16,
            stream,
        )?;
        Ok(self.hidden().as_const())
    }

    /// TP4 Sequence-Parallel ReduceScatter/AllReduce + local-slice HC combine (+ fused RMSNorm + inject).
    #[allow(clippy::too_many_arguments)]
    pub(super) fn all_reduce_and_hc_combine_sp_tp4(
        &self,
        comm: &Comm,
        hc_peer: Option<&HcPeerPool>,
        src_ptr: DevicePtr,
        skip_stage: bool,
        next_hc: Option<&HcWeights>,
        num_tokens: i32,
        sp_row_start: usize,
        sp_my_rows: i32,
        sp_lt: usize,
        stream: OnecatStream,
    ) -> Result<(bool, bool)> {
        let sh = self.shared;
        let h = sh.hidden_size as usize;
        let hyper_off = sp_row_start * (sh.hyper_dim as usize) * 2;
        let hyper_in = self.hyper().as_const().byte_add(hyper_off);
        let hyper_out = self.hyper().byte_add(hyper_off);
        if let Some(peer) = hc_peer {
            let (norm_w, out_normed, per_branch_weight, norm_done) = match next_hc {
                Some(nhc) => (
                    nhc.hc_norm.as_ptr(),
                    self.hc_normed().as_mut_ptr(),
                    nhc.per_branch_norm,
                    true,
                ),
                None => (std::ptr::null(), std::ptr::null_mut(), false, false),
            };
            let (next_w_inj, out_next_inj, inj_done) =
                match next_hc.and_then(|nhc| self.fp16_inject_ptr(nhc)) {
                    Some(w) => (w.as_ptr(), self.hc_inj().as_mut_ptr(), true),
                    None => (std::ptr::null(), std::ptr::null_mut(), false),
                };
            peer.reduce_combine_norm(
                &OnecatHcPeerReduceDesc {
                    first: if skip_stage {
                        std::ptr::null()
                    } else {
                        src_ptr.as_ptr()
                    },
                    second: std::ptr::null(),
                    x_residual: hyper_in.as_ptr(),
                    inj_logits: self.hc_inj().as_ptr(),
                    norm_w,
                    next_w_inj,
                    out_hyper: hyper_out.as_mut_ptr(),
                    out_normed,
                    out_next_inj,
                    valid_rows: num_tokens,
                    stride_rows: sp_lt as i32,
                    local_rows: sp_my_rows,
                    eps: sh.rms_eps,
                    per_branch_weight,
                    skip_stage,
                    pre_scaled8: false,
                },
                stream,
            )?;
            return Ok((norm_done, inj_done));
        }
        ops_comm::all_reduce(
            comm,
            src_ptr,
            self.hidden(),
            (num_tokens as usize) * h,
            OnecatDtype::ONECAT_DTYPE_FP16,
            stream,
        )?;
        let blk_slice = self.hidden().as_const().byte_add(sp_row_start * h * 2);
        self.run_hc_combine_step(
            hyper_in, hyper_out, blk_slice, next_hc, sp_my_rows, true, stream,
        )
    }

    pub(super) fn all_reduce_add_rms_norm(
        &self,
        comm: Option<&Comm>,
        norm_weight: DevicePtr,
        num_tokens: i32,
        stream: OnecatStream,
    ) -> Result<()> {
        let sh = self.shared;
        if sh.tp_size > 1 {
            ops_comm::all_reduce_rms_norm_fp16(
                require_comm(comm, "all_reduce_add_rms_norm")?,
                &OnecatCommRmsNormDesc {
                    hidden_inout: self.hidden().as_mut_ptr(),
                    residual_inout: self.residual().as_mut_ptr(),
                    norm_weight: norm_weight.as_ptr(),
                    num_tokens,
                    hidden_size: sh.hidden_size,
                    eps: sh.rms_eps,
                    gemma_style: sh.gemma_rms_norm,
                    ..Default::default()
                },
                stream,
            )?;
        } else {
            ops_hc::fused_add_rms_norm_fp16(
                &OnecatRmsNormDesc {
                    hidden_inout: self.hidden().as_mut_ptr(),
                    residual_inout: self.residual().as_mut_ptr(),
                    weight: norm_weight.as_ptr(),
                    num_tokens,
                    hidden_size: sh.hidden_size,
                    eps: sh.rms_eps,
                    gemma_style: sh.gemma_rms_norm,
                    ..Default::default()
                },
                stream,
            )?;
        }
        Ok(())
    }
}
