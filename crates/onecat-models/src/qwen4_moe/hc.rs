// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.0.0 — Qwen4-MoE HyperConnection (mHC, 1-hop TP4, SP-TP4) & residual norm ops (safe Rust).

use anyhow::Result;
use onecat_ops::comm as ops_comm;
use onecat_ops::norm_hc as ops_hc;
use onecat_ops::{
    Comm, DeviceMutPtr, DevicePtr, OnecatCommRmsNormDesc, OnecatDtype, OnecatHc1HopDesc,
    OnecatHcCombineDesc, OnecatHcNormDesc, OnecatRmsNormDesc, OnecatStream, P2pLlHandle, Session,
};

use crate::LinearWeight;
use crate::blocks::require_comm;

use super::linear::linear_forward_fast;
use super::shared::Qwen4ExecView;
use super::types::HcWeights;

/// Widest speculative verify round (rows x (k + 1) tokens) on the packed mHC path: 4 x 8.
const HC_PACKED_VERIFY_MAX_TOKENS: i32 = 32;

impl Qwen4ExecView<'_> {
    #[inline]
    pub(super) fn fp16_inject_ptr(&self, hc: &HcWeights) -> Option<DevicePtr> {
        let sh = self.shared;
        match &hc.inject {
            Some(LinearWeight::Fp16 { weight, n, k })
                if *n == sh.hc_count && *k == sh.hyper_dim =>
            {
                Some(*weight)
            }
            _ => None,
        }
    }

    #[inline]
    pub(super) fn fp16_up_ptr(&self, hc: &HcWeights, allow_h2560: bool) -> Option<DevicePtr> {
        let sh = self.shared;
        let ok = sh.hc_count == 4
            && ((sh.hidden_size == 2048 && sh.hc_lowrank == 256)
                || (allow_h2560 && sh.hidden_size == 2560 && sh.hc_lowrank == 320));
        match &hc.up {
            LinearWeight::Fp16 { weight, n, k }
                if ok && *n == sh.hyper_dim && *k == sh.hc_lowrank =>
            {
                Some(*weight)
            }
            _ => None,
        }
    }

    /// Packed mHC path (combine+norm, down+SiLU+inject, up+mix). Speculative verify rounds use it
    /// up to `HC_PACKED_VERIFY_MAX_TOKENS`; other callers keep the 8-row limit and their kernels.
    #[inline]
    fn hc_m8_packed_eligible(&self, hc: &HcWeights, num_tokens: i32) -> bool {
        let sh = self.shared;
        let max_tokens = if self.spec_verify_class {
            HC_PACKED_VERIFY_MAX_TOKENS
        } else {
            8
        };
        self.allow_global_bss_decode_kernels()
            && num_tokens <= max_tokens
            && sh.hidden_size == 2048
            && sh.hc_count == 4
            && sh.hc_lowrank == 256
            && hc.m8_down_packed.is_some()
            && hc.m8_up_packed.is_some()
    }

    #[inline]
    pub(super) fn run_hc_norm_step(
        &self,
        hc: &HcWeights,
        x_ptr: DevicePtr,
        num_tokens: i32,
        fuse_inj: bool,
        stream: OnecatStream,
    ) -> Result<bool> {
        let sh = self.shared;
        let sc = self.scratch;
        if fuse_inj && let Some(w_inj) = self.fp16_inject_ptr(hc) {
            ops_hc::hc_rms_norm_inj_fp16(
                &OnecatHcNormDesc {
                    x: x_ptr.as_ptr(),
                    weight: hc.hc_norm.as_ptr(),
                    w_inj: w_inj.as_ptr(),
                    output: sc.d_hc_normed.as_mut_ptr(),
                    out_inj: sc.d_hc_inj.as_mut_ptr(),
                    num_tokens,
                    hc_count: sh.hc_count,
                    hidden_size: sh.hidden_size,
                    eps: sh.rms_eps,
                    per_branch_weight: hc.per_branch_norm,
                },
                stream,
            )?;
            return Ok(true);
        }
        ops_hc::hc_rms_norm_fp16(
            &OnecatHcNormDesc {
                x: x_ptr.as_ptr(),
                weight: hc.hc_norm.as_ptr(),
                output: sc.d_hc_normed.as_mut_ptr(),
                num_tokens,
                hc_count: sh.hc_count,
                hidden_size: sh.hidden_size,
                eps: sh.rms_eps,
                per_branch_weight: hc.per_branch_norm,
                ..Default::default()
            },
            stream,
        )?;
        Ok(false)
    }

    #[inline]
    #[allow(clippy::too_many_arguments)]
    pub(super) fn run_hc_combine_step(
        &self,
        x_in: DevicePtr,
        x_out: DeviceMutPtr,
        blk_ptr: DevicePtr,
        next_hc: Option<&HcWeights>,
        num_tokens: i32,
        force_inj_kernel: bool,
        stream: OnecatStream,
    ) -> Result<(bool, bool)> {
        let sh = self.shared;
        let sc = self.scratch;
        if let Some(nhc) = next_hc {
            let m8_fuses_inj = !force_inj_kernel
                && self.hc_m8_packed_eligible(nhc, num_tokens)
                && nhc.m8_down_has_inj;
            let next_inj = if !m8_fuses_inj && sh.hc_count <= 32 {
                self.fp16_inject_ptr(nhc)
            } else {
                None
            };
            if force_inj_kernel
                || next_inj.is_some()
                || (num_tokens > 8
                    && !m8_fuses_inj
                    && sh.hc_count == 4
                    && matches!(sh.hidden_size, 2048 | 2560))
            {
                let (next_w_inj, out_next_inj, inj_done) = match next_inj {
                    Some(w) => (w, DeviceMutPtr::from_buf(&sc.d_hc_inj), true),
                    None => (DevicePtr::null(), DeviceMutPtr::null(), false),
                };
                ops_hc::hc_combine_rms_norm_inj_fp16(
                    &OnecatHcCombineDesc {
                        x_residual: x_in.as_ptr(),
                        block_out: blk_ptr.as_ptr(),
                        inj_logits: sc.d_hc_inj.as_ptr(),
                        norm_w: nhc.hc_norm.as_ptr(),
                        next_w_inj: next_w_inj.as_ptr(),
                        out_hyper: x_out.as_mut_ptr(),
                        out_normed: sc.d_hc_normed.as_mut_ptr(),
                        out_next_inj: out_next_inj.as_mut_ptr(),
                        num_tokens,
                        hc_count: sh.hc_count,
                        hidden_size: sh.hidden_size,
                        eps: sh.rms_eps,
                        per_branch_weight: nhc.per_branch_norm,
                    },
                    stream,
                )?;
                return Ok((true, inj_done));
            }
            ops_hc::hc_combine_rms_norm_fp16(
                &OnecatHcCombineDesc {
                    x_residual: x_in.as_ptr(),
                    block_out: blk_ptr.as_ptr(),
                    inj_logits: sc.d_hc_inj.as_ptr(),
                    norm_w: nhc.hc_norm.as_ptr(),
                    out_hyper: x_out.as_mut_ptr(),
                    out_normed: sc.d_hc_normed.as_mut_ptr(),
                    num_tokens,
                    hc_count: sh.hc_count,
                    hidden_size: sh.hidden_size,
                    eps: sh.rms_eps,
                    per_branch_weight: nhc.per_branch_norm,
                    ..Default::default()
                },
                stream,
            )?;
            return Ok((true, false));
        }
        ops_hc::hc_combine_fp16(
            &OnecatHcCombineDesc {
                x_residual: x_in.as_ptr(),
                block_out: blk_ptr.as_ptr(),
                inj_logits: sc.d_hc_inj.as_ptr(),
                out_hyper: x_out.as_mut_ptr(),
                num_tokens,
                hc_count: sh.hc_count,
                hidden_size: sh.hidden_size,
                ..Default::default()
            },
            stream,
        )?;
        Ok((false, false))
    }

    #[inline]
    #[allow(clippy::too_many_arguments)]
    pub(super) fn run_hc_down_silu(
        &self,
        sess: &Session,
        hc: &HcWeights,
        num_tokens: i32,
        ws_ptr: DeviceMutPtr,
        ws_bytes: usize,
        stream: OnecatStream,
    ) -> Result<()> {
        let sh = self.shared;
        let sc = self.scratch;
        linear_forward_fast(
            &hc.down,
            sess,
            DevicePtr::from_buf(&sc.d_hc_normed),
            DeviceMutPtr::from_buf(&sc.d_hc_lora),
            num_tokens,
            1.0,
            ws_ptr,
            ws_bytes,
            stream,
        )?;
        ops_hc::silu_scale_fp16(
            DevicePtr::from_buf(&sc.d_hc_lora),
            DeviceMutPtr::from_buf(&sc.d_hc_lora),
            (num_tokens as i64) * (sh.hc_lowrank as i64),
            1.0f32 / (sh.hc_count as f32),
            stream,
        )
    }

    #[inline]
    #[allow(clippy::too_many_arguments)]
    pub(super) fn run_hc_up_epilogue(
        &self,
        sess: &Session,
        hc: &HcWeights,
        out_hidden: DeviceMutPtr,
        num_tokens: i32,
        ws_ptr: DeviceMutPtr,
        ws_bytes: usize,
        stream: OnecatStream,
    ) -> Result<()> {
        let sh = self.shared;
        let sc = self.scratch;
        linear_forward_fast(
            &hc.up,
            sess,
            DevicePtr::from_buf(&sc.d_hc_lora),
            DeviceMutPtr::from_buf(&sc.d_hc_gate_logits),
            num_tokens,
            1.0,
            ws_ptr,
            ws_bytes,
            stream,
        )?;
        ops_hc::hc_mix_epilogue_fp16(
            DevicePtr::from_buf(&sc.d_hc_normed),
            DevicePtr::from_buf(&sc.d_hc_gate_logits),
            out_hidden,
            num_tokens,
            sh.hc_count,
            sh.hidden_size,
            stream,
        )
    }

    #[inline]
    #[allow(clippy::too_many_arguments)]
    pub(super) fn run_hc_inject_fallback(
        &self,
        sess: &Session,
        hc: &HcWeights,
        num_tokens: i32,
        ws_ptr: DeviceMutPtr,
        ws_bytes: usize,
        stream: OnecatStream,
    ) -> Result<()> {
        let sc = self.scratch;
        if let Some(ref inj) = hc.inject {
            linear_forward_fast(
                inj,
                sess,
                DevicePtr::from_buf(&sc.d_hc_normed),
                DeviceMutPtr::from_buf(&sc.d_hc_inj),
                num_tokens,
                1.0,
                ws_ptr,
                ws_bytes,
                stream,
            )?;
        }
        Ok(())
    }

    #[inline]
    #[allow(clippy::too_many_arguments)]
    pub(super) fn hc_mix_fast(
        &self,
        sess: &Session,
        hc: &HcWeights,
        num_tokens: i32,
        compute_inject: bool,
        norm_already_done: bool,
        inj_already_done: bool,
        ws_ptr: DeviceMutPtr,
        ws_bytes: usize,
        stream: OnecatStream,
    ) -> Result<()> {
        let sc = self.scratch;
        let mut inj_done = inj_already_done;
        let m8_ok = self.hc_m8_packed_eligible(hc, num_tokens);
        let m8_fuses_inj = m8_ok && hc.m8_down_has_inj;
        // 1. Per-stream GemmaRMSNorm (+ fused inject whenever m8_down does not fuse it):
        //    d_hyper -> d_hc_normed [T, HC*H]
        if !norm_already_done {
            let fuse_inj = !m8_fuses_inj && compute_inject && !inj_done;
            inj_done |= self.run_hc_norm_step(
                hc,
                DevicePtr::from_buf(&sc.d_hyper),
                num_tokens,
                fuse_inj,
                stream,
            )?;
        }

        // Fast Volta SM70 Packed M8 fused mHC path for 1 <= M <= 8 (~800 GB/s,
        // ZERO SMEM weight staging, ZERO K-loop syncs, 2 launches total!).
        // Verify rounds keep it up to M = 32, one weight pass per 16 rows. Whole step in a CUDA
        // Graph on V100-PCIE, generic vs packed: M=16 70.8 -> 26.7 us, M=32 79.0 -> 50.7.
        if m8_ok && let (Some(down_p), Some(up_p)) = (&hc.m8_down_packed, &hc.m8_up_packed) {
            let do_inj = compute_inject && !inj_done && hc.m8_down_has_inj;
            ops_hc::hc_down_silu_inj_m8_packed(
                DevicePtr::from_buf(&sc.d_hc_normed),
                DevicePtr::from_buf(down_p),
                DeviceMutPtr::from_buf(&sc.d_hc_lora),
                if do_inj {
                    DeviceMutPtr::from_buf(&sc.d_hc_inj)
                } else {
                    DeviceMutPtr::null()
                },
                num_tokens,
                do_inj,
                stream,
            )?;
            ops_hc::hc_up_mix_m8_packed(
                DevicePtr::from_buf(&sc.d_hc_lora),
                DevicePtr::from_buf(up_p),
                DevicePtr::from_buf(&sc.d_hc_normed),
                DeviceMutPtr::from_buf(&sc.d_hidden),
                num_tokens,
                stream,
            )?;
            if compute_inject && !inj_done && !do_inj {
                self.run_hc_inject_fallback(sess, hc, num_tokens, ws_ptr, ws_bytes, stream)?;
            }
            return Ok(());
        }

        // Prefill / generic path: down-proj + SiLU(x / hc_count) + up-mix + optional inject.
        self.run_hc_down_silu(sess, hc, num_tokens, ws_ptr, ws_bytes, stream)?;
        if let Some(w_up) = self.fp16_up_ptr(hc, false) {
            ops_hc::hc_up_mix(
                DevicePtr::from_buf(&sc.d_hc_lora),
                w_up,
                DevicePtr::from_buf(&sc.d_hc_normed),
                DeviceMutPtr::from_buf(&sc.d_hidden),
                num_tokens,
                stream,
            )?;
        } else {
            self.run_hc_up_epilogue(
                sess,
                hc,
                DeviceMutPtr::from_buf(&sc.d_hidden),
                num_tokens,
                ws_ptr,
                ws_bytes,
                stream,
            )?;
        }
        if compute_inject && !inj_done {
            self.run_hc_inject_fallback(sess, hc, num_tokens, ws_ptr, ws_bytes, stream)?;
        }
        Ok(())
    }

    #[inline]
    pub(super) fn can_hc_1hop_tp4(
        &self,
        p2p_ll: Option<&P2pLlHandle>,
        next_hc: Option<&HcWeights>,
        num_tokens: i32,
    ) -> bool {
        let sh = self.shared;
        let shape_ok = sh.hc_count == 4
            && ((sh.hidden_size == 2048 && sh.hc_lowrank == 256)
                || (sh.hidden_size == 2560 && sh.hc_lowrank == 320));
        sh.tp_size == 4
            && shape_ok
            && num_tokens > 0
            && num_tokens <= 512
            && p2p_ll.is_some()
            && next_hc.is_some_and(|nhc| {
                nhc.hcx1_down_packed.is_some()
                    && nhc.hcx1_inj_packed.is_some()
                    && nhc.hcx1_up_packed.is_some()
            })
    }

    #[inline]
    #[allow(clippy::too_many_arguments)]
    pub(super) fn try_hc_1hop_tp4_ex_dst(
        &self,
        p2p_ll: Option<&P2pLlHandle>,
        partial_ptr: DevicePtr,
        oproj_codes: DevicePtr,
        oproj_scales: DevicePtr,
        qpn8_mode: i32,
        next_hc: Option<&HcWeights>,
        blk_out_dst: DeviceMutPtr,
        num_tokens: i32,
        stream: OnecatStream,
    ) -> Result<bool> {
        if !self.can_hc_1hop_tp4(p2p_ll, next_hc, num_tokens) {
            return Ok(false);
        }
        let (Some(handle), Some(nhc)) = (p2p_ll, next_hc) else {
            return Ok(false);
        };
        let (Some(wd), Some(inj_w), Some(wu)) = (
            nhc.hcx1_down_packed.as_ref(),
            nhc.hcx1_inj_packed.as_ref(),
            nhc.hcx1_up_packed.as_ref(),
        ) else {
            return Ok(false);
        };
        let (sh, sc) = (self.shared, self.scratch);
        ops_hc::hc_1hop_ex(
            &OnecatHc1HopDesc {
                p2p_ll_handle: handle.raw(),
                partial: partial_ptr.as_ptr(),
                oproj_codes: oproj_codes.as_ptr(),
                oproj_scales: oproj_scales.as_ptr(),
                qpn8_mode,
                res_in: sc.d_hyper.as_ptr(),
                inj_in: sc.d_hc_inj.as_ptr(),
                norm_w: nhc.hc_norm.as_ptr(),
                wd_fp16: wd.as_ptr(),
                inj_w: inj_w.as_ptr(),
                wu_fp16: wu.as_ptr(),
                res_out: sc.d_hyper.as_mut_ptr(),
                blk_out: blk_out_dst.as_mut_ptr(),
                inj_out: sc.d_hc_inj.as_mut_ptr(),
                num_tokens,
                hidden_size: sh.hidden_size,
                lora_dim: sh.hc_lowrank,
                hc_count: sh.hc_count,
                per_branch_norm: nhc.per_branch_norm,
                eps: sh.rms_eps,
                ..Default::default()
            },
            stream,
        )?;
        Ok(true)
    }

    #[inline]
    #[allow(clippy::too_many_arguments)]
    pub(super) fn try_hc_1hop_tp4_ex(
        &self,
        p2p_ll: Option<&P2pLlHandle>,
        partial_ptr: DevicePtr,
        oproj_codes: DevicePtr,
        oproj_scales: DevicePtr,
        qpn8_mode: i32,
        next_hc: Option<&HcWeights>,
        num_tokens: i32,
        stream: OnecatStream,
    ) -> Result<bool> {
        self.try_hc_1hop_tp4_ex_dst(
            p2p_ll,
            partial_ptr,
            oproj_codes,
            oproj_scales,
            qpn8_mode,
            next_hc,
            DeviceMutPtr::from_buf(&self.scratch.d_hidden),
            num_tokens,
            stream,
        )
    }

    #[inline]
    #[allow(clippy::too_many_arguments)]
    pub(super) fn try_hc_1hop_tp4(
        &self,
        p2p_ll: Option<&P2pLlHandle>,
        partial_ptr: DevicePtr,
        next_hc: Option<&HcWeights>,
        num_tokens: i32,
        stream: OnecatStream,
    ) -> Result<bool> {
        self.try_hc_1hop_tp4_ex(
            p2p_ll,
            partial_ptr,
            DevicePtr::null(),
            DevicePtr::null(),
            0,
            next_hc,
            num_tokens,
            stream,
        )
    }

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
        let sc = self.scratch;
        if let Some(c) = comm
            && matches!(sh.tp_size, 2 | 4)
            && c.has_nvlink_p2p()
            && sh.hc_count == 4
            && matches!(sh.hidden_size, 2048 | 2560)
            && (1..=64).contains(&num_tokens)
            && (src_ptr.as_ptr() as usize).is_multiple_of(16)
        {
            let (
                norm_w,
                out_normed,
                per_branch_weight,
                next_w_inj,
                out_next_inj,
                norm_done,
                inj_done,
            ) = match next_hc {
                Some(nhc) => {
                    let m8_fuses_inj =
                        self.hc_m8_packed_eligible(nhc, num_tokens) && nhc.m8_down_has_inj;
                    let next_inj = if !m8_fuses_inj {
                        self.fp16_inject_ptr(nhc)
                    } else {
                        None
                    };
                    let (w_inj, o_inj, id) = match next_inj {
                        Some(w) => (w.as_ptr(), sc.d_hc_inj.as_mut_ptr(), true),
                        None => (std::ptr::null(), std::ptr::null_mut(), false),
                    };
                    (
                        nhc.hc_norm.as_ptr(),
                        sc.d_hc_normed.as_mut_ptr(),
                        nhc.per_branch_norm,
                        w_inj,
                        o_inj,
                        true,
                        id,
                    )
                }
                None => (
                    std::ptr::null(),
                    std::ptr::null_mut(),
                    false,
                    std::ptr::null(),
                    std::ptr::null_mut(),
                    false,
                    false,
                ),
            };
            ops_comm::comm_1stage_push_hc_combine_rms_norm_fp16(
                c,
                &ops_comm::OnecatCommHcCombineDesc {
                    x_residual: sc.d_hyper.as_ptr(),
                    block_partial: src_ptr.as_ptr(),
                    inj_logits: sc.d_hc_inj.as_ptr(),
                    norm_w,
                    next_w_inj,
                    out_hyper: sc.d_hyper.as_mut_ptr(),
                    out_normed,
                    out_next_inj,
                    num_tokens,
                    hc_count: sh.hc_count,
                    hidden_size: sh.hidden_size,
                    eps: sh.rms_eps,
                    per_branch_weight,
                    ..Default::default()
                },
                stream,
            )?;
            return Ok((norm_done, inj_done));
        }
        let reduced_ptr = if sh.tp_size > 1 {
            ops_comm::all_reduce(
                require_comm(comm, "HC all_reduce_and_hc_combine")?,
                src_ptr,
                DeviceMutPtr::from_buf(&sc.d_hidden),
                (num_tokens as usize) * (sh.hidden_size as usize),
                OnecatDtype::ONECAT_DTYPE_FP16,
                stream,
            )?;
            DevicePtr::from_buf(&sc.d_hidden)
        } else {
            src_ptr
        };
        self.run_hc_combine_step(
            DevicePtr::from_buf(&sc.d_hyper),
            DeviceMutPtr::from_buf(&sc.d_hyper),
            reduced_ptr,
            next_hc,
            num_tokens,
            false,
            stream,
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
        let sc = self.scratch;
        if sh.tp_size > 1 {
            ops_comm::all_reduce_rms_norm_fp16(
                require_comm(comm, "all_reduce_add_rms_norm")?,
                &OnecatCommRmsNormDesc {
                    hidden_inout: sc.d_hidden.as_mut_ptr(),
                    residual_inout: sc.d_residual.as_mut_ptr(),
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
                    hidden_inout: sc.d_hidden.as_mut_ptr(),
                    residual_inout: sc.d_residual.as_mut_ptr(),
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
