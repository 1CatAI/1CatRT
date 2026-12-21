// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.3.0 — Rank-invariant TP2/TP4 SP-HC eligibility and execution helpers.

use anyhow::Result;
use onecat_ops::comm as ops_comm;
use onecat_ops::norm_hc as ops_hc;
use onecat_ops::{
    Comm, DeviceMutPtr, DevicePtr, HcPeerPool, OnecatDtype, OnecatHcPeerReduceDesc,
    OnecatHcPeerUpMixDesc, OnecatStream, Session,
};

use super::shared::Qwen4ExecView;
use super::types::HcWeights;

/// Minimum row count owned by any rank in TP2/TP4 SP-HC sharding (owned by rank `tp_size - 1`).
/// Used for collective eligibility checks so all ranks always enter or skip SP-HC together.
#[inline]
pub(super) fn sp_hc_min_rows(num_tokens: usize, tp_size: usize) -> usize {
    if tp_size == 0 {
        return 0;
    }
    let sp_lt = num_tokens.div_ceil(tp_size);
    num_tokens.saturating_sub((tp_size - 1) * sp_lt)
}

/// Minimum row count owned by any rank in TP=4 SP-HC sharding (owned by rank 3).
#[inline]
#[allow(dead_code)]
pub(super) fn tp4_sp_hc_min_rows(num_tokens: usize) -> usize {
    sp_hc_min_rows(num_tokens, 4)
}

/// Rank-invariant TP2/TP4 SP-HC geometry and scratch-buffer bounds check (shared by Qwen4-35B
/// `H=2048, LORA=256`, Flash-Next 48L `H=2560, LORA=320`, and standalone HC-MTP models).
///
/// Minimum `num_tokens` crossover (`>= 128`):
/// - `tp_size == 4`: `sp_lt >= 32` with `sp_hc_min_rows(nt, 4) >= 32` across all 4 ranks.
/// - `tp_size == 2`: `sp_lt >= 64` with `sp_hc_min_rows(nt, 2) >= 64` across both ranks; on
///   PCIe Gen3 x16 full-duplex P2P, `all_gather` pushes `sp_lt * H * 2` = `256 KiB` per
///   direction (~25 us) while halving mHC HBM2 bandwidth and GEMM compute across all 39
///   post-PLE layers + final mixer on both Main Path and the 48-SM Mini-PD Prefill Lane.
#[inline]
#[allow(clippy::too_many_arguments)]
pub(super) fn sp_hc_dims_eligible(
    tp_size: usize,
    hidden_size: i32,
    hc_count: i32,
    hc_lowrank: i32,
    hyper_dim: i32,
    mtp_needs_hyper: bool,
    num_tokens: i32,
    max_step_tokens: usize,
    (d_hidden_bytes, d_hyper_bytes, d_hc_gate_logits_bytes): (usize, usize, usize),
) -> bool {
    if tp_size != 4
        || hidden_size <= 0
        || (hidden_size % 8) != 0
        || hc_count != 4
        || hc_lowrank <= 0
        || hc_count.checked_mul(hidden_size) != Some(hyper_dim)
        || num_tokens < 128
    {
        return false;
    }
    let nt = num_tokens as usize;
    let sp_lt = nt.div_ceil(tp_size);
    let h_bytes = (hidden_size as usize) * 2;
    let hyper_bytes = (hyper_dim as usize) * 2;
    tp_size * sp_lt <= max_step_tokens
        && sp_lt * h_bytes <= 16 * 1024 * 1024
        && tp_size * sp_lt * h_bytes <= d_hidden_bytes
        && sp_lt * hyper_bytes <= d_hc_gate_logits_bytes
        && (!mtp_needs_hyper || tp_size * sp_lt * hyper_bytes <= d_hyper_bytes)
        && sp_hc_min_rows(nt, tp_size) >= 32
}

/// Rank-invariant TP=4 compatibility wrapper around [`sp_hc_dims_eligible`].
#[inline]
#[allow(dead_code, clippy::too_many_arguments)]
pub(super) fn tp4_sp_hc_dims_eligible(
    hidden_size: i32,
    hc_count: i32,
    hc_lowrank: i32,
    hyper_dim: i32,
    mtp_needs_hyper: bool,
    num_tokens: i32,
    max_step_tokens: usize,
    buf_bytes: (usize, usize, usize),
) -> bool {
    sp_hc_dims_eligible(
        4,
        hidden_size,
        hc_count,
        hc_lowrank,
        hyper_dim,
        mtp_needs_hyper,
        num_tokens,
        max_step_tokens,
        buf_bytes,
    )
}

impl Qwen4ExecView<'_> {
    /// Lazily initializes the lockless 4-GPU NVLink P2P HyperConnection prefill peer pool
    /// (called in lockstep by all 4 TP ranks on first eligible SP-HC prefill).
    pub(super) fn ensure_hc_peer_pool(
        &self,
        sess: &Session,
        comm: &Comm,
        stream: OnecatStream,
    ) -> Option<&HcPeerPool> {
        if self.shared.tp_size != 4 || !matches!(self.shared.hidden_size, 2048 | 2560) {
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

    /// TP2/TP4 Sequence-Parallel HyperConnection mix for prefill (general `H % 8 == 0`, `HC = 4`):
    /// each rank operates only on its local `[sp_my_rows, hyper_dim]` slice of `d_hyper`.
    /// On TP4 `H=2048/2560` with `hc_peer`, uses zero-local-copy NVLink P2P `hc_up_all4_gate_mix`
    /// + 3-peer RX pull; on TP2 (and TP4 without `hc_peer`), runs local `hc_up_mix` (or `hc.up`
    /// + `hc_mix_epilogue_fp16`) followed by P2P `all_gather` into `d_hidden`.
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
        let hyper_slice = DevicePtr::from_buf_offset(&sc.d_hyper, sp_row_start * hyper_bytes);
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
                sc.d_hidden.as_mut_ptr()
            } else {
                std::ptr::null_mut()
            };
            return peer.up_mix_allgather(
                &OnecatHcPeerUpMixDesc {
                    x_normed: sc.d_hc_normed.as_ptr(),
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
                DevicePtr::from_buf(&sc.d_hc_normed),
                DeviceMutPtr::from_buf(&sc.d_hc_gate_logits),
                sp_my_rows,
                stream,
            )?;
            ops_comm::all_gather(
                comm,
                DevicePtr::from_buf(&sc.d_hc_gate_logits),
                DeviceMutPtr::from_buf(&sc.d_hidden),
                sp_lt * h,
                OnecatDtype::ONECAT_DTYPE_FP16,
                stream,
            )?;
            return Ok(DevicePtr::from_buf(&sc.d_hidden));
        }
        let hidden_off = sp_row_start * h * 2;
        self.run_hc_up_epilogue(
            sess,
            hc,
            DeviceMutPtr::from_buf_offset(&sc.d_hidden, hidden_off),
            sp_my_rows,
            ws_ptr,
            ws_bytes,
            stream,
        )?;
        ops_comm::all_gather(
            comm,
            DevicePtr::from_buf_offset(&sc.d_hidden, hidden_off),
            DeviceMutPtr::from_buf(&sc.d_hidden),
            sp_lt * h,
            OnecatDtype::ONECAT_DTYPE_FP16,
            stream,
        )?;
        Ok(DevicePtr::from_buf(&sc.d_hidden))
    }

    /// TP2/TP4 Sequence-Parallel ReduceScatter/AllReduce + local-slice HC combine (+ fused RMSNorm + inject).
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
        let sc = self.scratch;
        let h = sh.hidden_size as usize;
        let hyper_off = sp_row_start * (sh.hyper_dim as usize) * 2;
        let hyper_in = DevicePtr::from_buf_offset(&sc.d_hyper, hyper_off);
        let hyper_out = DeviceMutPtr::from_buf_offset(&sc.d_hyper, hyper_off);
        if let Some(peer) = hc_peer {
            let (norm_w, out_normed, per_branch_weight, norm_done) = match next_hc {
                Some(nhc) => (
                    nhc.hc_norm.as_ptr(),
                    sc.d_hc_normed.as_mut_ptr(),
                    nhc.per_branch_norm,
                    true,
                ),
                None => (std::ptr::null(), std::ptr::null_mut(), false, false),
            };
            let (next_w_inj, out_next_inj, inj_done) =
                match next_hc.and_then(|nhc| self.fp16_inject_ptr(nhc)) {
                    Some(w) => (w.as_ptr(), sc.d_hc_inj.as_mut_ptr(), true),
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
                    inj_logits: sc.d_hc_inj.as_ptr(),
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
            DeviceMutPtr::from_buf(&sc.d_hidden),
            (num_tokens as usize) * h,
            OnecatDtype::ONECAT_DTYPE_FP16,
            stream,
        )?;
        let blk_slice = DevicePtr::from_buf_offset(&sc.d_hidden, sp_row_start * h * 2);
        self.run_hc_combine_step(
            hyper_in, hyper_out, blk_slice, next_hc, sp_my_rows, true, stream,
        )
    }
}

#[cfg(test)]
#[path = "sp_hc_tests.rs"]
mod tests;
