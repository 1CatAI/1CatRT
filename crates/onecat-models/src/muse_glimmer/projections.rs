// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
//! The dense matrices of a Muse Glimmer layer: `[q, gate, k, v]` and gate and up in one product each,
//! and the two that leave partial sums (`o_proj`, `down_proj`).

use anyhow::Result;
use onecat_ops::norm_hc as ops_norm;
use onecat_ops::tensor as ops_tensor;
use onecat_ops::{
    DeviceMutPtr, DevicePtr, DirectPushMailbox, OnecatSplit4WayDesc, OnecatStream, Session,
};

use crate::LinearWeight;
use crate::blocks::dense_ops::{DenseLinearExCall, try_forward_dense_linear_ex};

use super::types::{MuseGlimmerLayerWeights, MuseGlimmerScratch};

/// The most rows `o_proj` and `down_proj` push straight into the peers' mailboxes.
pub(super) const MAX_PUSH_ROWS: usize = 256;

#[allow(clippy::too_many_arguments)]
#[inline]
pub(super) fn project_qkvg(
    sess: &Session,
    l: &MuseGlimmerLayerWeights,
    sc: &MuseGlimmerScratch,
    a: DevicePtr,
    hidden_k16_valid: bool,
    num_tokens: i32,
    q_dim: i32,
    kv_dim: i32,
    ws_ptr: DeviceMutPtr,
    ws_bytes: usize,
    stream: OnecatStream,
) -> Result<()> {
    let a_k16 = if hidden_k16_valid {
        DevicePtr::from_buf(&sc.d_hidden_k16)
    } else {
        DevicePtr::null()
    };
    if num_tokens <= 512 {
        let ws = [&l.qkvg_proj];
        let outs = [
            (DeviceMutPtr::from_buf(&sc.d_q), q_dim),
            (DeviceMutPtr::from_buf(&sc.d_gate), q_dim),
            (DeviceMutPtr::from_buf(&sc.d_k), kv_dim),
            (DeviceMutPtr::from_buf(&sc.d_v), kv_dim),
        ];
        let (ran, _) = try_forward_dense_linear_ex(
            sess,
            &DenseLinearExCall {
                a_fp16: a,
                a_k16,
                weights: &ws,
                outputs: &outs,
                out_k16: DeviceMutPtr::null(),
                ba_tail: None,
                dp: None,
                num_tokens,
                fuse_silu_mul: false,
                ws_ptr,
                ws_bytes,
            },
            stream,
        )?;
        if ran {
            return Ok(());
        }
    }
    l.qkvg_proj.forward(
        sess,
        a.as_ptr(),
        sc.d_gate_up.as_mut_ptr(),
        num_tokens,
        ws_ptr.as_mut_ptr(),
        ws_bytes,
        stream,
    )?;
    split_qkvg(sc, num_tokens, q_dim, kv_dim, stream)
}

/// Q, gate, K and V side by side in `d_gate_up` -> a buffer each.
pub(super) fn split_qkvg(
    sc: &MuseGlimmerScratch,
    num_tokens: i32,
    q_dim: i32,
    kv_dim: i32,
    stream: OnecatStream,
) -> Result<()> {
    ops_tensor::split_4way_fp16(
        &OnecatSplit4WayDesc {
            src: sc.d_gate_up.as_ptr(),
            out0: sc.d_q.as_mut_ptr(),
            out1: sc.d_gate.as_mut_ptr(),
            out2: sc.d_k.as_mut_ptr(),
            out3: sc.d_v.as_mut_ptr(),
            num_tokens,
            d0: q_dim,
            d1: q_dim,
            d2: kv_dim,
            d3: kv_dim,
        },
        stream,
    )
}

#[allow(clippy::too_many_arguments)]
#[inline]
pub(super) fn project_swiglu_mlp(
    sess: &Session,
    l: &MuseGlimmerLayerWeights,
    sc: &MuseGlimmerScratch,
    a: DevicePtr,
    hidden_k16_valid: bool,
    inter_local: i32,
    num_tokens: i32,
    ws_ptr: DeviceMutPtr,
    ws_bytes: usize,
    stream: OnecatStream,
) -> Result<bool> {
    let a_k16 = if hidden_k16_valid {
        DevicePtr::from_buf(&sc.d_hidden_k16)
    } else {
        DevicePtr::null()
    };
    if num_tokens <= 512 {
        let ws = [&l.mlp_gate_up_proj];
        let outs = [(DeviceMutPtr::from_buf(&sc.d_mlp_mid), inter_local)];
        let (ran, wrote_k16) = try_forward_dense_linear_ex(
            sess,
            &DenseLinearExCall {
                a_fp16: a,
                a_k16,
                weights: &ws,
                outputs: &outs,
                out_k16: DeviceMutPtr::from_buf(&sc.d_mlp_mid_k16),
                ba_tail: None,
                dp: None,
                num_tokens,
                fuse_silu_mul: true,
                ws_ptr,
                ws_bytes,
            },
            stream,
        )?;
        if ran {
            return Ok(wrote_k16);
        }
    }
    l.mlp_gate_up_proj.forward(
        sess,
        a.as_ptr(),
        sc.d_gate_up.as_mut_ptr(),
        num_tokens,
        ws_ptr.as_mut_ptr(),
        ws_bytes,
        stream,
    )?;
    ops_norm::silu_and_mul_fp16(
        DevicePtr::from_buf(&sc.d_gate_up),
        DeviceMutPtr::from_buf(&sc.d_mlp_mid),
        num_tokens,
        inter_local,
        0.0,
        stream,
    )?;
    Ok(false)
}

#[allow(clippy::too_many_arguments)]
#[inline]
pub(super) fn forward_row_parallel_dp(
    sess: &Session,
    dp: Option<&DirectPushMailbox>,
    w: &LinearWeight,
    a_fp16: DevicePtr,
    a_k16: DevicePtr,
    out_fp16: DeviceMutPtr,
    num_tokens: i32,
    hidden_size: i32,
    ws_ptr: DeviceMutPtr,
    ws_bytes: usize,
    stream: OnecatStream,
) -> Result<bool> {
    if let Some(mb) = dp
        && num_tokens > 0
        && num_tokens <= MAX_PUSH_ROWS as i32
        && (num_tokens as i64) * (hidden_size as i64) <= mb.max_elems
    {
        let ws = [w];
        let outs = [(out_fp16, hidden_size)];
        let (ran_dp, _) = try_forward_dense_linear_ex(
            sess,
            &DenseLinearExCall {
                a_fp16,
                a_k16,
                weights: &ws,
                outputs: &outs,
                out_k16: DeviceMutPtr::null(),
                ba_tail: None,
                dp: Some(mb),
                num_tokens,
                fuse_silu_mul: false,
                ws_ptr,
                ws_bytes,
            },
            stream,
        )?;
        if ran_dp {
            return Ok(true);
        }
    }
    if num_tokens <= 512 {
        let ws = [w];
        let outs = [(out_fp16, hidden_size)];
        let (ran_ex, _) = try_forward_dense_linear_ex(
            sess,
            &DenseLinearExCall {
                a_fp16,
                a_k16,
                weights: &ws,
                outputs: &outs,
                out_k16: DeviceMutPtr::null(),
                ba_tail: None,
                dp: None,
                num_tokens,
                fuse_silu_mul: false,
                ws_ptr,
                ws_bytes,
            },
            stream,
        )?;
        if ran_ex {
            return Ok(false);
        }
    }
    w.forward(
        sess,
        a_fp16.as_ptr(),
        out_fp16.as_mut_ptr(),
        num_tokens,
        ws_ptr.as_mut_ptr(),
        ws_bytes,
        stream,
    )?;
    Ok(false)
}
