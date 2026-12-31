// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// 1CatRT — Hy4 / Hy4.1-Flash DFly2.1 CUDA Graph Capture/Replay & 1-Hop Top1x Argmax Helpers.
// Zero unsafe. Zero production `.unwrap()/.expect()`.

use anyhow::Result;
use onecat_ops::comm as ops_comm;
use onecat_ops::lm_head as ops_lm_head;
use onecat_ops::mem as ops_mem;
use onecat_ops::{
    Comm, DeviceBuffer, DeviceMutPtr, DevicePtr, GraphCache, OnecatCommTransport, OnecatDtype,
    OnecatStream,
};
use tracing::warn;

use crate::blocks::{UnifiedLmHead, require_comm};

const DFLY_DRAFT_GRAPH_BASE: u64 = 0xD000_0000_0000_0000;
const DFLY_VERIFY_GRAPH_BASE: u64 = 0xD100_0000_0000_0000;

#[inline]
pub(super) fn draft_graph_key(b: usize, w: usize, sparse: bool, tiered_overflow: bool) -> u64 {
    DFLY_DRAFT_GRAPH_BASE
        | ((b as u64) << 24)
        | ((w as u64) << 8)
        | (u64::from(sparse) << 1)
        | u64::from(tiered_overflow)
}

#[inline]
pub(super) fn verify_indexer_bucket(max_kv_len: i32, threshold: i32, max_cap: i32) -> (u64, i32) {
    let cap = max_cap.max(1);
    if max_kv_len <= threshold {
        return (0, threshold.min(cap));
    }
    const BUCKETS: [i32; 9] = [
        4096, 8192, 16384, 32768, 65536, 131_072, 262_144, 524_288, 1_048_576,
    ];
    for (idx, &edge) in BUCKETS.iter().enumerate() {
        if max_kv_len <= edge {
            return ((idx + 1) as u64, edge.min(cap));
        }
    }
    (10, cap)
}

#[inline]
pub(super) fn verify_graph_key(
    b: usize,
    k: usize,
    idx_bucket: u64,
    materialize_logits: bool,
    has_mrope: bool,
    tiered_overflow: bool,
) -> u64 {
    DFLY_VERIFY_GRAPH_BASE
        | ((b as u64) << 24)
        | ((k as u64) << 16)
        | (u64::from(tiered_overflow) << 8)
        | (idx_bucket << 2)
        | (u64::from(materialize_logits) << 1)
        | u64::from(has_mrope)
}

/// Uploads `round.block_table` rows into `d_block_table` using fixed stride `dst_stride`
/// (copying only the active `src_stride` prefix per sequence for minimal PCIe overhead).
pub(super) fn upload_dfly_block_table(
    d_block_table: &DeviceBuffer,
    block_table: &[i32],
    num_seqs: usize,
    src_stride: usize,
    dst_stride: usize,
    stream: OnecatStream,
) -> Result<()> {
    if src_stride == 0 || num_seqs == 0 {
        return Ok(());
    }
    if src_stride == dst_stride {
        d_block_table.copy_from_host_slice(&block_table[..num_seqs * src_stride], stream)?;
        return Ok(());
    }
    let copy_len = src_stride.min(dst_stride);
    for seq in 0..num_seqs {
        let src = &block_table[seq * src_stride..seq * src_stride + copy_len];
        ops_mem::memcpy_h2d_slice_async(
            DeviceMutPtr::from_buf_offset(d_block_table, seq * dst_stride * 4),
            src,
            stream,
        )?;
    }
    Ok(())
}

/// Commits one sequence's sparse top-K row from `d_cand_topk[d][src_row]` into `d_seq_topk[d][slot]`.
pub(super) fn commit_dfly_seq_topk(
    d_seq_topk: &[DeviceBuffer],
    d_cand_topk: &[DeviceBuffer],
    slot: usize,
    src_row: usize,
    topk_bytes: usize,
    stream: OnecatStream,
) -> Result<()> {
    for (dst, src) in d_seq_topk.iter().zip(d_cand_topk.iter()) {
        ops_mem::memcpy_d2d_async(
            DeviceMutPtr::from_buf_offset(dst, slot * topk_bytes),
            DevicePtr::from_buf_offset(src, src_row * topk_bytes),
            topk_bytes,
            stream,
        )?;
    }
    Ok(())
}

/// Broadcasts each active sequence's committed top-K row into all `w` draft positions of `d_step_topk`.
pub(super) fn broadcast_dfly_step_topk(
    d_step_topk: &[DeviceBuffer],
    d_seq_topk: &[DeviceBuffer],
    mtp_seq_slots: &[i32],
    b: usize,
    w: usize,
    topk_bytes: usize,
    stream: OnecatStream,
) -> Result<()> {
    for (dst, src) in d_step_topk.iter().zip(d_seq_topk.iter()) {
        for (seq, &slot) in mtp_seq_slots.iter().enumerate().take(b) {
            let src_ptr = DevicePtr::from_buf_offset(src, (slot as usize) * topk_bytes);
            for j in 0..w {
                ops_mem::memcpy_d2d_async(
                    DeviceMutPtr::from_buf_offset(dst, (seq * w + j) * topk_bytes),
                    src_ptr,
                    topk_bytes,
                    stream,
                )?;
            }
        }
    }
    Ok(())
}

/// Builds and uploads the `[B, W]` DFly query-block metadata (`tokens`, `positions`, `slot_map`,
/// `t2s`, `kv_lens`, `seq_lens`, `q_start`, `perm_idx`) before draft graph capture/replay.
pub(super) fn upload_dfly_query_block(
    dfly: &super::dfly_weights::Hy4DflyState,
    round: &crate::MtpRoundInput,
    b: usize,
    w: usize,
    stream: OnecatStream,
) -> Result<()> {
    let bw = b * w;
    let mut h_tokens = vec![dfly.mask_token_id; bw];
    let mut h_pos = vec![0i32; bw];
    let mut h_hist_pos = vec![-1i32; bw];
    let mut h_slots = vec![0i32; bw];
    let mut h_t2s = vec![0i32; bw];
    let mut h_perm = vec![0i32; bw];
    let mut h_q_start = Vec::with_capacity(b + 1);
    for seq in 0..=b {
        h_q_start.push((seq * w) as i32);
    }
    for seq in 0..b {
        let delta = round.rope_pos_deltas.get(seq).copied().unwrap_or(0);
        let base_p = round.base_kv_lens[seq] + delta;
        let hist_last = round.base_kv_lens[seq] - 1;
        h_tokens[seq * w] = round.last_accepted_tokens[seq];
        for j in 0..w {
            let idx = seq * w + j;
            h_pos[idx] = base_p + (j as i32);
            h_hist_pos[idx] = hist_last;
            h_slots[idx] = idx as i32;
            h_t2s[idx] = seq as i32;
            h_perm[j * b + seq] = idx as i32;
        }
    }
    dfly.d_tokens.copy_from_host_slice(&h_tokens, stream)?;
    dfly.d_positions.copy_from_host_slice(&h_pos, stream)?;
    dfly.d_slot_map.copy_from_host_slice(&h_slots, stream)?;
    dfly.d_t2s.copy_from_host_slice(&h_t2s, stream)?;
    dfly.d_kv_lens.copy_from_host_slice(&h_hist_pos, stream)?;
    dfly.d_seq_lens.copy_from_host_slice(&round.base_kv_lens[..b], stream)?;
    dfly.d_q_start.copy_from_host_slice(&h_q_start, stream)?;
    dfly.d_perm_idx.copy_from_host_slice(&h_perm, stream)?;
    Ok(())
}

/// 1-hop NVLink `p2p_ll_top1x` / `top1x_argmax_split` reduction for DFly2.1 logit correction,
/// falling back to 2x AllGather + reduce_local_argmax on non-P2P transports.
#[allow(clippy::too_many_arguments)]
pub(super) fn dfly_reduce_argmax(
    lm_head: &UnifiedLmHead,
    comm: Option<&Comm>,
    tp_size: usize,
    d_local_v: &DeviceBuffer,
    d_local_id: &DeviceBuffer,
    d_gath_v: &DeviceBuffer,
    d_gath_id: &DeviceBuffer,
    d_out_ids: &DeviceBuffer,
    b_i: i32,
    stream: OnecatStream,
) -> Result<()> {
    if matches!(tp_size, 4 | 8)
        && (1..=512).contains(&b_i)
        && let Some(handle) = lm_head.p2p_ll_handle()
    {
        ops_comm::p2p_ll_top1x(
            handle,
            DevicePtr::from_buf(d_local_v),
            DevicePtr::from_buf(d_local_id),
            DeviceMutPtr::from_buf(d_out_ids),
            DeviceMutPtr::null(),
            b_i,
            stream,
        )?;
        return Ok(());
    }
    let c = require_comm(comm, "Hy4 DFly logit-correction argmax")?;
    let can_p2p_top1x = c.is_local_p2p()
        && (1..=512).contains(&b_i)
        && match c.transport() {
            OnecatCommTransport::ONECAT_COMM_TRANSPORT_NVLINK_MESH
            | OnecatCommTransport::ONECAT_COMM_TRANSPORT_NVLINK_DUAL_ISLAND
            | OnecatCommTransport::ONECAT_COMM_TRANSPORT_PCIE_DIRECT_P2P => {
                matches!(tp_size, 2 | 4 | 8)
            }
            OnecatCommTransport::ONECAT_COMM_TRANSPORT_PCIE_HOST_MAPPED => {
                matches!(tp_size, 2 | 4)
            }
            _ => false,
        };
    if can_p2p_top1x {
        ops_comm::top1x_argmax_split(
            c,
            DevicePtr::from_buf(d_local_v),
            DevicePtr::from_buf(d_local_id),
            DeviceMutPtr::from_buf(d_out_ids),
            b_i,
            stream,
        )?;
        return Ok(());
    }
    ops_comm::all_gather(
        c,
        DevicePtr::from_buf(d_local_v),
        DeviceMutPtr::from_buf(d_gath_v),
        b_i as usize,
        OnecatDtype::ONECAT_DTYPE_FP32,
        stream,
    )?;
    ops_comm::all_gather(
        c,
        DevicePtr::from_buf(d_local_id),
        DeviceMutPtr::from_buf(d_gath_id),
        b_i as usize,
        OnecatDtype::ONECAT_DTYPE_INT32,
        stream,
    )?;
    ops_lm_head::reduce_local_argmax(
        DevicePtr::from_buf(d_gath_v),
        DevicePtr::from_buf(d_gath_id),
        DeviceMutPtr::from_buf(d_out_ids),
        tp_size as i32,
        b_i,
        stream,
    )?;
    Ok(())
}

/// Lockstep 2-phase CUDA Graph capture/replay helper:
/// - 1st call for `key`: runs `body()` eagerly (warms cuBLAS/P2P scratch) and records `seen`.
/// - 2nd call for `key`: syncs stream, captures `body()` into `graph_cache`, then launches it.
/// - 3rd+ call for `key`: replays captured graph directly in 1 launch.
#[allow(clippy::too_many_arguments)]
pub(super) fn run_or_capture_graph<F>(
    graph_cache: &GraphCache,
    key: u64,
    can_graph: bool,
    seen: bool,
    failed: bool,
    rank: usize,
    label: &str,
    stream: OnecatStream,
    mut body: F,
) -> Result<(bool, bool)>
where
    F: FnMut() -> Result<()>,
{
    if !can_graph || failed {
        body()?;
        return Ok((seen, failed));
    }
    if graph_cache.has(key) {
        graph_cache.launch(key, stream)?;
        return Ok((true, false));
    }
    if !seen {
        body()?;
        return Ok((true, false));
    }
    ops_mem::stream_sync(stream)?;
    if let Err(e) = graph_cache.begin_capture(stream) {
        warn!(rank, label, key, error = %e, "Hy4 DFly CUDA Graph begin_capture failed; using eager");
        body()?;
        return Ok((true, true));
    }
    let body_res = body();
    let end_res = graph_cache.end_capture(key, stream);
    if let (Ok(()), Ok(())) = (body_res, end_res) {
        graph_cache.launch(key, stream)?;
        return Ok((true, false));
    }
    warn!(
        rank,
        label, key, "Hy4 DFly CUDA Graph capture failed; falling back to eager"
    );
    body()?;
    Ok((true, true))
}
