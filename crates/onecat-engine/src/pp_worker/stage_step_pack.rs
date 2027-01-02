// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// 1Cat-vLLM 2.0.0 — Pure-CPU Packing Helpers for the Last PP Stage's Logit Bias, Bitmasks & Logprobs.

use std::borrow::Cow;
use std::ops::Range;
use std::sync::Barrier;

use anyhow::Result;
use onecat_models::{ModelRunner, PipelineStage, SpecProfile, StageSpeculator};
use onecat_ops::{
    Comm, DeviceMutPtr, DevicePtr, OnecatStream, Session, stream_sync, stream_wait_event,
};

use crate::engine::sampler::{Shortlist, covers_nucleus_for, shortlist_for};
use crate::request::TokenLogprobInfo;

use super::stage_sparse_state::{SPARSE_K, StageSparseState, with_sparse_state};
use super::stage_worker::StageAsyncState;
use super::wire::PpStepWire;

pub(super) fn classify_step_shortlists(
    step: &PpStepWire,
    b: usize,
) -> (Vec<Shortlist>, bool, bool) {
    let mut sl = Vec::with_capacity(b);
    let mut any_full = false;
    let mut any_check = false;
    for s in 0..b {
        let t = step.temperatures.get(s).copied().unwrap_or(0.0);
        let p = step.top_ps.get(s).copied().unwrap_or(1.0);
        let k = step.top_ks.get(s).copied().unwrap_or(-1);
        let m = step.min_ps.get(s).copied().unwrap_or(0.0);
        let mode = shortlist_for(t, p, k, m);
        any_full |= mode == Shortlist::Full;
        any_check |= mode == Shortlist::CheckNucleus;
        sl.push(mode);
    }
    (sl, any_full, any_check)
}

pub(super) fn uncovered_step_rows(
    packed: &[f32],
    step: &PpStepWire,
    shortlists: &[Shortlist],
    rows_per_seq: usize,
) -> Vec<Range<usize>> {
    let mut runs: Vec<Range<usize>> = Vec::new();
    let rows = shortlists.len() * rows_per_seq;
    for (s, &mode) in shortlists.iter().enumerate() {
        if mode != Shortlist::CheckNucleus {
            continue;
        }
        let temp = step.temperatures.get(s).copied().unwrap_or(0.0);
        let top_p = step.top_ps.get(s).copied().unwrap_or(1.0);
        let min_p = step.min_ps.get(s).copied().unwrap_or(0.0);
        let start = s * rows_per_seq;
        for row in start..start + rows_per_seq {
            if covers_nucleus_for(packed, rows, row, temp, top_p, min_p, SPARSE_K) {
                continue;
            }
            if let Some(last) = runs.last_mut().filter(|r| r.end == row) {
                last.end += 1;
            } else {
                runs.push(row..row + 1);
            }
        }
    }
    runs
}

/// Zero-CPU-sync vocab-sharded exact Gumbel-Max sampling (`temp >= 0`, `top_p >= 1`, `top_k <= 0`),
/// writing sampled token IDs directly into `out_token_ids` (or `d_verify_tokens` when `None`) via
/// 1-hop/2-hop NVLink P2P-LL top1x.
#[allow(clippy::too_many_arguments)]
pub(super) fn run_gumbel_sample_to_dev(
    world_size: usize,
    sess: &Session,
    tp_comm: Option<&Comm>,
    tp_barrier: &Barrier,
    runner: &dyn ModelRunner,
    step: &PpStepWire,
    verify_k: usize,
    out_token_ids: Option<DeviceMutPtr>,
    stream: OnecatStream,
) -> Result<()> {
    let b = step.input.num_seqs as usize;
    let vk = verify_k.max(1);
    let total = b * vk;
    if total == 0 {
        return Ok(());
    }
    with_sparse_state(|guard| {
        let st = StageSparseState::ensure(
            guard,
            sess,
            world_size,
            b,
            total,
            0,
            0,
            0,
            0,
            Some(tp_barrier),
            Some(stream),
        )?;
        let (d_temps, d_seeds) = st.upload_gumbel_params(step, b, vk, stream)?;
        runner.gumbel_argmax_prepared(
            tp_comm,
            d_temps,
            d_seeds,
            step.step_offset,
            total as i32,
            out_token_ids,
            stream,
        )
    })
}

/// Optional async staged-context overlap parameters for PP final-stage verify D2H.
pub(super) struct VerifyCtxOverlap<'a> {
    pub(super) spec: Option<&'a dyn StageSpeculator>,
    pub(super) async_state: &'a mut StageAsyncState,
    pub(super) staged_ctx_count: usize,
}

/// Records `ev_verify_done` on `stream`, launches pre-staged draft `ctx_commit` asynchronously
/// on `stream`, and makes `copy_stream` wait on `ev_verify_done` so D2H overlaps `ctx_commit`.
/// When `overlap` is `None`, returns `(false, stream)` without launching ctx commit.
pub(super) fn overlap_ctx_commit_for_d2h(
    sess: &Session,
    tp_comm: Option<&Comm>,
    overlap: &mut Option<VerifyCtxOverlap<'_>>,
    stream: OnecatStream,
) -> Result<(bool, OnecatStream)> {
    let Some(ov) = overlap.as_mut() else {
        return Ok((false, stream));
    };
    ov.async_state.ev_verify_done.record(stream)?;
    let launched_ctx = if ov.staged_ctx_count > 0
        && let Some(spec) = ov.spec
        && spec.has_draft()
    {
        spec.draft_launch_staged_ctx_commit(sess, tp_comm, ov.staged_ctx_count, stream)?;
        true
    } else {
        false
    };
    let copy_stream = sess.copy_stream();
    stream_wait_event(copy_stream, &ov.async_state.ev_verify_done)?;
    Ok((launched_ctx, copy_stream))
}

/// Synchronizes D2H copies scheduled on `copy_stream` via `ev_vtoks_ready` when overlapped,
/// or falls back to `stream_sync(stream)` when no overlap context is active.
pub(super) fn sync_verify_d2h(
    overlap: &mut Option<VerifyCtxOverlap<'_>>,
    copy_stream: OnecatStream,
) -> Result<()> {
    if let Some(ov) = overlap.as_mut() {
        ov.async_state.ev_vtoks_ready.record(copy_stream)?;
        ov.async_state.ev_vtoks_ready.sync()?;
    } else {
        stream_sync(copy_stream)?;
    }
    Ok(())
}

/// Drafts the anchors of a prefill step over `num_seqs` sequences in the rounds the speculator
/// holds: `draft` returns the blocks of one round, `between` runs between two rounds.
pub(super) fn draft_in_rounds(
    profile: &SpecProfile,
    num_seqs: usize,
    mut draft: impl FnMut(Range<usize>) -> Result<Vec<i32>>,
    mut between: impl FnMut(),
) -> Result<Vec<i32>> {
    let mut drafts = Vec::new();
    for round in profile.draft_rounds(num_seqs) {
        if round.start > 0 {
            between();
        }
        drafts.extend(draft(round)?);
    }
    Ok(drafts)
}

#[inline]
pub(super) fn is_pure_gumbel_temp(step: &PpStepWire) -> bool {
    let b = step.input.num_seqs.max(0) as usize;
    b > 0
        && step.seeds.len() == b
        && !step.has_penalties_bias_or_mask()
        && !step.requests_logprobs()
        && step
            .temperatures
            .iter()
            .all(|&t| t <= 0.0 || (t.is_finite() && t.recip().is_finite()))
        && step
            .top_ps
            .iter()
            .all(|&p| !p.is_nan() && (p <= 0.0 || p >= 1.0))
        && step.top_ks.iter().all(|&k| k <= 0)
        && step.min_ps.iter().all(|&m| !m.is_nan() && m <= 0.0)
}

#[inline]
pub(super) fn can_zero_sync_gumbel_verify<R: PipelineStage>(
    runner: &R,
    step: &PpStepWire,
    is_verify: bool,
    has_draft: bool,
    b_seqs: usize,
    max_round: usize,
) -> bool {
    runner.is_last_stage()
        && is_verify
        && !step.is_pure_greedy()
        && is_pure_gumbel_temp(step)
        && runner.supports_gumbel_argmax()
        && has_draft
        && b_seqs > 0
        && b_seqs <= max_round
}

/// Pre-uploads `(temperatures, seeds)` into pinned/device `StageSparseState` buffers BEFORE
/// forward when the step qualifies for zero-sync GPU Gumbel-Max verify, so `ev_prep_done` can
/// be recorded pre-forward (zero cross-micro-batch CPU stall, matching `zero_sync_greedy_last`).
#[allow(clippy::too_many_arguments)]
pub(super) fn try_prep_verify_gumbel<R: PipelineStage>(
    world_size: usize,
    sess: &Session,
    tp_barrier: &Barrier,
    runner: &R,
    step: &PpStepWire,
    is_verify: bool,
    has_draft: bool,
    b_seqs: usize,
    max_round: usize,
    verify_k: usize,
    stream: OnecatStream,
) -> Result<Option<(DevicePtr, DevicePtr)>> {
    if !can_zero_sync_gumbel_verify(runner, step, is_verify, has_draft, b_seqs, max_round) {
        return Ok(None);
    }
    let b = step.input.num_seqs as usize;
    let vk = verify_k.max(1);
    let total = b * vk;
    let ptrs = with_sparse_state(|guard| {
        let st = StageSparseState::ensure(
            guard,
            sess,
            world_size,
            b,
            total,
            0,
            0,
            0,
            0,
            Some(tp_barrier),
            Some(stream),
        )?;
        st.upload_gumbel_params(step, b, vk, stream)
    })?;
    Ok(Some(ptrs))
}

#[allow(clippy::too_many_arguments)]
pub(super) fn run_verify_gumbel_zero_sync<R: PipelineStage>(
    sess: &Session,
    tp_comm: Option<&Comm>,
    runner: &R,
    step_offset: u64,
    d_temps: DevicePtr,
    d_seeds: DevicePtr,
    total_verify: usize,
    out_opt: Option<DeviceMutPtr>,
    stream: OnecatStream,
) -> Result<()> {
    let spec = runner
        .speculator_ref()
        .ok_or_else(|| anyhow::anyhow!("missing stage speculator for verify Gumbel"))?;
    spec.materialize_verify_logits_fp16(sess, total_verify as i32, stream)?;
    runner.gumbel_argmax_prepared(
        tp_comm,
        d_temps,
        d_seeds,
        step_offset,
        total_verify as i32,
        out_opt,
        stream,
    )
}

/// Returns whether sequence `seq_idx` in `step` actually produces a committed output token.
/// On pure decode steps every sequence produces output; on prefill steps (`!is_pure_decode`),
/// intermediate-only chunks carry an empty `logit_token_indices`, and mixed-output prefill steps
/// encode non-output sequences as `-1` at `logit_token_indices[seq_idx]`.
#[inline]
pub(super) fn seq_produces_output(step: &PpStepWire, seq_idx: usize) -> bool {
    if step.input.is_pure_decode {
        return true;
    }
    step.input
        .logit_token_indices
        .get(seq_idx)
        .copied()
        .is_some_and(|idx| idx >= 0)
}

/// Returns non-negative logit gather indices for `forward_prepared`, zero-copy when every entry
/// is already `>= 0` and substituting each non-output `-1` sentinel with its sequence's final
/// token index so LM-head row layout stays `0..num_seqs` without out-of-bounds GPU reads.
pub(super) fn forward_logit_indices(step: &PpStepWire) -> Cow<'_, [i32]> {
    let raw = &step.input.logit_token_indices;
    if raw.iter().all(|&idx| idx >= 0) {
        return Cow::Borrowed(raw.as_slice());
    }
    let num_tokens = step.input.num_tokens.max(1);
    let sanitized = raw
        .iter()
        .enumerate()
        .map(|(s, &idx)| {
            if idx >= 0 {
                idx
            } else {
                step.input
                    .query_start_loc
                    .get(s + 1)
                    .copied()
                    .unwrap_or(1)
                    .saturating_sub(1)
                    .clamp(0, num_tokens - 1)
            }
        })
        .collect();
    Cow::Owned(sanitized)
}

/// Filters `(state_slot, sampled_token)` pairs down to sequences that actually produce output on
/// `step`, preventing Stage-3 `SlotPenaltyHistory` from being polluted by discarded dummy tokens
/// sampled for intermediate-chunk sequences on mixed-output prefill steps.
pub(super) fn filter_output_slot_tokens(step: &PpStepWire, toks: &[i32]) -> (Vec<i32>, Vec<i32>) {
    let mut out_slots = Vec::with_capacity(toks.len());
    let mut out_tokens = Vec::with_capacity(toks.len());
    for (s, (&slot, &tok)) in step.input.state_slots.iter().zip(toks.iter()).enumerate() {
        if slot >= 0 && seq_produces_output(step, s) {
            out_slots.push(slot);
            out_tokens.push(tok);
        }
    }
    (out_slots, out_tokens)
}

pub(super) struct BiasCsr {
    pub(super) offsets: Vec<i32>,
    pub(super) ids: Vec<i32>,
    pub(super) vals: Vec<f32>,
}

/// Packs sparse per-sequence `logit_bias` pairs into CSR layout matching
/// `onecat_apply_penalties_and_mask_fp16` (`engine/sampler/mod.rs::pack_bias_csr`).
pub(super) fn pack_pp_bias_csr(logit_bias: &[Vec<(i32, f32)>], num_seqs: usize) -> BiasCsr {
    if !logit_bias.iter().any(|b| !b.is_empty()) {
        return BiasCsr {
            offsets: Vec::new(),
            ids: Vec::new(),
            vals: Vec::new(),
        };
    }
    let mut offsets = Vec::with_capacity(num_seqs + 1);
    let mut ids = Vec::new();
    let mut vals = Vec::new();
    offsets.push(0);
    for s in 0..num_seqs {
        if let Some(entries) = logit_bias.get(s) {
            for &(tok, bias) in entries {
                if tok >= 0 && bias != 0.0 {
                    ids.push(tok);
                    vals.push(bias);
                }
            }
        }
        offsets.push(ids.len() as i32);
    }
    BiasCsr { offsets, ids, vals }
}

pub(super) struct PackedBitmaskBatch {
    pub(super) words: Vec<u32>,
    pub(super) row_indices: Vec<i32>,
    pub(super) num_masked_rows: usize,
    pub(super) bitmask_words: usize,
}

/// Packs active per-sequence compact `u32` grammar bitmasks with an indirection table
/// `row_indices` (`-1` = unconstrained, `0..num_masked_rows` = row into `words`).
/// For speculative verify (`verify_k > 1`), constrains row `s * verify_k + 0` so defensive
/// 1-token fallback (`clamp_masked_verify_counts`) always enforces the exact mask.
pub(super) fn pack_pp_bitmask_batch(
    bitmasks: &[Option<Vec<u32>>],
    num_seqs: usize,
    verify_k: usize,
    vocab_size: usize,
) -> PackedBitmaskBatch {
    let bitmask_words = vocab_size.div_ceil(32).max(1);
    if !bitmasks.iter().any(Option::is_some) {
        return PackedBitmaskBatch {
            words: Vec::new(),
            row_indices: Vec::new(),
            num_masked_rows: 0,
            bitmask_words,
        };
    }
    let vk = verify_k.max(1);
    let total_rows = num_seqs * vk;
    let mut row_indices = vec![-1i32; total_rows];
    let mut words = Vec::new();
    let mut num_masked_rows = 0usize;
    for s in 0..num_seqs {
        if let Some(Some(bits)) = bitmasks.get(s) {
            let mask_idx = num_masked_rows as i32;
            let base = words.len();
            words.resize(base + bitmask_words, 0u32);
            let copy_n = bits.len().min(bitmask_words);
            words[base..base + copy_n].copy_from_slice(&bits[..copy_n]);
            row_indices[s * vk] = mask_idx;
            num_masked_rows += 1;
        }
    }
    PackedBitmaskBatch {
        words,
        row_indices,
        num_masked_rows,
        bitmask_words,
    }
}

/// Defensive fallback: if any sequence carrying an active single-step `token_mask_bitmasks`
/// entry reaches speculative verify, clamp its accepted count to 1 (masked position 0 only).
pub(super) fn clamp_masked_verify_counts(step: &PpStepWire, counts: &mut [i32]) {
    for (s, cnt) in counts.iter_mut().enumerate() {
        if step.token_mask_bitmasks.get(s).is_some_and(Option::is_some) {
            *cnt = 1;
        }
    }
}

/// Expands per-sequence temperatures `[num_seqs]` into per-verify-row `[num_seqs * verify_k]`
/// layout expected by `onecat_tp_merge_topk_and_sample`.
pub(super) fn expand_row_temperatures(temps: &[f32], verify_k: usize) -> Vec<f32> {
    let mut out = Vec::with_capacity(temps.len().saturating_mul(verify_k));
    for &t in temps {
        for _ in 0..verify_k {
            out.push(t);
        }
    }
    out
}

/// Assembles per-sequence `Option<TokenLogprobInfo>` from the last stage's GPU sparse Top-K outputs
/// for a standard 1-token prefill/decode step (matching `engine/sampler/mod.rs`).
pub(super) fn build_standard_logprobs(
    step: &PpStepWire,
    b: usize,
    lp_vals: &[f32],
    top_vals: &[f32],
    top_ids: &[i32],
    max_top_lp: usize,
) -> Vec<Option<TokenLogprobInfo>> {
    (0..b)
        .map(|i| {
            let want = step.want_logprobs.get(i).copied().unwrap_or(false);
            let top_k = step.top_logprobs.get(i).copied().unwrap_or(0);
            if !want && top_k == 0 {
                return None;
            }
            let take_n = top_k.min(max_top_lp);
            let mut tops = Vec::with_capacity(take_n);
            if take_n > 0 && max_top_lp > 0 {
                let base = i * max_top_lp;
                for j in 0..take_n {
                    let id = top_ids[base + j];
                    if id >= 0 {
                        tops.push((id, top_vals[base + j]));
                    }
                }
            }
            Some(TokenLogprobInfo {
                logprob: lp_vals[i],
                top_logprobs: tops,
            })
        })
        .collect()
}

/// Assembles accepted-token `Option<TokenLogprobInfo>` entries aligned 1:1 with the packed
/// `accepted_tokens` vector returned by `StageStepReply::VerifySpec`.
#[allow(clippy::too_many_arguments)]
pub(super) fn build_verify_accepted_logprobs(
    step: &PpStepWire,
    b: usize,
    verify_k: usize,
    counts: &[i32],
    lp_vals: &[f32],
    top_vals: &[f32],
    top_ids: &[i32],
    max_top_lp: usize,
) -> Vec<Option<TokenLogprobInfo>> {
    let vk = verify_k.max(1);
    let mut out = Vec::with_capacity(b * vk);
    for (s, &raw_cnt) in counts.iter().enumerate().take(b) {
        let cnt = (raw_cnt as usize).clamp(1, vk);
        let want = step.want_logprobs.get(s).copied().unwrap_or(false);
        let top_k = step.top_logprobs.get(s).copied().unwrap_or(0);
        let req_lp = want || top_k > 0;
        let take_n = top_k.min(max_top_lp);
        for j in 0..cnt {
            if !req_lp {
                out.push(None);
                continue;
            }
            let row = s * vk + j;
            let mut tops = Vec::with_capacity(take_n);
            if take_n > 0 && max_top_lp > 0 {
                let base = row * max_top_lp;
                for m in 0..take_n {
                    let id = top_ids[base + m];
                    if id >= 0 {
                        tops.push((id, top_vals[base + m]));
                    }
                }
            }
            out.push(Some(TokenLogprobInfo {
                logprob: lp_vals[row],
                top_logprobs: tops,
            }));
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use onecat_models::StepInput;

    use super::*;

    fn dummy_step_for_pack(num_seqs: usize) -> PpStepWire {
        PpStepWire {
            input: StepInput {
                lora_adapter_ids: Vec::new(),
                token_ids: vec![1; num_seqs],
                positions: vec![0; num_seqs],
                slot_mapping: Vec::new(),
                block_table: vec![0; num_seqs],
                max_blocks_per_seq: 1,
                seq_lens: vec![1; num_seqs],
                query_start_loc: (0..=num_seqs).map(|i| i as i32).collect(),
                state_slots: (0..num_seqs).map(|i| i as i32).collect(),
                reset_state_slots: Vec::new(),
                logit_token_indices: (0..num_seqs).map(|i| i as i32).collect(),
                num_seqs: num_seqs as i32,
                num_tokens: num_seqs as i32,
                max_q_len: 1,
                max_kv_len: 1,
                is_pure_decode: true,
                mtp_shifted_tokens: Vec::new(),
                mtp_seq_slots: Vec::new(),
                mtp_produces_output: Vec::new(),
                engram_prefix_seeds: Vec::new(),
                vision_inputs: Vec::new(),
                mrope_positions: None,
                rope_pos_deltas: Vec::new(),
            },
            graph_bucket: None,
            temperatures: Vec::new(),
            top_ps: Vec::new(),
            top_ks: Vec::new(),
            min_ps: Vec::new(),
            repetition_penalties: Vec::new(),
            presence_penalties: Vec::new(),
            frequency_penalties: Vec::new(),
            logit_bias: Vec::new(),
            token_mask_bitmasks: Vec::new(),
            want_logprobs: Vec::new(),
            top_logprobs: Vec::new(),
            restore_state_copies: Vec::new(),
            save_state_copies: Vec::new(),
            penalty_history_seeds: Vec::new(),
            all_greedy: true,
            seeds: vec![42; num_seqs],
            step_offset: 1,
        }
    }

    #[test]
    fn stage_step_pack_bias_bitmask_and_logprobs_parity() {
        let bcsr = pack_pp_bias_csr(
            &[vec![(42, -3.5), (7, 0.0), (-1, 5.0), (10, 2.0)], Vec::new()],
            2,
        );
        assert_eq!(bcsr.offsets, vec![0, 2, 2]);
        assert_eq!(bcsr.ids, vec![42, 10]);
        assert_eq!(bcsr.vals, vec![-3.5, 2.0]);
        assert!(pack_pp_bias_csr(&[], 2).ids.is_empty());

        let masks = vec![Some(vec![0b1011]), None, Some(vec![0b0100, 0b0010])];
        let std_bm = pack_pp_bitmask_batch(&masks, 3, 1, 64);
        assert_eq!(std_bm.bitmask_words, 2);
        assert_eq!(std_bm.num_masked_rows, 2);
        assert_eq!(std_bm.row_indices, vec![0, -1, 1]);
        assert_eq!(std_bm.words, vec![0b1011, 0, 0b0100, 0b0010]);

        let ver_bm = pack_pp_bitmask_batch(&masks, 3, 3, 64);
        assert_eq!(ver_bm.row_indices, vec![0, -1, -1, -1, -1, -1, 1, -1, -1]);

        let mut step = dummy_step_for_pack(3);
        step.token_mask_bitmasks = masks;
        step.want_logprobs = vec![true, false, false];
        step.top_logprobs = vec![2, 0, 1];

        let mut counts = vec![4, 5, 3];
        clamp_masked_verify_counts(&step, &mut counts);
        assert_eq!(counts, vec![1, 5, 1]);

        assert_eq!(
            expand_row_temperatures(&[0.5, 0.0], 3),
            vec![0.5, 0.5, 0.5, 0.0, 0.0, 0.0]
        );

        let std_lps = build_standard_logprobs(
            &step,
            3,
            &[-0.1, -0.2, -0.3],
            &[-0.1, -1.1, -0.2, -1.2, -0.3, -1.3],
            &[10, 11, 20, 21, 30, -1],
            2,
        );
        assert_eq!(
            std_lps[0].as_ref().unwrap().top_logprobs,
            vec![(10, -0.1), (11, -1.1)]
        );
        assert!(std_lps[1].is_none());
        assert_eq!(std_lps[2].as_ref().unwrap().top_logprobs, vec![(30, -0.3)]);

        let ver_lps = build_verify_accepted_logprobs(
            &step,
            3,
            2,
            &[1, 2, 1],
            &[-0.1, -0.2, -0.3, -0.4, -0.5, -0.6],
            &[
                -0.1, -1.0, -0.2, -2.0, -0.3, -3.0, -0.4, -4.0, -0.5, -5.0, -0.6, -6.0,
            ],
            &[10, 11, 12, 13, 20, 21, 22, 23, 30, -1, 32, 33],
            2,
        );
        assert_eq!(ver_lps.len(), 4);
        assert_eq!(ver_lps[0].as_ref().unwrap().logprob, -0.1);
        assert!(ver_lps[1].is_none());
        assert!(ver_lps[2].is_none());
        assert_eq!(ver_lps[3].as_ref().unwrap().top_logprobs, vec![(30, -0.5)]);
    }

    #[test]
    fn shortlist_classification_and_slot_penalty_history_isolation() {
        use crate::engine::sampler::{Shortlist, shortlist_for};
        use crate::pp_worker::wire::SlotPenaltyHistory;

        // Official DeepSeek-V4.1 default (T=1.0, top_p=1.0, top_k=-1) MUST use Full vocab!
        assert_eq!(shortlist_for(1.0, 1.0, -1, 0.0), Shortlist::Full);
        assert_eq!(shortlist_for(1.0, 0.95, -1, 0.0), Shortlist::CheckNucleus);
        assert_eq!(shortlist_for(1.0, 1.0, -1, 0.005), Shortlist::CheckNucleus);
        assert_eq!(shortlist_for(1.0, 0.95, -1, 0.05), Shortlist::CheckNucleus);
        assert_eq!(shortlist_for(1.0, 0.95, -1, 1.0), Shortlist::Full);
        assert_eq!(shortlist_for(1.0, 1.0, 100, 0.0), Shortlist::Full);
        assert_eq!(shortlist_for(1.0, 1.0, 64, 0.0), Shortlist::Bounded);
        assert_eq!(shortlist_for(0.0, 1.0, -1, 0.0), Shortlist::Bounded);

        // SlotPenaltyHistory: seed replaces stale history, reset clears cleanly.
        let mut hist = SlotPenaltyHistory::default();
        hist.record_outputs(&[0], &[999]);
        hist.seed_slots(&[(0, vec![(11, 0), (22, 3)])]);
        let (off, ids, cnts) = hist.build_csr(&[0]);
        assert_eq!(off, vec![0, 2]);
        let mut pairs: Vec<(i32, i32)> = ids.into_iter().zip(cnts).collect();
        pairs.sort_unstable();
        assert_eq!(pairs, vec![(11, 0), (22, 3)]);

        // `record_prompt` must not duplicate/overwrite already-seeded slot 0.
        let mut step = dummy_step_for_pack(1);
        step.input.token_ids = vec![77];
        step.penalty_history_seeds = vec![(0, vec![(11, 0), (22, 3)])];
        hist.record_prompt(&step);
        let (_, ids_after, _) = hist.build_csr(&[0]);
        assert!(!ids_after.contains(&77));

        hist.reset_slots(&[0]);
        let (off2, ids2, _) = hist.build_csr(&[0]);
        assert_eq!(off2, vec![0, 0]);
        assert!(ids2.is_empty());
    }

    #[test]
    fn mixed_output_prefill_filters_non_output_slots_and_sanitizes_forward_indices() {
        use crate::pp_worker::wire::SlotPenaltyHistory;

        // Mixed-output prefill: seq 0 (slot 2, 20 tokens) finishes -> logit idx 19;
        // seq 1 (slot 5, 44 tokens) is intermediate -> sentinel -1;
        // seq 2 (slot 7, 10 tokens) finishes -> logit idx 73.
        let mut step = dummy_step_for_pack(3);
        step.input.is_pure_decode = false;
        step.input.num_tokens = 74;
        step.input.query_start_loc = vec![0, 20, 64, 74];
        step.input.state_slots = vec![2, 5, 7];
        step.input.logit_token_indices = vec![19, -1, 73];

        assert!(seq_produces_output(&step, 0));
        assert!(!seq_produces_output(&step, 1));
        assert!(seq_produces_output(&step, 2));

        // Forward logit indices must replace -1 with seq 1's valid in-bounds final token (63).
        let fwd = forward_logit_indices(&step);
        assert_eq!(fwd.as_ref(), &[19, 63, 73]);

        // Penalty output filter must skip seq 1 so slot 5 is never polluted.
        let sampled = [101, 202, 303];
        let (out_slots, out_tokens) = filter_output_slot_tokens(&step, &sampled);
        assert_eq!(out_slots, vec![2, 7]);
        assert_eq!(out_tokens, vec![101, 303]);

        let mut hist = SlotPenaltyHistory::default();
        hist.record_outputs(&out_slots, &out_tokens);
        let (off, ids, cnts) = hist.build_csr(&[2, 5, 7]);
        assert_eq!(off, vec![0, 1, 1, 2]);
        assert_eq!(ids, vec![101, 303]);
        assert_eq!(cnts, vec![1, 1]);

        // Pure intermediate prefill (empty logit_token_indices) records zero output tokens.
        step.input.logit_token_indices.clear();
        assert_eq!(
            filter_output_slot_tokens(&step, &sampled),
            (Vec::new(), Vec::new())
        );

        // Pure decode always records all valid non-negative slots, even if logit_token_indices is empty.
        step.input.is_pure_decode = true;
        assert_eq!(
            filter_output_slot_tokens(&step, &sampled),
            (vec![2, 5, 7], vec![101, 202, 303])
        );
    }
}
