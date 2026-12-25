// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
//! Muse Glimmer's long prompt passes in two parts of their rows (`blocks::parts`).

use anyhow::{Result, ensure};
use onecat_ops::comm as ops_comm;
use onecat_ops::comm::RowExchange;
use onecat_ops::mem as ops_mem;
use onecat_ops::norm_hc as ops_norm;
use onecat_ops::{
    Comm, DeviceBuffer, DeviceMutPtr, DevicePtr, OnecatCommSandwichNormDesc, OnecatStream, Session,
};

use crate::blocks::dflash2::DFlash2Shared;
use crate::blocks::parts::{
    DenseCost, InTwoParts, cut_row, min_rows_in_parts, most_rows_of_a_part, run_in_two_parts,
};
use crate::blocks::{LayerCancelPacer, PagedKvArena};
use crate::{LinearWeight, StepInput};

use super::layers::write_kv_and_attend;
use super::projections::{forward_row_parallel_dp, project_qkvg, project_swiglu_mlp, split_qkvg};
use super::types::{MuseGlimmerScratch, MuseGlimmerShared, StepPtrs};

/// The fewest rows a pass takes in two parts. 1,024 rows fill whole waves in one piece (220 ms, 237 in
/// two parts); from there on two parts are quicker: 1,152 rows 258 -> 245 ms, 1,408 rows 305 -> 276.
const MIN_ROWS: usize = 1025;
/// The exchanges of the parts run in slots 0 and 1, the rows for the drafter in 2 and 3.
const TAP_SLOT: usize = 2;

/// The rows and sequences of one part of a step.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct Part {
    first_row: usize,
    num_tokens: i32,
    first_seq: usize,
    num_seqs: i32,
    max_q_len: i32,
    max_kv_len: i32,
}

/// A part with its own `seq_lens` and `query_start_loc`.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
struct CutPart {
    part: Part,
    seq_lens: Vec<i32>,
    query_start_loc: Vec<i32>,
}

impl CutPart {
    fn new(first_row: usize, first_seq: usize, seq_lens: Vec<i32>, starts: Vec<i32>) -> Self {
        let longest = starts.windows(2).map(|w| w[1] - w[0]).max().unwrap_or(0);
        Self {
            part: Part {
                first_row,
                num_tokens: starts.last().copied().unwrap_or(0),
                first_seq,
                num_seqs: seq_lens.len() as i32,
                max_q_len: longest,
                max_kv_len: seq_lens.iter().copied().max().unwrap_or(0),
            },
            seq_lens,
            query_start_loc: starts,
        }
    }
}

/// Cuts the rows of a prompt step in two, `None` below `min_rows`. The cut may fall inside a
/// sequence: the first part then sees the KV up to the cut, and the second part goes on from there.
fn cut_in_two(
    seq_lens: &[i32],
    starts: &[i32],
    min_rows: usize,
    dense: &DenseCost,
) -> Option<[CutPart; 2]> {
    let rows = usize::try_from(*starts.last()?).ok()?;
    let cut = cut_row(rows, min_rows, dense)?;
    if starts.len() != seq_lens.len() + 1 {
        return None;
    }
    let at = cut as i32;
    // The last sequence of the first part, and how many of its rows are left for the second.
    let last = starts.iter().skip(1).position(|&end| end >= at)?;
    let left = starts[last + 1] - at;
    let mut first_lens = seq_lens[..=last].to_vec();
    first_lens[last] -= left;
    let mut first_starts = starts[..=last].to_vec();
    first_starts.push(at);
    let next = if left > 0 { last } else { last + 1 };
    let mut second_starts = vec![0];
    second_starts.extend(starts[next + 1..].iter().map(|&end| end - at));
    Some([
        CutPart::new(0, 0, first_lens, first_starts),
        CutPart::new(cut, next, seq_lens[next..].to_vec(), second_starts),
    ])
}

/// What passes in two parts keep on the device, and the parts of the step that is prepared.
pub(super) struct PassParts {
    /// The peers' partial sums on their way to this rank, of both parts.
    d_stage: DeviceBuffer,
    /// `seq_lens` and `query_start_loc` of both parts.
    d_meta: DeviceBuffer,
    max_batch: usize,
    dense: DenseCost,
    ready: bool,
    parts: Option<[Part; 2]>,
}

impl PassParts {
    /// The bytes of the buffers for steps of `max_step_tokens` rows.
    fn bytes(
        tp: usize,
        max_step_tokens: usize,
        hidden_size: usize,
        max_batch: usize,
        dense: &DenseCost,
    ) -> (usize, usize) {
        // A rank stages `ceil(rows / tp)` rows of a part for each peer.
        let share = most_rows_of_a_part(max_step_tokens, dense).div_ceil(tp);
        (
            2 * (tp - 1) * share * hidden_size * 2,
            4 * (max_batch + 1) * size_of::<i32>(),
        )
    }

    pub(super) fn alloc(
        sess: &Session,
        tp: usize,
        max_step_tokens: usize,
        hidden_size: usize,
        max_batch: usize,
        dense: DenseCost,
    ) -> Result<Option<Self>> {
        if !matches!(tp, 2 | 4)
            || max_step_tokens < min_rows_in_parts(MIN_ROWS)
            || !hidden_size.is_multiple_of(8)
        {
            return Ok(None);
        }
        let (stage, meta) = Self::bytes(tp, max_step_tokens, hidden_size, max_batch, &dense);
        Ok(Some(Self {
            d_stage: sess.alloc_buffer(stage)?,
            d_meta: sess.alloc_buffer(meta)?,
            max_batch,
            dense,
            ready: false,
            parts: None,
        }))
    }

    /// Meets the other ranks to create the copy streams. Without NVLink between all of them every
    /// pass stays whole.
    pub(super) fn warm_up(&mut self, comm: Option<&Comm>) -> Result<()> {
        self.ready = match comm {
            Some(c) => ops_comm::rows_prepare(c)?,
            None => false,
        };
        Ok(())
    }

    /// The next pass is not the one of `stage_step`.
    pub(super) fn clear(&mut self) {
        self.parts = None;
    }

    /// Cuts a prompt step in two if it is long enough, and uploads what the parts need.
    pub(super) fn stage_step(&mut self, step: &StepInput, stream: OnecatStream) -> Result<()> {
        self.parts = None;
        if !self.ready || step.is_pure_decode || step.num_seqs.max(0) as usize > self.max_batch {
            return Ok(());
        }
        let Some(cut) = cut_in_two(
            &step.seq_lens,
            &step.query_start_loc,
            min_rows_in_parts(MIN_ROWS),
            &self.dense,
        ) else {
            return Ok(());
        };
        let row = self.max_batch + 1;
        let mut meta = vec![0i32; 4 * row];
        for (at, part) in meta.chunks_exact_mut(2 * row).zip(&cut) {
            at[..part.seq_lens.len()].copy_from_slice(&part.seq_lens);
            at[row..row + part.query_start_loc.len()].copy_from_slice(&part.query_start_loc);
        }
        self.d_meta.copy_from_host_slice(&meta, stream)?;
        self.parts = Some(cut.map(|c| c.part));
        Ok(())
    }

    pub(super) fn staged(&self) -> bool {
        self.parts.is_some()
    }

    /// The step pointers of part `p` of a step with these `ptrs`.
    fn ptrs_of(&self, p: usize, part: &Part, ptrs: &StepPtrs, blocks_per_seq: i32) -> StepPtrs {
        let row = self.max_batch + 1;
        let rows = |ptr: DevicePtr| {
            if ptr.is_null() {
                ptr
            } else {
                ptr.elem_add::<i32>(part.first_row)
            }
        };
        let seqs = |ptr: DevicePtr| {
            if ptr.is_null() {
                ptr
            } else {
                ptr.elem_add::<i32>(part.first_seq * blocks_per_seq.max(0) as usize)
            }
        };
        StepPtrs {
            token_ids: rows(ptrs.token_ids),
            positions: rows(ptrs.positions),
            slot_mapping: rows(ptrs.slot_mapping),
            block_table: seqs(ptrs.block_table),
            seq_lens: DevicePtr::from_buf(&self.d_meta).elem_add::<i32>(2 * p * row),
            query_start_loc: DevicePtr::from_buf(&self.d_meta).elem_add::<i32>((2 * p + 1) * row),
            swa_slot_mapping: rows(ptrs.swa_slot_mapping),
            swa_block_table: seqs(ptrs.swa_block_table),
        }
    }
}

/// The norms around an exchange: of the partial sums, and of the next step's input.
#[derive(Clone, Copy)]
struct Norms {
    post: DevicePtr,
    next: DevicePtr,
    next_gemma: bool,
}

/// One pass in two parts, from the first layer's normed input to the last layer's normed output.
pub(super) struct TwoParts<'a> {
    pub(super) sess: &'a Session,
    pub(super) comm: &'a Comm,
    pub(super) sh: &'a MuseGlimmerShared,
    pub(super) sc: &'a MuseGlimmerScratch,
    pub(super) swa_kv: Option<&'a PagedKvArena>,
    pub(super) df_shared: Option<&'a DFlash2Shared>,
    pub(super) df_aux_taps: Option<&'a [DeviceBuffer]>,
    pub(super) staged: &'a PassParts,
    pub(super) ptrs: &'a StepPtrs,
    pub(super) max_blocks_per_seq: i32,
    pub(super) stream: OnecatStream,
}

impl TwoParts<'_> {
    /// Runs all layers on the embedded rows in `d_hidden` and `d_residual`. `false`: given up between
    /// two layers.
    pub(super) fn run(&self, pacer: &mut LayerCancelPacer<'_>) -> Result<bool> {
        let Some(parts) = &self.staged.parts else {
            anyhow::bail!("MuseGlimmer: no pass in two parts is staged");
        };
        let pass = Pass {
            call: self,
            parts: *parts,
            ptrs: [0, 1].map(|p| {
                self.staged
                    .ptrs_of(p, &parts[p], self.ptrs, self.max_blocks_per_seq)
            }),
        };
        let layers = self.sh.layers.len();
        // A layer is two blocks: attention and MLP.
        let done = run_in_two_parts(&pass, 2 * layers, |block| {
            if block % 2 != 0 {
                return Ok(false);
            }
            pacer.after_layer(block / 2 - 1, self.stream)?;
            Ok(block / 2 < layers && pacer.before_layer(block / 2)?)
        })?;
        self.drafter_rows_wait()?;
        Ok(done)
    }

    fn row_bytes(&self) -> usize {
        self.sh.hidden_size as usize * 2
    }

    fn rows_at(&self, part: &Part) -> usize {
        part.first_row * self.row_bytes()
    }

    fn stage_at(&self, p: usize) -> usize {
        p * (self.staged.d_stage.len() / 2 / 16 * 16)
    }

    fn norms_behind_attention(&self, layer: usize) -> Norms {
        let l = &self.sh.layers[layer];
        Norms {
            post: l.post_attention_layernorm,
            next: l.pre_feedforward_layernorm,
            next_gemma: true,
        }
    }

    fn norms_behind_mlp(&self, layer: usize) -> Norms {
        let next = self.sh.layers.get(layer + 1);
        Norms {
            post: self.sh.layers[layer].post_feedforward_layernorm,
            next: next.map_or(self.sh.final_norm, |l| l.input_layernorm),
            next_gemma: next.is_some(),
        }
    }

    /// The drafter reads the residual behind some layers: the own rows of it go to all ranks'
    /// `df_aux_taps` on the side. A slot's last rows left several layers ago.
    fn keep_for_drafter(&self, layer: usize, p: usize, parts: &[Part; 2]) -> Result<()> {
        let (Some(df), Some(taps)) = (self.df_shared, self.df_aux_taps) else {
            return Ok(());
        };
        let Some(tap) = df.tap_of_layer(layer).and_then(|t| taps.get(t)) else {
            return Ok(());
        };
        let (part, ranks) = (&parts[p], self.sh.tp_size);
        let rows = part.num_tokens as usize;
        let share = rows.div_ceil(ranks);
        let first = (self.sh.rank * share).min(rows);
        let at = self.rows_at(part) + first * self.row_bytes();
        let bytes = share.min(rows - first) * self.row_bytes();
        ensure!(
            at + bytes <= tap.len(),
            "MuseGlimmer: the drafter's buffer is shorter than the pass"
        );
        ops_comm::rows_wait(self.comm, TAP_SLOT + p, self.stream)?;
        if bytes > 0 {
            ops_mem::memcpy_d2d_async(
                DeviceMutPtr::from_buf_offset(tap, at),
                DevicePtr::from_buf_offset(&self.sc.d_residual, at),
                bytes,
                self.stream,
            )?;
        }
        ops_comm::rows_to_all(
            self.comm,
            &RowExchange {
                slot: TAP_SLOT + p,
                buf: tap,
                offset: self.rows_at(part),
                num_rows: part.num_tokens,
                row_bytes: self.row_bytes(),
            },
            self.stream,
        )
    }

    fn drafter_rows_wait(&self) -> Result<()> {
        if self.df_shared.is_some() && self.df_aux_taps.is_some() {
            ops_comm::rows_wait(self.comm, TAP_SLOT, self.stream)?;
            ops_comm::rows_wait(self.comm, TAP_SLOT + 1, self.stream)?;
        }
        Ok(())
    }
}

/// The two matrices of a block, unpacked at the end of the workspace.
struct Kept {
    /// What is left of the workspace in front of them.
    before: usize,
    first: DeviceMutPtr,
    last: DeviceMutPtr,
}

impl Kept {
    fn both(first: &LinearWeight, last: &LinearWeight, workspace: &DeviceBuffer) -> Option<Self> {
        let (a, b) = (first.unpacked_bytes()?, last.unpacked_bytes()?);
        let last_at = workspace.len().checked_sub(b)? / 256 * 256;
        let first_at = last_at.checked_sub(a)? / 256 * 256;
        Some(Self {
            before: first_at,
            first: DeviceMutPtr::from_buf_offset(workspace, first_at),
            last: DeviceMutPtr::from_buf_offset(workspace, last_at),
        })
    }
}

/// A pass with its two parts.
struct Pass<'a> {
    call: &'a TwoParts<'a>,
    parts: [Part; 2],
    ptrs: [StepPtrs; 2],
}

impl Pass<'_> {
    /// Up to 512 rows have kernels of their own that multiply with the packed weights.
    fn long_parts(&self) -> bool {
        self.parts.iter().all(|part| part.num_tokens > 512)
    }
}

impl InTwoParts for Pass<'_> {
    fn compute(&self, p: usize, block: usize, middle: &dyn Fn() -> Result<()>) -> Result<()> {
        let (call, part) = (self.call, &self.parts[p]);
        let (sh, sc, stream) = (call.sh, call.sc, call.stream);
        let (layer, l) = (block / 2, &sh.layers[block / 2]);
        let (q_dim, kv_dim) = (
            sh.local_q_heads * sh.head_dim,
            sh.local_kv_heads * sh.head_dim,
        );
        let rows = part.num_tokens;
        let input = DevicePtr::from_buf_offset(&sc.d_hidden, call.rows_at(part));
        let sums = DeviceMutPtr::from_buf_offset(&sc.d_hidden, call.rows_at(part));
        let attention = block.is_multiple_of(2);
        let (first, last) = if attention {
            (&l.qkvg_proj, &l.o_proj)
        } else {
            (&l.mlp_gate_up_proj, &l.mlp_down_proj)
        };
        // Both parts multiply with the same two matrices one after the other: the first part
        // unpacks them, the second one finds them at the end of the workspace.
        let kept = Kept::both(first, last, &sc.d_workspace).filter(|_| self.long_parts());
        let ws_bytes = kept.as_ref().map_or(sc.d_workspace.len(), |k| k.before);
        let ws_ptr = DeviceMutPtr::from_buf(&sc.d_workspace);
        if let Some(kept) = &kept {
            let into = DeviceMutPtr::from_buf(&sc.d_gate_up);
            first.forward_keep(call.sess, input, into, rows, kept.first, p > 0, stream)?;
            if attention {
                split_qkvg(sc, rows, q_dim, kv_dim, stream)?;
            } else {
                ops_norm::silu_and_mul_fp16(
                    into.as_const(),
                    DeviceMutPtr::from_buf(&sc.d_mlp_mid),
                    rows,
                    sh.inter_local,
                    0.0,
                    stream,
                )?;
            }
        } else if attention {
            project_qkvg(
                call.sess, l, sc, input, false, rows, q_dim, kv_dim, ws_ptr, ws_bytes, stream,
            )?;
        } else {
            project_swiglu_mlp(
                call.sess,
                l,
                sc,
                input,
                false,
                sh.inter_local,
                rows,
                ws_ptr,
                ws_bytes,
                stream,
            )?;
        }
        middle()?;
        let from = if attention {
            write_kv_and_attend(
                call.sess,
                sh,
                sc,
                call.swa_kv,
                layer,
                &self.ptrs[p],
                part.num_seqs,
                rows,
                part.max_q_len,
                part.max_kv_len,
                call.max_blocks_per_seq,
                ws_bytes,
                stream,
            )?;
            DevicePtr::from_buf(&sc.d_attn_out)
        } else {
            DevicePtr::from_buf(&sc.d_mlp_mid)
        };
        if let Some(kept) = &kept {
            return last.forward_keep(call.sess, from, sums, rows, kept.last, p > 0, stream);
        }
        forward_row_parallel_dp(
            call.sess,
            None,
            last,
            from,
            DevicePtr::null(),
            sums,
            rows,
            sh.hidden_size,
            ws_ptr,
            ws_bytes,
            stream,
        )?;
        Ok(())
    }

    fn send_sums(&self, p: usize) -> Result<()> {
        let (call, part) = (self.call, &self.parts[p]);
        ops_comm::rows_to_owners(
            call.comm,
            &RowExchange {
                slot: p,
                buf: &call.sc.d_hidden,
                offset: call.rows_at(part),
                num_rows: part.num_tokens,
                row_bytes: call.row_bytes(),
            },
            &call.staged.d_stage,
            call.stage_at(p),
            call.stream,
        )
    }

    fn finish(&self, p: usize, block: usize) -> Result<()> {
        let (call, part) = (self.call, &self.parts[p]);
        let (sh, sc) = (call.sh, call.sc);
        let at = call.rows_at(part);
        let norms = if block.is_multiple_of(2) {
            call.norms_behind_attention(block / 2)
        } else {
            call.norms_behind_mlp(block / 2)
        };
        ops_comm::rows_wait(call.comm, p, call.stream)?;
        ops_comm::sandwich_norm_own_rows_fp16(
            call.comm,
            &OnecatCommSandwichNormDesc {
                hidden_inout: DeviceMutPtr::from_buf_offset(&sc.d_hidden, at).as_mut_ptr(),
                residual_inout: DeviceMutPtr::from_buf_offset(&sc.d_residual, at).as_mut_ptr(),
                post_norm_weight: norms.post.as_ptr(),
                next_norm_weight: norms.next.as_ptr(),
                num_tokens: part.num_tokens,
                hidden_size: sh.hidden_size,
                post_eps: sh.meta.post_norm_eps,
                next_eps: sh.meta.rms_norm_eps,
                post_gemma_style: true,
                next_gemma_style: norms.next_gemma,
                ..Default::default()
            },
            DevicePtr::from_buf_offset(&call.staged.d_stage, call.stage_at(p)),
            call.stream,
        )?;
        ops_comm::rows_to_all(
            call.comm,
            &RowExchange {
                slot: p,
                buf: &sc.d_hidden,
                offset: at,
                num_rows: part.num_tokens,
                row_bytes: call.row_bytes(),
            },
            call.stream,
        )?;
        if block % 2 == 1 {
            call.keep_for_drafter(block / 2, p, &self.parts)?;
        }
        Ok(())
    }

    fn arrive(&self, p: usize) -> Result<()> {
        ops_comm::rows_wait(self.call.comm, p, self.call.stream)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn part(first_row: usize, num_tokens: i32, first_seq: usize, num_seqs: i32) -> Part {
        Part {
            first_row,
            num_tokens,
            first_seq,
            num_seqs,
            ..Default::default()
        }
    }

    /// Matrices that prefer no cut to another.
    fn any() -> DenseCost {
        DenseCost::default()
    }

    #[test]
    fn one_prompt_goes_on_in_the_second_part_where_the_first_ends() {
        // 2,048 rows behind 10,000 cached tokens.
        let [a, b] = cut_in_two(&[12_048], &[0, 2048], 1024, &any()).expect("long enough");
        assert_eq!(a.query_start_loc, [0, 1024]);
        assert_eq!(a.seq_lens, [11_024]);
        assert_eq!(b.query_start_loc, [0, 1024]);
        assert_eq!(b.seq_lens, [12_048]);
        assert_eq!(
            a.part,
            Part {
                max_q_len: 1024,
                max_kv_len: 11_024,
                ..part(0, 1024, 0, 1)
            }
        );
        assert_eq!(
            b.part,
            Part {
                max_q_len: 1024,
                max_kv_len: 12_048,
                ..part(1024, 1024, 0, 1)
            }
        );
    }

    #[test]
    fn a_cut_between_two_prompts_gives_each_part_whole_ones() {
        let [a, b] =
            cut_in_two(&[700, 2036, 900], &[0, 512, 1024, 2048], 1024, &any()).expect("long");
        assert_eq!(a.query_start_loc, [0, 512, 1024]);
        assert_eq!(a.seq_lens, [700, 2036]);
        assert_eq!(b.query_start_loc, [0, 1024]);
        assert_eq!(b.seq_lens, [900]);
        assert_eq!(b.part.first_seq, 2);
        assert_eq!(a.part.max_kv_len, 2036);
    }

    #[test]
    fn a_cut_inside_the_middle_prompt_gives_it_to_both_parts() {
        let [a, b] =
            cut_in_two(&[100, 5000, 100], &[0, 100, 1948, 2048], 1024, &any()).expect("long");
        assert_eq!(a.query_start_loc, [0, 100, 1024]);
        assert_eq!(a.seq_lens, [100, 5000 - 924]);
        assert_eq!(b.query_start_loc, [0, 924, 1024]);
        assert_eq!(b.seq_lens, [5000, 100]);
        assert_eq!(b.part.first_seq, 1);
        assert_eq!(b.part.max_q_len, 924);
    }

    #[test]
    fn every_row_is_in_one_part_and_every_kv_length_fits() {
        for (lens, starts) in [
            (vec![4096], vec![0, 4096]),
            (vec![4095], vec![0, 4095]),
            (vec![9000, 1100], vec![0, 1024, 1100]),
            (vec![64; 32], (0..=32).map(|i| i * 64).collect::<Vec<i32>>()),
            (vec![1100, 5, 7], vec![0, 1100, 1105, 1112]),
        ] {
            let rows = *starts.last().expect("a start");
            let parts = cut_in_two(&lens, &starts, 1024, &any()).expect("long enough");
            assert_eq!(
                parts[0].part.num_tokens + parts[1].part.num_tokens,
                rows,
                "{lens:?}"
            );
            assert_eq!(parts[1].part.first_row as i32, parts[0].part.num_tokens);
            for (p, cut) in parts.iter().enumerate() {
                assert!(cut.part.num_tokens > 0);
                assert_eq!(cut.query_start_loc.len(), cut.seq_lens.len() + 1);
                for (s, w) in cut.query_start_loc.windows(2).enumerate() {
                    // The last row of the sequence in this part sees the keys up to itself.
                    let seq = cut.part.first_seq + s;
                    let behind = lens[seq] - (starts[seq + 1] - starts[seq]);
                    let end = cut.part.first_row as i32 + w[1] - starts[seq];
                    assert_eq!(cut.seq_lens[s], behind + end, "part {p}, sequence {seq}");
                }
            }
        }
    }

    #[test]
    fn a_short_pass_stays_whole() {
        assert_eq!(cut_in_two(&[1023], &[0, 1023], 1024, &any()), None);
        assert_eq!(cut_in_two(&[], &[0], 1024, &any()), None);
        assert_eq!(cut_in_two(&[4096], &[0, 4096], usize::MAX, &any()), None);
        // A pass of one tile cannot be cut.
        assert_eq!(cut_in_two(&[128], &[0, 128], 1, &any()), None);
    }

    #[test]
    fn the_staging_rows_of_both_parts_fit() {
        for tp in [2usize, 4] {
            for rows in [1024usize, 1087, 1921, 4096] {
                let (stage, _) = PassParts::bytes(tp, rows, 6656, 8, &any());
                let half = stage / 2 / 16 * 16;
                let parts =
                    cut_in_two(&[rows as i32], &[0, rows as i32], 1024, &any()).expect("long");
                for p in &parts {
                    let share = (p.part.num_tokens as usize).div_ceil(tp);
                    assert!(
                        (tp - 1) * share * 6656 * 2 <= half,
                        "{tp} ranks, {rows} rows"
                    );
                }
            }
        }
    }
}
