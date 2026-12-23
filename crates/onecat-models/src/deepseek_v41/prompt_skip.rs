// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
//! Ends a prompt pass at layer 20 for the tokens whose output nothing reads.
//!
//! Layers 20 to 39 read older tokens only through the compressed KV that layer 20 stores and through
//! a window of 128 tokens in each layer. So once layer 20 has stored a pass, the tokens in front of
//! `StepInput::full_depth_from` are done: the rows of the others move to the front of the buffers and
//! the pass goes on with them alone.
//!
//! The first rows that go on read window entries that were never written for this prompt. That is why
//! `ModelFamily::full_depth_prompt_tail` is 127 tokens longer for every layer after 20: what those
//! rows compute reaches nothing that is read later.

use anyhow::Result;
use onecat_ops::mem as ops_mem;
use onecat_ops::{Comm, DeviceBuffer, DeviceMutPtr, DevicePtr, OnecatStream, Session};

use crate::{GraphCaptureDims, StepInput};

use super::DeepseekV41Rank;
use super::types::DSV41_CAND_SOURCE_LAYER;

/// Sequences that would lose fewer rows than this keep all of them. It also bounds the number of
/// copies that move the others: none is shorter, except the last one of each sequence.
const MIN_CUT_ROWS: usize = 128;

/// The rows of a prompt pass that go on past layer 20, and where they are in its buffers.
pub(super) struct KeptRows {
    pub(super) num_tokens: i32,
    pub(super) max_q_len: i32,
    /// `StepInput::logit_token_indices` for the kept rows. A sequence without any gets another's row:
    /// it is still at an earlier part of its prompt, so its logits are not read. Empty without rows.
    pub(super) logit_rows: Vec<i32>,
    pub(super) image_runs: Vec<(i32, i32, bool)>,
    /// Positions, sequence of each row and `query_start_loc`, one after the other for one upload.
    table: Vec<i32>,
    /// `(from, to, rows)` of each sequence.
    spans: Vec<(usize, usize, usize)>,
}

impl KeptRows {
    /// `None` when every row goes on.
    pub(super) fn plan(input: &StepInput, image_runs: &[(i32, i32, bool)]) -> Option<Self> {
        let mut spans = Vec::with_capacity(input.full_depth_from.len());
        let mut rows = 0;
        for (seq, ends) in input.query_start_loc.windows(2).enumerate() {
            let &full_depth_from = input.full_depth_from.get(seq)?;
            let (first, end) = (ends[0] as usize, ends[1] as usize);
            let cut = input.positions[first..end].partition_point(|&p| p < full_depth_from);
            let from = if cut < MIN_CUT_ROWS {
                first
            } else {
                first + cut
            };
            spans.push((from, rows, end - from));
            rows += end - from;
        }
        if rows == input.positions.len() {
            return None;
        }

        let mut table = Vec::with_capacity(2 * rows + spans.len() + 1);
        for &(from, _, n) in &spans {
            table.extend_from_slice(&input.positions[from..from + n]);
        }
        for (seq, &(_, _, n)) in spans.iter().enumerate() {
            table.extend(std::iter::repeat_n(seq as i32, n));
        }
        table.extend(spans.iter().map(|&(_, to, _)| to as i32));
        table.push(rows as i32);

        let moved = |row: i32| {
            let row = row as usize;
            spans
                .iter()
                .find(|&&(from, _, n)| (from..from + n).contains(&row))
                .map_or(0, |&(from, to, _)| (row - from + to) as i32)
        };
        let logit_rows = if rows == 0 {
            Vec::new()
        } else {
            let wanted = input.logit_token_indices.iter();
            wanted.map(|&row| moved(row)).collect()
        };
        let mut kept_runs = Vec::new();
        for &(from, to, n) in &spans {
            for &(run, len, is_image) in image_runs {
                let start = (run as usize).max(from);
                let end = ((run + len) as usize).min(from + n);
                if start < end {
                    kept_runs.push(((start - from + to) as i32, (end - start) as i32, is_image));
                }
            }
        }
        Some(Self {
            num_tokens: rows as i32,
            max_q_len: spans.iter().map(|s| s.2 as i32).max().unwrap_or(0),
            logit_rows,
            image_runs: kept_runs,
            table,
            spans,
        })
    }

    pub(super) fn positions(&self) -> &[i32] {
        &self.table[..self.num_tokens as usize]
    }

    fn token_to_seq(&self) -> &[i32] {
        let rows = self.num_tokens as usize;
        &self.table[rows..2 * rows]
    }

    pub(super) fn query_start_loc(&self) -> &[i32] {
        &self.table[2 * self.num_tokens as usize..]
    }

    /// Copies `(from, to, rows)` that bring the kept rows to the front, in this order. None of them
    /// overlaps itself, because no copy is longer than the distance it moves its rows by.
    pub(super) fn moves(&self) -> impl Iterator<Item = (usize, usize, usize)> + '_ {
        self.spans
            .iter()
            .filter(|&&(from, to, _)| from > to)
            .flat_map(|&(from, to, rows)| {
                let step = from - to;
                (0..rows)
                    .step_by(step)
                    .map(move |at| (from + at, to + at, step.min(rows - at)))
            })
    }
}

/// The prompt pass that is prepared or running.
pub(super) struct PromptSkip {
    /// `None` when every row goes through every layer, and on stages that end before layer 20.
    pub(super) kept: Option<KeptRows>,
    /// `KeptRows::table` on the GPU, uploaded with the rest of the step.
    d_table: DeviceBuffer,
}

impl PromptSkip {
    pub(super) fn new(sess: &Session, max_step_tokens: usize, max_batch: usize) -> Result<Self> {
        Ok(Self {
            kept: None,
            d_table: sess.alloc_buffer((2 * max_step_tokens + max_batch + 1) * 4)?,
        })
    }
}

impl DeepseekV41Rank {
    /// Plans which rows of the step go on past layer 20. Needs its `step_image_runs`.
    pub(super) fn prepare_prompt_skip(
        &mut self,
        input: &StepInput,
        stream: OnecatStream,
    ) -> Result<()> {
        self.prompt_skip.kept = if self.end_layer > DSV41_CAND_SOURCE_LAYER {
            KeptRows::plan(input, &self.step_image_runs)
        } else {
            None
        };
        if let Some(kept) = &self.prompt_skip.kept {
            self.prompt_skip
                .d_table
                .copy_from_host_slice(&kept.table, stream)?;
        }
        Ok(())
    }

    /// Whether an earlier stage already dropped the rows that end at layer 20.
    pub(super) fn starts_after_prompt_skip(&self) -> bool {
        self.start_layer > DSV41_CAND_SOURCE_LAYER
    }

    /// Stores layer 20's compressed KV for the whole pass and leaves only the kept rows for its
    /// attention. Runs after the layer's input was mixed and normed into `d_block_in`.
    pub(super) fn end_prompt_rows(
        &mut self,
        sess: &Session,
        comm: Option<&Comm>,
        li: usize,
        kept: &KeptRows,
        dims: GraphCaptureDims,
        stream: OnecatStream,
    ) -> Result<()> {
        let layer = &self.layers[li];
        if let Some(comp) = &layer.compressor {
            self.run_mla_compressor(
                sess,
                comm,
                layer,
                comp,
                dims.num_seqs,
                dims.num_tokens,
                dims.max_blocks_per_seq,
                stream,
            )?;
        }
        let row_bytes = (self.hidden_size as usize) * 2;
        let rows_of = [
            (&self.d_block_in, row_bytes),
            (
                &self.d_hidden_fp32,
                (self.hc_count as usize) * row_bytes * 2,
            ),
            (&self.d_pre_b, 4 * 4),
            (&self.d_post_fp32, 4 * 4),
            (&self.d_comb_fp32, 16 * 4),
        ];
        for (from, to, rows) in kept.moves() {
            for (buf, bytes) in rows_of {
                ops_mem::memcpy_d2d_async(
                    DeviceMutPtr::from_buf_offset(buf, to * bytes),
                    DevicePtr::from_buf_offset(buf, from * bytes),
                    rows * bytes,
                    stream,
                )?;
            }
        }
        self.switch_step_to(kept, stream)
    }

    /// Makes the step's arrays describe the kept rows only.
    pub(super) fn switch_step_to(&mut self, kept: &KeptRows, stream: OnecatStream) -> Result<()> {
        let mut first = 0;
        for (array, part) in [
            (&self.step_io.d_positions, kept.positions()),
            (&self.step_io.d_token_to_seq, kept.token_to_seq()),
            (&self.step_io.d_query_start_loc, kept.query_start_loc()),
        ] {
            ops_mem::memcpy_d2d_async(
                DeviceMutPtr::from_buf(array),
                DevicePtr::from_buf_offset(&self.prompt_skip.d_table, first * 4),
                part.len() * 4,
                stream,
            )?;
            first += part.len();
        }
        self.step_image_runs.clone_from(&kept.image_runs);
        Ok(())
    }
}

#[cfg(test)]
#[path = "prompt_skip_tests.rs"]
mod tests;
