// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
//! Which prompt tokens have to run through every layer of the model.

use super::{ActiveSequence, ContinuousScheduler};

impl ContinuousScheduler {
    /// First position of the prompt pass `start..end` that has to run through every layer. The
    /// tokens before it are only needed for the KV cache the later ones read, because the prompt's
    /// next saved state, or its end, is more than `full_depth_tail` tokens away from them.
    ///
    /// The prefill lane has no such pass, so nothing is cut while a prompt may move there.
    pub(super) fn plan_full_depth_from(
        &mut self,
        seq_idx: usize,
        start: usize,
        end: usize,
    ) -> usize {
        if self.full_depth_tail == 0 || self.prefill_lane_enabled() {
            return start;
        }
        let seq = &mut self.running[seq_idx];
        let prompt_len = seq.req.prompt_tokens.len();
        let read_at = seq
            .checkpoint_targets
            .iter()
            .copied()
            .find(|&target| target > start)
            .map_or(prompt_len, |target| target.min(prompt_len));
        let from = read_at
            .saturating_sub(self.full_depth_tail)
            .clamp(start, end);
        if from > start {
            seq.full_depth_from = from;
        }
        from
    }
}

impl ActiveSequence {
    /// Whether every token that a state saved after `end` tokens depends on ran through every layer.
    /// Another request can ask for a state here after the tokens in front of it were cut.
    pub(super) fn has_full_depth_state(&self, end: usize, tail: usize) -> bool {
        self.full_depth_from == 0 || end >= self.full_depth_from + tail
    }
}

#[cfg(test)]
#[path = "prompt_tail_tests.rs"]
mod tests;
