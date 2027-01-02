// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
//! Prompts that come together and begin alike: one of them reads what they share.
//!
//! The helpers that an agent starts at once send the same system prompt, each with a task of its
//! own. A prompt goes on only from what was read before it came, so each of them read those
//! thousands of tokens itself, side by side in the same passes. A waiting prompt now lets one that
//! is being read go ahead up to the last block they share, and goes on from the state saved there.
//!
//! That costs the waiting one nothing as long as the shared part is long: it starts later, but the
//! pass has room for the reader alone meanwhile, and it has only its own part left. Below
//! [`MIN_SHARED_START_TOKENS`] a pass more would take as long as the tokens it saves.

use super::vision_prefix::common_multimodal_prefix_len;
use super::{ActiveSequence, ContinuousScheduler};

/// Fewer tokens than this are read again rather than waited for. The part of a pass that takes the
/// same time for any number of tokens is worth some 500 of them on a V100.
pub(super) const MIN_SHARED_START_TOKENS: usize = 1024;

/// A waiting prompt and what it waits for: `reader` to have read its first `tokens` tokens.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct Hold {
    waiting: u64,
    reader: u64,
    tokens: usize,
}

#[derive(Debug, Default)]
pub(super) struct SharedStarts {
    holds: Vec<Hold>,
    /// The waiting prompts that were compared with all running ones. Only an admission changes that.
    compared: Vec<u64>,
}

impl Hold {
    /// Whether its reader is still on the way. One that was cancelled or pushed out is not.
    fn lasts(&self, running: &[ActiveSequence]) -> bool {
        running
            .iter()
            .any(|s| s.req.id == self.reader && s.prompt_processed < self.tokens)
    }
}

impl SharedStarts {
    /// A prompt more is being read: those that wait are compared with it too.
    pub(super) fn admitted(&mut self) {
        self.compared.clear();
    }
}

impl ActiveSequence {
    /// Saves this prompt's state at `at`, where another one leaves the same path, as a fork.
    pub(super) fn save_fork_at(&mut self, at: usize) {
        if let Ok(place) = self.periodic_checkpoints.binary_search(&at) {
            self.periodic_checkpoints.remove(place);
        }
        if let Err(place) = self.checkpoint_targets.binary_search(&at) {
            self.checkpoint_targets.insert(place, at);
        }
        self.split_checkpoints.add_fork(at);
    }
}

impl ContinuousScheduler {
    /// Whether the waiting prompt `id` lets another one read their common start.
    pub(super) fn waits_for_shared_start(&self, id: u64) -> bool {
        let mut holds = self.shared_starts.holds.iter();
        holds.any(|h| h.waiting == id && h.lasts(&self.running))
    }

    /// Lets the prompts go that have waited long enough, and holds those back that begin like one
    /// which is being read now.
    pub(super) fn hold_for_shared_starts(&mut self) {
        let mut starts = std::mem::take(&mut self.shared_starts);
        let waits = |id: u64| self.waiting.iter().any(|w| w.req.id == id);
        starts
            .holds
            .retain(|h| h.lasts(&self.running) && waits(h.waiting));
        starts.compared.retain(|&id| waits(id));
        for idx in 0..self.waiting.len() {
            let waiting = self.waiting[idx].req.id;
            if starts.holds.iter().any(|h| h.waiting == waiting)
                || starts.compared.contains(&waiting)
            {
                continue;
            }
            match self.reader_of_shared_start(idx) {
                Some((reader, tokens)) => {
                    let seq = &mut self.running[reader];
                    if self.hybrid_cache.is_some() {
                        seq.save_fork_at(tokens);
                    }
                    let reader = seq.req.id;
                    starts.holds.push(Hold {
                        waiting,
                        reader,
                        tokens,
                    });
                }
                None => starts.compared.push(waiting),
            }
        }
        self.shared_starts = starts;
    }

    /// The running prompt that `waiting[idx]` shares the most with and that still has to read enough
    /// of it, with the tokens up to the last block they share.
    fn reader_of_shared_start(&self, idx: usize) -> Option<(usize, usize)> {
        let w = &self.waiting[idx];
        let (prompt, bs) = (&w.req.prompt_tokens, self.kv_pool.block_size());
        // On pipeline stages a pass over the shared part may be under way already, and a prompt with
        // an answer is no longer the one that its client sent.
        if bs == 0
            || !self.allow_prefix_reuse
            || self.disable_local_prefill_prefix_reuse
            || self.policy.pp_stages() > 1
            || w.req.prefix_leader_id.is_some()
            || !w.preempted_generated_tokens.is_empty()
            || prompt.len() <= MIN_SHARED_START_TOKENS
        {
            return None;
        }
        let next = usize::from(self.mtp_prefix_next);
        let shared_with = |s: &ActiveSequence| {
            let other = &s.req.prompt_tokens;
            if !s.is_prefilling() || s.req.lora_hash() != w.req.lora_hash() {
                return 0;
            }
            let common = common_multimodal_prefix_len(
                other,
                &s.req.vision_images,
                prompt,
                &w.req.vision_images,
            );
            let most = common.saturating_sub(next).min(prompt.len() - 1);
            most.min(other.len() - 1) / bs * bs
        };
        let (reader, tokens) = self
            .running
            .iter()
            .enumerate()
            .map(|(i, s)| (i, shared_with(s)))
            .filter(|&(i, tokens)| self.running[i].prompt_processed < tokens)
            .max_by_key(|&(i, tokens)| (tokens, self.running[i].prompt_processed))?;
        if tokens < MIN_SHARED_START_TOKENS {
            return None;
        }
        let (on_gpu, on_host, _) = self.waiting_lpm_score(&w.req);
        let cached = (on_gpu + on_host) * bs;
        let worth_it = tokens >= cached + MIN_SHARED_START_TOKENS
            && self.running[reader].prompt_processed >= cached;
        let can_save = self
            .hybrid_cache
            .as_ref()
            .is_none_or(|hc| hc.can_alloc_checkpoint_slot());
        (worth_it && can_save).then_some((reader, tokens))
    }
}

#[cfg(test)]
#[path = "shared_start_tests.rs"]
mod tests;
