// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// 1Cat-vLLM 2.0.0 — PP Grammar-Constrained Speculative Verification.
//
// Evaluates per-verify-position grammar bitmasks (`spec_verify_bitmasks`) for sequences whose
// `TokenMaskProvider` advertises `supports_spec_verify` and currently carries an active step-0
// bitmask. Latent/deferred mask providers (e.g. during `<think>`), single-step-only masks, and
// logprobs requests stay on their existing single-token path; never trust a speculative mask
// whose position-0 row diverges from the step's ground-truth current bitmask.

use super::coordinator::PpCoordinator;
use super::wire::PpStepWire;
use crate::scheduler::ScheduledSeqMeta;

impl PpCoordinator {
    pub(super) fn matching_verify_drafts(
        &self,
        step: &PpStepWire,
        i: usize,
        active_draft_k: usize,
    ) -> Option<&[i32]> {
        let slot = step.input.state_slots[i];
        let pos = step.input.positions[i];
        let tok = step.input.token_ids[i];
        let st = self.spec_slots.get(usize::try_from(slot).ok()?)?;
        if pos + (active_draft_k as i32) >= self.graph_max_kv_len {
            return None;
        }
        let known_blocks = self.known_blocks_for_seq(step, i);
        if !st.can_prelaunch_blocks(
            pos as usize,
            active_draft_k,
            self.block_size,
            self.staging_per_slot,
            known_blocks,
        ) {
            return None;
        }
        match &st.pending_drafts {
            Some((ep, et, d)) if *ep == pos && *et == tok && d.len() >= active_draft_k => {
                Some(&d[..active_draft_k])
            }
            _ => None,
        }
    }
}

type VerifyMaskRows = Vec<Option<Vec<u32>>>;

fn rows_valid(rows: &VerifyMaskRows, current: &[u32], verify_k: usize, words: usize) -> bool {
    rows.len() == verify_k
        && rows.first().and_then(Option::as_deref) == Some(current)
        && rows.iter().all(|row| {
            row.as_ref()
                .is_some_and(|bits| bits.len() == words && bits.iter().any(|&w| w != 0))
        })
}

#[derive(Default)]
pub(super) struct GrammarVerifyMasks {
    masks: Vec<Option<VerifyMaskRows>>,
}

impl GrammarVerifyMasks {
    /// Returns `true` when sequence `i` has an active grammar bitmask and a provider that
    /// supports multi-position speculative verification, so it is eligible for drafting reseed
    /// when it does not yet hold pending drafts.
    pub(super) fn supports_masked_spec(
        step: &PpStepWire,
        meta: Option<&ScheduledSeqMeta>,
        i: usize,
    ) -> bool {
        let Some(meta) = meta else { return false };
        let Some(provider) = meta.token_mask.as_ref() else {
            return false;
        };
        if !meta.produces_output || !provider.supports_spec_verify(&meta.generated_prefix) {
            return false;
        }
        step.token_mask_bitmasks.get(i).is_some_and(Option::is_some)
    }

    /// Evaluates and caches `[verify_k]` per-position bitmasks for masked sequence `i` against
    /// its candidate `drafts` (`len == verify_k - 1`). Returns `true` iff every verify position
    /// has a validated non-empty bitmask whose row 0 matches `step.token_mask_bitmasks[i]`.
    pub(super) fn resolve(
        &mut self,
        step: &PpStepWire,
        meta: Option<&ScheduledSeqMeta>,
        i: usize,
        drafts: &[i32],
        vocab_size: usize,
    ) -> bool {
        if vocab_size == 0 || drafts.is_empty() {
            return false;
        }
        let Some(meta) = meta else { return false };
        let Some(provider) = meta.token_mask.as_ref() else {
            return false;
        };
        let Some(Some(current)) = step.token_mask_bitmasks.get(i) else {
            return false;
        };
        if !meta.produces_output || !provider.supports_spec_verify(&meta.generated_prefix) {
            return false;
        }
        let Some(rows) = provider.spec_verify_bitmasks(&meta.generated_prefix, drafts, vocab_size)
        else {
            return false;
        };
        if !rows_valid(&rows, current, drafts.len() + 1, vocab_size.div_ceil(32)) {
            return false;
        }
        if self.masks.is_empty() {
            self.masks
                .resize_with(step.input.num_seqs as usize, || None);
        }
        self.masks[i] = Some(rows);
        true
    }

    /// Extracts `[indices.len() * verify_k]` row-major bitmasks following a micro-batch slice's
    /// sequence permutation, filling `None` for unconstrained sibling sequences. Returns an empty
    /// `Vec` when no sequence in `indices` carries cached verify masks.
    pub(super) fn take_rows(&mut self, indices: &[usize], verify_k: usize) -> VerifyMaskRows {
        if self.masks.is_empty() || !indices.iter().any(|&i| self.masks[i].is_some()) {
            return Vec::new();
        }
        let mut rows = Vec::with_capacity(verify_k * indices.len());
        for &i in indices {
            if let Some(part) = self.masks[i].take() {
                rows.extend(part);
            } else {
                rows.resize_with(rows.len() + verify_k, || None);
            }
        }
        rows
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reject_partial_empty_or_divergent_masks() {
        let rows = vec![Some(vec![1]), Some(vec![2])];
        assert!(rows_valid(&rows, &[1], 2, 1));
        assert!(!rows_valid(&rows, &[2], 2, 1));
        assert!(!rows_valid(&rows, &[1], 3, 1));
        assert!(!rows_valid(&rows, &[1], 2, 2));
        assert!(!rows_valid(&vec![Some(vec![1]), None], &[1], 2, 1));
        assert!(!rows_valid(&vec![Some(vec![1]), Some(vec![0])], &[1], 2, 1));
    }

    #[test]
    fn masks_follow_microbatch_permutation() {
        let mut g = GrammarVerifyMasks {
            masks: vec![None, None, Some(vec![Some(vec![1]), Some(vec![2])])],
        };
        assert!(g.take_rows(&[1], 2).is_empty());
        assert_eq!(
            g.take_rows(&[2, 0], 2),
            vec![Some(vec![1]), Some(vec![2]), None, None]
        );
    }
}
