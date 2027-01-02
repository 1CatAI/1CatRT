// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// 1Cat-vLLM 2.0.0 — Request-level priority tier & elastic background prefill yielding.

use super::ActiveSequence;

/// Tracks whether foreground (`priority <= 0`) decoders are active while only background
/// (`priority > 0`) requests are prefilling, applying tighter chunk caps and 2x decode-yield
/// rounds so interactive streams stay smooth while idle GPUs immediately return to full speed.
#[derive(Debug, Default, Clone, Copy)]
pub(super) struct PriorityYieldState {
    bg_yielding: bool,
}

impl PriorityYieldState {
    pub(super) fn observe_dispatch(&mut self, running: &[ActiveSequence]) {
        let has_fg_decoder = running
            .iter()
            .any(|s| !s.is_prefilling() && s.req.sampling.priority <= 0);
        let has_any_prefill = running.iter().any(|s| s.is_prefilling());
        let only_bg_prefill = has_any_prefill
            && running
                .iter()
                .filter(|s| s.is_prefilling())
                .all(|s| s.req.sampling.priority > 0);
        self.observe_flags(has_fg_decoder, only_bg_prefill);
    }

    #[inline]
    pub(super) fn observe_flags(&mut self, has_fg_decoder: bool, only_bg_prefill: bool) {
        self.bg_yielding = has_fg_decoder && only_bg_prefill;
    }

    #[cfg(test)]
    #[inline]
    pub(super) fn is_bg_yielding(&self) -> bool {
        self.bg_yielding
    }

    #[inline]
    pub(super) fn adjust_yield_rounds(&self, base_rounds: usize) -> usize {
        if self.bg_yielding {
            base_rounds.saturating_mul(2).min(16)
        } else {
            base_rounds
        }
    }

    #[inline]
    pub(super) fn cap_mixed_budget(&self, budget: usize, max_prefill_kv: usize) -> usize {
        if self.bg_yielding && max_prefill_kv >= 8_192 {
            budget.min(512)
        } else if self.bg_yielding {
            (budget / 2).max(256)
        } else {
            budget
        }
    }

    pub(super) fn resolve_budget(
        &self,
        configured: usize,
        mixed: bool,
        pp_stages: usize,
        interactive_pp: bool,
        running: &[ActiveSequence],
        base_budget: impl FnOnce(usize) -> usize,
    ) -> usize {
        const PP_MIXED_LONG_CTX_THRESHOLD: usize = 131_072;
        const PP_MIXED_LONG_CTX_CHUNK_CAP: usize = 2_048;
        if pp_stages > 1 && mixed {
            let max_prefill_kv = running
                .iter()
                .filter(|s| s.is_prefilling())
                .map(|s| s.kv_len.max(s.prompt_processed))
                .max()
                .unwrap_or(0);
            let cap = if max_prefill_kv >= PP_MIXED_LONG_CTX_THRESHOLD {
                configured.min(PP_MIXED_LONG_CTX_CHUNK_CAP)
            } else {
                configured
            };
            let budget = base_budget(cap);
            return if interactive_pp {
                self.cap_mixed_budget(budget, max_prefill_kv)
            } else {
                budget
            };
        }
        base_budget(configured)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bg_prefill_yields_to_fg_decoder_and_recovers_when_fg_idle() {
        let mut st = PriorityYieldState::default();
        st.observe_flags(true, true);
        assert!(st.is_bg_yielding());
        assert_eq!(st.cap_mixed_budget(2048, 16_384), 512);
        assert_eq!(st.cap_mixed_budget(2048, 2_048), 1024);
        assert_eq!(st.adjust_yield_rounds(6), 12);

        // Once foreground completes, background immediately regains full budget.
        st.observe_flags(false, true);
        assert!(!st.is_bg_yielding());
        assert_eq!(st.cap_mixed_budget(2048, 16_384), 2048);
        assert_eq!(st.adjust_yield_rounds(6), 6);
    }

    #[test]
    fn fg_prefill_is_never_throttled_by_bg_yield() {
        let mut st = PriorityYieldState::default();
        st.observe_flags(true, false);
        assert!(!st.is_bg_yielding());
        assert_eq!(st.cap_mixed_budget(2048, 16_384), 2048);
        assert_eq!(st.adjust_yield_rounds(6), 6);
    }
}
