// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// 1Cat-vLLM 2.0.0 — Context-aware prefill cost buckets & ITL P95 AIMD closed-loop controller.

/// Context-length-bucketed prefill token cost estimator (`<8K`, `8K..24K`, `24K..64K`, `>=64K`)
/// paired with an AIMD closed-loop ITL P95 budget controller for mixed `--interactive-pp` loads.
#[derive(Debug, Clone)]
pub(super) struct PrefillSloEstimator {
    ctx_bucket_cost: [Option<f64>; 4],
    last_prefill_max_kv: usize,
    itl_slo_scale: f64,
}

impl Default for PrefillSloEstimator {
    fn default() -> Self {
        Self {
            ctx_bucket_cost: [None; 4],
            last_prefill_max_kv: 0,
            itl_slo_scale: 1.0,
        }
    }
}

impl PrefillSloEstimator {
    #[inline]
    pub(super) fn bucket_index(kv_len: usize) -> usize {
        if kv_len < 8_192 {
            0
        } else if kv_len < 24_576 {
            1
        } else if kv_len < 65_536 {
            2
        } else {
            3
        }
    }

    #[inline]
    pub(super) fn note_dispatch_kv(&mut self, max_kv_len: usize) {
        self.last_prefill_max_kv = max_kv_len;
    }

    #[inline]
    pub(super) fn is_active(&self) -> bool {
        self.ctx_bucket_cost.iter().any(Option::is_some) || self.itl_slo_scale < 1.0
    }

    #[inline]
    pub(super) fn extra_yield_rounds(&self) -> usize {
        if self.itl_slo_scale < 0.55 {
            4
        } else if self.itl_slo_scale < 0.85 {
            2
        } else {
            0
        }
    }

    fn estimated_cost(&self, kv_len: usize, fallback_global: Option<f64>) -> Option<f64> {
        let idx = Self::bucket_index(kv_len);
        if let Some(c) = self.ctx_bucket_cost[idx] {
            return Some(c);
        }
        if let Some(base) = (0..idx).rev().find_map(|b| self.ctx_bucket_cost[b]) {
            let scale = 1.0 + (kv_len as f64 / 24_576.0);
            return Some(base * scale);
        }
        fallback_global
    }

    pub(super) fn observe(
        &mut self,
        cost_per_tok: f64,
        itl_p95_ms: f64,
        target_burst_ms: f64,
        interactive_pp: bool,
    ) {
        let idx = Self::bucket_index(self.last_prefill_max_kv);
        self.ctx_bucket_cost[idx] = Some(match self.ctx_bucket_cost[idx] {
            Some(prev) => prev * 0.65 + cost_per_tok * 0.35,
            None => cost_per_tok,
        });
        if interactive_pp && itl_p95_ms > 0.0 && target_burst_ms > 0.0 {
            if itl_p95_ms > target_burst_ms * 1.05 {
                self.itl_slo_scale = (self.itl_slo_scale * 0.75).max(0.30);
            } else if itl_p95_ms < target_burst_ms * 0.85 {
                self.itl_slo_scale = (self.itl_slo_scale + 0.05).min(1.0);
            }
        }
    }

    pub(super) fn mixed_chunk_budget(
        &self,
        configured: usize,
        max_prefill_kv: usize,
        target_burst_s: f64,
        fallback_global: Option<f64>,
    ) -> usize {
        let target_s = target_burst_s * self.itl_slo_scale;
        let predicted = self
            .estimated_cost(max_prefill_kv, fallback_global)
            .map_or(1024, |c| (target_s / c) as usize);
        let min_tiles = if max_prefill_kv >= 16_384 { 1 } else { 2 };
        let max_tiles = (configured / 256).clamp(1, 8);
        let tiled = (predicted / 256).clamp(min_tiles, max_tiles) * 256;
        configured.min(tiled)
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn resolve_running_budget(
        &self,
        configured: usize,
        mixed: bool,
        pp_stages: usize,
        interactive_pp_active: bool,
        target_burst_s: f64,
        fallback_global: Option<f64>,
        running: &[super::ActiveSequence],
        fallback: impl FnOnce(usize) -> usize,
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
            if interactive_pp_active && self.is_active() {
                return self.mixed_chunk_budget(
                    configured,
                    max_prefill_kv,
                    target_burst_s,
                    fallback_global,
                );
            }
            if max_prefill_kv >= PP_MIXED_LONG_CTX_THRESHOLD {
                return fallback(configured.min(PP_MIXED_LONG_CTX_CHUNK_CAP));
            }
        }
        fallback(configured)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn context_buckets_prevent_short_prefill_from_masking_long_ctx_stall() {
        let mut est = PrefillSloEstimator::default();
        est.note_dispatch_kv(2_048);
        est.observe(0.00007, 25.0, 180.0, true);
        est.note_dispatch_kv(40_000);
        est.observe(0.00030, 25.0, 180.0, true);

        assert_eq!(
            est.mixed_chunk_budget(2048, 2_048, 0.18, Some(0.00007)),
            2048
        );
        assert_eq!(
            est.mixed_chunk_budget(2048, 40_000, 0.18, Some(0.00007)),
            512
        );
    }

    #[test]
    fn cold_long_bucket_monotonically_scales_from_short_bucket() {
        let mut est = PrefillSloEstimator::default();
        est.note_dispatch_kv(1_024);
        est.observe(0.00008, 20.0, 180.0, true);

        let short_b = est.mixed_chunk_budget(2048, 1_024, 0.18, Some(0.00008));
        let long_b = est.mixed_chunk_budget(2048, 48_000, 0.18, Some(0.00008));
        assert!(long_b < short_b);
    }

    #[test]
    fn itl_p95_aimd_feedback_shrinks_and_recovers() {
        let mut est = PrefillSloEstimator::default();
        est.note_dispatch_kv(32_768);
        est.observe(0.00018, 20.0, 180.0, true);
        let initial = est.mixed_chunk_budget(2048, 32_768, 0.18, None);
        assert_eq!(initial, 768);

        est.observe(0.00018, 320.0, 180.0, true);
        assert!(est.itl_slo_scale < 0.80);
        assert!(est.mixed_chunk_budget(2048, 32_768, 0.18, None) < initial);
        assert_eq!(est.extra_yield_rounds(), 2);

        for _ in 0..8 {
            est.observe(0.00018, 40.0, 180.0, true);
        }
        assert!((est.itl_slo_scale - 1.0).abs() < 1e-9);
        assert_eq!(est.extra_yield_rounds(), 0);
    }
}
