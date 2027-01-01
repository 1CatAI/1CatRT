// SPDX-License-Identifier: LicenseRef-MITNC-1.0
//! Runtime mode selection over already qualified speculative graph widths.
use super::ContinuousScheduler;

impl ContinuousScheduler {
    pub(crate) fn change_idle_spec_mode(&mut self, dynamic: bool) -> anyhow::Result<()> {
        anyhow::ensure!(
            !self.has_work() && !self.has_active_lane_jobs(),
            "engine busy"
        );
        anyhow::ensure!(
            self.supports_dynamic_k && self.mtp_steps > 1,
            "dynamic speculation unavailable"
        );
        anyhow::ensure!(
            self.adaptive_spec
                .allowed_ks_for_rows(self.mtp_max_batch.min(self.max_concurrency))
                .is_some(),
            "live speculation graph coverage does not reach the active batch limit"
        );
        self.adaptive_spec.change_live_mode(dynamic)
    }
}

#[cfg(test)]
mod tests {
    use super::super::AdaptiveSpecController;

    #[test]
    fn live_mode_can_switch_both_ways_over_qualified_widths() {
        let mut ctrl = AdaptiveSpecController::new(4, true)
            .with_captured_spec_ks(vec![(1, vec![4, 2, 1]), (16, vec![4, 2, 1])]);
        ctrl.change_live_mode(false).expect("qualified fixed mode");
        assert!(!ctrl.is_enabled());
        assert_eq!(ctrl.active_k_for_batch(&[1, 2]), 4);
        ctrl.change_live_mode(true).expect("qualified dynamic mode");
        assert!(ctrl.is_enabled());
    }

    #[test]
    fn rejects_uncaptured_or_bucket_capped_graph_sets_without_changing_mode() {
        for tiers in [
            vec![],
            vec![(1, vec![4]), (16, vec![4])],
            vec![(1, vec![4, 2, 1]), (16, vec![2, 1])],
        ] {
            let mut ctrl = AdaptiveSpecController::new(4, true).with_captured_spec_ks(tiers);
            assert!(ctrl.change_live_mode(false).is_err());
            assert!(ctrl.is_enabled());
        }
    }
}
