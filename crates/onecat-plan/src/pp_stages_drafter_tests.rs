// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// The stages of a pipeline whose drafter is packed beside the last one.

use super::*;

#[test]
fn a_pack_leaves_the_external_drafter_to_the_last_stage() {
    let arena = 20 * GIB;
    let weights = |stage: usize, tensors: &[(&str, &str, &str)]| {
        let pack = PackDir::new((4, 3, stage), arena, tensors);
        // The drafter sits beside the pack, as `has_dspark_sidecar` finds it.
        write_fake_onecw(&pack.0.join("dspark"), (4, 1, 0), GIB, &[]);
        flash_stage_plan(stage, 5, Some(&pack))
            .vram
            .estimated_weights_bytes
    };
    assert_eq!(weights(0, &[]), arena);
    assert_eq!(weights(1, &[]), arena);
    assert_eq!(weights(2, &[]), arena + 2 * GIB);
    // A drafter packed into the stage's own arena is not charged twice.
    assert_eq!(
        weights(2, &[("dspark.config_meta", "int32", "row_major")]),
        arena
    );
}

/// The drafter of DeepSeek-V4.1 taps no earlier stage, so a stage that plans without it agrees with
/// a last stage that speculates.
#[test]
fn a_drafter_without_taps_is_no_value_the_stages_share() {
    let planned = |stage: usize, with_sidecar: bool| {
        let pack = PackDir::new((4, 3, stage), 20 * GIB, &[]);
        if with_sidecar {
            write_fake_onecw(&pack.0.join("dspark"), (4, 1, 0), GIB, &[]);
        }
        flash_stage_plan(stage, 5, Some(&pack))
    };
    let (first, last) = (planned(0, false), planned(2, true));
    assert_eq!((first.mtp_steps, last.mtp_steps), (0, 5));
    let values = crate::AgreedPlanValues::of;
    assert!(values(&last).fixed_differences(&values(&first)).is_empty());
}
