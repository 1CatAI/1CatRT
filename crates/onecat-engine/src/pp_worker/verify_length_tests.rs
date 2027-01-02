// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// Which steps of a decode batch verify, and how long each sequence's verify is.

use super::*;
use crate::pp_worker::adaptive_verify::PrefetchedVerifyResult;
use crate::pp_worker::step_multi::plan_verify_micro_batches;
use crate::pp_worker::suffix_draft::DraftOrigin;

/// One sequence on two stages with a verify length of its own, adapted to what it accepts.
fn adapting_cluster(cost_ratio: f64) -> Cluster {
    let widths = per_sequence(cost_ratio);
    let profile = SpecProfile::new(DRAFT_BLOCK + 1, 64, vec![1], Vec::new(), widths).unwrap();
    let mut cluster = Cluster::with_profile(profile.clone(), 2, true, false);
    cluster.coord.spec = Some(SpecRuntime::new(profile, 2, false, true));
    cluster
}

/// The drafters of these clusters are wrong now and then, and a verified draft costs as much as
/// the rest of a round: the verifies get shorter and the tokens stay the same.
#[test]
fn a_sequence_that_rejects_drafts_verifies_shorter_and_decodes_the_same() {
    let mut cluster = adapting_cluster(1.0);
    let mut seq = Seq::new(0, 1);
    cluster.prefill(&mut seq);
    let mut lengths = Vec::new();
    for _ in 0..12 {
        let result = cluster.decode(&mut [(&mut seq, Ask::Plain)]);
        lengths.push(result.verify_len_per_seq[0]);
    }
    assert_eq!(lengths[0], DRAFT_BLOCK + 1);
    assert!(
        lengths.iter().any(|&len| len < DRAFT_BLOCK + 1),
        "{lengths:?}"
    );
    settle(&mut cluster, &mut [&mut seq]);
    assert_as_alone(&cluster, &seq, 1, usize::MAX);
}

/// A round that a drain parked counts for the verify length when a step takes it over, not when it
/// is rejected, and a reset slot forgets it.
#[test]
fn a_taken_over_round_counts_for_the_verify_length_of_its_slot() {
    let mut cluster = adapting_cluster(10.0);
    let parked = || PrefetchedVerifyResult {
        expected_pos: 11,
        expected_tok: 3,
        expected_seed: 17,
        accepted_tokens: vec![5],
        new_drafts: None,
        new_draft_origin: DraftOrigin::DsparkOnly,
        verify_len: DRAFT_BLOCK + 1,
    };
    let full = DRAFT_BLOCK + 1;

    cluster.coord.spec_slots[0].prefetched_result = Some(parked());
    assert!(cluster.coord.settle_parked_round(0, None).is_none());
    assert_eq!(cluster.coord.resolve_verify_k(&[0]), full);

    cluster.coord.spec_slots[0].prefetched_result = Some(parked());
    assert!(
        cluster
            .coord
            .settle_parked_round(0, Some((11, 3, None)))
            .is_some()
    );
    assert!(cluster.coord.resolve_verify_k(&[0]) < full);

    cluster.coord.reset_spec_slot(0);
    assert_eq!(cluster.coord.resolve_verify_k(&[0]), full);
}

/// The round limit applies to the sequences that verify, not to the decode batch: DSpark holds 16
/// per round, and two of 18 sequences ask for logprobs.
#[test]
fn a_batch_over_one_round_speculates_while_its_verifying_sequences_fit() {
    let profile = dspark_spec_profile().unwrap();
    let mut cluster = Cluster::with_profile(profile, 1, true, false);
    let mut seqs: Vec<Seq> = (0..18).map(|i| Seq::new(i, i + 1)).collect();
    for seq in &mut seqs {
        cluster.prefill(seq);
    }
    for _ in 0..3 {
        let mut batch: Vec<(&mut Seq, Ask)> = seqs
            .iter_mut()
            .map(|seq| {
                let ask = if seq.slot < 2 {
                    Ask::Logprobs
                } else {
                    Ask::Plain
                };
                (seq, ask)
            })
            .collect();
        assert!(cluster.decode(&mut batch).is_spec_round);
    }
}

/// The looped drafter returns no drafts for a round it cannot hold, so its steps keep their path.
#[test]
fn the_round_limit_leaves_the_looped_steps_alone() {
    let profile = dspark_spec_profile().unwrap();
    let mut cluster = Cluster::with_profile(profile, 1, true, false);
    assert!(!cluster.coord.rounds_fit(17));
    cluster.coord.uses_looped_pp = true;
    assert!(cluster.coord.rounds_fit(17));
}

/// Two sequences on one stage make a round of two, which this speculator does not hold: they decode
/// without a verify, and drafting again would only produce drafts that are thrown away.
#[test]
fn a_batch_over_one_round_drafts_nothing() {
    let mut cluster = Cluster::of_stages(1, true, false);
    let (mut a, mut b) = (Seq::new(0, 1), Seq::new(1, 2));
    cluster.prefill(&mut a);
    cluster.prefill(&mut b);
    for _ in 0..3 {
        cluster.decode(&mut [(&mut a, Ask::Plain), (&mut b, Ask::Plain)]);
    }
    let modes = cluster.stage().modes.clone();
    assert_eq!(modes[2..], [STEP_MODE_STANDARD; 3]);
}

/// Interactive PP batch-width calibration may narrow a batch-breakpoint speculator, never a
/// per-sequence throughput policy.
#[test]
fn interactive_pp_calibration_only_overrides_batch_breakpoints() {
    let mut per_seq = adapting_cluster(10.0);
    per_seq.coord.interactive_pp = true;
    per_seq.coord.spec_dynamic = true;
    for _ in 0..12 {
        per_seq.coord.prices.observe(&[6], 1, 0.06);
    }
    assert_eq!(per_seq.coord.select_verify_k(1, &[0]), 6);

    let profile = dspark_spec_profile().unwrap();
    let mut breakpoints = Cluster::with_profile(profile.clone(), 2, true, false);
    breakpoints.coord.spec = Some(SpecRuntime::new(profile, 2, false, true));
    breakpoints.coord.interactive_pp = true;
    breakpoints.coord.spec_dynamic = true;
    for _ in 0..12 {
        breakpoints.coord.prices.observe(&[6], 1, 0.06);
    }
    assert_eq!(breakpoints.coord.select_verify_k(1, &[0]), 5);
}

/// Multi-stage PP2 caps DSpark verify micro-batches to `max_round_seqs` (16), so `C=48` (`3x16`)
/// and `C=64` (`4x16`) keep speculating with continuous `pp_size`-deep prelaunch instead of
/// falling back to plain decode, and decode identically to running each sequence alone.
#[test]
fn pp2_dspark_caps_verify_micro_batches_for_c48_and_c64() {
    let idx64: Vec<usize> = (0..64).collect();
    let planned48 = plan_verify_micro_batches(&idx64[..48], 2, false, 16);
    let lens48: Vec<usize> = planned48.iter().map(|s| s.seq_indices.len()).collect();
    assert_eq!(lens48, vec![16, 16, 16]);
    let planned64 = plan_verify_micro_batches(&idx64, 2, false, 16);
    let lens64: Vec<usize> = planned64.iter().map(|s| s.seq_indices.len()).collect();
    assert_eq!(lens64, vec![16, 16, 16, 16]);
    // 1-seq-per-round speculators (GLM) and PP1 are unaffected.
    assert_eq!(
        plan_verify_micro_batches(&idx64[..3], 2, false, 1)
            .iter()
            .map(|s| s.seq_indices.len())
            .collect::<Vec<_>>(),
        vec![2, 1]
    );
    assert_eq!(
        plan_verify_micro_batches(&idx64[..32], 1, false, 16)
            .iter()
            .map(|s| s.seq_indices.len())
            .collect::<Vec<_>>(),
        vec![32]
    );

    let dspark = dspark_spec_profile().unwrap();
    let profile = SpecProfile::new(
        dspark.verify_k(),
        dspark.max_concurrency(),
        dspark.verify_batch_buckets().to_vec(),
        Vec::new(),
        dspark.widths().clone(),
    )
    .unwrap();
    for batch_size in [48usize, 64] {
        let mut cluster = Cluster::with_profile(profile.clone(), 2, true, false);
        let mut seqs: Vec<Seq> = (0..batch_size as i32)
            .map(|i| Seq::new(i, (i % VOCAB) + 1))
            .collect();
        for seq in &mut seqs {
            cluster.prefill(seq);
        }
        for _ in 0..4 {
            let mut batch: Vec<(&mut Seq, Ask)> =
                seqs.iter_mut().map(|s| (s, Ask::Plain)).collect();
            let res = cluster.decode(&mut batch);
            assert!(res.is_spec_round, "C={batch_size} must keep speculating");
            assert_eq!(
                cluster.coord.in_flight.len(),
                2,
                "C={batch_size} PP2 prelaunch depth must stay capped at pp_size=2"
            );
        }
        let mut refs: Vec<&mut Seq> = seqs.iter_mut().collect();
        settle(&mut cluster, &mut refs);
        for seq in &seqs {
            assert_as_alone(&cluster, seq, (seq.slot % VOCAB) + 1, usize::MAX);
        }
    }
}
