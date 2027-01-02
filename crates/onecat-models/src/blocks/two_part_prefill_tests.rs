// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors

use super::*;

#[test]
fn single_seq_and_prefix_cached_split_is_causally_exact() {
    // 1 sequence of 4096 new tokens on top of 8192 cached prefix tokens (total seq_len = 12288).
    let plan = TwoPartPlan::build(
        OnecatCommTransport::ONECAT_COMM_TRANSPORT_PCIE_HOST_MAPPED,
        TwoPartPolicy::PcieOnly,
        4,
        &[0, 4096],
        &[12288],
        4096,
        5120,
        &[],
    )
    .expect("plan should build");
    assert_eq!(plan.part_a.tok_offset, 0);
    assert_eq!(plan.part_a.num_tokens, 2048);
    assert_eq!(plan.part_a.seq_offset, 0);
    assert_eq!(plan.part_a.num_seqs, 1);
    assert_eq!(plan.part_a.query_start_loc, vec![0, 2048]);
    assert_eq!(plan.part_a.seq_lens, vec![10240]);
    assert_eq!(plan.part_a.max_kv_len, 10240);

    assert_eq!(plan.part_b.tok_offset, 2048);
    assert_eq!(plan.part_b.num_tokens, 2048);
    assert_eq!(plan.part_b.seq_offset, 0);
    assert_eq!(plan.part_b.num_seqs, 1);
    assert_eq!(plan.part_b.query_start_loc, vec![0, 2048]);
    assert_eq!(plan.part_b.seq_lens, vec![12288]);
    assert_eq!(plan.part_b.max_kv_len, 12288);
}

#[test]
fn ragged_multi_seq_with_straddling_sequence_splits_cleanly() {
    // 3 sequences: lengths [700, 1500, 800] (total = 3000), seq 1 straddles split = 1536.
    let plan = TwoPartPlan::build(
        OnecatCommTransport::ONECAT_COMM_TRANSPORT_NVLINK_MESH,
        TwoPartPolicy::PcieAndNvlink,
        4,
        &[0, 700, 2200, 3000],
        &[700, 2500, 1000],
        3000,
        5120,
        &[],
    )
    .expect("plan should build");
    assert_eq!(plan.part_a.num_tokens, 1536);
    assert_eq!(plan.part_a.seq_offset, 0);
    assert_eq!(plan.part_a.query_start_loc, vec![0, 700, 1536]);
    // seq 1 has 836 toks in A and 664 toks in B -> seq_len_a = 2500 - 664 = 1836
    assert_eq!(plan.part_a.seq_lens, vec![700, 1836]);

    assert_eq!(plan.part_b.tok_offset, 1536);
    assert_eq!(plan.part_b.num_tokens, 1464);
    assert_eq!(plan.part_b.seq_offset, 1);
    assert_eq!(plan.part_b.query_start_loc, vec![0, 664, 1464]);
    assert_eq!(plan.part_b.seq_lens, vec![2500, 1000]);
}

#[test]
fn small_hidden_size_respects_async_rs_ag_element_floor() {
    // 128 * 1024 == 131_072 <= kOneShotMaxElems: must decline two-part to avoid UNSUPPORTED.
    assert!(
        TwoPartPlan::build(
            OnecatCommTransport::ONECAT_COMM_TRANSPORT_PCIE_HOST_MAPPED,
            TwoPartPolicy::PcieOnly,
            4,
            &[0, 256],
            &[256],
            256,
            1024,
            &[],
        )
        .is_none()
    );
    // 192 * 1024 == 196_608 > 131_072: safely accepted.
    assert!(
        TwoPartPlan::build(
            OnecatCommTransport::ONECAT_COMM_TRANSPORT_PCIE_HOST_MAPPED,
            TwoPartPolicy::PcieOnly,
            4,
            &[0, 384],
            &[384],
            384,
            1024,
            &[],
        )
        .is_some()
    );
}

#[test]
fn transport_thresholds_gate_nvlink_pcie_and_single_gpu() {
    assert!(!TwoPartPlan::should_enable(
        OnecatCommTransport::ONECAT_COMM_TRANSPORT_SINGLE_GPU,
        TwoPartPolicy::PcieAndNvlink,
        1,
        4096,
        5120,
    ));
    assert!(!TwoPartPlan::should_enable(
        OnecatCommTransport::ONECAT_COMM_TRANSPORT_NCCL,
        TwoPartPolicy::PcieAndNvlink,
        4,
        4096,
        5120,
    ));
    assert!(TwoPartPlan::should_enable(
        OnecatCommTransport::ONECAT_COMM_TRANSPORT_PCIE_HOST_MAPPED,
        TwoPartPolicy::PcieOnly,
        4,
        256,
        5120,
    ));
    assert!(TwoPartPlan::should_enable(
        OnecatCommTransport::ONECAT_COMM_TRANSPORT_PCIE_DIRECT_P2P,
        TwoPartPolicy::PcieOnly,
        2,
        512,
        5120,
    ));
    assert!(!TwoPartPlan::should_enable(
        OnecatCommTransport::ONECAT_COMM_TRANSPORT_NVLINK_MESH,
        TwoPartPolicy::PcieOnly,
        4,
        4096,
        5120,
    ));
    assert!(!TwoPartPlan::should_enable(
        OnecatCommTransport::ONECAT_COMM_TRANSPORT_NVLINK_MESH,
        TwoPartPolicy::PcieAndNvlink,
        4,
        1024,
        5120,
    ));
    assert!(TwoPartPlan::should_enable(
        OnecatCommTransport::ONECAT_COMM_TRANSPORT_NVLINK_MESH,
        TwoPartPolicy::PcieAndNvlink,
        4,
        1025,
        5120,
    ));
    let packed = |rows| {
        TwoPartPlan::should_enable(
            OnecatCommTransport::ONECAT_COMM_TRANSPORT_NVLINK_MESH,
            TwoPartPolicy::PcieAndNvlinkPacked,
            4,
            rows,
            6656,
        )
    };
    let cut = [319, 320, 512, 704, 705, 1024, 1025].map(packed);
    assert_eq!(cut, [false, true, true, true, false, false, true]);
}

#[test]
fn short_passes_with_packed_weights_are_cut_at_whole_blocks_of_rows() {
    for rows in 320..=704 {
        let plan = TwoPartPlan::build(
            OnecatCommTransport::ONECAT_COMM_TRANSPORT_NVLINK_MESH,
            TwoPartPolicy::PcieAndNvlinkPacked,
            4,
            &[0, rows],
            &[20_000],
            rows,
            6656,
            &[(13_312, 6656), (39_936, 6656)],
        )
        .expect("cut");
        let (a, b) = (plan.part_a.num_tokens, plan.part_b.num_tokens);
        assert_eq!((a % 64, a + b), (0, rows));
        // No more blocks than the whole pass has, and both parts short enough for the kernels.
        assert_eq!(a / 64 + (b + 63) / 64, (rows + 63) / 64);
        assert!((128..=512).contains(&a) && (128..=512).contains(&b));
    }
}

#[test]
fn ws_partition_invalidates_kept_weights_before_full_fallback() {
    let base = DeviceMutPtr::from_raw(0x1000_0000usize as *mut std::ffi::c_void);
    let ws_bytes = 100 << 20;
    // Only head (80 MiB) + mid (16 MiB) fit; tail (40 MiB) cannot be kept.
    let wp = TwoPartWsPartition::plan(base, ws_bytes, Some(80 << 20), Some(40 << 20), 16 << 20);
    assert!(wp.can_keep_head && !wp.can_keep_tail);
    let (mut hb, mut tb) = (80 << 20, 0usize);
    // Proj2 needing 40 MiB cannot fit in 20 MiB remainder -> falls back to full ws and clears head_bytes!
    let (p2, b2, m2) = wp.select_proj2_ws(
        TwoPartId::A,
        &mut hb,
        &mut tb,
        40 << 20,
        true,
        base,
        ws_bytes,
    );
    assert_eq!(
        (p2.as_mut_ptr(), b2, m2, hb),
        (base.as_mut_ptr(), ws_bytes, Nvfp4CacheMode::Normal, 0)
    );

    // When both head (40 MiB) and tail (40 MiB) fit with 20 MiB mid, Part B needing 50 MiB mid
    // reuses [0..head_bytes) (60 MiB) without clobbering tail_bytes!
    let wp2 = TwoPartWsPartition::plan(base, ws_bytes, Some(40 << 20), Some(40 << 20), 20 << 20);
    assert!(wp2.can_keep_head && wp2.can_keep_tail);
    let (mut hb2, mut tb2) = (40 << 20, 40 << 20);
    let (pm, bm) = wp2.select_mid_ws(TwoPartId::B, &mut hb2, &mut tb2, 50 << 20, base, ws_bytes);
    assert_eq!(
        (pm.as_mut_ptr(), bm, hb2, tb2),
        (base.as_mut_ptr(), 60 << 20, 0, 40 << 20)
    );
    // Part B needing 70 MiB mid must fall back to full ws and clear tail_bytes!
    let (pm2, bm2) = wp2.select_mid_ws(TwoPartId::B, &mut hb2, &mut tb2, 70 << 20, base, ws_bytes);
    assert_eq!(
        (pm2.as_mut_ptr(), bm2, tb2),
        (base.as_mut_ptr(), ws_bytes, 0)
    );
}
