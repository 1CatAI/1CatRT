// SPDX-License-Identifier: LicenseRef-MITNC-1.0
use super::*;
fn dir(tag: &str) -> std::path::PathBuf {
    let p = std::env::temp_dir().join(format!(
        "1cat-{}-{tag}-{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ));
    std::fs::create_dir(&p).unwrap();
    p
}
#[test]
fn tp2_restart_byte_exact_partial_peer_and_isolation() {
    let dir = dir("restart");
    let open = |ns| DiskTier::open(&dir, 100_000, [ns; 32], 2, 16, 9).unwrap();
    let toks = [1, 2, 3, 4, 5];
    let hashes = [10, 11];
    let t = open(0);
    let keys = t.register_text(&hashes, &toks, 2, true);
    t.capture(1, 10, Payload::Kv, &[9; 16]);
    t.capture(0, 10, Payload::Kv, &[4; 16]);
    t.capture(0, 11, Payload::Kv, &[6; 16]);
    for (r, b) in [(0, 22), (1, 33)] {
        t.capture(r, 10, Payload::Boundary, &[b; 9]);
        t.capture(r, 11, Payload::Boundary, &[b; 9]);
    }
    drop(t);
    let t = open(0);
    let found = t.lookup(&keys, 0, 0).unwrap();
    assert_eq!(found.len(), 1);
    assert_eq!(found[0].kv, [vec![4; 16], vec![9; 16]]);
    assert_eq!(found[0].boundary, Some(vec![vec![22; 9], vec![33; 9]]));
    assert!(t.lookup(&keys, 0, 1).is_none());
    let other = t.register_text(&hashes, &[8, 2, 3, 4, 5], 2, true);
    assert!(t.lookup(&other, 0, 0).is_none());
    drop(t);
    assert!(open(1).lookup(&keys, 0, 0).is_none());
    std::fs::remove_dir_all(dir).unwrap();
}
#[test]
fn changed_mtp_lookahead_cannot_restore_the_old_boundary() {
    let dir = dir("mtp");
    let open = || DiskTier::open(&dir, 100_000, [1; 32], 2, 3, 4).unwrap();
    let t = open();
    let old = t.register_text(&[9], &[1, 2, 3], 2, true);
    for r in 0..2 {
        t.capture(r, 9, Payload::Kv, &[r as u8; 3]);
        t.capture(r, 9, Payload::Boundary, &[r as u8; 4]);
    }
    drop(t);
    let t = open();
    let changed = t.register_text(&[10], &[1, 2, 4], 2, true);
    assert_ne!(old, changed);
    assert!(t.lookup(&changed, 0, 0).is_none());
    assert!(t.lookup(&old, 0, 0).is_some());
    drop(t);
    std::fs::remove_dir_all(dir).unwrap();
}
#[test]
fn worker_drains_complete_cohorts_on_shutdown_with_either_medium() {
    for (profile, reader) in [
        (IoProfile::Ssd, IoProfile::Optane),
        (IoProfile::Optane, IoProfile::Ssd),
    ] {
        let dir = dir("media");
        let t = DiskTier::open_with_profile(&dir, 1 << 20, [7; 32], 2, 16, 9, profile).unwrap();
        let ids = t.register_text(&[1, 2, 3], &[101, 102, 103], 1, false);
        for h in [1, 2, 3] {
            for r in 0..2 {
                t.capture(r, h, Payload::Kv, &[r as u8; 16]);
            }
        }
        for r in 0..2 {
            t.capture(r, 3, Payload::Boundary, &[r as u8; 9]);
        }
        let report = t.store.clone();
        drop(t);
        let io = lock(&report).counts();
        assert_eq!(io.writes, 4);
        assert!(io.commit_batches > 0 && io.commit_batches <= 4);
        if profile == IoProfile::Optane {
            assert_eq!(io.commit_batches, 4);
        }
        drop(report);
        let t = DiskTier::open_with_profile(&dir, 1 << 20, [7; 32], 2, 16, 9, reader).unwrap();
        let recs = t.lookup(&ids, 0, 0).unwrap();
        assert_eq!(recs.len(), 3);
        assert_eq!(recs[2].boundary.as_ref().unwrap()[1], [1; 9]);
        drop(t);
        std::fs::remove_dir_all(dir).unwrap();
    }
}
#[test]
fn stalled_writer_rank_burst_keeps_peer_reservation_and_state() {
    const N: usize = 512;
    for (profile, first) in [(IoProfile::Optane, 0), (IoProfile::Ssd, 1)] {
        let dir = dir("burst");
        let open = || {
            DiskTier::open_with_limits(
                &dir,
                4 << 20,
                [41; 32],
                2,
                16,
                32,
                profile,
                QueueLimits {
                    bytes: [N * 32, 64],
                    records: [N, 1],
                },
            )
            .unwrap()
        };
        let t = open();
        let hashes: Vec<u64> = (1..=(N + 1) as u64).collect();
        let toks: Vec<i32> = (1..=(N + 1) as i32).collect();
        let ids = t.register_text(&hashes, &toks, 1, false);
        let guard = lock(&t.store);
        for rank in [first, 1 - first] {
            for &h in &hashes {
                t.capture(rank, h, Payload::Kv, &[rank as u8; 16]);
            }
            t.capture(rank, N as u64, Payload::Boundary, &[50 + rank as u8; 32]);
        }
        let m = t.telemetry().unwrap();
        assert_eq!(m.dropped, 2);
        assert_eq!(m.reserved_kv_bytes, (N * 32) as u64);
        assert_eq!(m.reserved_state_bytes, 64);
        assert!(t.lookup(&ids, 0, 0).is_none());
        assert_eq!(t.telemetry().unwrap().lookup.busy, 1);
        drop(guard);
        drop(t);
        let t = open();
        let found = t.lookup(&ids, 0, 0).unwrap();
        assert_eq!(found.len(), N);
        assert_eq!(found[0].kv, [vec![0; 16], vec![1; 16]]);
        assert_eq!(
            found[N - 1].boundary,
            Some(vec![vec![50; 32], vec![51; 32]])
        );
        assert_eq!(
            t.telemetry().unwrap().lookup.last_contiguous_blocks,
            N as u64
        );
        assert_eq!(t.telemetry().unwrap().lookup.last_boundary_blocks, N as u64);
        drop(t);
        std::fs::remove_dir_all(dir).unwrap();
    }
}
#[test]
fn incomplete_observations_from_separate_dispatches_never_form_a_record() {
    let dir = dir("cohort");
    let open = || DiskTier::open(&dir, 100_000, [3; 32], 2, 16, 32).unwrap();
    let t = open();
    let ids = t.register_text(&[1], &[1], 1, false);
    t.capture_at(0, 1, Payload::Kv, &[1; 16], CaptureCohort::KvEviction(1));
    t.capture_at(1, 1, Payload::Kv, &[2; 16], CaptureCohort::KvEviction(2));
    t.capture_at(
        0,
        1,
        Payload::Boundary,
        &[3; 32],
        CaptureCohort::KvEviction(1),
    );
    t.capture_at(
        1,
        1,
        Payload::Boundary,
        &[4; 32],
        CaptureCohort::StateDemotion(1),
    );
    drop(t);
    let t = open();
    assert!(t.lookup(&ids, 0, 0).is_none());
    assert_eq!(t.telemetry().unwrap().used, 0);
    drop(t);
    std::fs::remove_dir_all(dir).unwrap();
}

#[test]
fn lookup_diagnostics_disambiguate_no_chain_from_missing_boundary() {
    let dir = dir("diag");
    let open = || DiskTier::open(&dir, 100_000, [31; 32], 2, 16, 32).unwrap();
    let t = open();
    let ids = t.register_text(&[1, 2], &[1, 2], 1, false);
    assert!(t.lookup(&ids, 0, 0).is_none());
    assert_eq!(t.telemetry().unwrap().lookup.chain, 1);
    for rank in 0..2 {
        t.capture(rank, 1, Payload::Kv, &[rank as u8; 16]);
    }
    drop(t);
    let t = open();
    assert!(t.lookup(&ids, 0, 0).is_none());
    let m = t.telemetry().unwrap().lookup;
    assert_eq!(m.boundary, 1);
    assert_eq!(m.last_requested_blocks, 2);
    assert_eq!(m.last_contiguous_blocks, 1);
    assert_eq!(m.last_boundary_blocks, 0);
    drop(t);
    std::fs::remove_dir_all(dir).unwrap();
}
#[test]
fn corrupt_middle_rank_forces_whole_chain_miss() {
    let dir = dir("corrupt");
    let open = || DiskTier::open(&dir, 100_000, [8; 32], 2, 8, 4).unwrap();
    let t = open();
    let ids = t.register_text(&[4, 5], &[8, 9, 10], 1, false);
    for r in 0..2 {
        for h in [4, 5] {
            t.capture(r, h, Payload::Kv, &[4; 8]);
        }
        t.capture(r, 5, Payload::Boundary, &[5; 4]);
    }
    drop(t);
    let suffix = ids[0]
        .iter()
        .map(|b| format!("{b:02x}"))
        .collect::<String>()
        + "k";
    let f = std::fs::read_dir(dir.join("onecat-prefix-v1"))
        .unwrap()
        .flatten()
        .find(|e| e.file_name().to_string_lossy().ends_with(&suffix))
        .unwrap();
    std::fs::OpenOptions::new()
        .write(true)
        .open(f.path())
        .unwrap()
        .set_len(7)
        .unwrap();
    let t = open();
    assert!(t.lookup(&ids, 0, 0).is_none());
    assert_eq!(t.telemetry().unwrap().io.rejected, 1);
    drop(t);
    std::fs::remove_dir_all(dir).unwrap();
}
