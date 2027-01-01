// SPDX-License-Identifier: LicenseRef-MITNC-1.0
use super::*;
#[test]
fn normal_scheduler_reads_both_disk_ranks_after_restart_or_prefills_on_corruption() {
    use onecat_kv::{disk_tier::DiskTier, file_prefix_store::Payload};
    let path = std::env::temp_dir().join(format!(
        "onecat-sched-{}-{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ));
    std::fs::create_dir(&path).unwrap();
    let open = || {
        Arc::new(
            DiskTier::open_with_profile(
                &path,
                1 << 20,
                [17; 32],
                2,
                32,
                12,
                onecat_kv::file_prefix_store::IoProfile::Optane,
            )
            .unwrap(),
        )
    };
    let scheduler = || {
        ContinuousScheduler::new(
            PagedKvPool::new(512, 4, true),
            8,
            4,
            1024,
            1024,
            true,
            0,
            0,
            vec![63],
        )
        .with_hybrid_prefix_cache(9, 4)
        .with_hicache(1024, 32)
    };
    const BLOCKS: usize = 160;
    let tokens: Vec<_> = (1..=(BLOCKS * 4 + 2) as i32).collect();
    let hashes = scheduler().admission_prefix_key(&tokens, &[], 0, BLOCKS);
    {
        let tier = open();
        tier.register_text(hashes.as_slice(), &tokens, 4, false);
        // One rank submits the entire burst before its peer. The old 128-fragment
        // Optane queue was unable to guarantee a contiguous two-rank chain here.
        for r in 0..2 {
            for (i, &hash) in hashes.as_slice().iter().enumerate() {
                tier.capture(r, hash, Payload::Kv, &[10 * r as u8 + i as u8; 32]);
                if i + 1 == BLOCKS {
                    tier.capture(r, hash, Payload::Boundary, &[r as u8 + 50; 12]);
                }
            }
        }
    }
    for damaged in [false, true] {
        if damaged {
            let p = std::fs::read_dir(path.join("onecat-prefix-v1"))
                .unwrap()
                .flatten()
                .find(|e| e.file_name().to_string_lossy().ends_with('s'))
                .unwrap()
                .path();
            std::fs::OpenOptions::new()
                .write(true)
                .open(p)
                .unwrap()
                .set_len(3)
                .unwrap();
        }
        let mut sched = scheduler().with_prefix_disk(Some(open()));
        let (req, _rx) = make_req(1, tokens.clone(), 1, None);
        sched.enqueue(req);
        let ScheduledWork::Standard(step) = sched.schedule_next().unwrap() else {
            panic!("normal step")
        };
        if !damaged {
            assert_eq!(
                step.input.positions,
                [(BLOCKS * 4) as i32, (BLOCKS * 4 + 1) as i32]
            );
            assert_eq!(step.hicache_prefetch_ops.len(), BLOCKS);
            assert_eq!(step.restore_gdn_copies.len(), 1);
            for (i, op) in step.hicache_prefetch_ops.iter().enumerate() {
                let b = op.disk.as_ref().unwrap();
                assert_eq!(b.kv[1], [10 + i as u8; 32]);
                if i + 1 == BLOCKS {
                    assert_eq!(b.boundary.as_ref().unwrap()[1], [51; 12]);
                }
            }
        } else {
            assert_eq!(sched.prefix_cache_hit_tokens(), 0);
            assert!(step.hicache_prefetch_ops.is_empty());
            assert_eq!(step.input.positions[0], 0);
        }
    }
    std::fs::remove_dir_all(path).unwrap();
}
