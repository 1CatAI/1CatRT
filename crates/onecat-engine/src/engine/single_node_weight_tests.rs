// SPDX-License-Identifier: LicenseRef-MITNC-1.0
//! CPU simulated dual-rank weight generations across sleep/wake and rollback.
use super::*;

#[test]
fn sleep_drains_rejects_and_wake_resumes_exact_generation() {
    const FREED_PER_RANK: u64 = 24 * 1024 * 1024 * 1024;
    const REM_PER_RANK: u64 = 256 * 1024 * 1024;

    let shared = Arc::new(SharedState::new(EngineStats::default()));
    let pack_a = std::path::PathBuf::from("A");
    let pack_b = std::path::PathBuf::from("B");
    *shared.active_weights.lock() = Some(crate::engine::WeightGeneration {
        pack: pack_a.clone(),
        generation: 0,
        has_vision_tower: false,
    });
    let tok = dummy_tokenizer();
    let sched_cfg = test_sched_cfg();
    let sched = sched_cfg.build(64, 32, 0, 33, 2, 4, 0, 0);

    let rank_loaded = [
        Arc::new(AtomicBool::new(true)),
        Arc::new(AtomicBool::new(true)),
    ];
    let mut worker_txs = Vec::new();
    let mut worker_done_rxs = Vec::new();
    let mut workers = Vec::new();
    for (rank, loaded_flag) in rank_loaded.iter().enumerate() {
        let (cmd_tx, cmd_rx) = std_mpsc::channel::<WorkerCmd>();
        let (done_tx, done_rx) = std_mpsc::channel::<Result<WorkerResult>>();
        worker_txs.push(cmd_tx);
        worker_done_rxs.push(done_rx);
        let loaded = Arc::clone(loaded_flag);
        workers.push(thread::spawn(move || {
            let mut step_num = 0i32;
            let mut revision_offset = 0;
            while let Ok(cmd) = cmd_rx.recv() {
                match cmd {
                    WorkerCmd::Adapter(_)
                    | WorkerCmd::CreatePrefillLane { .. }
                    | WorkerCmd::SetMainRestrictedPartition(_)
                    | WorkerCmd::DrainPrimary(_) => unreachable!(),
                    WorkerCmd::Shutdown => break,
                    WorkerCmd::Sleep => {
                        loaded.store(false, Ordering::SeqCst);
                        let _ = done_tx.send(Ok(WorkerResult::Slept {
                            freed_vram_bytes: FREED_PER_RANK,
                            remaining_vram_bytes: REM_PER_RANK,
                        }));
                    }
                    WorkerCmd::Wake(pack) => {
                        step_num = 0;
                        let mut report = mock_wake_report(rank);
                        if let Some(pack) = pack {
                            report.has_vision_tower =
                                pack.as_ref() == std::path::Path::new("bad-vision") && rank == 1;
                            if pack.as_ref() == std::path::Path::new("bad") && rank == 1 {
                                let _ = done_tx
                                    .send(Err(anyhow::anyhow!("injected rank 1 load failure")));
                                continue;
                            }
                            revision_offset = i32::from(pack.as_ref() == std::path::Path::new("B"));
                        }
                        loaded.store(true, Ordering::SeqCst);
                        let _ = done_tx.send(Ok(WorkerResult::Woken(Box::new(report))));
                    }
                    WorkerCmd::Step(step) => {
                        if !loaded.load(Ordering::Acquire) {
                            let _ = done_tx.send(Err(anyhow::anyhow!("rank {rank} is sleeping")));
                            continue;
                        }
                        step_num += 1;
                        let n = step.input.num_seqs as usize;
                        let out = if rank == 0 {
                            vec![10 + step_num + revision_offset; n]
                        } else {
                            Vec::new()
                        };
                        let _ = done_tx.send(Ok(WorkerResult::Tokens {
                            tokens: out,
                            logprobs: None,
                            lookahead_launched: false,
                        }));
                    }
                    WorkerCmd::ContinueLookahead { .. } => {
                        let _ = done_tx.send(Ok(WorkerResult::Tokens {
                            tokens: Vec::new(),
                            logprobs: None,
                            lookahead_launched: false,
                        }));
                    }
                    WorkerCmd::MtpRound(dispatch) => {
                        if !loaded.load(Ordering::Acquire) {
                            let _ = done_tx.send(Err(anyhow::anyhow!("rank {rank} is sleeping")));
                            continue;
                        }
                        let b = dispatch.round.num_seqs as usize;
                        let (drafts, verify) = if rank == 0 {
                            (
                                (0..b).flat_map(|_| [20, 21]).collect(),
                                (0..b).flat_map(|_| [20, 21, 22]).collect(),
                            )
                        } else {
                            (Vec::new(), Vec::new())
                        };
                        let _ = done_tx.send(Ok(mtp_round(drafts, verify)));
                    }
                    WorkerCmd::MtpSync { .. }
                    | WorkerCmd::SyncTieredKv { .. }
                    | WorkerCmd::WarmVisionCache(_) => {
                        let _ = done_tx.send(Ok(WorkerResult::Synced));
                    }
                    WorkerCmd::EmbedChunk { .. } => {
                        let _ = done_tx.send(Ok(WorkerResult::EmbedHidden(None)));
                    }
                }
            }
        }));
    }

    let coord_shared = Arc::clone(&shared);
    let coord_tok = Arc::clone(&tok);
    let coord_txs = worker_txs.clone();
    let coord = thread::spawn(move || {
        coordinator_loop(
            sched,
            sched_cfg,
            coord_shared,
            coord_tok,
            coord_txs,
            worker_done_rxs,
            vec![1, 2, 4, 8],
            vec![1, 2, 4, 8],
            2,
            128,
            None,
        );
    });

    let expected = vec![
        (11, None),
        (20, None),
        (21, None),
        (22, None),
        (20, None),
        (21, Some(FinishReason::Length)),
    ];

    // 1. Pre-sleep request completes deterministically.
    let mut rx1 = push_test_req(&shared, 1, vec![1, 2, 3, 4, 5], 6);
    assert_eq!(collect_tokens(&mut rx1, 6), expected);

    // 2. Enter sleep: drains cleanly, releases VRAM across both TP ranks, updates SleepState.
    let (sleep_tx, sleep_rx) = std_mpsc::channel();
    shared
        .push_control_cmd(ControlCmd::Sleep {
            drain_timeout: Duration::from_secs(5),
            reply_tx: sleep_tx,
        })
        .unwrap();
    let sleep_rep = sleep_rx
        .recv_timeout(Duration::from_secs(5))
        .unwrap()
        .unwrap();
    assert!(sleep_rep.sleeping);
    assert!((sleep_rep.freed_vram_mb - 49152.0).abs() < 1e-6);
    assert!((sleep_rep.remaining_vram_mb - 512.0).abs() < 1e-6);
    assert!(shared.sleeping.load(Ordering::Acquire));
    assert_eq!(
        *shared.sleep_state.read(),
        SleepState::Sleeping {
            freed_vram_bytes: FREED_PER_RANK * 2,
        }
    );
    assert!(!rank_loaded[0].load(Ordering::Acquire));
    assert!(!rank_loaded[1].load(Ordering::Acquire));

    // 3. Requests submitted while sleeping are immediately rejected (channel dropped).
    let mut rx_rejected = push_test_req(&shared, 2, vec![7, 8, 9], 4);
    let reject_deadline = Instant::now() + Duration::from_secs(2);
    loop {
        match rx_rejected.try_recv() {
            Err(tokio_mpsc::error::TryRecvError::Disconnected) => break,
            Err(tokio_mpsc::error::TryRecvError::Empty) => {
                assert!(
                    Instant::now() < reject_deadline,
                    "sleeping coordinator did not reject incoming request"
                );
                thread::sleep(Duration::from_millis(1));
            }
            Ok(tok) => panic!("sleeping engine unexpectedly generated token: {tok:?}"),
        }
    }

    // 4. Wake reloads both TP ranks, rebuilds fresh scheduler, and clears SleepState.
    let (wake_tx, wake_rx) = std_mpsc::channel();
    shared
        .push_control_cmd(ControlCmd::Wake {
            pack: Some(Arc::new(pack_b.clone())),
            reply_tx: wake_tx,
        })
        .unwrap();
    let wake_rep = wake_rx
        .recv_timeout(Duration::from_secs(5))
        .unwrap()
        .unwrap();
    assert!(!wake_rep.sleeping);
    assert!(!shared.sleeping.load(Ordering::Acquire));
    assert_eq!(*shared.sleep_state.read(), SleepState::Awake);
    assert!(rank_loaded[0].load(Ordering::Acquire));
    assert!(rank_loaded[1].load(Ordering::Acquire));

    // 5. The new pack is committed before requests are admitted; fake rank output differs.
    assert_eq!(shared.active_weights.lock().as_ref().unwrap().generation, 1);
    assert_eq!(shared.active_weights.lock().as_ref().unwrap().pack, pack_b);
    let mut expected_b = expected.clone();
    expected_b[0].0 += 1;
    let mut rx_after = push_test_req(&shared, 3, vec![1, 2, 3, 4, 5], 6);
    assert_eq!(collect_tokens(&mut rx_after, 6), expected_b);

    let sleep = || {
        let (tx, rx) = std_mpsc::channel();
        shared
            .push_control_cmd(ControlCmd::Sleep {
                drain_timeout: Duration::from_secs(5),
                reply_tx: tx,
            })
            .unwrap();
        rx.recv_timeout(Duration::from_secs(5)).unwrap().unwrap();
    };
    let wake = |pack: std::path::PathBuf| {
        let (tx, rx) = std_mpsc::channel();
        shared
            .push_control_cmd(ControlCmd::Wake {
                pack: Some(Arc::new(pack)),
                reply_tx: tx,
            })
            .unwrap();
        rx.recv_timeout(Duration::from_secs(5)).unwrap()
    };

    // 6. One failed rank never publishes a mixed generation; both ranks are put to sleep.
    sleep();
    assert!(wake("bad".into()).is_err());
    assert!(shared.sleeping.load(Ordering::Acquire));
    assert!(!rank_loaded[0].load(Ordering::Acquire));
    assert!(!rank_loaded[1].load(Ordering::Acquire));
    assert_eq!(shared.active_weights.lock().as_ref().unwrap().generation, 1);
    assert!(wake("bad-vision".into()).is_err());
    assert!(!rank_loaded[0].load(Ordering::Acquire));
    assert!(!rank_loaded[1].load(Ordering::Acquire));
    assert_eq!(shared.active_weights.lock().as_ref().unwrap().generation, 1);
    // Rollback to B, then A; simulate actual generated output after both transitions.
    wake(pack_b.clone()).unwrap();
    let mut rx_rollback = push_test_req(&shared, 4, vec![1, 2, 3, 4, 5], 6);
    assert_eq!(collect_tokens(&mut rx_rollback, 6), expected_b);
    assert_eq!(shared.active_weights.lock().as_ref().unwrap().generation, 1);
    sleep();
    wake(pack_a.clone()).unwrap();
    let mut rx_original = push_test_req(&shared, 5, vec![1, 2, 3, 4, 5], 6);
    assert_eq!(collect_tokens(&mut rx_original, 6), expected);
    assert_eq!(shared.active_weights.lock().as_ref().unwrap().generation, 2);
    assert_eq!(shared.active_weights.lock().as_ref().unwrap().pack, pack_a);

    // Clean shutdown.
    shared.shutdown.store(true, Ordering::SeqCst);
    shared.wake.notify_all();
    coord.join().unwrap();
    for tx in &worker_txs {
        let _ = tx.send(WorkerCmd::Shutdown);
    }
    for w in workers {
        w.join().unwrap();
    }
}
