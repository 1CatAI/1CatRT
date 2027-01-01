// SPDX-License-Identifier: LicenseRef-MITNC-1.0
//! Lockstep rank sleep/wake dispatch and terminal failure classification.

use super::types::{RankInitReport, WorkerCmd, WorkerResult};
use anyhow::{Result, bail};
use std::sync::{Arc, mpsc as std_mpsc};
use std::time::Instant;

pub(super) fn execute_sleep_workers(
    worker_txs: &[std_mpsc::Sender<WorkerCmd>],
    worker_done_rxs: &[std_mpsc::Receiver<Result<WorkerResult>>],
) -> Result<(u64, u64)> {
    for tx in worker_txs {
        if tx.send(WorkerCmd::Sleep).is_err() {
            bail!("rank worker channel closed during Sleep");
        }
    }
    let mut total_freed = 0u64;
    let mut total_remaining = 0u64;
    for (rank, rx) in worker_done_rxs.iter().enumerate() {
        match rx.recv() {
            Ok(Ok(WorkerResult::Slept {
                freed_vram_bytes,
                remaining_vram_bytes,
            })) => {
                total_freed = total_freed.saturating_add(freed_vram_bytes);
                total_remaining = total_remaining.saturating_add(remaining_vram_bytes);
            }
            Ok(Ok(_)) => bail!("unexpected WorkerResult variant from rank {rank} during Sleep"),
            Ok(Err(e)) => bail!("rank {rank} failed to sleep: {e}"),
            Err(_) => bail!("rank {rank} worker channel closed during Sleep"),
        }
    }
    Ok((total_freed, total_remaining))
}

#[derive(Debug)]
pub(super) struct FatalWake(pub(super) String);

impl std::fmt::Display for FatalWake {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "engine unavailable: {}", self.0)
    }
}
impl std::error::Error for FatalWake {}

pub(super) fn execute_wake_workers(
    pack: Option<Arc<std::path::PathBuf>>,
    worker_txs: &[std_mpsc::Sender<WorkerCmd>],
    worker_done_rxs: &[std_mpsc::Receiver<Result<WorkerResult>>],
) -> Result<(f64, Vec<RankInitReport>)> {
    let t0 = Instant::now();
    for tx in worker_txs {
        if tx.send(WorkerCmd::Wake(pack.clone())).is_err() {
            return Err(FatalWake("rank worker channel closed during Wake".into()).into());
        }
    }
    // Drain every response even after a peer error. An unread Woken reply would otherwise
    // be consumed by the next wake attempt.
    let mut reports = Vec::with_capacity(worker_done_rxs.len());
    let mut failure = None;
    for (rank, rx) in worker_done_rxs.iter().enumerate() {
        let err = match rx.recv() {
            Ok(Ok(WorkerResult::Woken(rep))) => {
                reports.push(*rep);
                continue;
            }
            Ok(Ok(_)) => anyhow::Error::new(FatalWake(format!(
                "unexpected WorkerResult variant from rank {rank} during Wake"
            ))),
            Ok(Err(e)) => e.context(format!("rank {rank} failed to wake")),
            Err(_) => {
                return Err(
                    FatalWake(format!("rank {rank} worker channel closed during Wake")).into(),
                );
            }
        };
        if err.is::<FatalWake>() || failure.is_none() {
            failure = Some(err);
        }
    }
    if let Some(err) = failure {
        if !err.is::<FatalWake>() && !reports.is_empty() {
            execute_sleep_workers(worker_txs, worker_done_rxs).map_err(|e| {
                FatalWake(format!("failed to discard partially loaded ranks: {e:#}"))
            })?;
        }
        return Err(err);
    }
    reports.sort_by_key(|r| r.rank);
    Ok((t0.elapsed().as_secs_f64(), reports))
}
