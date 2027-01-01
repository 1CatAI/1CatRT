// SPDX-License-Identifier: LicenseRef-MITNC-1.0
//! Native engine sleep/wake and experimental trusted-local weight generation refresh.

use std::{
    sync::{Arc, atomic::Ordering, mpsc as std_mpsc},
    time::{Duration, Instant},
};

use anyhow::{Context, Result, bail, ensure};
pub use onecat_weights::refresh_preflight::PreparedRefresh;

use super::{
    OnecatEngine, SleepReport, SleepState, WakeReport, WeightGeneration, types::ControlCmd,
};

const DEFAULT_SLEEP_DRAIN_TIMEOUT: Duration = Duration::from_secs(60);
const BYTES_PER_MIB: f64 = 1024.0 * 1024.0;

impl OnecatEngine {
    /// Current committed weight pack (not the immutable boot configuration).
    pub fn weight_generation(&self) -> Option<WeightGeneration> {
        self.shared.active_weights.lock().clone()
    }

    /// Verify the engine is a supported target before performing expensive staging.
    pub fn validate_weight_refresh_target(&self) -> Result<()> {
        ensure!(
            self.config.pp_size() == 1 && self.plan.dcp_size == 1,
            "weight refresh requires native single-node TP, DCP=1"
        );
        ensure!(
            self.model_cfg.family.supports_local_weight_refresh(),
            "weight refresh currently accepts Qwen4"
        );
        ensure!(
            self.loras.is_empty(),
            "unload adapters before weight refresh"
        );
        ensure!(
            self.is_alive() && !self.is_sleeping(),
            "weight refresh requires an awake engine"
        );
        ensure!(
            self.weight_generation().is_some(),
            "no committed native generation"
        );
        Ok(())
    }

    /// Prepare one explicitly trusted local pack while serving the current generation.
    /// Every candidate rank is verified against the configured full-file digest.
    pub fn prepare_weight_refresh(
        &self,
        candidate: &std::path::Path,
        budget: u64,
        expected: &[[u8; 32]],
    ) -> Result<PreparedRefresh> {
        self.validate_weight_refresh_target()?;
        let before = self
            .weight_generation()
            .ok_or_else(|| anyhow::anyhow!("no current generation"))?;
        let result = onecat_weights::refresh_preflight::prepare_refresh_sha256(
            &before.pack,
            candidate,
            self.config.tp_size(),
            budget,
            expected,
        )?;
        ensure!(
            self.weight_generation().as_ref() == Some(&before),
            "weight generation changed during preparation"
        );
        self.validate_weight_refresh_target()?;
        Ok(result)
    }

    /// An administrator-prepared same-layout refresh. The old generation remains
    /// committed until every rank has rebuilt and the coordinator has reconstructed
    /// its scheduler. New admissions are rejected during draining/reloading.
    /// On candidate failure, attempt to wake the previous pack; if this too fails,
    /// leave the engine sleeping rather than advertising a mixed generation.
    ///
    /// This experimental path is deliberately restricted to native, colocated,
    /// Qwen4 without adapters or DCP. Vision capability must remain unchanged. Its HTTP adapter must use explicitly trusted aliases and authentication.
    /// Do not combine with persistent KV caches without a validated generation namespace.
    pub fn activate_prepared_refresh(
        &self,
        prepared: &PreparedRefresh,
        expected_generation: u64,
        drain_timeout: Duration,
    ) -> Result<Duration> {
        let _guard = self.shared.lifecycle_lock.lock();
        self.validate_weight_refresh_target()?;
        let old = self
            .weight_generation()
            .ok_or_else(|| anyhow::anyhow!("no committed native generation"))?;
        ensure!(
            old.generation == expected_generation
                && old.pack == prepared.active()
                && prepared.tp() == self.config.tp_size(),
            "prepared pack does not correspond to the active generation"
        );
        prepared.recheck()?;
        let started = Instant::now();
        self.sleep_locked(drain_timeout)?;
        let result = prepared
            .recheck()
            .and_then(|_| self.wake_locked(Some(Arc::new(prepared.candidate().to_path_buf()))));
        match result {
            Ok(_) => Ok(started.elapsed()),
            Err(candidate_error) => {
                // The coordinator did not reopen admissions on candidate failure.
                // Always explicitly select the committed pack for rollback.
                match prepared
                    .recheck_active()
                    .and_then(|_| self.wake_locked(Some(Arc::new(old.pack))))
                {
                    Ok(_) => {
                        Err(candidate_error.context("candidate failed; previous pack restored"))
                    }
                    Err(rollback) => Err(candidate_error.context(format!(
                        "candidate and rollback failed; engine unavailable: {rollback:#}"
                    ))),
                }
            }
        }
    }

    pub fn sleep_state(&self) -> SleepState {
        *self.shared.sleep_state.read()
    }

    /// Rejects new incoming submissions immediately, drains active in-flight requests cleanly,
    /// and releases GPU weights, KV cache, and CUDA Graphs across all TP ranks in lockstep.
    pub fn sleep(&self) -> Result<SleepReport> {
        self.sleep_with_timeout(DEFAULT_SLEEP_DRAIN_TIMEOUT)
    }

    pub fn sleep_with_timeout(&self, drain_timeout: Duration) -> Result<SleepReport> {
        let _guard = self.shared.lifecycle_lock.lock();
        self.sleep_locked(drain_timeout)
    }

    fn sleep_locked(&self, drain_timeout: Duration) -> Result<SleepReport> {
        if !self.loras.is_empty() {
            bail!("lora_in_use: unload adapters before sleep");
        }
        if self.config.pp_size() > 1 {
            bail!("sleep/wake is only supported in single-node TP mode (pp_size == 1)");
        }
        if !self.is_alive() {
            bail!("engine is unavailable");
        }
        if let SleepState::Sleeping { freed_vram_bytes } = *self.shared.sleep_state.read() {
            let rem = self
                .shared
                .last_remaining_vram_bytes
                .load(Ordering::Acquire);
            return Ok(SleepReport {
                sleeping: true,
                freed_vram_mb: freed_vram_bytes as f64 / BYTES_PER_MIB,
                remaining_vram_mb: rem as f64 / BYTES_PER_MIB,
            });
        }

        self.shared.sleeping.store(true, Ordering::SeqCst);
        let (reply_tx, reply_rx) = std_mpsc::channel();
        if let Err(e) = self.shared.push_control_cmd(ControlCmd::Sleep {
            drain_timeout,
            reply_tx,
        }) {
            self.shared.sleeping.store(false, Ordering::SeqCst);
            return Err(e);
        }

        match reply_rx.recv() {
            Ok(Ok(report)) => Ok(report),
            Ok(Err(e)) => {
                if self.is_alive() {
                    self.shared.sleeping.store(false, Ordering::SeqCst);
                }
                Err(e)
            }
            Err(_) => {
                self.shared.sleeping.store(false, Ordering::SeqCst);
                bail!("scheduler coordinator stopped while entering sleep")
            }
        }
    }

    /// Reloads `.1cw` weights from NVMe pack dir, rebuilds model runners and priority CUDA Graphs
    /// across all TP ranks in lockstep, and resumes serving.
    pub fn wake(&self) -> Result<WakeReport> {
        let _guard = self.shared.lifecycle_lock.lock();
        let pack = self.weight_generation().map(|g| Arc::new(g.pack));
        self.wake_locked(pack)
    }

    fn wake_locked(&self, pack: Option<Arc<std::path::PathBuf>>) -> Result<WakeReport> {
        if self.config.pp_size() > 1 {
            bail!("sleep/wake is only supported in single-node TP mode (pp_size == 1)");
        }
        if !self.is_alive() {
            bail!("engine is unavailable");
        }
        if matches!(*self.shared.sleep_state.read(), SleepState::Awake)
            && !self.shared.sleeping.load(Ordering::Acquire)
        {
            return Ok(WakeReport {
                sleeping: false,
                wake_s: 0.0,
            });
        }

        let (reply_tx, reply_rx) = std_mpsc::channel();
        self.shared
            .push_control_cmd(ControlCmd::Wake { pack, reply_tx })?;

        reply_rx
            .recv()
            .context("scheduler coordinator stopped while waking from sleep")?
    }
}
