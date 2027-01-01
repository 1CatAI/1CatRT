// SPDX-License-Identifier: LicenseRef-MITNC-1.0
//! Explicit idle-boundary control of the scheduler policy, without loading weights.
use super::OnecatEngine;
use super::single_node_control::PendingControls;
use super::types::{ControlCmd, SharedState};
use crate::scheduler::ContinuousScheduler;
use anyhow::{Context, Result, ensure};
use onecat_plan::SpecAccelPolicy;
use std::sync::atomic::{AtomicU8, Ordering};
use std::sync::{Arc, mpsc};
use std::time::Duration;

pub(crate) struct SpecModeRequest {
    dynamic: bool,
    reply: mpsc::Sender<Result<()>>,
    disposition: Arc<AtomicU8>,
}
impl SpecModeRequest {
    fn claim(&self) -> bool {
        self.disposition
            .compare_exchange(0, 1, Ordering::AcqRel, Ordering::Acquire)
            .is_ok()
    }
    pub(super) fn fail(self, reason: &str) {
        let _ = self.reply.send(Err(anyhow::anyhow!("{reason}")));
    }
}
impl OnecatEngine {
    /// Effective policy, distinct from startup graph capabilities.
    pub fn runtime_spec_dynamic(&self) -> bool {
        match self.shared.spec_mode_override.load(Ordering::Acquire) {
            1 => false,
            2 => true,
            _ => self.plan.spec_dynamic,
        }
    }
    /// Applies only on an idle single-node native MTP coordinator that booted with
    /// dynamic graph widths. No changes to rank weights, graph, or prefix state.
    pub fn set_runtime_spec_dynamic(&self, dynamic: bool) -> Result<()> {
        let _guard = self
            .shared
            .lifecycle_lock
            .try_lock()
            .context("engine lifecycle transition busy")?;
        ensure!(
            self.plan.pp_size() == 1
                && self.plan.dcp_size == 1
                && self.plan.accel.spec.policy == SpecAccelPolicy::MtpAutoregressive
                && self.plan.spec_dynamic
                && self.plan.enable_cudagraph,
            "live speculation requires native single-node dynamic MTP startup"
        );
        ensure!(
            self.is_alive() && !self.is_sleeping(),
            "engine unavailable or sleeping"
        );
        let (reply, rx) = mpsc::channel();
        let disposition = Arc::new(AtomicU8::new(0));
        self.shared
            .push_control_cmd(ControlCmd::SetSpecMode(SpecModeRequest {
                dynamic,
                reply,
                disposition: Arc::clone(&disposition),
            }))?;
        match rx.recv_timeout(Duration::from_secs(5)) {
            Ok(result) => result,
            Err(mpsc::RecvTimeoutError::Disconnected) => Err(anyhow::anyhow!(
                "coordinator exited during speculation mode request"
            )),
            Err(mpsc::RecvTimeoutError::Timeout) => {
                // A pending request is cancelled before any mutation; if already claimed,
                // finish the short CPU-only policy commit instead of reporting a false timeout.
                if disposition
                    .compare_exchange(0, 2, Ordering::AcqRel, Ordering::Acquire)
                    .is_ok()
                {
                    anyhow::bail!("speculation mode request timed out before application");
                }
                rx.recv()
                    .context("coordinator exited after claiming speculation mode request")?
            }
        }
    }
}
pub(super) fn queue_idle_spec_mode(
    shared: &SharedState,
    pending: &mut PendingControls,
    req: SpecModeRequest,
) {
    // Reject during overlapped dispatch rather than waiting indefinitely for an idle period.
    let busy = {
        let stats = shared.stats.read();
        stats.running_reqs != 0 || stats.waiting_reqs != 0
    };
    if shared.gpu_step_tokens.load(Ordering::Acquire) != 0
        || shared.lane_step_tokens.load(Ordering::Acquire) != 0
        || busy
    {
        req.fail("engine busy");
    } else {
        pending.spec_modes.push_back(req);
    }
}
pub(super) fn apply_idle_spec_modes(
    shared: &SharedState,
    scheduler: &mut ContinuousScheduler,
    pending: &mut PendingControls,
) {
    while let Some(req) = pending.spec_modes.pop_front() {
        // Hold the incoming lock across the check and apply; later admissions enter
        // the scheduler only after this generation's mode has been acknowledged.
        let incoming = shared.incoming.lock();
        if !incoming.is_empty()
            || shared.pending_http_admissions.load(Ordering::Acquire) != 0
            || shared.sleeping.load(Ordering::Acquire)
            || pending.has_pending()
        {
            req.fail("engine busy");
            continue;
        }
        if !req.claim() {
            continue;
        }
        let result = scheduler.change_idle_spec_mode(req.dynamic);
        if result.is_ok() {
            shared
                .spec_mode_override
                .store(if req.dynamic { 2 } else { 1 }, Ordering::Release);
        }
        let _ = req.reply.send(result);
        drop(incoming);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::engine::EngineStats;
    use onecat_kv::PagedKvPool;

    fn scheduler() -> ContinuousScheduler {
        ContinuousScheduler::new(
            PagedKvPool::new(64, 16, true),
            16,
            16,
            16,
            256,
            true,
            4,
            16,
            vec![0],
        )
        .with_spec_dynamic(true)
        .with_captured_spec_ks(vec![(1, vec![4, 2, 1]), (16, vec![4, 2, 1])])
    }

    fn request(dynamic: bool) -> (SpecModeRequest, mpsc::Receiver<Result<()>>) {
        let (reply, rx) = mpsc::channel();
        (
            SpecModeRequest {
                dynamic,
                reply,
                disposition: Arc::new(AtomicU8::new(0)),
            },
            rx,
        )
    }

    #[test]
    fn changes_only_at_idle_and_reports_actual_policy() {
        let shared = SharedState::new(EngineStats::default());
        let mut scheduler = scheduler();
        let mut pending = PendingControls::default();
        for (dynamic, mode) in [(false, 1), (true, 2)] {
            let (req, rx) = request(dynamic);
            queue_idle_spec_mode(&shared, &mut pending, req);
            apply_idle_spec_modes(&shared, &mut scheduler, &mut pending);
            assert!(rx.recv().expect("reply").is_ok());
            assert_eq!(shared.spec_mode_override.load(Ordering::Acquire), mode);
            assert_eq!(scheduler.dynamic_spec_enabled(), dynamic);
        }
    }

    #[test]
    fn rejects_inflight_and_pending_http_admission() {
        let shared = SharedState::new(EngineStats::default());
        let mut scheduler = scheduler();
        let mut pending = PendingControls::default();
        shared.gpu_step_tokens.store(1, Ordering::Release);
        let (req, rx) = request(false);
        queue_idle_spec_mode(&shared, &mut pending, req);
        assert!(rx.recv().expect("reply").is_err());
        shared.gpu_step_tokens.store(0, Ordering::Release);
        shared.pending_http_admissions.store(1, Ordering::Release);
        let (req, rx) = request(false);
        queue_idle_spec_mode(&shared, &mut pending, req);
        apply_idle_spec_modes(&shared, &mut scheduler, &mut pending);
        assert!(rx.recv().expect("reply").is_err());
        assert_eq!(shared.spec_mode_override.load(Ordering::Acquire), 0);
        assert!(scheduler.dynamic_spec_enabled());
    }
    #[test]
    fn cancelled_queued_mode_cannot_apply_late() {
        let shared = SharedState::new(EngineStats::default());
        let mut scheduler = scheduler();
        let mut pending = PendingControls::default();
        let (req, rx) = request(false);
        let disposition = Arc::clone(&req.disposition);
        queue_idle_spec_mode(&shared, &mut pending, req);
        assert!(
            disposition
                .compare_exchange(0, 2, Ordering::AcqRel, Ordering::Acquire)
                .is_ok()
        );
        apply_idle_spec_modes(&shared, &mut scheduler, &mut pending);
        assert!(rx.recv().is_err());
        assert!(scheduler.dynamic_spec_enabled());
        assert_eq!(shared.spec_mode_override.load(Ordering::Acquire), 0);
    }
}
