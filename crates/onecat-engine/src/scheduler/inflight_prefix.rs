// SPDX-License-Identifier: LicenseRef-MITNC-1.0
//! Cross-request In-Flight Prefix Sharing (Leader-Follower Co-Prefill).
//!
//! When multiple independent requests arrive concurrently with a long shared uncached prefix
//! (e.g., multi-agent coding sessions sharing a 10k-100k system/repo prefix), admitting all
//! of them simultaneously causes redundant prefill computation. This module attaches later
//! arrivals as followers of the active/lane/queued leader sharing the longest uncached prefix
//! within the same tenant (`lora_hash`) isolation domain, schedules a hybrid/recurrent fork
//! checkpoint at the shared split boundary when `hybrid_cache` is active, and enforces a
//! bounded wait timeout with automatic leader promotion on cancellation.

use std::time::Duration;

use crate::request::GenerateRequest;

use super::{ContinuousScheduler, WaitingRequest};

/// Minimum uncached shared prefix tokens required to coalesce an independent follower.
const MIN_INFLIGHT_SHARE_TOKENS: usize = 512;

/// Maximum time a cross-request follower waits on an in-flight leader before falling back
/// to independent admission (prevents starvation under extreme load).
pub(super) const INFLIGHT_SHARE_TIMEOUT: Duration = Duration::from_secs(15);

#[inline]
fn common_prefix_len(a: &[i32], b: &[i32]) -> usize {
    a.iter().zip(b.iter()).take_while(|(x, y)| x == y).count()
}

/// Recomputes `prefix_share_target_blocks` for a surviving follower when leader `A` cancels and
/// follower `B` is promoted to be the new leader. Returns `None` if `follower` and `new_leader`
/// no longer share at least `MIN_INFLIGHT_SHARE_TOKENS` aligned prefix tokens.
#[inline]
pub(super) fn recompute_promoted_share_blocks(
    follower_tokens: &[i32],
    new_leader_tokens: &[i32],
    bs: usize,
    mtp_next: usize,
) -> Option<usize> {
    if bs == 0 || follower_tokens.len() <= 1 || new_leader_tokens.len() <= 1 {
        return None;
    }
    let max_share = follower_tokens
        .len()
        .min(new_leader_tokens.len())
        .saturating_sub(1);
    let common = common_prefix_len(follower_tokens, new_leader_tokens)
        .saturating_sub(mtp_next)
        .min(max_share);
    let share_blocks = common / bs;
    if share_blocks * bs < MIN_INFLIGHT_SHARE_TOKENS {
        return None;
    }
    Some(share_blocks)
}

impl ContinuousScheduler {
    /// Finds an active prefilling, Mini-PD lane, or queued leader sharing a long uncached prefix
    /// with `req` in the same tenant (`lora_hash`) domain. Returns `(leader_id, share_target_blocks)`.
    pub(super) fn find_inflight_prefix_leader(
        &self,
        req: &GenerateRequest,
    ) -> Option<(u64, usize)> {
        if !self.inflight_prefix_share
            || !self.allow_prefix_reuse
            || req.prefix_leader_id.is_some()
            || !req.vision_images.is_empty()
        {
            return None;
        }
        let bs = self.kv_pool.block_size();
        let prompt_len = req.prompt_tokens.len();
        if bs == 0 || prompt_len < MIN_INFLIGHT_SHARE_TOKENS + 1 {
            return None;
        }
        let max_share_tokens = prompt_len - 1;
        let next = usize::from(self.mtp_prefix_next);
        let lora = req.lora_hash();

        let resident = self.peek_resident_hashes(&req.prompt_tokens, &req.vision_images, lora);
        let already_cached_blocks = self.peek_matched_prefix_blocks(&resident);

        let mut best: Option<(u64, usize)> = None;
        let mut consider = |peer_id: u64, peer_tokens: &[i32], peer_processed: usize| {
            let limit = max_share_tokens.min(peer_tokens.len().saturating_sub(1));
            let common = common_prefix_len(&req.prompt_tokens, peer_tokens)
                .saturating_sub(next)
                .min(limit);
            let share_blocks = common / bs;
            let share_end = share_blocks * bs;
            if share_blocks <= already_cached_blocks || peer_processed >= share_end {
                return;
            }
            let uncached_saved_tokens = (share_blocks - already_cached_blocks) * bs;
            if uncached_saved_tokens < MIN_INFLIGHT_SHARE_TOKENS {
                return;
            }
            if best.is_none_or(|(_, best_blk)| share_blocks > best_blk) {
                best = Some((peer_id, share_blocks));
            }
        };

        for seq in &self.running {
            if seq.req.vision_images.is_empty()
                && seq.req.lora_hash() == lora
                && !seq.req.cancel.is_cancelled()
                && !seq.req.tx.is_closed()
                && seq.prompt_processed < seq.req.prompt_tokens.len()
            {
                consider(seq.req.id, &seq.req.prompt_tokens, seq.prompt_processed);
            }
        }

        for job in &self.lane.jobs {
            if job.req.vision_images.is_empty()
                && job.req.lora_hash() == lora
                && !job.req.cancel.is_cancelled()
                && !job.req.tx.is_closed()
                && job.computed_tokens < job.target_lane_tokens
            {
                consider(job.req.id, &job.req.prompt_tokens, job.computed_tokens);
            }
        }

        for peer in &self.waiting {
            if peer.req.prefix_leader_id.is_none()
                && peer.req.vision_images.is_empty()
                && peer.req.lora_hash() == lora
                && !peer.req.cancel.is_cancelled()
                && !peer.req.tx.is_closed()
            {
                consider(peer.req.id, &peer.req.prompt_tokens, 0);
            }
        }

        best
    }

    /// Schedules a hybrid/recurrent fork checkpoint on an already-admitted (`running` or
    /// Mini-PD `lane.jobs`) leader at `target_blocks * block_size` so followers on hybrid models
    /// (GDN / SWA / recurrent) can restore both KV blocks and recurrent state at the split point.
    pub(super) fn schedule_inflight_leader_fork_checkpoint(
        &mut self,
        leader_id: u64,
        target_blocks: usize,
    ) {
        if self.hybrid_cache.is_none() {
            return;
        }
        let bs = self.kv_pool.block_size();
        let aligned = target_blocks.saturating_mul(bs);
        if bs == 0 || aligned < bs.saturating_mul(2) {
            return;
        }
        if let Some(peer) = self.running.iter_mut().find(|s| s.req.id == leader_id) {
            if peer.prompt_processed < aligned && aligned < peer.req.prompt_tokens.len() {
                if let Ok(p_idx) = peer.periodic_checkpoints.binary_search(&aligned) {
                    peer.periodic_checkpoints.remove(p_idx);
                }
                if peer.checkpoint_targets.binary_search(&aligned).is_err() {
                    peer.checkpoint_targets.push(aligned);
                    peer.checkpoint_targets.sort_unstable();
                }
                peer.split_checkpoints.add_fork(aligned);
            }
            return;
        }
        if let Some(job) = self.lane.jobs.iter_mut().find(|j| j.req.id == leader_id)
            && job.computed_tokens < aligned
            && aligned <= job.target_lane_tokens
        {
            if let Ok(p_idx) = job.periodic_checkpoints.binary_search(&aligned) {
                job.periodic_checkpoints.remove(p_idx);
            }
            if job.checkpoint_targets.binary_search(&aligned).is_err() {
                job.checkpoint_targets.push(aligned);
                job.checkpoint_targets.sort_unstable();
            }
            job.split_checkpoints.add_fork(aligned);
        }
    }

    /// Collects split boundaries for a newly admitted leader from any queued followers already
    /// waiting on `leader_id` in `self.waiting`, so hybrid models save a fork checkpoint at the
    /// exact block boundary where those followers will diverge.
    pub(super) fn collect_waiting_follower_split_boundaries(
        &self,
        leader_id: u64,
        bs: usize,
        splits: &mut Vec<usize>,
    ) {
        if bs == 0 {
            return;
        }
        let mut added = false;
        for w in &self.waiting {
            if w.req.prefix_leader_id == Some(leader_id)
                && let Some(target_blocks) = w.prefix_share_target_blocks
            {
                let aligned = target_blocks.saturating_mul(bs);
                if aligned >= bs.saturating_mul(2) {
                    splits.push(aligned);
                    added = true;
                }
            }
        }
        if added {
            splits.sort_unstable();
            splits.dedup();
        }
    }

    /// Promotes the first surviving follower when a co-prefill leader exits or cancels,
    /// recomputing each remaining cross-request follower's shared-block target against the
    /// promoted leader's prompt so followers never stall on an unreachable block target.
    pub(super) fn promote_prefix_leader_followers(&mut self, removed_id: u64) {
        let bs = self.kv_pool.block_size();
        let next = usize::from(self.mtp_prefix_next);
        let mut new_leader: Option<(u64, Vec<i32>)> = None;
        for w in &mut self.waiting {
            if w.req.prefix_leader_id != Some(removed_id) {
                continue;
            }
            if w.req.cancel.is_cancelled() || w.req.tx.is_closed() {
                w.req.prefix_leader_id = None;
                w.prefix_share_target_blocks = None;
                continue;
            }
            match &new_leader {
                None => {
                    new_leader = Some((w.req.id, w.req.prompt_tokens.clone()));
                    w.req.prefix_leader_id = None;
                    w.prefix_share_target_blocks = None;
                }
                Some((nl_id, nl_tokens)) => {
                    if w.prefix_share_target_blocks.is_some() {
                        if let Some(target_blocks) = recompute_promoted_share_blocks(
                            &w.req.prompt_tokens,
                            nl_tokens,
                            bs,
                            next,
                        ) {
                            w.req.prefix_leader_id = Some(*nl_id);
                            w.prefix_share_target_blocks = Some(target_blocks);
                        } else {
                            w.req.prefix_leader_id = None;
                            w.prefix_share_target_blocks = None;
                        }
                    } else {
                        w.req.prefix_leader_id = Some(*nl_id);
                    }
                }
            }
        }
    }

    #[inline]
    pub(super) fn inflight_follower_timed_out(w: &WaitingRequest) -> bool {
        w.prefix_share_target_blocks.is_some() && w.enqueued_at.elapsed() >= INFLIGHT_SHARE_TIMEOUT
    }
}

#[cfg(test)]
mod tests {
    use onecat_kv::PagedKvPool;
    use onecat_plan::SchedulerPolicyConfig;
    use tokio::sync::mpsc;

    use crate::request::{CancellationToken, GenerateRequest, SamplingParams, TokenOutput};
    use crate::scheduler::ContinuousScheduler;
    use crate::scheduler::lane::LaneJob;

    fn make_req(
        id: u64,
        prompt: Vec<i32>,
    ) -> (GenerateRequest, mpsc::UnboundedReceiver<TokenOutput>) {
        let (tx, rx) = mpsc::unbounded_channel();
        (
            GenerateRequest {
                id,
                prompt_tokens: prompt,
                sampling: SamplingParams {
                    max_tokens: 16,
                    ..Default::default()
                },
                tx,
                cancel: CancellationToken::new(),
                token_mask: None,
                vision_images: Vec::new(),
                mrope_positions: None,
                mrope_position_delta: 0,
                lora_adapter: None,
                prefix_leader_id: None,
            },
            rx,
        )
    }

    #[test]
    fn coalesces_independent_requests_with_shared_long_prefix() {
        let kv = PagedKvPool::new(512, 16, true);
        let mut sched = ContinuousScheduler::new(kv, 16, 16, 2048, 4096, true, 0, 8, vec![2]);

        let shared: Vec<i32> = (0..1024).collect();
        let mut p1 = shared.clone();
        p1.extend_from_slice(&[9001, 9002, 9003]);
        let mut p2 = shared.clone();
        p2.extend_from_slice(&[9101, 9102, 9103]);
        let p3: Vec<i32> = (5000..6024).collect();

        let (r1, _rx1) = make_req(1, p1);
        let (r2, _rx2) = make_req(2, p2);
        let (r3, _rx3) = make_req(3, p3);
        sched.enqueue(r1);
        sched.enqueue(r2);
        sched.enqueue(r3);

        assert_eq!(sched.waiting[0].req.prefix_leader_id, None);
        assert_eq!(sched.waiting[1].req.prefix_leader_id, Some(1));
        assert_eq!(sched.waiting[1].prefix_share_target_blocks, Some(64));
        // Disjoint prompt must NOT coalesce
        assert_eq!(sched.waiting[2].req.prefix_leader_id, None);
        assert_eq!(sched.waiting[2].prefix_share_target_blocks, None);
        assert!(sched.is_waiting_on_prefix_leader(&sched.waiting[1]));
    }

    #[test]
    fn promotes_follower_and_recomputes_target_blocks_against_new_leader() {
        let kv = PagedKvPool::new(512, 16, true);
        let mut sched = ContinuousScheduler::new(kv, 16, 16, 2048, 4096, true, 0, 8, vec![2]);

        // Leader A: 1024 shared tokens + tail
        let mut p_a: Vec<i32> = (0..1024).collect();
        p_a.push(9001);
        // Follower B: shares first 640 tokens (40 blocks) with A, then diverges
        let mut p_b: Vec<i32> = (0..640).collect();
        p_b.extend(2000..2100);
        // Follower C: shares all 1024 tokens with A (64 blocks), so only 640 tokens (40 blocks) with B
        let mut p_c: Vec<i32> = (0..1024).collect();
        p_c.push(9003);

        let (r_a, _rx_a) = make_req(1, p_a);
        let (r_b, _rx_b) = make_req(2, p_b);
        let (r_c, _rx_c) = make_req(3, p_c);
        sched.enqueue(r_a);
        sched.enqueue(r_b);
        sched.enqueue(r_c);

        assert_eq!(sched.waiting[1].req.prefix_leader_id, Some(1));
        assert_eq!(sched.waiting[1].prefix_share_target_blocks, Some(40));
        assert_eq!(sched.waiting[2].req.prefix_leader_id, Some(1));
        assert_eq!(sched.waiting[2].prefix_share_target_blocks, Some(64));

        // Cancel A -> promote B; C must shrink target from 64 down to 40 blocks
        sched.promote_prefix_leader_followers(1);
        assert_eq!(sched.waiting[1].req.prefix_leader_id, None);
        assert_eq!(sched.waiting[1].prefix_share_target_blocks, None);
        assert_eq!(sched.waiting[2].req.prefix_leader_id, Some(2));
        assert_eq!(sched.waiting[2].prefix_share_target_blocks, Some(40));
    }

    #[test]
    fn follower_unblocks_and_admits_once_leader_crosses_target_boundary() {
        let kv = PagedKvPool::new(512, 16, true);
        let mut sched = ContinuousScheduler::new(kv, 4, 16, 2048, 4096, true, 0, 8, vec![2]);

        let shared: Vec<i32> = (0..1024).collect();
        let mut p1 = shared.clone();
        p1.push(9001);
        let mut p2 = shared.clone();
        p2.push(9002);

        let (r1, _rx1) = make_req(1, p1);
        let (r2, _rx2) = make_req(2, p2);
        sched.enqueue(r1);
        sched.enqueue(r2);
        assert_eq!(sched.waiting[1].req.prefix_leader_id, Some(1));

        // Admit leader; follower stays queued while leader has not crossed 1024 tokens.
        sched.admit_waiting();
        assert_eq!(sched.running.len(), 1);
        assert_eq!(sched.waiting.len(), 1);
        assert!(sched.is_waiting_on_prefix_leader(&sched.waiting[0]));

        // Once leader crosses target boundary, follower unblocks and admits immediately.
        sched.running[0].prompt_processed = 1024;
        assert!(!sched.is_waiting_on_prefix_leader(&sched.waiting[0]));
        sched.admit_waiting();
        assert_eq!(sched.running.len(), 2);
        assert!(sched.waiting.is_empty());
    }

    #[test]
    fn finds_leader_in_mini_pd_prefill_lane() {
        let kv = PagedKvPool::new(512, 16, true);
        let mut sched = ContinuousScheduler::new(kv, 16, 16, 2048, 4096, true, 0, 8, vec![2]);

        let shared: Vec<i32> = (0..1024).collect();
        let mut p1 = shared.clone();
        p1.push(9001);
        let mut p2 = shared.clone();
        p2.push(9002);

        let (r1, _rx1) = make_req(1, p1);
        let target_lane_tokens = r1.prompt_tokens.len() - 1;
        sched.lane.jobs.push(LaneJob {
            req: r1,
            gdn_slot: 0,
            mtp_slot: -1,
            needs_gdn_reset: true,
            pending_gdn_restore: None,
            restored_prefix_hash: None,
            in_flight_pin_hash: None,
            in_flight_gdn_save: None,
            checkpoint_targets: Vec::new(),
            periodic_checkpoints: Vec::new(),
            split_checkpoints: Default::default(),
            computed_tokens: 0,
            target_lane_tokens,
            preempted_generated_tokens: Vec::new(),
            in_flight: true,
        });

        let (r2, _rx2) = make_req(2, p2);
        sched.enqueue(r2);
        assert_eq!(sched.waiting[0].req.prefix_leader_id, Some(1));
        assert_eq!(sched.waiting[0].prefix_share_target_blocks, Some(64));
        assert!(sched.is_waiting_on_prefix_leader(&sched.waiting[0]));
    }

    #[test]
    fn schedules_hybrid_fork_checkpoint_on_inflight_and_waiting_leaders() {
        let kv = PagedKvPool::new(512, 16, true);
        let mut sched = ContinuousScheduler::new(kv, 16, 16, 2048, 4096, true, 0, 8, vec![2])
            .with_hybrid_prefix_cache(16, 8);

        let shared: Vec<i32> = (0..1024).collect();
        let mut p1 = shared.clone();
        p1.push(9001);
        let mut p2 = shared.clone();
        p2.push(9002);
        let mut p3 = shared.clone();
        p3.push(9003);

        // Case 1: follower arrives while leader is still waiting -> admitted leader gets split fork
        let (r1, _rx1) = make_req(1, p1);
        let (r2, _rx2) = make_req(2, p2);
        sched.enqueue(r1);
        sched.enqueue(r2);
        sched.admit_waiting();
        assert_eq!(sched.running.len(), 1);
        assert!(sched.running[0].checkpoint_targets.contains(&1024));
        assert!(sched.running[0].split_checkpoints.is_fork(1024));

        // Case 2: follower arrives after leader is already running -> leader gets fork at 768
        let mut p4: Vec<i32> = (0..768).collect();
        p4.push(9004);
        let (r3, _rx3) = make_req(3, p3);
        let (r4, _rx4) = make_req(4, p4);
        sched.enqueue(r3);
        sched.enqueue(r4);
        assert!(sched.running[0].checkpoint_targets.contains(&768));
        assert!(sched.running[0].split_checkpoints.is_fork(768));
    }

    #[test]
    fn respects_scheduler_policy_config_disable() {
        let kv = PagedKvPool::new(512, 16, true);
        let cfg = SchedulerPolicyConfig {
            inflight_prefix_share: false,
            ..SchedulerPolicyConfig::default()
        };
        let mut sched = ContinuousScheduler::new(kv, 16, 16, 2048, 4096, true, 0, 8, vec![2])
            .with_scheduler_policy_config(&cfg);

        let shared: Vec<i32> = (0..1024).collect();
        let mut p1 = shared.clone();
        p1.push(9001);
        let mut p2 = shared.clone();
        p2.push(9002);
        let (r1, _rx1) = make_req(1, p1);
        let (r2, _rx2) = make_req(2, p2);
        sched.enqueue(r1);
        sched.enqueue(r2);

        assert_eq!(sched.waiting[1].req.prefix_leader_id, None);
        assert_eq!(sched.waiting[1].prefix_share_target_blocks, None);
    }
}
