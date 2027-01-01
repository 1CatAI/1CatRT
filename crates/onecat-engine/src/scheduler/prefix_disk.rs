// SPDX-License-Identifier: LicenseRef-MITNC-1.0
use super::*;
impl ContinuousScheduler {
    #[cfg(test)]
    pub(in super::super) fn register_admitted_prefix(
        &mut self,
        seq_id: u64,
        prompt_tokens: &[i32],
        images: &[VisionImageInput],
        tenant: u64,
    ) -> Result<AdmittedPrefixPlan> {
        self.register_prefix_mode(seq_id, prompt_tokens, images, tenant, true)
    }

    pub(in super::super) fn peek_matched_prefix_blocks(&self, resident: &[u64]) -> usize {
        if resident.is_empty() {
            return 0;
        }
        if let Some(ref hc) = self.hybrid_cache {
            let l2_st = self.l2_state_cache.as_ref();
            for m in (1..=resident.len()).rev() {
                let h = resident[m - 1];
                if hc.contains(h) || l2_st.is_some_and(|st| st.contains(h)) {
                    return m;
                }
            }
            0
        } else {
            resident.len()
        }
    }

    /// The longest prefix that reaches into HiCache and has its state on the host as well:
    /// `(blocks, hash)`. The state left the GPU either with its KV block (attached to the HiCache
    /// entry) or before it (`L2StateCache`).
    pub(super) fn host_state_boundary(&self, m: &PrefixL2Match) -> Option<(usize, u64)> {
        let l2 = self.kv_pool.hicache()?;
        let states = self.l2_state_cache.as_ref();
        (m.l1_blocks + 1..=m.total_blocks())
            .rev()
            .map(|blocks| (blocks, m.hashes[blocks - 1]))
            .find(|&(_, h)| l2.has_gdn_snapshot(h) || states.is_some_and(|st| st.contains(h)))
    }

    // Stage only whole rank cohorts with a complete terminal recurrent-state boundary.
    pub(super) fn try_disk_prefix(
        &mut self,
        seq_id: u64,
        prompt_tokens: &[i32],
        resident: usize,
        l2_gdn_hit: Option<(usize, u64)>,
        split_boundaries: &[usize],
    ) -> Result<Option<AdmittedPrefixPlan>> {
        let Some(disk) = self.prefix_disk.clone() else {
            return Ok(None);
        };
        let bs = self.kv_pool.block_size();
        let images = &[];
        let tenant = 0;
        let keys = self.admission_prefix_key(prompt_tokens, images, tenant, usize::MAX);
        let ids = disk.register_text(keys.as_slice(), prompt_tokens, bs, self.mtp_prefix_next);

        let min_end = l2_gdn_hit.map_or(resident, |(n, _)| n);
        if let Some(records) = disk.lookup(&ids, resident, min_end) {
            let end = resident + records.len();
            let cost = self
                .kv_pool
                .count_unpinned_prefix_blocks(&keys.as_slice()[..resident])
                + records.len();
            if cost < self.kv_pool.free_blocks() {
                // Register/pin L1 ancestors before allocating a destination state (which
                // may evict a state unit and its formerly unpinned ancestors).
                let matched =
                    self.register_kv_prefix(seq_id, prompt_tokens, images, tenant, resident)?;
                if matched.cached_blocks == resident
                    && let Some(slot) = self.alloc_restore_slot(None)
                {
                    let allocation = self.kv_pool.append_slots(seq_id, records.len() * bs);
                    self.sync_hybrid_evictions();
                    if allocation.is_ok() {
                        let dest = self
                            .kv_pool
                            .block_table(seq_id)
                            .and_then(|table| table.get(resident..end))
                            .ok_or_else(|| anyhow::anyhow!("incomplete GPU destination table"))?;
                        let stop = keys.as_slice()[end - 1];
                        let ops: Vec<_> = dest
                            .iter()
                            .zip(records)
                            .zip(&keys.as_slice()[resident..end])
                            .map(|((&dst, record), &hash)| HiCachePrefetchOp {
                                block_hash: hash,
                                l2_slot_id: usize::MAX,
                                dst_l1_block_id: dst as usize,
                                dst_gdn_snapshot_slot: (hash == stop).then_some(slot as usize),
                                disk: Some(record),
                            })
                            .collect();
                        // These same ops are dispatched BEFORE the model's forward step.
                        self.pending_hicache_prefetch.extend(ops);
                        self.kv_pool
                            .commit_prefix_keys(seq_id, &keys.as_slice()[..end]);
                        let cached = end * bs;
                        let (targets, periodic, splits) = self.plan_hybrid_checkpoints_for_prompt(
                            prompt_tokens,
                            bs,
                            cached,
                            split_boundaries,
                        );
                        let hc = self
                            .hybrid_cache
                            .as_mut()
                            .ok_or_else(|| anyhow::anyhow!("missing hybrid checkpoint pool"))?;
                        touch_resident_ancestors(hc, keys.as_slice(), end, bs);
                        hc.insert_checkpoint(stop, cached, HybridStateKind::GdnSlot(slot));
                        hc.pin(stop);
                        self.kv_pool.attach_state_anchor(stop);
                        self.sync_state_unit_evictions(true);
                        self.prefix_cache_hits += 1;
                        self.prefix_cache_hit_tokens += cached as u64;
                        return Ok(Some(AdmittedPrefixPlan {
                            cached_tokens: cached,
                            needs_gdn_reset: false,
                            pending_gdn_restore: Some((slot, stop)),
                            checkpoint_targets: targets,
                            periodic_checkpoints: periodic,
                            split_checkpoints: splits,
                        }));
                    }
                    self.recycle_gdn_slot_safe(slot);
                }
                self.kv_pool.free_sequence(seq_id);
                // Original peek can no longer be trusted after eviction during allocation.
                // Re-evaluate without a second disk attempt.
                self.rollback_prefix_lookup_stats(0, prompt_tokens.len());
                return self
                    .register_prefix_mode(seq_id, prompt_tokens, images, tenant, false)
                    .map(Some);
            }
        }

        Ok(None)
    }
}
