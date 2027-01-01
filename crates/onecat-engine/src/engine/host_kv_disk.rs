// SPDX-License-Identifier: LicenseRef-MITNC-1.0
use super::*;

impl RankHiCacheHost {
    pub(in super::super) fn configure_disk(
        host: &mut Option<Self>,
        ctx: &super::super::rank_worker_init::RankCtx,
    ) -> Result<()> {
        if let Some(cfg) = &ctx.config.prefix_disk {
            host.as_mut()
                .context("disk prefix tier requires a real L2 KV slab; increase --hicache-gb")?
                .attach_disk(ctx, cfg)?;
        }
        Ok(())
    }
    /// Fail closed when the pack cannot provide a rank-complete, byte-identical snapshot.
    pub(in super::super) fn attach_disk(
        &mut self,
        ctx: &super::super::rank_worker_init::RankCtx,
        cfg: &onecat_plan::config::PrefixDiskConfig,
    ) -> Result<()> {
        use std::io::Write;
        use std::os::unix::fs::MetadataExt;
        anyhow::ensure!(
            ctx.plan.supports_tp2_disk_prefix()
                && ctx.world_size == 2
                && self.replica_group_size == 1
                && ctx.plan.enable_prefix_cache
                && self.gdn_slot_bytes > 0
                && self.max_gdn_host_bufs > 0,
            "unsupported disk cache topology: requires normal Qwen4 MoE TP2/DCP1, complete state/physical L2 on both ranks"
        );
        let mut disk = ctx.shared_host_kv.disk.lock();
        if disk.is_none() {
            let mut fingerprint = Vec::new();
            writeln!(
                &mut fingerprint,
                "format=1; rev={:?} layout={:?}/{:?}; kv={}; state={}; block={}; rope={:?}; mtp={}; spec={:?}; qsa={:?}; devices={:?}",
                cfg.revision,
                ctx.model_cfg.family,
                ctx.plan.kv_codec,
                self.kv_block_bytes,
                self.gdn_slot_bytes,
                ctx.plan.block_size,
                ctx.plan.qwen4_rope,
                ctx.plan.mtp_steps,
                ctx.plan.accel.spec.policy,
                ctx.plan.scheduler.qsa_index,
                ctx.plan.devices
            )?;
            let mut paths = vec![
                std::env::current_exe()?,
                ctx.config.model_path.join("config.json"),
            ];
            for entry in std::fs::read_dir(&ctx.config.pack_dir)? {
                let path = entry?.path();
                if std::fs::metadata(&path)?.is_file() {
                    paths.push(path);
                }
            }
            paths.sort();
            paths.dedup();
            for path in paths {
                let m = std::fs::metadata(&path)?;
                writeln!(
                    &mut fingerprint,
                    "{:?}:{}:{}:{}:{}:{}",
                    path,
                    m.dev(),
                    m.ino(),
                    m.len(),
                    m.ctime(),
                    m.ctime_nsec()
                )?;
            }
            let ns = onecat_kv::disk_tier::fingerprint(&fingerprint);
            let capacity =
                (ctx.plan.scheduler.topology.l3_nvme_gb as f64 * ((1u64 << 30) as f64)) as u64;
            *disk = Some(Arc::new(onecat_kv::disk_tier::DiskTier::open_with_profile(
                &cfg.directory,
                capacity,
                ns,
                ctx.world_size,
                self.kv_block_bytes,
                self.gdn_slot_bytes,
                match cfg.medium {
                    onecat_plan::config::PrefixDiskMedium::Ssd => {
                        onecat_kv::file_prefix_store::IoProfile::Ssd
                    }
                    onecat_plan::config::PrefixDiskMedium::Optane => {
                        onecat_kv::file_prefix_store::IoProfile::Optane
                    }
                },
            )?));
        }
        let tier = disk.as_ref().context("disk tier unavailable")?;
        anyhow::ensure!(
            tier.layout_is(ctx.world_size, self.kv_block_bytes, self.gdn_slot_bytes),
            "asymmetric rank layout; refusing disk reuse"
        );
        // Reuse a bounded, CUDA-pinned bounce buffer; disk reads never DMA from a pageable Vec.
        self.disk_stage = Some(PinnedBuf::<u8>::zeroed(
            (8usize << 20)
                .max(self.kv_block_bytes)
                .max(self.gdn_slot_bytes),
        )?);
        self.disk = Some((ctx.rank, tier.clone()));
        Ok(())
    }
}

impl RankHiCacheHost {
    pub(super) fn capture_disk_evicts(&mut self, evict_ops: &[HiCacheEvictOp]) -> Result<()> {
        if let Some((rank, tier)) = &self.disk
            && !evict_ops.is_empty()
        {
            self.dma_stream.sync()?;
            self.disk_capture_epoch = self.disk_capture_epoch.wrapping_add(1);
            let cohort = onecat_kv::disk_tier::CaptureCohort::KvEviction(self.disk_capture_epoch);
            let mut owners = std::collections::HashMap::new();
            let mut ambiguous = std::collections::HashSet::new();
            for op in evict_ops {
                if op.l1_block_id != onecat_kv::HICACHE_DROP_GDN_ONLY_L1_BLOCK
                    && owners
                        .insert(op.l2_slot_id, op.block_hash)
                        .is_some_and(|old| old != op.block_hash)
                {
                    ambiguous.insert(op.l2_slot_id);
                }
            }
            let mut ordered: Vec<_> = evict_ops.iter().collect();
            ordered.sort_by_cached_key(|op| tier.capture_priority(op.block_hash));
            for op in ordered {
                if ambiguous.contains(&op.l2_slot_id) {
                    continue;
                }
                if op.l1_block_id == onecat_kv::HICACHE_DROP_GDN_ONLY_L1_BLOCK {
                    continue;
                }
                // SKIP_KV means exact KV already resides in this slot. Retry it
                // alongside the newly materialized state checkpoint.
                let base = op.l2_slot_id * self.kv_block_bytes;
                tier.capture_at(
                    *rank,
                    op.block_hash,
                    onecat_kv::file_prefix_store::Payload::Kv,
                    &self.kv_slab.as_slice()[base..base + self.kv_block_bytes],
                    cohort,
                );
                if (op.gdn_snapshot_slot.is_some() || op.src_state_slab_slot.is_some())
                    && let Some(buf) = self.gdn_bufs.get_mut(&op.l2_slot_id)
                {
                    tier.capture_at(
                        *rank,
                        op.block_hash,
                        onecat_kv::file_prefix_store::Payload::Boundary,
                        buf.as_mut_slice(),
                        cohort,
                    );
                }
            }
        }
        Ok(())
    }
}

impl RankHiCacheHost {
    /// Complete all disk promotions before forwarding the batch; never hand a transient pointer to CUDA.
    pub(super) fn restore_disk(
        &mut self,
        runner: &dyn ModelRunner,
        ops: &[HiCachePrefetchOp],
    ) -> Result<()> {
        if !ops.iter().any(|op| op.disk.is_some()) {
            return Ok(());
        }
        let (rank, tier) = self
            .disk
            .as_ref()
            .context("disk restore without backing tier")?;
        let stage = self
            .disk_stage
            .as_mut()
            .context("missing pinned disk staging")?;
        let block = self.kv_block_bytes;
        let portions = stage.len() / block;
        let ops: Vec<_> = ops
            .iter()
            .filter_map(|op| op.disk.as_ref().map(|record| (op, record)))
            .collect();
        let dma = self.dma_stream.raw();
        for chunk in ops.chunks(portions) {
            let mut addrs = Vec::with_capacity(chunk.len());
            for (i, (op, b)) in chunk.iter().enumerate() {
                let data = b.kv.get(*rank).context("missing rank KV")?;
                anyhow::ensure!(data.len() == block, "rank KV length changed");
                stage.as_mut_slice()[i * block..(i + 1) * block].copy_from_slice(data);
                addrs.push((stage.as_host_ptr().byte_add(i * block), op.dst_l1_block_id));
            }
            runner.prefetch_kv_blocks_batch_from_host_async(&addrs, dma, &self.dma_done_ev)?;
            self.dma_stream.sync()?;
            tier.record_completed_dma(*rank, chunk.len() as u64, 0);
        }
        for (op, b) in ops {
            if let Some(slot) = op.dst_gdn_snapshot_slot {
                let data = b
                    .boundary
                    .as_ref()
                    .and_then(|v| v.get(*rank))
                    .context("missing rank boundary")?;
                anyhow::ensure!(
                    data.len() == self.gdn_slot_bytes,
                    "rank boundary length changed"
                );
                stage.as_mut_slice()[..data.len()].copy_from_slice(data);
                runner.prefetch_gdn_slot_from_host_async(
                    stage.as_host_ptr(),
                    slot,
                    dma,
                    &self.dma_done_ev,
                )?;
                self.dma_stream.sync()?;
                tier.record_completed_dma(*rank, 0, 1);
            }
        }
        Ok(())
    }
}
