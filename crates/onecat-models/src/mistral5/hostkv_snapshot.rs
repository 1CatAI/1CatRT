// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors

//! Host KV prefix checkpoints of one Mistral5 rank: the GDP recurrent states and the
//! INT8 DSA index rows of the trunk layers. Native MTP stays on its own FP16 arena and
//! is not part of a checkpoint.

use std::sync::Arc;

use anyhow::{Context, Result, ensure};
use onecat_hostkv::snapshot::CopyResult;
use onecat_ops::{DeviceBuffer, DeviceMutPtr, OnecatStream, Session};

use super::Mistral5Rank;
use super::types::Mistral5Shared;
use crate::hostkv_snapshot::{self, SnapshotSource, StatePiece};
use crate::{
    HostKvSnapshotBatch, HostKvSnapshotConfig, HostKvSnapshotLayout, HostKvSnapshotReply,
    HostKvSnapshotRunner,
};

/// One buffer holding a fixed-size part of every slot. GDN recurrent states
/// live in the physical slot behind a snapshot, as `map_logical_slots_to_phys`
/// writes them.
#[derive(Clone, Copy, Debug)]
struct StatePart {
    base: DeviceMutPtr,
    slot_bytes: usize,
    slots: usize,
}

impl StatePart {
    fn of(buf: &DeviceBuffer, slot_bytes: usize) -> Self {
        Self {
            base: DeviceMutPtr::from_buf(buf),
            slot_bytes,
            slots: buf.len().checked_div(slot_bytes).unwrap_or(0),
        }
    }

    fn at(&self, logical: usize, physical: usize) -> Result<StatePiece> {
        let slot = physical;
        ensure!(
            slot < self.slots,
            "Host KV snapshot slot {slot} (logical {logical}) exceeds a state buffer of {} slots",
            self.slots
        );
        Ok(StatePiece {
            gpu: Some(self.base.byte_add(slot * self.slot_bytes)),
            bytes: self.slot_bytes,
        })
    }
}

/// Keeps every GPU range alive for the copy threads.
struct Mistral5SnapshotSource {
    shared: Arc<Mistral5Shared>,
    parts: Vec<StatePart>,
    index: Vec<DeviceMutPtr>,
    layout: HostKvSnapshotLayout,
}

impl Mistral5Rank {
    fn hostkv_snapshot_source(&self) -> Result<Mistral5SnapshotSource> {
        let sh = &self.shared;
        ensure!(
            sh.dsa_kv.layers.len() == sh.num_dsa_layers,
            "Host KV snapshots need the index cache of every trunk DSA layer"
        );
        let gdn = &sh.gdn_pool;
        let mut parts = Vec::new();
        for layer in &gdn.layers {
            for (buf, bytes) in [
                (&layer.conv_state, gdn.conv_slot_bytes),
                (&layer.ssm_state, gdn.ssm_slot_bytes),
            ] {
                parts.push(StatePart::of(buf, bytes));
            }
        }
        parts.retain(|part| part.slot_bytes != 0);
        if parts.is_empty() {
            anyhow::bail!("Host KV snapshots need a non-empty GDP state");
        }
        // Bytes one block's index row occupies on this rank: `[idx_k | idx_s]`.
        let width = sh.dsa_kv.idx_k_bytes_per_block + sh.dsa_kv.idx_s_bytes_per_block;
        let usable = sh
            .dsa_kv
            .usable_virtual_blocks
            .div_ceil(sh.dsa_kv.dcp_size.max(1));
        ensure!(
            width != 0
                && usable > 0
                && sh.dsa_kv
                    .layers
                    .iter()
                    .all(|l| l.idx_cache.len() / width > usable),
            "Host KV snapshot index buffers are smaller than the block pool"
        );
        let index: Vec<_> = sh
            .dsa_kv
            .layers
            .iter()
            .map(|l| DeviceMutPtr::from_buf(&l.idx_cache))
            .collect();
        Ok(Mistral5SnapshotSource {
            layout: HostKvSnapshotLayout {
                state_bytes: parts.iter().map(|part| part.slot_bytes).sum::<usize>(),
                draft_window_pages: 0,
                index_layers: index.len(),
                index_block_bytes_per_layer: width,
                index_page_bytes: index.len() * width,
            },
            index,
            parts,
            shared: sh.clone(),
        })
    }
}

impl SnapshotSource<DeviceMutPtr> for Mistral5SnapshotSource {
    fn layout(&self) -> HostKvSnapshotLayout {
        self.layout
    }

    /// Index buffers hold one row per physical block this rank owns; `usable` is the
    /// virtual block count of one rank's share.
    fn index(&self) -> (&[DeviceMutPtr], usize) {
        let usable = self
            .shared
            .dsa_kv
            .usable_virtual_blocks
            .div_ceil(self.shared.dsa_kv.dcp_size.max(1));
        (&self.index, usable)
    }

    fn state_parts(&self, slot: i32, _draft_blocks: &[i32]) -> CopyResult<Vec<StatePiece>> {
        let gdn = &self.shared.gdn_pool;
        let logical = usize::try_from(slot).context("negative Host KV snapshot slot")?;
        if !(gdn.usable_slots + 1..gdn.total_slots).contains(&logical) {
            return Err(format!("slot {slot} is not a prefix snapshot slot").into());
        }
        let physical = gdn.translate_slot(slot);
        if physical <= gdn.phys_dummy_slot {
            return Err(format!("snapshot slot {slot} maps outside the prefix pool").into());
        }
        self.parts
            .iter()
            .map(|part| part.at(logical, physical as usize))
            .collect::<Result<Vec<_>>>()
            .map_err(Into::into)
    }

    fn mapped_range(
        &self,
        layer: usize,
        range: std::ops::Range<usize>,
        visit: &mut dyn FnMut(&mut [u8]),
    ) -> CopyResult<()> {
        Ok(self
            .shared
            .hostkv
            .as_ref()
            .context("missing Host KV mapping")?
            .mapped_range(layer, range, visit)?)
    }

    fn host_state(&self, _slot: i32) -> Vec<u8> {
        Vec::new()
    }

    fn set_host_state(&self, _slot: i32, _state: &[u8]) -> CopyResult<()> {
        Ok(())
    }
}

impl HostKvSnapshotRunner for Mistral5Rank {
    fn layout(&self) -> Result<HostKvSnapshotLayout> {
        Ok(self.hostkv_snapshot_source()?.layout)
    }

    fn start(&mut self, sess: &Session, cfg: HostKvSnapshotConfig) -> Result<()> {
        ensure!(
            self.hostkv_snapshots.is_none(),
            "Host KV snapshots already run on this rank"
        );
        let source = Arc::new(self.hostkv_snapshot_source()?);
        self.hostkv_snapshots = Some(hostkv_snapshot::on_device(sess, source, cfg)?);
        Ok(())
    }

    fn submit(
        &mut self,
        sess: &Session,
        mut batch: HostKvSnapshotBatch,
        ready: OnecatStream,
        reply: HostKvSnapshotReply,
    ) {
        // Only a block's DCP owner keeps its index row, at a `dcp`-th of the global
        // block number; the coordinator lists every global block on every rank.
        let (dcp, rank) = (self.shared.dcp_size.max(1), self.shared.dcp_rank);
        if dcp > 1 {
            batch
                .indices
                .retain(|&(block, _)| block >= 0 && (block as usize) % dcp == rank);
            for entry in &mut batch.indices {
                entry.0 /= dcp as i32;
            }
        }
        hostkv_snapshot::submit_after(self.hostkv_snapshots.as_ref(), sess, batch, ready, reply);
    }

    fn cancel(&self, batch_id: u64) {
        if let Some(io) = &self.hostkv_snapshots {
            io.cancel(batch_id);
        }
    }

    fn remove(&self, ids: &[u64]) {
        if let Some(io) = &self.hostkv_snapshots {
            io.remove(ids);
        }
    }

    fn stop(&mut self) -> Result<()> {
        self.hostkv_snapshots.take().map_or(Ok(()), |mut io| {
            io.close().map_err(anyhow::Error::from_boxed)
        })
    }
}
