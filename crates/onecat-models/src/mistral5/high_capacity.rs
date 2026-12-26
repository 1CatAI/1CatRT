// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
//! Loads a Mistral 5 rank on the high-capacity host KV.
//!
//! The plan fixes the active blocks, borrowable slots and windows for all ranks before any
//! runner is built. [`measure_hostkv_rank`] supplies the memory of one rank for that decision.
//! The runner then allocates what the plan says. The native arenas keep geometry and block
//! numbers but no pages, and only the GPU snapshot slots depend on the memory of this rank.
//!
//! Mistral 5 keeps its native FP16 MTP KV in its own arena: the host history only carries the
//! trunk DSA layers and the GDP recurrent states.

use anyhow::{Context, Result, ensure};
use onecat_ops::{OnecatStream, Session};
use onecat_plan::mistral5_config::{estimate_mistral5_scratch_bytes, mistral5_gdp_slot_bytes_per_rank};
use onecat_plan::{EngineConfig, HostKvBudget, ModelConfig, SM70ExecutionPlan, SpecAccelPolicy};
use onecat_weights::WeightArena;
use tracing::info;

use crate::blocks::gdn_pool::prefix_slots_with_ratio;
use crate::blocks::resolve_max_batch;
use crate::hostkv_active::HostKvDevice;
use crate::hostkv_pool::HostKvPoolShape;

use super::prefill_lane::MAX_LANE_SEQS;

#[cfg(test)]
#[path = "high_capacity_tests.rs"]
mod tests;

/// Snapshot slots every rank keeps on the GPU. The plan charges the first one.
const FIRST_SNAPSHOT_SLOTS: usize = 1;
/// Pages one query row may read, its own tail included.
const ROW_PAGES: usize = 129;
/// Driver allocations that may appear between the measurement and the runner. The safety
/// margin within the native headroom covers them.
const LOAD_DRIFT_BYTES: usize = 32 << 20;
const GIB: u64 = 1 << 30;
const MIB: usize = 1 << 20;

/// Memory of one loaded rank, in the terms of `onecat_plan::HostKvResources`.
pub use crate::qwen4_moe::HostKvRankMemory;

/// Measures a rank after `WeightArena::load_rank` and before its runner exists. The caller
/// collects all ranks, fits the common plan once and builds every runner from the result.
pub fn measure_hostkv_rank(
    sess: &Session,
    arena: &WeightArena,
    model_cfg: &ModelConfig,
    plan: &SM70ExecutionPlan,
) -> Result<HostKvRankMemory> {
    selected(plan)?;
    let has_mtp = has_mtp(arena, plan);
    let free = free_vram(sess)?;
    let arena_bytes = arena.manifest.arena_bytes as usize;
    let room = hostkv_room(plan, arena_bytes, model_cfg, has_mtp, free);
    let device_bytes_without_lane = if plan.prefill_lane.enabled {
        hostkv_room(&main_only(plan), arena_bytes, model_cfg, has_mtp, free)
    } else {
        room
    };
    let slot = gdn_slot(model_cfg, plan) as u64;
    Ok(HostKvRankMemory {
        device_bytes: room as u64,
        device_bytes_without_lane: device_bytes_without_lane as u64,
        checkpoint_bytes: slot,
        gpu_slot_bytes: slot,
    })
}

/// `plan` as its runner sees it once the Lane was dropped.
fn main_only(plan: &SM70ExecutionPlan) -> SM70ExecutionPlan {
    let mut plan = plan.clone();
    plan.prefill_lane.disable("measuring without the Lane");
    plan
}

fn selected(plan: &SM70ExecutionPlan) -> Result<&HostKvBudget> {
    plan.high_capacity
        .as_ref()
        .context("the plan does not select the high-capacity host KV")
}

fn free_vram(sess: &Session) -> Result<usize> {
    let info = onecat_ops::runtime::device_query(sess.device_id())
        .context("host KV needs the free memory of the device")?;
    Ok(info.free_vram_bytes as usize)
}

/// Native MTP layers of the pack, as `weights::load_mtp_weights` decides.
fn has_mtp(arena: &WeightArena, plan: &SM70ExecutionPlan) -> bool {
    plan.mtp_steps > 0
        && plan.accel.spec.policy != SpecAccelPolicy::DFlash2Parallel
        && arena.has("mtp.eh_proj.weight")
        && arena.has("mtp.layers.0.attention.wq.weight")
}

fn gdn_slot(model_cfg: &ModelConfig, plan: &SM70ExecutionPlan) -> usize {
    mistral5_gdp_slot_bytes_per_rank(model_cfg, plan.tp_size.max(1)) as usize
}

fn spec_cap(plan: &SM70ExecutionPlan) -> usize {
    if plan.vram.total_vram_bytes >= 24 * GIB {
        64
    } else {
        32
    }
}

/// Per-rank bytes of the index row width, per global block, on the DCP owner.
fn index_row_bytes(model_cfg: &ModelConfig, plan: &SM70ExecutionPlan) -> usize {
    let dsa_hd = dsa_head_dim(model_cfg);
    let idx_w = dsa_hd + (dsa_hd / 64).max(1) * 4;
    (plan.block_size.max(1) * idx_w).div_ceil(plan.dcp_size.max(1))
}

fn dsa_head_dim(model_cfg: &ModelConfig) -> usize {
    if model_cfg.dsa_head_dim > 0 {
        model_cfg.dsa_head_dim.max(64)
    } else {
        128
    }
}

/// Post-KV physical headroom of the native budget (`qwen4_moe/buffers.rs`:
/// `post_kv_physical_headroom_bytes`), with Mistral 5 layer dimensions. The DSA indexer
/// counts as a QSA indexer of 128 dimensions.
fn post_kv_headroom(model_cfg: &ModelConfig, plan: &SM70ExecutionPlan) -> usize {
    let tp = plan.tp_size.max(1);
    let h = model_cfg.hidden_size;
    let num_gdn = model_cfg.num_gdn_layers();
    let num_kv = model_cfg.num_kv_layers();
    let gdn_k = (model_cfg.linear_num_key_heads / tp).max(1);
    let gdn_v = (model_cfg.linear_num_value_heads / tp).max(1);
    let gdn_qkv = 2 * gdn_k * model_cfg.linear_key_head_dim
        + gdn_v * model_cfg.linear_value_head_dim;
    let gdn_v_dim = gdn_v * model_cfg.linear_value_head_dim;
    let gdn_m8 = num_gdn * ((gdn_qkv + 2 * gdn_v_dim) * h + 128 * 1024);
    let q_dim = (model_cfg.num_attention_heads / tp).max(1) * model_cfg.head_dim;
    let kv_dim = (model_cfg.num_key_value_heads / tp).max(1) * model_cfg.head_dim;
    let idx_dim = dsa_head_dim(model_cfg) * 2;
    let attn_m8 = num_kv * ((3 * q_dim + 2 * kv_dim + idx_dim) * h + 128 * 1024);
    let sw_pack = (num_kv + num_gdn) * (4 / tp).clamp(1, 4) * MIB;
    let total = plan.vram.total_vram_bytes;
    let safety = if total > 0 && total < 24 * GIB {
        768 * MIB
    } else {
        384 * MIB
    };
    gdn_m8 + attn_m8 + sw_pack + 280 * MIB + safety
}

/// What `free` leaves for the Host KV layout. Mirrors the percentage/native budget of
/// `estimate_qwen4_base` for Mistral 5, whose snapshot state costs one GDP slot and no
/// raw-K, PLE or draft bytes.
fn hostkv_room(
    plan: &SM70ExecutionPlan,
    arena_bytes: usize,
    model_cfg: &ModelConfig,
    has_mtp: bool,
    free: usize,
) -> usize {
    let tp = plan.tp_size.max(1);
    let dcp = plan.dcp_size.max(1);
    let max_batch = resolve_max_batch(plan);
    let mtp_steps = if has_mtp && plan.mtp_steps > 0 {
        plan.mtp_steps.clamp(1, 5)
    } else {
        0
    };
    let spec_max_batch = if mtp_steps > 0 {
        max_batch.clamp(1, spec_cap(plan))
    } else {
        0
    };
    let slot = gdn_slot(model_cfg, plan);
    let phys_gdn_no_lane = if mtp_steps > 0 {
        max_batch + 4 + spec_max_batch * (mtp_steps + 1)
    } else {
        max_batch + 4
    };
    let base_gdn_no_lane = (phys_gdn_no_lane + 1).saturating_mul(slot);
    let (lane_slots, lane_reserve) = if plan.prefill_lane.enabled {
        (
            plan.prefill_lane.max_concurrent_jobs,
            plan.prefill_lane.estimated_vram_reserve_bytes,
        )
    } else {
        (0, 0)
    };
    let max_step_tokens = plan
        .prefill_chunk
        .max(max_batch)
        .max(spec_max_batch * (mtp_steps + 1))
        .max(256);
    let mtp_kv_l = if mtp_steps > 0 {
        model_cfg.mtp_num_hidden_layers.max(1)
    } else {
        0
    };
    let usable = plan
        .vram
        .usable_vram_bytes
        .min(
            arena_bytes
                .saturating_add(free.saturating_sub(post_kv_headroom(model_cfg, plan)))
                as u64,
        ) as usize;
    let weights = (arena_bytes as u64).max(plan.vram.estimated_weights_bytes) as usize;
    let cfg = EngineConfig {
        tp_size: tp,
        ..EngineConfig::default()
    };
    let scratch = estimate_mistral5_scratch_bytes(
        &cfg,
        model_cfg,
        (dcp, max_step_tokens, max_batch, mtp_steps),
        mtp_kv_l,
        plan.vram.usable_vram_bytes.saturating_sub(plan.vram.estimated_weights_bytes),
    ) as usize;
    usable
        .saturating_sub(weights)
        .saturating_sub(base_gdn_no_lane)
        .saturating_sub(lane_slots.saturating_mul(slot))
        .saturating_sub(slot)
        .saturating_sub(scratch)
        .saturating_sub(lane_reserve)
}

/// Everything decided before the first allocation of a runner on host KV.
pub(super) struct HostKvLoad {
    shape: HostKvPoolShape,
    /// Active blocks of all ranks without the dummy.
    pub(super) blocks: usize,
    host_pages: usize,
    max_seqs: usize,
    snapshot_slots: usize,
    pub(super) snapshot_gdn_bytes: usize,
}

impl HostKvLoad {
    /// `None` unless the plan selects host KV.
    pub(super) fn resolve(
        sess: &Session,
        arena: &WeightArena,
        model_cfg: &ModelConfig,
        plan: &SM70ExecutionPlan,
        rank: usize,
    ) -> Result<Option<Self>> {
        if plan.high_capacity.is_none() {
            return Ok(None);
        }
        ensure!(
            plan.enable_prefix_cache && !plan.host_kv.active_sparse_enabled(),
            "host KV needs the prefix cache and excludes the tiered KV backend"
        );
        let has_mtp = has_mtp(arena, plan);
        let shape = pool_shape(plan, rank, model_cfg, has_mtp)?;
        let arena_bytes = arena.manifest.arena_bytes as usize;
        let room = hostkv_room(plan, arena_bytes, model_cfg, has_mtp, free_vram(sess)?);
        Self::new(plan, rank, model_cfg, shape, room).map(Some)
    }

    /// `room` is this rank's [`HostKvRankMemory::device_bytes`].
    fn new(
        plan: &SM70ExecutionPlan,
        rank: usize,
        model_cfg: &ModelConfig,
        shape: HostKvPoolShape,
        room: usize,
    ) -> Result<Self> {
        let budget = selected(plan)?;
        let slot = gdn_slot(model_cfg, plan);
        let charge = budget.device_bytes_per_rank as usize;
        let with_margin = room.saturating_add(LOAD_DRIFT_BYTES);
        ensure!(
            with_margin >= charge,
            "host KV: the plan needs {charge} B on rank {rank}, only {room} B are left after \
             its weights and native state. Fit the plan to all loaded ranks first"
        );
        // Let the pool absorb small driver allocations only up to the reserved sources.
        let reserved = budget.extra_snapshot_bytes_per_rank as usize;
        let pool_floor = if reserved > 0 && with_margin - charge >= reserved {
            let extra = plan
                .prefix_state
                .l1_gpu_slots
                .saturating_sub(FIRST_SNAPSHOT_SLOTS)
                .saturating_mul(slot);
            charge.min(room.saturating_sub(extra))
        } else {
            charge
        };
        let max_batch = resolve_max_batch(plan);
        let (spare_slots, _) = prefix_slots_with_ratio(
            true,
            1,
            slot,
            0,
            room.saturating_add(slot),
            max_batch,
            pool_floor,
            plan.scheduler.prefix_state_vram_ratio,
        );
        let snapshot_slots = spare_slots.max(FIRST_SNAPSHOT_SLOTS);
        if snapshot_slots < plan.prefix_state.l1_gpu_slots {
            tracing::warn!(
                rank,
                planned = plan.prefix_state.l1_gpu_slots,
                snapshot_slots,
                "host KV: less room for checkpoint sources after the rank fit"
            );
        }
        Ok(Self {
            shape,
            blocks: budget.blocks,
            host_pages: budget.host_pages,
            max_seqs: max_batch.max(if shape.lane { MAX_LANE_SEQS } else { 1 }),
            snapshot_slots,
            snapshot_gdn_bytes: snapshot_slots * slot,
        })
    }

    /// Allocates the pool shared by both paths, and block numbers without native pages.
    pub(super) fn place(&self, sess: &Session, stream: OnecatStream) -> Result<HostKvDevice> {
        let device = HostKvDevice::new(
            sess,
            self.shape,
            self.blocks,
            self.host_pages,
            self.max_seqs,
            stream,
        )?;
        info!(
            blocks = self.blocks,
            host_pages = self.host_pages,
            decode_slots = self.shape.decode_slots,
            extra_slots = self.shape.extra_slots,
            lane = self.shape.lane,
            snapshot_slots = self.snapshot_slots,
            "allocated Mistral 5 high-capacity host KV"
        );
        Ok(device)
    }
}

/// The pool the plan charged, once the loaded weights match that charge.
fn pool_shape(
    plan: &SM70ExecutionPlan,
    rank: usize,
    model_cfg: &ModelConfig,
    has_mtp: bool,
) -> Result<HostKvPoolShape> {
    let budget = selected(plan)?;
    let layout = budget
        .layout()
        .context("host KV needs the live layout of the plan")?;
    let geometry = &layout.geometry;
    let page = &geometry.page;
    let tp = plan.tp_size.max(1);
    let block_size = plan.block_size.max(1);
    let local_kv_heads = if model_cfg.num_key_value_heads >= tp {
        model_cfg.num_key_value_heads / tp
    } else {
        model_cfg.num_key_value_heads
    }
    .max(1);
    let rows = block_size * local_kv_heads;
    let page_data_bytes = rows * model_cfg.head_dim * plan.kv_codec.bytes_per_elem_x2() / 2;
    let page_scale_bytes = if plan.kv_codec.has_scales() {
        rows * 4
    } else {
        0
    };
    let index_bytes = index_row_bytes(model_cfg, plan);
    let planned = [
        geometry.main_layers,
        geometry.draft.mtp_layers(),
        page.tokens,
        page.data,
        page.scale,
        geometry.index.0,
    ];
    let loaded = [
        model_cfg.num_kv_layers(),
        0,
        block_size,
        page_data_bytes,
        page_scale_bytes,
        index_bytes,
    ]
    .map(|n| n as u64);
    ensure!(
        planned == loaded,
        "host KV: the plan charged [main layers, MTP layers, page tokens, data, scale, index \
         bytes] = {planned:?}, the loaded weights have {loaded:?}"
    );

    // Every step a graph or the scheduler can form must fit the planned rows and pages.
    let max_batch = resolve_max_batch(plan);
    let mtp_steps = if has_mtp && plan.mtp_steps > 0 {
        plan.mtp_steps.clamp(1, 5)
    } else {
        0
    };
    let spec_max_batch = if mtp_steps > 0 {
        max_batch.clamp(1, spec_cap(plan))
    } else {
        0
    };
    let decode_rows = max_batch.max(spec_max_batch * (mtp_steps + 1));
    ensure!(
        decode_rows.max(plan.prefill_chunk) <= budget.main_write_rows
            && decode_rows * ROW_PAGES <= budget.decode_slots,
        "host KV: {decode_rows} decode rows and {} prefill rows exceed the planned {} write \
         rows or {} hot slots",
        plan.prefill_chunk,
        budget.main_write_rows,
        budget.decode_slots
    );
    let lane = budget.lane_window > 0;
    ensure!(
        lane == plan.prefill_lane.enabled,
        "host KV: the Prefill Lane and its planned window disagree"
    );
    Ok(HostKvPoolShape {
        main_layers: model_cfg.num_kv_layers(),
        mtp_layers: 0,
        decode_slots: budget.decode_slots,
        extra_slots: budget.extra_slots,
        context_pages: plan.max_context.div_ceil(block_size),
        lane,
        main_write_rows: budget.main_write_rows,
        lane_write_rows: budget.lane_write_rows,
        page_tokens: block_size,
        page_data_bytes,
        page_scale_bytes,
        dcp_size: plan.dcp_size.max(1),
        dcp_rank: plan.dcp_rank(rank),
    })
}
