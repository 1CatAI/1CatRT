// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors

use anyhow::bail;
use onecat_ops::DeviceInfo;
use onecat_plan::mistral5_config::mistral5_gdp_slot_bytes_per_rank;
use onecat_plan::{
    BackendCapabilities, EngineConfig, HostKvFit, HostKvResources, KvCodecKind,
    SchedulerPolicyConfig,
};
use serde_json::json;

use super::*;
use crate::HostKvPath;
use crate::hostkv_view::{
    HostKvBinding, HostKvViews, KvReadRequest, KvReadView, KvWriteRequest, KvWriteView, lend,
    sync_bindings,
};

const TEST_GIB: u64 = 1 << 30;

fn m5() -> ModelConfig {
    onecat_plan::mistral5_config::from_mistral_params_value(&json!({
        "dim": 3072, "n_layers": 72, "head_dim": 256, "hidden_dim": 12288,
        "n_heads": 16, "n_kv_heads": 1, "rope_theta": 10000.0, "norm_eps": 1e-05,
        "vocab_size": 262144, "tied_embeddings": false, "max_position_embeddings": 1048576,
        "nope": "nope",
        "dsa": {"topk": 2048, "n_heads": 4, "head_dim": 128, "rope_head_dim": 0,
                "match_nope": true, "norm_eps": 1e-06, "fp8_indexer": true, "fp8_kv_cache": true},
        "moe": {"num_experts": 512, "num_experts_per_tok": 10, "routed_scale": 3.16,
                "expert_hidden_dim": 4096, "num_shared_experts": 1, "expert_latent_dim": 768,
                "shortcut_moe_pos1": true, "experts_fake_quant": "mxfp4",
                "renorm_strategy": "NORMALIZED_SIGMOID"},
        "mtp": {"n_layers": 1, "depth": 3, "is_moe": true, "nope": "nope",
                "dsa": {"topk": 2048, "n_heads": 4, "head_dim": 128, "fp8_indexer": true, "fp8_kv_cache": false}},
        "hybrid_layer_pattern": "M-M-M*EMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEM*EMEM-M-",
        "gdp": {"n_qk_heads": 24, "n_v_heads": 24, "qk_head_dim": 128, "v_head_dim": 64,
                "conv_kernel_size": 4, "num_householder": 3},
        "residual": {"wide_residual": {"num_residuals": 3, "retention": {"max_forget": 0.1}}},
        "quantization": {"qformat_weight": "fp8_e4m3", "qscheme_weight": "BLOCK"},
        "converted": {"PackMxfp4RoutedExperts": true}
    }))
    .unwrap()
}

fn test_devices(mesh: bool) -> Vec<DeviceInfo> {
    (0..4)
        .map(|id| DeviceInfo {
            device_id: id,
            sm_major: 7,
            sm_minor: 0,
            sm_count: if mesh { 96 } else { 80 },
            sm_clock_mhz: 1530,
            mem_clock_mhz: 877,
            total_vram_bytes: 48 * TEST_GIB,
            free_vram_bytes: 47 * TEST_GIB,
            nvlink_peers_mask: if mesh { 0xf ^ (1 << id) } else { 0 },
            ecc_uncorrected: 0,
            name: "Synthetic SM70".to_string(),
        })
        .collect()
}

/// A TP4 DCP4 Mistral 5 plan at `util`.
fn plan_of(
    mesh: bool,
    util: f32,
    change: impl FnOnce(&mut EngineConfig),
) -> Result<SM70ExecutionPlan> {
    let hw = test_devices(mesh);
    let mut config = EngineConfig {
        tp_size: 4,
        max_context: 32_768,
        max_concurrency: 16,
        kv_codec: KvCodecKind::Int8PerTokenHead,
        gpu_memory_util: util,
        mtp_steps: 5,
        block_size: 16,
        ..EngineConfig::default()
    };
    change(&mut config);
    let policy = SchedulerPolicyConfig {
        hostkv_ram_gb: Some(40.0),
        ..Default::default()
    };
    SM70ExecutionPlan::resolve_with_scheduler_config(&config, &hw, &m5(), true, policy)
}

fn plan(mesh: bool) -> SM70ExecutionPlan {
    plan_of(mesh, 0.9, |_| {}).unwrap()
}

fn charge(plan: &SM70ExecutionPlan) -> usize {
    plan.high_capacity.as_ref().unwrap().device_bytes_per_rank as usize
}

fn slot(model: &ModelConfig, plan: &SM70ExecutionPlan) -> usize {
    mistral5_gdp_slot_bytes_per_rank(model, plan.tp_size.max(1)) as usize
}

/// The runner's measured room once its weights are loaded (`free` is post-load VRAM).
fn room(plan: &SM70ExecutionPlan, model: &ModelConfig) -> usize {
    let est = plan.vram.estimated_weights_bytes as usize;
    let free = 47 * TEST_GIB as usize - est;
    hostkv_room(plan, est, model, true, free)
}

/// The `HostKvLoad` the plan and this model resolve to at `room`.
fn hostkv(
    plan: &SM70ExecutionPlan,
    model: &ModelConfig,
    rank: usize,
    room: usize,
) -> Result<HostKvLoad> {
    let shape = pool_shape(plan, rank, model, true)?;
    HostKvLoad::new(plan, rank, model, shape, room)
}

#[test]
fn room_follows_the_measured_free_memory() {
    let plan = plan(true);
    let model = m5();
    let est = plan.vram.estimated_weights_bytes as usize;
    let free = 47 * TEST_GIB as usize - est;
    let room = hostkv_room(&plan, est, &model, true, free);
    // The utilization ceiling holds however much is free.
    assert_eq!(
        room,
        hostkv_room(&plan, est, &model, true, free + TEST_GIB as usize)
    );
    // Below it, measured memory decides.
    let short = hostkv_room(&plan, est, &model, true, 8 * TEST_GIB as usize);
    let shorter = hostkv_room(&plan, est, &model, true, 7 * TEST_GIB as usize);
    assert_eq!(short - shorter, TEST_GIB as usize);
    assert_eq!(hostkv_room(&plan, est, &model, true, 0), 0);
}

#[test]
fn measurement_agrees_with_preflight_at_its_limit() {
    let (mut low, mut high) = (0.2f32, 0.9f32);
    for _ in 0..24 {
        let mid = (low + high) / 2.0;
        if plan_of(true, mid, |_| {}).is_ok() {
            high = mid;
        } else {
            low = mid;
        }
    }
    let plan = plan_of(true, high, |_| {}).unwrap();
    let model = m5();
    let measured = room(&plan, &model);
    assert!(
        measured.abs_diff(charge(&plan)) < 1 << 20,
        "util={high} measured {measured}, planned {}",
        charge(&plan)
    );
}

#[test]
fn pool_follows_the_plan() {
    for mesh in [true, false] {
        let plan = plan(mesh);
        assert_eq!(plan.prefill_lane.enabled, mesh);
        let model = m5();
        let budget = plan.high_capacity.as_ref().unwrap();
        let host = hostkv(&plan, &model, 3, charge(&plan)).unwrap();
        let s = &host.shape;
        assert_eq!((host.blocks, host.host_pages), (budget.blocks, budget.host_pages));
        assert_eq!(
            (s.decode_slots, s.extra_slots, s.lane),
            (budget.decode_slots, budget.extra_slots, mesh)
        );
        assert_eq!((s.main_layers, s.mtp_layers, s.context_pages), (8, 0, 2048));
        assert_eq!((s.page_data_bytes, s.page_scale_bytes), (4096, 64));
        assert_eq!((s.dcp_size, s.dcp_rank), (4, 3));
        assert_eq!(host.max_seqs, 16);
        assert!(crate::HostKvPoolLayout::new(*s).is_ok());
    }
}

/// Every buffer of `HostKvDevice` and its contexts, and the index, with the live batch.
fn pool_bytes(host: &HostKvLoad, index_block_bytes: usize) -> usize {
    let s = &host.shape;
    let pool = crate::HostKvPoolLayout::new(*s).unwrap();
    let layers = s.main_layers + s.mtp_layers;
    let local = host.blocks.div_ceil(s.dcp_size);
    let (data, scale) = pool.buffer_bytes();
    let tags = pool.window(HostKvPath::Main).start - layers;
    let mut buffers = vec![data, data, scale, scale, tags * 16, 8];
    let paths = [
        (HostKvPath::Main, s.main_write_rows),
        (HostKvPath::Lane, s.lane_write_rows),
    ];
    for (path, rows) in &paths[..if s.lane { 2 } else { 1 }] {
        buffers.extend([
            local * 16,
            layers * local * 4,
            layers * 32,
            layers * 12 * size_of::<u64>(),
            (2 * local + pool.window(*path).len()) * 4,
            host.max_seqs * (s.context_pages + 1) * 4,
            layers * rows * 4,
            4096 * 16,
        ]);
    }
    let device: usize = buffers.iter().map(|n| n.next_multiple_of(256)).sum();
    layers * ((host.blocks + 1) * index_block_bytes).next_multiple_of(256) + device
}

#[test]
fn the_plan_charges_every_pool_buffer_once() {
    for mesh in [true, false] {
        let plan = plan(mesh);
        let model = m5();
        let host = hostkv(&plan, &model, 3, charge(&plan)).unwrap();
        let s = &host.shape;
        let layers = s.main_layers + s.mtp_layers;
        let index_block_bytes = plan
            .high_capacity
            .as_ref()
            .unwrap()
            .layout()
            .unwrap()
            .geometry
            .index
            .0 as usize;
        assert_eq!(
            charge(&plan),
            pool_bytes(&host, index_block_bytes),
            "mesh {mesh}"
        );

        let layout = plan.high_capacity.as_ref().unwrap().layout().unwrap();
        let ram = layout.host(host.blocks as u64, host.host_pages as u64);
        let layer = host.host_pages * 2 * (s.page_data_bytes + s.page_scale_bytes);
        assert_eq!(
            ram.unwrap().kv,
            (layers * layer.next_multiple_of(4096)) as u64
        );
    }
}

#[test]
fn only_snapshots_use_the_spare_memory_of_a_rank() {
    let plan = plan(true);
    let model = m5();
    let slot = slot(&model, &plan);
    let tight = hostkv(&plan, &model, 3, charge(&plan)).unwrap();
    assert_eq!(tight.snapshot_slots, 1);
    assert_eq!(tight.snapshot_gdn_bytes, slot);

    let room = charge(&plan) + 2 * TEST_GIB as usize;
    let spare = hostkv(&plan, &model, 3, room).unwrap();
    assert!(spare.snapshot_slots > 1);
    // The first snapshot is already part of `room`.
    assert!((spare.snapshot_slots - 1) * slot <= room - charge(&plan));
    assert_eq!(
        (spare.blocks, spare.host_pages, spare.shape),
        (tight.blocks, tight.host_pages, tight.shape)
    );
}

#[test]
fn a_plan_that_was_not_fitted_to_this_rank_fails_before_allocation() {
    let mut plan = plan(true);
    let model = m5();
    let room = charge(&plan) - LOAD_DRIFT_BYTES;
    assert!(hostkv(&plan, &model, 3, room).is_ok());
    let err = hostkv(&plan, &model, 3, room - 1).err().unwrap();
    assert!(err.to_string().contains("all loaded ranks"), "{err:#}");

    // Fitting the measured rank makes it load. B is the engine's to change, not the runner's.
    let slot = slot(&model, &plan) as u64;
    let budget = plan.high_capacity.as_ref().unwrap();
    let room = budget.device_bytes_per_rank - (LOAD_DRIFT_BYTES as u64 + 1);
    let host_bytes = budget.host_budget_bytes;
    plan.fit_high_capacity(
        HostKvFit::Load,
        HostKvResources {
            device_bytes: &[2 * room, 2 * room, room, 2 * room],
            host_bytes,
            checkpoint_bytes: slot,
            gpu_slot_bytes: slot,
            layout: None,
            backend_caps: BackendCapabilities::default(),
        },
    )
    .unwrap();
    assert!(hostkv(&plan, &model, 3, room as usize).is_ok());
}

/// The room measured without the Lane is what the runner finds once the Lane is gone.
#[test]
fn dropping_the_lane_frees_its_reserve_and_state_slots() {
    let mut plan = plan(true);
    let model = m5();
    let main = main_only(&plan);
    let est = plan.vram.estimated_weights_bytes as usize;
    let free = 47 * TEST_GIB as usize - est;
    let with_lane = hostkv_room(&plan, est, &model, true, free);
    let alone = hostkv_room(&main, est, &model, true, free);
    let lane = &plan.prefill_lane;
    assert_eq!(
        alone - with_lane,
        lane.estimated_vram_reserve_bytes + lane.max_concurrent_jobs * slot(&model, &plan)
    );

    let budget = plan.high_capacity.as_ref().unwrap();
    let mut layout = *budget.layout().unwrap();
    layout.shape.lane = false;
    let room = layout.device(budget.blocks as u64, 0).unwrap().total();
    assert!(room < budget.device_bytes_per_rank);
    let (blocks, host_bytes) = (budget.blocks, budget.host_budget_bytes);
    plan.fit_high_capacity(
        HostKvFit::Load,
        HostKvResources {
            device_bytes: &[room; 4],
            host_bytes,
            checkpoint_bytes: slot(&model, &plan) as u64,
            gpu_slot_bytes: slot(&model, &plan) as u64,
            layout: Some(layout),
            backend_caps: BackendCapabilities::default(),
        },
    )
    .unwrap();
    let host = hostkv(&plan, &model, 3, room as usize).unwrap();
    assert!(!host.shape.lane);
    assert_eq!((host.blocks, host.shape.lane_write_rows), (blocks, 0));
}

#[test]
fn weights_that_differ_from_the_charge_are_rejected() {
    let plan = plan(true);
    let model = m5();
    let room = charge(&plan);
    let fails = |model: &ModelConfig, why: &str| {
        let err = hostkv(&plan, model, 3, room).err().unwrap();
        assert!(err.to_string().contains(why), "{err:#}");
    };
    let mut wrong_layers = model.clone();
    wrong_layers.head_dim = 128;
    fails(&wrong_layers, "loaded weights");

    let mut too_wide = plan.clone();
    too_wide.max_concurrency = 1 << 20;
    let shape = pool_shape(&too_wide, 3, &model, true).err().unwrap();
    assert!(shape.to_string().contains("decode rows"), "{shape:#}");

    let mut native = plan.clone();
    native.high_capacity = None;
    assert!(hostkv(&native, &model, 3, room).is_err());
    let mut no_lane = plan.clone();
    no_lane.prefill_lane.enabled = false;
    let err = hostkv(&no_lane, &model, 3, room).err().unwrap();
    assert!(err.to_string().contains("Prefill Lane"), "{err:#}");
}

#[derive(Default)]
struct Recorder {
    synced: Vec<i32>,
    lent: Vec<bool>,
}

impl HostKvViews for Recorder {
    fn prepare_write(&self, _: &KvWriteRequest, _: OnecatStream) -> Result<KvWriteView> {
        bail!("not used")
    }

    fn after_write(&self, _: &KvWriteRequest, _: OnecatStream) -> Result<()> {
        bail!("not used")
    }

    fn resolve_read(&self, _: &KvReadRequest, _: OnecatStream) -> Result<KvReadView> {
        bail!("not used")
    }

    fn end_segment(&self, _: OnecatStream) -> Result<()> {
        bail!("not used")
    }

    fn sync_bindings(&mut self, updates: &[HostKvBinding], _: OnecatStream) -> Result<()> {
        self.synced.extend(updates.iter().map(|u| u.block));
        Ok(())
    }

    fn lend(&mut self, lending: bool, _: OnecatStream) -> Result<()> {
        self.lent.push(lending);
        Ok(())
    }
}

#[test]
fn updates_reach_the_views_and_never_vanish_on_native_kv() {
    let stream = OnecatStream::default();
    let update = [HostKvBinding {
        block: 7,
        page: 3,
        generation: 1,
    }];
    let mut views = Recorder::default();
    sync_bindings(Some(&mut views), &update, stream).unwrap();
    lend(Some(&mut views), true, stream).unwrap();
    lend(Some(&mut views), false, stream).unwrap();
    assert_eq!((views.synced, views.lent), (vec![7], vec![true, false]));

    sync_bindings(None, &[], stream).unwrap();
    assert!(sync_bindings(None, &update, stream).is_err());
    lend(None, false, stream).unwrap();
    assert!(lend(None, true, stream).is_err());
}
