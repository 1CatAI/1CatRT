// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2026 1CatAI and contributors

use super::*;

#[test]
fn sm86_fp8_compatibility_is_opt_in_and_bounded() {
    let mut model = qwen35_dense_cfg();
    model.quant_scheme = QuantScheme::Fp8Block;
    let mut hw = full_mesh_v100s(1);
    hw[0].name = "RTX 3090".into();
    hw[0].sm_major = 8;
    hw[0].sm_minor = 6;
    hw[0].sm_count = 82;
    hw[0].total_vram_bytes = 48 * GIB;
    hw[0].free_vram_bytes = 47 * GIB;
    let mut cfg = EngineConfig {
        tp_size: 1,
        max_context: 8192,
        max_concurrency: 1,
        mtp_steps: 0,
        ..EngineConfig::default()
    };
    let resolve =
        |cfg: &EngineConfig, model: &ModelConfig| SM70ExecutionPlan::resolve(cfg, &hw, model);
    if onecat_ops::runtime::EXPERIMENTAL_SM86 {
        let plan = resolve(&cfg, &model).unwrap();
        assert_eq!(plan.sm_version, "SM86");
        let summary = plan.format_summary();
        assert!(summary.contains("SM86 Execution Plan"));
        assert!(summary.contains("SM86 Acceleration Matrix"));
        assert!(plan.kernels.gemm.starts_with("sm86_fp8_qpn8"));
        assert_eq!(
            plan.accel.gemm.policy,
            crate::accel::GemmAccelPolicy::Fp8Qpn8
        );
        assert!(!plan.accel.gemm.active);
        let mut tp2 = cfg.clone();
        tp2.tp_size = 2;
        let mut two = hw.clone();
        two.push(hw[0].clone());
        two[1].device_id = 1;
        assert!(SM70ExecutionPlan::resolve(&tp2, &two, &model).is_err());
        cfg.strict_plan = false;
        assert!(resolve(&cfg, &qwen35_dense_cfg()).is_err());
        cfg.mtp_steps = 1;
        assert!(resolve(&cfg, &model).is_err());
        cfg.mtp_steps = 0;
        cfg.kv_codec = KvCodecKind::Fp8E4m3;
        assert!(resolve(&cfg, &model).is_err());
    } else {
        assert!(resolve(&cfg, &model).is_err());
    }
}
