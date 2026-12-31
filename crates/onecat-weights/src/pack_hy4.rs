// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// 1CatRT — Pure-Rust Safetensors -> .1cw packer for Hy4 / Hy4.1-Flash
// (W4A16-AWQ routed LatentMoE + FP16 absorbed MLA + iHC + Engram + DFly2.1).

use std::fs;
use std::path::Path;
use std::time::Instant;

use anyhow::{Result, bail};
use onecat_plan::ModelConfig;
use serde_json::json;
use tracing::info;

use crate::auto_pack::{HfPackOptions, PackSummary};
use crate::onecw_writer::{OnecwWriteStats, OnecwWriter};
use crate::pack_hy4_layers::{
    emit_hy4_layer_replicated, emit_rep_f32_all, pack_hy4_dense_mlp_sharded,
    pack_hy4_engram_sharded, pack_hy4_mla_sharded, pack_row_sharded_fp16,
};
use crate::pack_hy4_w8_sidecar::Hy4W8SharedSidecar;
use crate::pack_ops::copy_hf_aux_files;
use crate::pack_wna16::Wna16Config;
use crate::pack_wna16::moe::{detect_moe_layer, pack_wna16_moe_layer};
use crate::pack_wna16_pack::emit_rep_fp16_all;
use crate::safetensors::SafetensorsSource;
use crate::source::WeightSource;

/// Packs a `tencent/Hy4-flash` or `Hy4.1-flash` (BF16 or W4A16-AWQ) checkpoint into `.1cw`.
pub fn pack_hy4_to_onecw(
    model_path: &Path,
    cfg_dir: &Path,
    out_dir: &Path,
    opts: &HfPackOptions,
) -> Result<PackSummary> {
    let t0 = Instant::now();
    let (tp_size, pp_size) = (opts.tp_size, opts.pp_size);
    if !matches!(tp_size, 1 | 2 | 4 | 8) {
        bail!("Hy4 packer requires tp_size in {{1,2,4,8}} (got {tp_size})");
    }
    if pp_size != 1 {
        bail!("Hy4 packer currently supports pp_size=1 (got {pp_size})");
    }
    fs::create_dir_all(out_dir)?;

    let model_cfg = ModelConfig::from_model_dir(cfg_dir)?;
    let hy4 = model_cfg
        .hy4
        .as_ref()
        .ok_or_else(|| anyhow::anyhow!("config.json is not a HyV4Flash model"))?;
    let src = SafetensorsSource::open(model_path)?;
    let wna16_cfg = crate::pack_wna16::detect_wna16_config(cfg_dir)?;
    let w8_sidecar = Hy4W8SharedSidecar::open_verified(model_path, &src)?;
    let has_dfly = hy4.dfly_num_layers > 0
        && src
            .meta("model.dfly_layers.0.input_layernorm.weight")
            .is_some();

    info!(
        model = %model_path.display(),
        layers = model_cfg.num_hidden_layers,
        tp = tp_size,
        wna16 = wna16_cfg.is_some(),
        w8_shared_sidecar = w8_sidecar.is_some(),
        engram_tables = hy4.engram_layers.len(),
        dfly_layers = if has_dfly { hy4.dfly_num_layers } else { 0 },
        "packing Hy4/Hy4.1-Flash Safetensors to .1cw"
    );

    let mut writers = Vec::with_capacity(tp_size);
    for rank in 0..tp_size {
        let rank_path = out_dir.join(format!("rank{rank}.1cw"));
        writers.push(OnecwWriter::create(
            &rank_path,
            rank as u32,
            tp_size as u32,
            tp_size as u32,
            1,
            &model_cfg.architecture,
            opts.dedup_replicated,
            opts.prepack_qpn2,
        )?);
    }

    let lm_head_sharded = tp_size > 1 && model_cfg.vocab_size.is_multiple_of(tp_size);

    // Phase 1: Replicated global + per-layer + DFly2.1 weights
    emit_rep_fp16_all(
        &mut writers,
        &src,
        "model.embed_tokens.weight",
        "embed_tokens.weight",
    )?;
    emit_rep_fp16_all(&mut writers, &src, "model.norm.weight", "norm.weight")?;
    for (sk, dk) in [
        ("model.hc_head.hc_head_fn", "hc_head.fn"),
        ("model.hc_head.hc_head_scale", "hc_head.scale"),
        ("model.hc_head.hc_head_base", "hc_head.base"),
    ] {
        emit_rep_f32_all(&mut writers, &src, sk, dk)?;
    }
    if !lm_head_sharded {
        emit_rep_fp16_all(&mut writers, &src, "lm_head.weight", "lm_head.weight")?;
    }

    for i in 0..model_cfg.num_hidden_layers {
        let has_engram = hy4.engram_layers.iter().any(|e| e.layer_idx == i);
        emit_hy4_layer_replicated(
            &mut writers,
            &src,
            &format!("model.layers.{i}"),
            &format!("layers.{i}"),
            hy4.is_swa_layer.get(i).copied().unwrap_or(false),
            hy4.is_dense_mlp_layer.get(i).copied().unwrap_or(i == 0),
            has_engram,
            hy4.hc_mult,
            model_cfg.hidden_size,
        )?;
    }

    if has_dfly {
        emit_dfly_replicated(&mut writers, &src, hy4.dfly_num_layers)?;
    }

    // Phase 2: Sharded weights (lm_head, per-layer MLA + MLP/LatentMoE + Engram, DFly2.1)
    if lm_head_sharded {
        pack_row_sharded_fp16(&mut writers, &src, "lm_head.weight", "lm_head.weight")?;
    }

    let default_wna16 = Wna16Config {
        method: crate::pack_wna16::Wna16Method::Awq,
        bits: 4,
        group_size: 32,
        has_zero_point: true,
        gptq_zero_offset: 0,
    };
    let eff_wna16 = wna16_cfg.as_ref().unwrap_or(&default_wna16);
    let total_engram_heads =
        hy4.engram_n_head_per_ngram * hy4.engram_max_ngram_size.saturating_sub(1);
    let mut w8_shared_layers = 0usize;

    for i in 0..model_cfg.num_hidden_layers {
        let is_swa = hy4.is_swa_layer.get(i).copied().unwrap_or(false);
        let is_dense = hy4.is_dense_mlp_layer.get(i).copied().unwrap_or(i == 0);
        let num_heads = if is_swa {
            hy4.swa_num_heads
        } else {
            hy4.sparse_num_heads
        };
        let src_lp = format!("model.layers.{i}");
        let dst_lp = format!("layers.{i}");

        pack_hy4_mla_sharded(
            &mut writers,
            &src,
            &format!("{src_lp}.self_attn"),
            &format!("{dst_lp}.self_attn"),
            num_heads,
            hy4.qk_nope_head_dim,
            hy4.qk_rope_head_dim,
            hy4.v_head_dim,
            hy4.kv_lora_rank,
        )?;

        if is_dense {
            pack_hy4_dense_mlp_sharded(
                &mut writers,
                &src,
                &format!("{src_lp}.mlp"),
                &format!("{dst_lp}.mlp"),
            )?;
        } else if src
            .meta(&format!("{src_lp}.mlp.experts.0.gate_proj.weight_packed"))
            .is_some()
        {
            crate::pack_hy4_quant::pack_hy4_nvfp4_moe_layer(
                &mut writers,
                &src,
                &src_lp,
                &dst_lp,
                model_cfg.num_experts,
            )?;
            let use_w8_shared = w8_sidecar.as_ref().is_some_and(|sc| sc.has_layer(i));
            if let Some(sc) = w8_sidecar.as_ref().filter(|_| use_w8_shared) {
                sc.pack_layer(&mut writers, i, opts.prepack_qpn2)?;
                w8_shared_layers += 1;
            } else {
                pack_hy4_dense_mlp_sharded(
                    &mut writers,
                    &src,
                    &format!("{src_lp}.mlp.shared_experts"),
                    &format!("{dst_lp}.mlp.shared_expert"),
                )?;
            }
        } else if src
            .meta(&format!("{src_lp}.mlp.experts.0.gate_proj.blocks"))
            .is_some()
        {
            crate::pack_hy4_quant::pack_hy4_mxfp4_moe_layer(
                &mut writers,
                &src,
                &src_lp,
                &dst_lp,
                model_cfg.num_experts,
            )?;
            let use_w8_shared = w8_sidecar.as_ref().is_some_and(|sc| sc.has_layer(i));
            if let Some(sc) = w8_sidecar.as_ref().filter(|_| use_w8_shared) {
                sc.pack_layer(&mut writers, i, opts.prepack_qpn2)?;
                w8_shared_layers += 1;
            } else {
                pack_hy4_dense_mlp_sharded(
                    &mut writers,
                    &src,
                    &format!("{src_lp}.mlp.shared_experts"),
                    &format!("{dst_lp}.mlp.shared_expert"),
                )?;
            }
        } else if let Some(mut layout) = detect_moe_layer(&src, &src_lp, model_cfg.num_experts) {
            let use_w8_shared = w8_sidecar.as_ref().is_some_and(|sc| sc.has_layer(i));
            if use_w8_shared {
                layout.shared_prefix = None;
            }
            pack_wna16_moe_layer(&mut writers, &src, eff_wna16, i, &layout, opts.prepack_qpn2)?;
            if let Some(sc) = w8_sidecar.as_ref().filter(|_| use_w8_shared) {
                sc.pack_layer(&mut writers, i, opts.prepack_qpn2)?;
                w8_shared_layers += 1;
            }
        } else {
            bail!("Hy4 MoE layer {i} missing routed experts under '{src_lp}.mlp.experts'");
        }

        if hy4.engram_layers.iter().any(|e| e.layer_idx == i) {
            pack_hy4_engram_sharded(
                &mut writers,
                &src,
                &format!("{src_lp}.engram_layer"),
                &format!("{dst_lp}.engram"),
                total_engram_heads,
                hy4.engram_head_dim,
                hy4.hc_mult,
                model_cfg.hidden_size,
            )?;
        }
    }

    if has_dfly {
        for d in 0..hy4.dfly_num_layers {
            pack_hy4_mla_sharded(
                &mut writers,
                &src,
                &format!("model.dfly_layers.{d}.self_attn"),
                &format!("dfly.layers.{d}.self_attn"),
                hy4.sparse_num_heads,
                hy4.qk_nope_head_dim,
                hy4.qk_rope_head_dim,
                hy4.v_head_dim,
                hy4.kv_lora_rank,
            )?;
            pack_hy4_dense_mlp_sharded(
                &mut writers,
                &src,
                &format!("model.dfly_layers.{d}.mlp"),
                &format!("dfly.layers.{d}.mlp"),
            )?;
        }
        let lc_out = "model.dfly_layers.logit_correction.out_proj.weight";
        if src.meta(lc_out).is_some() {
            if lm_head_sharded {
                pack_row_sharded_fp16(
                    &mut writers,
                    &src,
                    lc_out,
                    "dfly.logit_correction.out_proj.weight",
                )?;
            } else {
                emit_rep_fp16_all(
                    &mut writers,
                    &src,
                    lc_out,
                    "dfly.logit_correction.out_proj.weight",
                )?;
            }
        }
    }

    // Link host-offloaded FP8 Engram safetensors shards into out_dir (zero-copy hardlink/symlink)
    for spec in &hy4.engram_layers {
        let fname = format!("hy4-engram-fp8-{:02}.safetensors", spec.layer_idx);
        let src_file = model_path.join(&fname);
        let dst_file = out_dir.join(&fname);
        if src_file.is_file() && !dst_file.exists() && fs::hard_link(&src_file, &dst_file).is_err()
        {
            #[cfg(unix)]
            std::os::unix::fs::symlink(&src_file, &dst_file)?;
        }
    }

    let rank_stats = std::thread::scope(|scope| -> Result<Vec<OnecwWriteStats>> {
        let handles: Vec<_> = writers
            .into_iter()
            .map(|w| scope.spawn(move || w.finish()))
            .collect();
        let mut stats = Vec::with_capacity(tp_size);
        for h in handles {
            stats.push(
                h.join()
                    .map_err(|_| anyhow::anyhow!("Hy4 writer finalize panicked"))??,
            );
        }
        Ok(stats)
    })?;

    copy_hf_aux_files(cfg_dir, out_dir)?;
    let total_disk_bytes: u64 = rank_stats.iter().map(|s| s.file_bytes).sum();
    let arena_bytes = rank_stats.first().map_or(0, |s| s.arena_bytes);
    let replicated_bytes = rank_stats.first().map_or(0, |s| s.replicated_bytes);
    let elapsed_s = t0.elapsed().as_secs_f64();
    let meta_json = json!({
        "source_model": model_path.display().to_string(),
        "source_format": "safetensors",
        "model_arch": model_cfg.architecture,
        "model_family": "hy_v4_flash",
        "num_experts": model_cfg.num_experts,
        "tp_size": tp_size,
        "pp_size": pp_size,
        "qpn2_prepacked": opts.prepack_qpn2,
        "dedup_replicated": opts.dedup_replicated && tp_size > 1,
        "lm_head_sharded": lm_head_sharded,
        "has_dflash2": has_dfly,
        "w8_shared_sidecar": w8_shared_layers > 0,
        "w8_shared_sidecar_layers": w8_shared_layers,
        "total_disk_bytes": total_disk_bytes,
        "elapsed_s": (elapsed_s * 1000.0).round() / 1000.0,
    });
    fs::write(
        out_dir.join("pack_meta.json"),
        serde_json::to_vec_pretty(&meta_json)?,
    )?;
    Ok(PackSummary {
        out_dir: out_dir.to_path_buf(),
        model_arch: model_cfg.architecture,
        tp_size,
        pp_size,
        total_disk_bytes,
        arena_bytes,
        replicated_bytes,
        elapsed_s,
        has_mtp: false,
        has_dflash2: has_dfly,
    })
}

fn emit_dfly_replicated(
    writers: &mut [OnecwWriter],
    src: &SafetensorsSource,
    num_layers: usize,
) -> Result<()> {
    for (sk, dk) in [
        (
            "model.dfly_layers.final_norm.weight",
            "dfly.final_norm.weight",
        ),
        (
            "model.dfly_layers.mtp_fusion.eh_proj.weight",
            "dfly.mtp_fusion.eh_proj.weight",
        ),
        (
            "model.dfly_layers.mtp_fusion.enorm.weight",
            "dfly.mtp_fusion.enorm.weight",
        ),
        (
            "model.dfly_layers.mtp_fusion.hnorm.weight",
            "dfly.mtp_fusion.hnorm.weight",
        ),
        (
            "model.dfly_layers.logit_correction.down_proj.weight",
            "dfly.logit_correction.down_proj.weight",
        ),
        (
            "model.dfly_layers.logit_correction.gate_proj.weight",
            "dfly.logit_correction.gate_proj.weight",
        ),
        (
            "model.dfly_layers.logit_correction.up_proj.weight",
            "dfly.logit_correction.up_proj.weight",
        ),
        (
            "model.dfly_layers.logit_correction.embed_norm.weight",
            "dfly.logit_correction.embed_norm.weight",
        ),
        (
            "model.dfly_layers.logit_correction.hidden_norm.weight",
            "dfly.logit_correction.hidden_norm.weight",
        ),
        (
            "model.dfly_layers.confidence_head.proj.weight",
            "dfly.confidence_head.proj.weight",
        ),
        (
            "model.dfly_layers.confidence_head.proj.bias",
            "dfly.confidence_head.proj.bias",
        ),
    ] {
        if src.meta(sk).is_some() {
            emit_rep_fp16_all(writers, src, sk, dk)?;
        }
    }
    for (sk, dk) in [
        ("model.dfly_layers.mtp_fusion.gate", "dfly.mtp_fusion.gate"),
        (
            "model.dfly_layers.mtp_fusion.gate1",
            "dfly.mtp_fusion.gate1",
        ),
        (
            "model.dfly_layers.mtp_fusion.gate2",
            "dfly.mtp_fusion.gate2",
        ),
        (
            "model.dfly_layers.logit_correction.slot_scale",
            "dfly.logit_correction.slot_scale",
        ),
    ] {
        if src.meta(sk).is_some() {
            emit_rep_f32_all(writers, src, sk, dk)?;
        }
    }
    for d in 0..num_layers {
        for suf in [
            "input_layernorm.weight",
            "post_attention_layernorm.weight",
            "self_attn.q_a_layernorm.weight",
            "self_attn.kv_a_layernorm.weight",
            "self_attn.post_proj_norm.weight",
        ] {
            let sk = format!("model.dfly_layers.{d}.{suf}");
            if src.meta(&sk).is_some() {
                emit_rep_fp16_all(writers, src, &sk, &format!("dfly.layers.{d}.{suf}"))?;
            }
        }
        for pfx in ["self_attn.q_a_proj", "self_attn.kv_a_proj_with_mqa"] {
            let sp = format!("model.dfly_layers.{d}.{pfx}");
            if src.meta(&format!("{sp}.weight")).is_some()
                || src.meta(&format!("{sp}.weight_packed")).is_some()
            {
                crate::pack_hy4_quant::emit_rep_linear(
                    writers,
                    src,
                    &sp,
                    &format!("dfly.layers.{d}.{pfx}"),
                )?;
            }
        }
    }
    Ok(())
}
