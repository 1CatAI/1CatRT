// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// 1CatRT — Hy4 / Hy4.1-Flash WeightArena tensor binding.
// Zero unsafe. Zero production `.unwrap()/.expect()`.

use anyhow::{Result, bail};
use onecat_ops::{DevicePtr, OnecatDtype, OnecatQuantLayout};
use onecat_plan::{Hy4FlashConfig, ModelConfig, SM70ExecutionPlan};
use onecat_weights::WeightArena;

use super::types::{
    Hy4EngramGpuWeights, Hy4IhcWeights, Hy4IndexerWeights, Hy4LatentMoeWeights, Hy4LayerWeights,
    Hy4MlaWeights, Hy4MlpWeights, Hy4SharedExpertWeights,
};

pub(super) struct ResolvedHy4Weights {
    pub(super) embed_tokens: DevicePtr,
    pub(super) final_norm: DevicePtr,
    pub(super) hc_head: Hy4IhcWeights,
    pub(super) lm_head: DevicePtr,
    pub(super) lm_head_sharded: bool,
    pub(super) vocab_local: i32,
    pub(super) vocab_offset: i32,
    pub(super) dense_inter_local: i32,
    pub(super) layers: Vec<Hy4LayerWeights>,
    pub(super) engram_lookup_tables: Vec<(usize, DevicePtr)>,
    pub(super) w8_shared_layers: usize,
}

fn req_ptr(arena: &WeightArena, name: &str) -> Result<DevicePtr> {
    let (_, raw) = arena.get(name)?;
    Ok(DevicePtr::from_raw(raw))
}

fn bind_ihc(arena: &WeightArena, prefix: &str) -> Result<Hy4IhcWeights> {
    Ok(Hy4IhcWeights {
        fn_w: req_ptr(arena, &format!("{prefix}.fn"))?,
        scale: req_ptr(arena, &format!("{prefix}.scale"))?,
        base: req_ptr(arena, &format!("{prefix}.base"))?,
    })
}

pub(super) fn resolve_hy4_weights(
    arena: &WeightArena,
    model_cfg: &ModelConfig,
    hy4: &Hy4FlashConfig,
    plan: &SM70ExecutionPlan,
    rank: usize,
) -> Result<ResolvedHy4Weights> {
    let tp = plan.tp_size;
    let embed_tokens = req_ptr(arena, "embed_tokens.weight")?;
    let final_norm = req_ptr(arena, "norm.weight")?;
    let hc_head = bind_ihc(arena, "hc_head")?;
    let lm_head = req_ptr(arena, "lm_head.weight")?;
    let (lm_meta, _) = arena.get("lm_head.weight")?;
    let vocab_local = lm_meta.shape.first().copied().unwrap_or(0) as i32;
    let lm_head_sharded = vocab_local < model_cfg.vocab_size as i32;
    let vocab_offset = if lm_head_sharded {
        (rank as i32) * vocab_local
    } else {
        0
    };

    let mut dense_inter_local = (model_cfg.intermediate_size / tp) as i32;
    let mut layers = Vec::with_capacity(model_cfg.num_hidden_layers);
    let mut engram_lookup_tables = Vec::new();
    let mut sparse_counter = 0usize;
    let mut swa_counter = 0usize;
    let mut w8_shared_layers = 0usize;
    let total_engram_heads =
        hy4.engram_n_head_per_ngram * hy4.engram_max_ngram_size.saturating_sub(1);
    let local_engram_heads = (total_engram_heads / tp) as i32;

    for i in 0..model_cfg.num_hidden_layers {
        let lp = format!("layers.{i}");
        let is_swa = hy4.is_swa_layer.get(i).copied().unwrap_or(false);
        let is_dense = hy4.is_dense_mlp_layer.get(i).copied().unwrap_or(i == 0);
        let num_heads = if is_swa {
            hy4.swa_num_heads
        } else {
            hy4.sparse_num_heads
        };
        if !num_heads.is_multiple_of(tp) {
            bail!("Hy4 layer {i} num_heads={num_heads} not divisible by tp={tp}");
        }
        let num_local_heads = (num_heads / tp) as i32;

        let hc_attn = bind_ihc(arena, &format!("{lp}.hc_attn"))?;
        let hc_mlp = bind_ihc(arena, &format!("{lp}.hc_mlp"))?;
        let input_layernorm = req_ptr(arena, &format!("{lp}.input_layernorm.weight"))?;
        let post_attention_layernorm =
            req_ptr(arena, &format!("{lp}.post_attention_layernorm.weight"))?;

        let sp = format!("{lp}.self_attn");
        let (sparse_slot, indexer) = if !is_swa {
            let slot = sparse_counter;
            sparse_counter += 1;
            let ip = format!("{sp}.idx");
            (
                Some(slot),
                Some(Hy4IndexerWeights {
                    q_proj: req_ptr(arena, &format!("{ip}.query_projection.weight"))?,
                    head_w: req_ptr(arena, &format!("{ip}.head_weight_projection.weight"))?,
                    tok_k_proj: req_ptr(arena, &format!("{ip}.token_key_projection.weight"))?,
                    tok_k_norm: req_ptr(arena, &format!("{ip}.token_key_norm.weight"))?,
                    k_val: req_ptr(arena, &format!("{ip}.key_value_projection.weight"))?,
                    k_gate: req_ptr(arena, &format!("{ip}.key_gate_projection.weight"))?,
                    ape: req_ptr(arena, &format!("{ip}.intra_group_ape"))?,
                    k_norm: req_ptr(arena, &format!("{ip}.key_norm.weight"))?,
                }),
            )
        } else {
            (None, None)
        };
        let swa_slot = if is_swa {
            let s = swa_counter;
            swa_counter += 1;
            Some(s)
        } else {
            None
        };

        let attn = Hy4MlaWeights {
            q_a_proj: req_ptr(arena, &format!("{sp}.q_a_proj.weight"))?,
            q_a_norm: req_ptr(arena, &format!("{sp}.q_a_layernorm.weight"))?,
            q_b_proj: req_ptr(arena, &format!("{sp}.q_b_proj.weight"))?,
            kv_a_proj: req_ptr(arena, &format!("{sp}.kv_a_proj_with_mqa.weight"))?,
            kv_a_norm: req_ptr(arena, &format!("{sp}.kv_a_layernorm.weight"))?,
            w_uk: req_ptr(arena, &format!("{sp}.w_uk.weight"))?,
            w_uv: req_ptr(arena, &format!("{sp}.w_uv.weight"))?,
            linear_gate: req_ptr(arena, &format!("{sp}.linear_gate.weight"))?,
            o_proj: req_ptr(arena, &format!("{sp}.o_proj.weight"))?,
            post_proj_norm: req_ptr(arena, &format!("{sp}.post_proj_norm.weight"))?,
            sink: req_ptr(arena, &format!("{sp}.learnable_sink_param"))?,
            indexer,
        };

        let mlp = if is_dense {
            let gu = req_ptr(arena, &format!("{lp}.mlp.gate_up_proj.weight"))?;
            let (gu_meta, _) = arena.get(&format!("{lp}.mlp.gate_up_proj.weight"))?;
            let inter_loc = (gu_meta.shape.first().copied().unwrap_or(0) / 2) as i32;
            dense_inter_local = dense_inter_local.max(inter_loc);
            Hy4MlpWeights::Dense {
                gate_up: gu,
                down: req_ptr(arena, &format!("{lp}.mlp.down_proj.weight"))?,
                post_fc2_norm: req_ptr(arena, &format!("{lp}.mlp.post_fc2_norm.weight"))?,
                inter_local: inter_loc,
            }
        } else {
            let ep = format!("{lp}.mlp.experts");
            let (w13_meta, _) = arena.get(&format!("{ep}.w13.qweight"))?;
            let (w13_sc_meta, _) = arena.get(&format!("{ep}.w13.scales"))?;
            let wna16_layout = w13_meta.layout;
            let bits = match w13_meta.dtype {
                OnecatDtype::ONECAT_DTYPE_INT8 | OnecatDtype::ONECAT_DTYPE_UINT8 => 8,
                _ => 4,
            };
            let ng = if wna16_layout == OnecatQuantLayout::ONECAT_LAYOUT_AWQ_QPN {
                w13_sc_meta.shape.get(1).copied().unwrap_or(1).max(1) as i32
            } else {
                w13_sc_meta.shape.get(2).copied().unwrap_or(1).max(1) as i32
            };
            let group_size = (model_cfg.moe_latent_dim as i32) / ng;
            let w13_qz_opt = arena.get_opt(&format!("{ep}.w13.qzeros"));
            let w13_qz = w13_qz_opt.map(|(_, p)| DevicePtr::from_raw(p));
            let w2_qz = arena
                .get_opt(&format!("{ep}.w2.qzeros"))
                .map(|(_, p)| DevicePtr::from_raw(p));
            let has_zp = w13_qz.is_some();
            let zeros_are_fp16 =
                w13_qz_opt.is_some_and(|(m, _)| m.dtype == OnecatDtype::ONECAT_DTYPE_FP16);

            Hy4MlpWeights::LatentMoe(Box::new(Hy4LatentMoeWeights {
                gate: req_ptr(arena, &format!("{lp}.mlp.gate.weight"))?,
                router_bias: req_ptr(arena, &format!("{lp}.mlp.gate.e_score_correction_bias"))?,
                down_proj: req_ptr(arena, &format!("{lp}.mlp.routed_expert_down_proj.weight"))?,
                up_proj: req_ptr(arena, &format!("{lp}.mlp.routed_expert_up_proj.weight"))?,
                w13_qweight: req_ptr(arena, &format!("{ep}.w13.qweight"))?,
                w13_scales: req_ptr(arena, &format!("{ep}.w13.scales"))?,
                w13_qzeros: w13_qz,
                w2_qweight: req_ptr(arena, &format!("{ep}.w2.qweight"))?,
                w2_scales: req_ptr(arena, &format!("{ep}.w2.scales"))?,
                w2_qzeros: w2_qz,
                wna16_layout,
                bits,
                group_size,
                has_zp,
                zeros_are_fp16,
                shared: {
                    let sh_base = format!("{lp}.mlp.shared_expert");
                    if let Some((gu_meta, gu_raw)) =
                        arena.get_opt(&format!("{sh_base}.gate_up_proj.qweight"))
                    {
                        let (gu_sc_meta, gu_sc_raw) =
                            arena.get(&format!("{sh_base}.gate_up_proj.scales"))?;
                        let (dn_meta, dn_raw) =
                            arena.get(&format!("{sh_base}.down_proj.qweight"))?;
                        let (dn_sc_meta, dn_sc_raw) =
                            arena.get(&format!("{sh_base}.down_proj.scales"))?;
                        let infer_gs = |qw_m: &onecat_weights::LoadedTensor,
                                        sc_m: &onecat_weights::LoadedTensor,
                                        k_fallback: i32|
                         -> i32 {
                            if qw_m.quant_group_size > 0 {
                                return qw_m.quant_group_size;
                            }
                            let k = qw_m.shape.get(1).copied().unwrap_or(k_fallback as i64) as i32;
                            let ng = if qw_m.layout == OnecatQuantLayout::ONECAT_LAYOUT_AWQ_QPN {
                                sc_m.shape.first().copied().unwrap_or(1).max(1) as i32
                            } else {
                                sc_m.shape.get(1).copied().unwrap_or(1).max(1) as i32
                            };
                            (k / ng).max(1)
                        };
                        let gu_gs = infer_gs(gu_meta, gu_sc_meta, model_cfg.hidden_size as i32);
                        let dn_gs = infer_gs(
                            dn_meta,
                            dn_sc_meta,
                            (model_cfg.moe_intermediate_size / tp) as i32,
                        );
                        w8_shared_layers += 1;
                        Hy4SharedExpertWeights::W8A16 {
                            gate_up_qweight: DevicePtr::from_raw(gu_raw),
                            gate_up_scales: DevicePtr::from_raw(gu_sc_raw),
                            gate_up_layout: gu_meta.layout,
                            gate_up_group_size: gu_gs,
                            down_qweight: DevicePtr::from_raw(dn_raw),
                            down_scales: DevicePtr::from_raw(dn_sc_raw),
                            down_layout: dn_meta.layout,
                            down_group_size: dn_gs,
                        }
                    } else {
                        Hy4SharedExpertWeights::Fp16 {
                            gate_up: req_ptr(arena, &format!("{sh_base}.gate_up_proj.weight"))?,
                            down: req_ptr(arena, &format!("{sh_base}.down_proj.weight"))?,
                        }
                    }
                },
                combine_output_norm: req_ptr(
                    arena,
                    &format!("{lp}.mlp.combine_output_norm.weight"),
                )?,
                inter_local: (model_cfg.moe_intermediate_size / tp) as i32,
            }))
        };

        let engram = hy4
            .engram_layers
            .iter()
            .position(|e| e.layer_idx == i)
            .map(|ch_idx| -> Result<Hy4EngramGpuWeights> {
                let egp = format!("{lp}.engram");
                let lt = req_ptr(arena, &format!("{egp}.lookup_table"))?;
                engram_lookup_tables.push((ch_idx, lt));
                Ok(Hy4EngramGpuWeights {
                    lookup_per_head_norms: req_ptr(arena, &format!("{egp}.lookup_per_head_norms"))?,
                    kv_proj: req_ptr(arena, &format!("{egp}.kv_proj.weight"))?,
                    kv_proj_bias: req_ptr(arena, &format!("{egp}.kv_proj.bias"))?,
                    norm_key: req_ptr(arena, &format!("{egp}.norm_key"))?,
                    norm_query: req_ptr(arena, &format!("{egp}.norm_query"))?,
                    pre_gamma: req_ptr(arena, &format!("{egp}.unified_pre_gamma"))?,
                    per_hc_scales: req_ptr(arena, &format!("{egp}.unified_per_hc_scales"))?,
                    local_heads: local_engram_heads,
                    head_dim: hy4.engram_head_dim as i32,
                    channel_idx: ch_idx,
                })
            })
            .transpose()?;

        layers.push(Hy4LayerWeights {
            is_swa,
            sparse_slot,
            swa_slot,
            num_local_heads,
            hc_attn,
            hc_mlp,
            input_layernorm,
            post_attention_layernorm,
            attn,
            mlp,
            engram,
        });
    }

    Ok(ResolvedHy4Weights {
        embed_tokens,
        final_norm,
        hc_head,
        lm_head,
        lm_head_sharded,
        vocab_local,
        vocab_offset,
        dense_inter_local,
        layers,
        engram_lookup_tables,
        w8_shared_layers,
    })
}
