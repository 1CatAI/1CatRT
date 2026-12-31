// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// 1CatRT — Hy4 / Hy4.1-Flash WeightArena tensor binding (WNA16, NVFP4 VEC4, MXFP4 QPN-GU, FP8/NVFP4 linears).
// Zero unsafe. Zero production `.unwrap()/.expect()`.

use anyhow::{Result, bail};
use onecat_ops::mem as ops_mem;
use onecat_ops::moe as ops_moe;
use onecat_ops::{
    DeviceBuffer, DeviceMutPtr, DevicePtr, OnecatDtype, OnecatMoeMxfp4PrepackDesc,
    OnecatMoeMxfp4QpnGuRepackDesc, OnecatMoeNvfp4PrepackDesc, OnecatQuantLayout, OnecatStream,
    Session,
};
use onecat_plan::{Hy4FlashConfig, ModelConfig, SM70ExecutionPlan};
use onecat_weights::WeightArena;

use crate::LinearWeight;

use super::types::{
    Hy4EngramGpuWeights, Hy4IhcWeights, Hy4IndexerWeights, Hy4LatentMoeWeights, Hy4LayerWeights,
    Hy4MlaWeights, Hy4MlpWeights, Hy4RoutedExperts, Hy4SharedExpertWeights,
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
    pub(super) has_mxfp4_moe: bool,
    pub(super) has_nvfp4_moe: bool,
    pub(super) max_linear_ws_bytes: usize,
}

struct PrepackScratch {
    buf: Option<DeviceBuffer>,
}

impl PrepackScratch {
    fn new() -> Self {
        Self { buf: None }
    }

    fn ensure(
        &mut self,
        sess: &Session,
        min_bytes: usize,
        stream: OnecatStream,
    ) -> Result<&DeviceBuffer> {
        if self.buf.as_ref().is_none_or(|b| b.len() < min_bytes) {
            if self.buf.is_some() {
                ops_mem::stream_sync(stream)?;
            }
            self.buf = Some(sess.alloc_buffer(min_bytes)?);
        }
        self.buf
            .as_ref()
            .ok_or_else(|| anyhow::anyhow!("prepack scratch allocation failed"))
    }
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

#[allow(clippy::too_many_arguments)]
fn prepack_nvfp4_vec4_in_place(
    sess: &Session,
    codes: DevicePtr,
    scales: DevicePtr,
    code_bytes: usize,
    scale_bytes: usize,
    num_experts: i32,
    n_rows: i32,
    k_cols: i32,
    is_w13: bool,
    scratch: &mut PrepackScratch,
    stream: OnecatStream,
) -> Result<()> {
    let scale_off = code_bytes.next_multiple_of(256);
    let need_ws = scale_off
        .checked_add(scale_bytes)
        .ok_or_else(|| anyhow::anyhow!("Hy4 NVFP4 prepack workspace overflow"))?;
    let ws = scratch.ensure(sess, need_ws, stream)?;
    ops_moe::moe_nvfp4_qpn_prepack(
        &OnecatMoeNvfp4PrepackDesc {
            raw_codes: codes.as_ptr(),
            raw_scales: scales.as_ptr(),
            dst_qcodes: ws.as_mut_ptr(),
            dst_qscales: DeviceMutPtr::from_buf_offset(ws, scale_off).as_mut_ptr(),
            num_experts,
            n_rows,
            k_cols,
            vec4_interleaved: true,
            is_w13,
            scale_format: 0,
        },
        stream,
    )?;
    ops_mem::memcpy_d2d_async(
        DeviceMutPtr::from_raw_u64(codes.as_u64()),
        DevicePtr::from_buf(ws),
        code_bytes,
        stream,
    )?;
    ops_mem::memcpy_d2d_async(
        DeviceMutPtr::from_raw_u64(scales.as_u64()),
        DevicePtr::from_buf_offset(ws, scale_off),
        scale_bytes,
        stream,
    )
}

#[allow(clippy::too_many_arguments)]
fn prepack_mxfp4_in_place(
    sess: &Session,
    codes: DevicePtr,
    scales: DevicePtr,
    num_experts: i32,
    n_rows: i32,
    k_cols: i32,
    repack_qpngu: bool,
    scratch: &mut PrepackScratch,
    stream: OnecatStream,
) -> Result<DeviceBuffer> {
    let gscales_buf = sess.alloc_buffer((num_experts as usize) * 4)?;
    let ws = scratch.ensure(sess, 64 * 1024 * 1024, stream)?;
    ops_moe::moe_mxfp4_qpn_prepack(
        sess,
        &OnecatMoeMxfp4PrepackDesc {
            codes_inout: DeviceMutPtr::from_raw_u64(codes.as_u64()).as_mut_ptr(),
            scales_inout: DeviceMutPtr::from_raw_u64(scales.as_u64()).as_mut_ptr(),
            gscales_out: DeviceMutPtr::from_buf(&gscales_buf).as_typed_mut_ptr::<f32>(),
            workspace: ws.as_mut_ptr(),
            workspace_bytes: ws.len(),
            num_experts,
            n_rows,
            k_cols,
        },
        stream,
    )?;
    if repack_qpngu {
        ops_moe::moe_mxfp4_qpngu_repack(
            &OnecatMoeMxfp4QpnGuRepackDesc {
                qcodes: DeviceMutPtr::from_raw_u64(codes.as_u64()).as_mut_ptr(),
                qscales: DeviceMutPtr::from_raw_u64(scales.as_u64()).as_mut_ptr(),
                workspace: ws.as_mut_ptr(),
                workspace_bytes: ws.len(),
                num_experts,
                intermediate_size: n_rows / 2,
                hidden_size: k_cols,
            },
            stream,
        )?;
    }
    Ok(gscales_buf)
}

#[allow(clippy::too_many_arguments)]
pub(super) fn resolve_hy4_weights(
    sess: &Session,
    arena: &WeightArena,
    model_cfg: &ModelConfig,
    hy4: &Hy4FlashConfig,
    plan: &SM70ExecutionPlan,
    rank: usize,
    stream: OnecatStream,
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
    let mut has_mxfp4_moe = false;
    let mut has_nvfp4_moe = false;
    let mut max_linear_ws_bytes = 0usize;
    let mut prepack_scratch = PrepackScratch::new();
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

        let q_a_proj = LinearWeight::resolve(arena, &format!("{sp}.q_a_proj"))?;
        let q_b_proj = LinearWeight::resolve(arena, &format!("{sp}.q_b_proj"))?;
        let kv_a_proj = LinearWeight::resolve(arena, &format!("{sp}.kv_a_proj_with_mqa"))?;
        let linear_gate = LinearWeight::resolve(arena, &format!("{sp}.linear_gate"))?;
        let o_proj = LinearWeight::resolve(arena, &format!("{sp}.o_proj"))?;
        for lw in [q_a_proj, q_b_proj, kv_a_proj, linear_gate, o_proj] {
            max_linear_ws_bytes = max_linear_ws_bytes.max(lw.prefill_workspace_bytes());
        }

        let attn = Hy4MlaWeights {
            q_a_proj,
            q_a_norm: req_ptr(arena, &format!("{sp}.q_a_layernorm.weight"))?,
            q_b_proj,
            kv_a_proj,
            kv_a_norm: req_ptr(arena, &format!("{sp}.kv_a_layernorm.weight"))?,
            w_uk: req_ptr(arena, &format!("{sp}.w_uk.weight"))?,
            w_uv: req_ptr(arena, &format!("{sp}.w_uv.weight"))?,
            linear_gate,
            o_proj,
            post_proj_norm: req_ptr(arena, &format!("{sp}.post_proj_norm.weight"))?,
            sink: req_ptr(arena, &format!("{sp}.learnable_sink_param"))?,
            indexer,
        };

        let mlp = if is_dense {
            let gate_up = LinearWeight::resolve(arena, &format!("{lp}.mlp.gate_up_proj"))?;
            let down = LinearWeight::resolve(arena, &format!("{lp}.mlp.down_proj"))?;
            max_linear_ws_bytes = max_linear_ws_bytes
                .max(gate_up.prefill_workspace_bytes())
                .max(down.prefill_workspace_bytes());
            let inter_loc = gate_up.out_features() / 2;
            dense_inter_local = dense_inter_local.max(inter_loc);
            Hy4MlpWeights::Dense {
                gate_up,
                down,
                post_fc2_norm: req_ptr(arena, &format!("{lp}.mlp.post_fc2_norm.weight"))?,
                inter_local: inter_loc,
            }
        } else {
            let ep = format!("{lp}.mlp.experts");
            let inter_local = (model_cfg.moe_intermediate_size / tp) as i32;
            let latent = model_cfg.moe_latent_dim as i32;
            let num_e = model_cfg.num_experts as i32;

            let experts = if let Some((w13_m, w13_p)) =
                arena.get_opt(&format!("{ep}.w13.nvfp4_codes"))
            {
                let (w13_sm, w13_sp) = arena.get(&format!("{ep}.w13.nvfp4_scales"))?;
                let w13_gscales = req_ptr(arena, &format!("{ep}.w13.nvfp4_gscales"))?;
                let (w2_m, w2_p) = arena.get(&format!("{ep}.w2.nvfp4_codes"))?;
                let (w2_sm, w2_sp) = arena.get(&format!("{ep}.w2.nvfp4_scales"))?;
                let w2_gscales = req_ptr(arena, &format!("{ep}.w2.nvfp4_gscales"))?;
                let w13_codes = DevicePtr::from_raw(w13_p);
                let w13_scales = DevicePtr::from_raw(w13_sp);
                let w2_codes = DevicePtr::from_raw(w2_p);
                let w2_scales = DevicePtr::from_raw(w2_sp);
                prepack_nvfp4_vec4_in_place(
                    sess,
                    w13_codes,
                    w13_scales,
                    w13_m.nbytes as usize,
                    w13_sm.nbytes as usize,
                    num_e,
                    2 * inter_local,
                    latent,
                    true,
                    &mut prepack_scratch,
                    stream,
                )?;
                prepack_nvfp4_vec4_in_place(
                    sess,
                    w2_codes,
                    w2_scales,
                    w2_m.nbytes as usize,
                    w2_sm.nbytes as usize,
                    num_e,
                    latent,
                    inter_local,
                    false,
                    &mut prepack_scratch,
                    stream,
                )?;
                has_nvfp4_moe = true;
                Hy4RoutedExperts::Nvfp4 {
                    w13_codes,
                    w13_scales,
                    w13_gscales,
                    w2_codes,
                    w2_scales,
                    w2_gscales,
                    vec4_interleaved: true,
                }
            } else if let Some((_, w13_p)) = arena.get_opt(&format!("{ep}.w13.mxfp4_blocks")) {
                let w13_codes = DevicePtr::from_raw(w13_p);
                let w13_scales = req_ptr(arena, &format!("{ep}.w13.mxfp4_scales"))?;
                let w2_codes = req_ptr(arena, &format!("{ep}.w2.mxfp4_blocks"))?;
                let w2_scales = req_ptr(arena, &format!("{ep}.w2.mxfp4_scales"))?;
                let w13_gscales = prepack_mxfp4_in_place(
                    sess,
                    w13_codes,
                    w13_scales,
                    num_e,
                    2 * inter_local,
                    latent,
                    true,
                    &mut prepack_scratch,
                    stream,
                )?;
                let w2_gscales = prepack_mxfp4_in_place(
                    sess,
                    w2_codes,
                    w2_scales,
                    num_e,
                    latent,
                    inter_local,
                    false,
                    &mut prepack_scratch,
                    stream,
                )?;
                has_mxfp4_moe = true;
                Hy4RoutedExperts::Mxfp4QpnGu {
                    w13_codes,
                    w13_scales,
                    w13_gscales,
                    w2_codes,
                    w2_scales,
                    w2_gscales,
                }
            } else {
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
                let group_size = latent / ng;
                let w13_qz_opt = arena.get_opt(&format!("{ep}.w13.qzeros"));
                let w13_qz = w13_qz_opt.map(|(_, p)| DevicePtr::from_raw(p));
                let w2_qz = arena
                    .get_opt(&format!("{ep}.w2.qzeros"))
                    .map(|(_, p)| DevicePtr::from_raw(p));
                let has_zp = w13_qz.is_some();
                let zeros_are_fp16 =
                    w13_qz_opt.is_some_and(|(m, _)| m.dtype == OnecatDtype::ONECAT_DTYPE_FP16);
                Hy4RoutedExperts::Wna16 {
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
                }
            };

            let down_proj = LinearWeight::resolve(arena, &format!("{lp}.mlp.routed_expert_down_proj"))?;
            let up_proj = LinearWeight::resolve(arena, &format!("{lp}.mlp.routed_expert_up_proj"))?;
            max_linear_ws_bytes = max_linear_ws_bytes
                .max(down_proj.prefill_workspace_bytes())
                .max(up_proj.prefill_workspace_bytes());

            Hy4MlpWeights::LatentMoe(Box::new(Hy4LatentMoeWeights {
                gate: req_ptr(arena, &format!("{lp}.mlp.gate.weight"))?,
                router_bias: req_ptr(arena, &format!("{lp}.mlp.gate.e_score_correction_bias"))?,
                down_proj,
                up_proj,
                experts,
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
                        let dn_gs = infer_gs(dn_meta, dn_sc_meta, inter_local);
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
                        let gate_up = LinearWeight::resolve(arena, &format!("{sh_base}.gate_up_proj"))?;
                        let down = LinearWeight::resolve(arena, &format!("{sh_base}.down_proj"))?;
                        max_linear_ws_bytes = max_linear_ws_bytes
                            .max(gate_up.prefill_workspace_bytes())
                            .max(down.prefill_workspace_bytes());
                        Hy4SharedExpertWeights::Linear { gate_up, down }
                    }
                },
                combine_output_norm: req_ptr(
                    arena,
                    &format!("{lp}.mlp.combine_output_norm.weight"),
                )?,
                inter_local,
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

    if prepack_scratch.buf.is_some() {
        ops_mem::stream_sync(stream)?;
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
        has_mxfp4_moe,
        has_nvfp4_moe,
        max_linear_ws_bytes,
    })
}
