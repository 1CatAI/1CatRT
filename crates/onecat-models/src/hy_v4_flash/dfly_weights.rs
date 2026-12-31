// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// 1CatRT — Hy4 / Hy4.1-Flash DFly2.1 Speculative Drafter Weights & State.
// Zero unsafe. Zero production `.unwrap()/.expect()`.

use std::collections::HashSet;

use anyhow::Result;
use onecat_ops::mem as ops_mem;
use onecat_ops::{DeviceBuffer, DevicePtr, OnecatStream, Session};
use onecat_plan::{Hy4FlashConfig, ModelConfig, SM70ExecutionPlan};
use onecat_weights::WeightArena;

use crate::LinearWeight;

use super::types::Hy4MlaWeights;

pub(super) struct Hy4DflyFusionWeights {
    pub(super) eh_proj: DevicePtr,
    pub(super) enorm: DevicePtr,
    pub(super) hnorm: DevicePtr,
    pub(super) gate: DevicePtr,
    pub(super) gate1: Option<DevicePtr>,
    pub(super) gate2: Option<DevicePtr>,
}

pub(super) struct Hy4DflyLogitCorrectionWeights {
    pub(super) hidden_norm: DevicePtr,
    pub(super) embed_norm: DevicePtr,
    pub(super) gate_proj: DevicePtr,
    pub(super) up_proj: DevicePtr,
    pub(super) down_proj: DevicePtr,
    pub(super) out_proj_local: DevicePtr,
    pub(super) inter_size: i32,
    pub(super) rank: i32,
    pub(super) slot_scales: Vec<f32>,
}

pub(super) struct Hy4DflyLayerWeights {
    pub(super) target_kv_layer: usize,
    pub(super) target_index_layer: usize,
    pub(super) num_local_heads: i32,
    pub(super) input_layernorm: DevicePtr,
    pub(super) post_attention_layernorm: DevicePtr,
    pub(super) attn: Hy4MlaWeights,
    pub(super) mlp_gate_up: LinearWeight,
    pub(super) mlp_down: LinearWeight,
    pub(super) mlp_inter_local: i32,
}

pub(super) struct Hy4DflyState {
    pub(super) steps: usize,
    pub(super) max_batch: usize,
    pub(super) target_index_topk: usize,
    pub(super) mask_token_id: i32,
    pub(super) final_norm: DevicePtr,
    pub(super) fusion: Hy4DflyFusionWeights,
    pub(super) logit_correction: Hy4DflyLogitCorrectionWeights,
    pub(super) layers: Vec<Hy4DflyLayerWeights>,
    // Per-sequence committed post-norm backbone hidden state `[max_batch, H]` FP16
    pub(super) d_seq_hidden: DeviceBuffer,
    // Draft-block staging & activations
    pub(super) d_tokens: DeviceBuffer,    // [max_b * max_w] i32
    pub(super) d_positions: DeviceBuffer, // [max_b * max_w] i32
    pub(super) d_slot_map: DeviceBuffer,  // [max_b * max_w] i32 (0..B*W-1)
    pub(super) d_t2s: DeviceBuffer,       // [max_b * max_w] i32
    pub(super) d_kv_lens: DeviceBuffer,   // [max_b * max_w] i32 (hist_last per draft tok)
    pub(super) d_seq_lens: DeviceBuffer,  // [max_b] i32 (base_kv_len per seq for tiered KV)
    pub(super) d_q_start: DeviceBuffer,   // [max_b + 1] i32 (query_start_loc for tiered KV)
    pub(super) d_perm_idx: DeviceBuffer,  // [max_w * max_b] i32 (slot-major gather)
    // Per-DFly-layer sparse topk snapshots borrowed from backbone `dfly_target_index_layers`
    pub(super) d_cand_topk: Vec<DeviceBuffer>, // [max_b * (steps + 1), target_index_topk] i32
    pub(super) d_seq_topk: Vec<DeviceBuffer>,  // [max_b, target_index_topk] i32
    pub(super) d_step_topk: Vec<DeviceBuffer>, // [max_b * max_w, target_index_topk] i32
    pub(super) seq_topk_valid: Vec<bool>,      // [max_b]
    pub(super) last_verify_captured_topk: bool,
    pub(super) d_blocks: DeviceBuffer,    // [max_b * max_w, H] FP16
    pub(super) d_norm: DeviceBuffer,      // [max_b * max_w, H] FP16
    pub(super) d_out: DeviceBuffer,       // [max_b * max_w, H] FP16
    pub(super) d_extra_kv: DeviceBuffer,  // [max_b * max_w, 576] FP16
    pub(super) d_mlp_gu: DeviceBuffer,    // [max_b * max_w, 2 * dfly_inter_loc] FP16
    pub(super) d_mlp_act: DeviceBuffer,   // [max_b * max_w, dfly_inter_loc] FP16
    // Fusion & LogitCorrection scratch
    pub(super) d_anchor_h: DeviceBuffer,    // [max_b, H] FP16
    pub(super) d_target_h: DeviceBuffer,    // [max_b, H] FP16
    pub(super) d_norm_a: DeviceBuffer,      // [max_b, H] FP16
    pub(super) d_norm_b: DeviceBuffer,      // [max_b, H] FP16
    pub(super) d_concat: DeviceBuffer,      // [max_b, 2 * H] FP16
    pub(super) d_fused: DeviceBuffer,       // [max_b, H] FP16
    pub(super) d_slot_h: DeviceBuffer,      // [max_w * max_b, H] FP16
    pub(super) d_base_logits: DeviceBuffer, // [max_w * max_b, V_loc] FP16
    pub(super) d_lc_gate: DeviceBuffer,     // [max_b, lc_inter] FP16
    pub(super) d_lc_up: DeviceBuffer,       // [max_b, lc_inter] FP16
    pub(super) d_lc_gu: DeviceBuffer,       // [max_b, 2 * lc_inter] FP16
    pub(super) d_lc_act: DeviceBuffer,      // [max_b, lc_inter] FP16
    pub(super) d_lc_low: DeviceBuffer,      // [max_b, lc_rank] FP16
    pub(super) d_prev_toks: DeviceBuffer,   // [max_b] i32
    pub(super) d_prev_emb: DeviceBuffer,    // [max_b, H] FP16
    pub(super) d_local_v: DeviceBuffer,     // [max_b] FP32
    pub(super) d_local_id: DeviceBuffer,    // [max_b] i32
    pub(super) d_gath_v: DeviceBuffer,      // [tp * max_b] FP32
    pub(super) d_gath_id: DeviceBuffer,     // [tp * max_b] i32
    pub(super) d_drafts_sm: DeviceBuffer,   // [max_w * max_b] i32 (slot-major)
    // Engram history snapshot taken before Target Verify for exact rollback on partial accept
    pub(super) engram_snap: Vec<Vec<(usize, [i32; 2])>>,
    pub(super) verify_tokens_snap: Vec<Vec<i32>>,
    pub(super) graph_seen: HashSet<u64>,
    pub(super) graph_failed: HashSet<u64>,
    pub(super) p2p_primed: bool,
}

fn opt_ptr(arena: &WeightArena, name: &str) -> Option<DevicePtr> {
    arena.get_opt(name).map(|(_, p)| DevicePtr::from_raw(p))
}

fn req_ptr(arena: &WeightArena, name: &str) -> Result<DevicePtr> {
    let (_, p) = arena.get(name)?;
    Ok(DevicePtr::from_raw(p))
}

impl Hy4DflyState {
    pub(super) fn try_load(
        sess: &Session,
        arena: &WeightArena,
        model_cfg: &ModelConfig,
        hy4: &Hy4FlashConfig,
        plan: &SM70ExecutionPlan,
        vocab_local: usize,
        stream: OnecatStream,
    ) -> Result<Option<Self>> {
        if plan.mtp_steps == 0
            || hy4.dfly_num_layers == 0
            || !hy4.dfly_enable_logit_correction
            || arena.get_opt("dfly.final_norm.weight").is_none()
            || arena
                .get_opt("dfly.logit_correction.out_proj.weight")
                .is_none()
        {
            return Ok(None);
        }

        let cap = if hy4.dfly_sample_from_anchor {
            hy4.dfly_block_size
        } else {
            hy4.dfly_block_size.saturating_sub(1)
        };
        let max_k = if hy4.dfly_logit_correction_num_slots > 0 {
            cap.min(hy4.dfly_logit_correction_num_slots)
        } else {
            cap
        }
        .clamp(1, 7);
        let steps = plan.mtp_steps.clamp(1, max_k);
        let max_batch = plan.max_concurrency.clamp(1, 32);
        let tp = plan.tp_size.max(1);
        let h = model_cfg.hidden_size;
        let max_bw = max_batch * steps;

        let fusion = Hy4DflyFusionWeights {
            eh_proj: req_ptr(arena, "dfly.mtp_fusion.eh_proj.weight")?,
            enorm: req_ptr(arena, "dfly.mtp_fusion.enorm.weight")?,
            hnorm: req_ptr(arena, "dfly.mtp_fusion.hnorm.weight")?,
            gate: req_ptr(arena, "dfly.mtp_fusion.gate")?,
            gate1: opt_ptr(arena, "dfly.mtp_fusion.gate1"),
            gate2: opt_ptr(arena, "dfly.mtp_fusion.gate2"),
        };

        let lc_inter = hy4.dfly_logit_correction_inter;
        let lc_rank = hy4.dfly_logit_correction_rank;
        let slot_scales =
            if let Some((meta, ptr)) = arena.get_opt("dfly.logit_correction.slot_scale") {
                let n = meta.shape.first().copied().unwrap_or(steps as i64).max(1) as usize;
                let mut host = vec![1.0f32; n];
                ops_mem::memcpy_d2h_slice_async(&mut host, DevicePtr::from_raw(ptr), stream)?;
                ops_mem::stream_sync(stream)?;
                host
            } else {
                vec![1.0f32; steps]
            };
        let logit_correction = Hy4DflyLogitCorrectionWeights {
            hidden_norm: req_ptr(arena, "dfly.logit_correction.hidden_norm.weight")?,
            embed_norm: req_ptr(arena, "dfly.logit_correction.embed_norm.weight")?,
            gate_proj: req_ptr(arena, "dfly.logit_correction.gate_proj.weight")?,
            up_proj: req_ptr(arena, "dfly.logit_correction.up_proj.weight")?,
            down_proj: req_ptr(arena, "dfly.logit_correction.down_proj.weight")?,
            out_proj_local: req_ptr(arena, "dfly.logit_correction.out_proj.weight")?,
            inter_size: lc_inter as i32,
            rank: lc_rank as i32,
            slot_scales,
        };

        let mut layers = Vec::with_capacity(hy4.dfly_num_layers);
        let mut max_mlp_inter_loc = 1usize;
        for d in 0..hy4.dfly_num_layers {
            let lp = format!("dfly.layers.{d}");
            let ap = format!("{lp}.self_attn");
            let mlp_gate_up = LinearWeight::resolve(arena, &format!("{lp}.mlp.gate_up_proj"))?;
            let mlp_down = LinearWeight::resolve(arena, &format!("{lp}.mlp.down_proj"))?;
            let inter_loc = (mlp_gate_up.out_features() / 2) as usize;
            max_mlp_inter_loc = max_mlp_inter_loc.max(inter_loc);
            let target_kv_layer = hy4
                .dfly_target_kv_layers
                .get(d)
                .copied()
                .unwrap_or(model_cfg.num_hidden_layers.saturating_sub(1));
            let target_index_layer = hy4
                .dfly_target_index_layers
                .get(d)
                .copied()
                .unwrap_or(target_kv_layer);
            layers.push(Hy4DflyLayerWeights {
                target_kv_layer,
                target_index_layer,
                num_local_heads: (hy4.sparse_num_heads / tp) as i32,
                input_layernorm: req_ptr(arena, &format!("{lp}.input_layernorm.weight"))?,
                post_attention_layernorm: req_ptr(
                    arena,
                    &format!("{lp}.post_attention_layernorm.weight"),
                )?,
                attn: Hy4MlaWeights {
                    q_a_proj: LinearWeight::resolve(arena, &format!("{ap}.q_a_proj"))?,
                    q_a_norm: req_ptr(arena, &format!("{ap}.q_a_layernorm.weight"))?,
                    q_b_proj: LinearWeight::resolve(arena, &format!("{ap}.q_b_proj"))?,
                    kv_a_proj: LinearWeight::resolve(arena, &format!("{ap}.kv_a_proj_with_mqa"))?,
                    kv_a_norm: req_ptr(arena, &format!("{ap}.kv_a_layernorm.weight"))?,
                    w_uk: req_ptr(arena, &format!("{ap}.w_uk.weight"))?,
                    w_uv: req_ptr(arena, &format!("{ap}.w_uv.weight"))?,
                    linear_gate: LinearWeight::resolve(arena, &format!("{ap}.linear_gate"))?,
                    o_proj: LinearWeight::resolve(arena, &format!("{ap}.o_proj"))?,
                    post_proj_norm: opt_ptr(arena, &format!("{ap}.post_proj_norm.weight"))
                        .unwrap_or_else(DevicePtr::null),
                    sink: req_ptr(arena, &format!("{ap}.learnable_sink_param"))?,
                    indexer: None,
                },
                mlp_gate_up,
                mlp_down,
                mlp_inter_local: inter_loc as i32,
            });
        }

        let kv_dim = hy4.kv_head_dim();
        let backbone_topk =
            (hy4.compressed_indexer_group_topk * hy4.compressed_indexer_ratio.max(1)).max(1);
        let target_index_topk = if hy4.dfly_target_index_topk > 0 {
            hy4.dfly_target_index_topk.min(backbone_topk)
        } else {
            backbone_topk
        };
        let max_cand_rows = max_batch * (steps + 1);
        let mut d_cand_topk = Vec::with_capacity(layers.len());
        let mut d_seq_topk = Vec::with_capacity(layers.len());
        let mut d_step_topk = Vec::with_capacity(layers.len());
        for _ in 0..layers.len() {
            d_cand_topk.push(sess.alloc_zeroed(max_cand_rows * target_index_topk * 4, stream)?);
            d_seq_topk.push(sess.alloc_zeroed(max_batch * target_index_topk * 4, stream)?);
            d_step_topk.push(sess.alloc_zeroed(max_bw * target_index_topk * 4, stream)?);
        }
        Ok(Some(Self {
            steps,
            max_batch,
            target_index_topk,
            mask_token_id: hy4.dfly_mask_token_id,
            final_norm: req_ptr(arena, "dfly.final_norm.weight")?,
            fusion,
            logit_correction,
            layers,
            d_seq_hidden: sess.alloc_zeroed(max_batch * h * 2, stream)?,
            d_tokens: sess.alloc_zeroed(max_bw * 4, stream)?,
            d_positions: sess.alloc_zeroed(max_bw * 4, stream)?,
            d_slot_map: sess.alloc_zeroed(max_bw * 4, stream)?,
            d_t2s: sess.alloc_zeroed(max_bw * 4, stream)?,
            d_kv_lens: sess.alloc_zeroed(max_bw * 4, stream)?,
            d_seq_lens: sess.alloc_zeroed(max_batch * 4, stream)?,
            d_q_start: sess.alloc_zeroed((max_batch + 1) * 4, stream)?,
            d_perm_idx: sess.alloc_zeroed(max_bw * 4, stream)?,
            d_cand_topk,
            d_seq_topk,
            d_step_topk,
            seq_topk_valid: vec![false; max_batch],
            last_verify_captured_topk: false,
            d_blocks: sess.alloc_buffer(max_bw * h * 2)?,
            d_norm: sess.alloc_buffer(max_bw * h * 2)?,
            d_out: sess.alloc_buffer(max_bw * h * 2)?,
            d_extra_kv: sess.alloc_buffer(max_bw * kv_dim * 2)?,
            d_mlp_gu: sess.alloc_buffer(max_bw * 2 * max_mlp_inter_loc * 2)?,
            d_mlp_act: sess.alloc_buffer(max_bw * max_mlp_inter_loc * 2)?,
            d_anchor_h: sess.alloc_buffer(max_batch * h * 2)?,
            d_target_h: sess.alloc_buffer(max_batch * h * 2)?,
            d_norm_a: sess.alloc_buffer(max_batch * h * 2)?,
            d_norm_b: sess.alloc_buffer(max_batch * h * 2)?,
            d_concat: sess.alloc_buffer(max_batch * 2 * h * 2)?,
            d_fused: sess.alloc_buffer(max_batch * h * 2)?,
            d_slot_h: sess.alloc_buffer(max_bw * h * 2)?,
            d_base_logits: sess.alloc_buffer(max_bw * vocab_local * 2)?,
            d_lc_gate: sess.alloc_buffer(max_batch * lc_inter * 2)?,
            d_lc_up: sess.alloc_buffer(max_batch * lc_inter * 2)?,
            d_lc_gu: sess.alloc_buffer(max_batch * 2 * lc_inter * 2)?,
            d_lc_act: sess.alloc_buffer(max_batch * lc_inter * 2)?,
            d_lc_low: sess.alloc_buffer(max_batch * lc_rank * 2)?,
            d_prev_toks: sess.alloc_zeroed(max_batch * 4, stream)?,
            d_prev_emb: sess.alloc_buffer(max_batch * h * 2)?,
            d_local_v: sess.alloc_zeroed(max_batch * 4, stream)?,
            d_local_id: sess.alloc_zeroed(max_batch * 4, stream)?,
            d_gath_v: sess.alloc_zeroed(tp * max_batch * 4, stream)?,
            d_gath_id: sess.alloc_zeroed(tp * max_batch * 4, stream)?,
            d_drafts_sm: sess.alloc_zeroed(max_bw * 4, stream)?,
            engram_snap: Vec::new(),
            verify_tokens_snap: Vec::new(),
            graph_seen: HashSet::new(),
            graph_failed: HashSet::new(),
            p2p_primed: false,
        }))
    }
}
