// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// 1CatRT — Hy4 / Hy4.1-Flash configuration parsing (hybrid 1:3 Sparse/SWA MLA,
// iHC 4-stream, LatentMoE 512E, 4x Engram tables, Gated Ratio-4 Compressed Indexer,
// and DFly2 / DFly2.1 5-layer speculative drafter).

use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::config::KvCodecKind;
use crate::model_config::{ModelConfig, ModelFamily};

/// Per-layer Engram table prime vocab sizes (1-based `layer_id` in config -> 0-based `layer_idx`).
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct Hy4EngramLayerSpec {
    pub layer_idx: usize,
    pub config_layer_id: usize,
    pub primes: Vec<i64>,
}

/// Architecture-specific parameters for `ModelFamily::HyV4Flash` (Hy4-Flash & Hy4.1-Flash).
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct Hy4FlashConfig {
    pub is_swa_layer: Vec<bool>,
    pub is_dense_mlp_layer: Vec<bool>,
    pub q_lora_rank: usize,
    pub kv_lora_rank: usize,
    pub qk_nope_head_dim: usize,
    pub qk_rope_head_dim: usize,
    pub v_head_dim: usize,
    pub sparse_num_heads: usize,
    pub swa_num_heads: usize,
    pub sliding_window: usize,
    pub sparse_rope_theta: f64,
    pub swa_rope_theta: f64,
    pub hc_mult: usize,
    pub hc_magnitude: f32,
    pub hc_eps: f32,
    pub swiglu_limit: f32,
    pub sandwich_norm: bool,
    pub compressed_indexer_ratio: usize,
    pub compressed_indexer_num_heads: usize,
    pub compressed_indexer_head_dim: usize,
    pub compressed_indexer_group_topk: usize,
    pub engram_max_ngram_size: usize,
    pub engram_n_head_per_ngram: usize,
    pub engram_head_dim: usize,
    pub engram_pad_id: i32,
    pub engram_seed: u64,
    pub engram_layers: Vec<Hy4EngramLayerSpec>,
    // DFly2 / DFly2.1 speculative draft configuration
    pub dfly_num_layers: usize,
    pub dfly_block_size: usize,
    pub dfly_intermediate_size: usize,
    pub dfly_mask_token_id: i32,
    pub dfly_target_kv_layers: Vec<usize>,
    pub dfly_target_index_layers: Vec<usize>,
    pub dfly_target_index_topk: usize,
    pub dfly_sample_from_anchor: bool,
    pub dfly_use_fuse012: bool,
    pub dfly_enable_logit_correction: bool,
    pub dfly_logit_correction_rank: usize,
    pub dfly_logit_correction_inter: usize,
    pub dfly_logit_correction_num_slots: usize,
    pub dfly_enable_confidence_head: bool,
    pub dfly_confidence_head_with_lc: bool,
}

impl Hy4FlashConfig {
    pub fn num_sparse_layers(&self) -> usize {
        self.is_swa_layer.iter().filter(|&&s| !s).count()
    }

    pub fn num_swa_layers(&self) -> usize {
        self.is_swa_layer.iter().filter(|&&s| s).count()
    }

    /// Sparse-only MLA KV bytes per token for one sparse layer under `kv_codec`:
    /// - `Fp16`: `576 * 2 = 1152` B/tok
    /// - `Fp8E4m3` (`fp8_ds_mla`): `512` B FP8 E4M3FN latent + `4 * 4 = 16` B FP32 scales + `64 * 2 = 128` B FP16 RoPE = `656` B/tok
    /// - `Int8PerTokenHead`: `576` B INT8 + `4` B FP32 scale = `580` B/tok
    pub fn sparse_kv_bytes_per_token(&self, kv_codec: KvCodecKind) -> u64 {
        match kv_codec {
            KvCodecKind::Fp8E4m3 => {
                let latent = self.kv_lora_rank as u64;
                let groups = latent.div_ceil(128);
                let rope = (self.qk_rope_head_dim as u64) * 2;
                latent + groups * 4 + rope
            }
            KvCodecKind::Int8PerTokenHead => (self.kv_head_dim() as u64) + 4,
            KvCodecKind::Fp16 | KvCodecKind::Nvfp4Planar | KvCodecKind::Tq4Nc => {
                (self.kv_head_dim() as u64) * 2
            }
        }
    }

    /// Sparse-only MLA KV + FP16 compressed-indexer bytes per KV block (16 tokens default).
    /// SWA layers live in a bounded per-sequence FP16 modulo ring (`SwaRingManager`) rather than the global paged pool.
    pub fn kv_bytes_per_block(
        &self,
        _num_layers: usize,
        block_size: u64,
        kv_codec: KvCodecKind,
    ) -> u64 {
        let sparse = self.num_sparse_layers() as u64;
        let kv_b = sparse * block_size * self.sparse_kv_bytes_per_token(kv_codec);
        let groups = block_size.div_ceil(self.compressed_indexer_ratio.max(1) as u64);
        let idx_b = sparse * groups * (self.compressed_indexer_head_dim as u64) * 2;
        kv_b + idx_b
    }

    /// Number of paired K/V layers in `PagedKvArena` needed to store all `num_swa_layers()` single-tensor MLA SWA layers.
    pub fn swa_paired_layers(&self) -> usize {
        self.num_swa_layers().div_ceil(2)
    }

    pub fn kv_head_dim(&self) -> usize {
        self.kv_lora_rank + self.qk_rope_head_dim
    }

    pub fn attn_kernel_name(kv_codec: KvCodecKind) -> &'static str {
        match kv_codec {
            KvCodecKind::Fp8E4m3 => "flash_v100_mla_latent576_fp8_ds_mla_sm70",
            KvCodecKind::Int8PerTokenHead => "flash_v100_mla_latent576_i8_sm70",
            _ => "flash_v100_mla_latent576_fp16_sm70",
        }
    }

    pub fn kv_codec_label(kv_codec: KvCodecKind) -> &'static str {
        match kv_codec {
            KvCodecKind::Fp8E4m3 => "fp8_ds_mla",
            other => other.as_str(),
        }
    }

    /// Active SWA modulo rings for `max_batch`. Single-stream (`max_batch == 1`) needs only
    /// 2 active rings (1 live + 1 spare) plus the dummy ring, avoiding 150+ MiB of idle ring VRAM.
    #[inline]
    pub const fn swa_active_rings(max_batch: usize) -> usize {
        if max_batch <= 1 { 2 } else { max_batch + 2 }
    }

    /// Resolves Hy4 SWA modulo-ring layout using [`Self::swa_active_rings`].
    pub fn swa_ring_layout(
        &self,
        block_size: usize,
        max_chunk: usize,
        max_batch: usize,
        prefix_slots: usize,
    ) -> crate::Inkling2CacheLayout {
        let swa_paired = self.swa_paired_layers();
        let kv_dim = self.kv_head_dim();
        let swa_window = self.sliding_window.max(512);
        let mut layout = crate::Inkling2CacheLayout::resolve(
            self.num_sparse_layers(),
            swa_paired,
            0,
            0,
            KvCodecKind::Fp16,
            block_size,
            1,
            kv_dim,
            swa_window,
            max_chunk,
            max_batch,
            prefix_slots,
        );
        let rings = Self::swa_active_rings(max_batch);
        if rings != layout.num_active_rings && layout.ring_blocks > 0 {
            let aux_bpb = crate::Inkling2CacheLayout::bytes_per_block_per_visit(
                block_size,
                1,
                kv_dim,
                KvCodecKind::Fp16,
            );
            layout.num_active_rings = rings;
            layout.swa_ring_total_blocks = (rings + 1) * layout.ring_blocks + 1;
            layout.main_swa_fixed_bytes =
                swa_paired * (layout.swa_ring_total_blocks + layout.swa_prefix_total_blocks) * aux_bpb;
            layout.total_swa_fixed_bytes = layout.main_swa_fixed_bytes;
        }
        layout
    }

    /// Computes `(eff_kv_bytes, swa_fixed_bytes, kv_block_bytes, prefix_slots)` for Hy4/Hy4.1-Flash.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn kv_layout(
        &self,
        model_cfg: &ModelConfig,
        config: &crate::EngineConfig,
        kv_cache_bytes: u64,
        (prefill_chunk, mtp_steps, prefix_ratio): (usize, usize, f32),
    ) -> (u64, u64, u64, usize) {
        let block_size = config.block_size;
        let enable_prefix_cache = config.enable_prefix_cache;
        let bpb = self
            .kv_bytes_per_block(
                model_cfg.num_hidden_layers,
                block_size as u64,
                config.kv_codec,
            )
            .max(1);
        let swa_paired = self.swa_paired_layers();
        let kv_dim = self.kv_head_dim();
        let max_batch = config.max_concurrency.clamp(1, 64);
        let chunk_eff = prefill_chunk.max(mtp_steps + 1);
        let base_layout = self.swa_ring_layout(block_size, chunk_eff, max_batch, 0);
        let free_after_rings =
            kv_cache_bytes.saturating_sub(base_layout.total_swa_fixed_bytes as u64);
        let min_kv =
            crate::vram_budget::target_min_kv_bytes(config, model_cfg, bpb, free_after_rings);
        let aux_bpb = crate::Inkling2CacheLayout::bytes_per_block_per_visit(
            block_size,
            1,
            kv_dim,
            KvCodecKind::Fp16,
        ) as u64;
        let slot_bytes = (swa_paired as u64)
            .saturating_mul(base_layout.tail_blocks as u64)
            .saturating_mul(aux_bpb);
        let (prefix_slots, _) = crate::state_pool_budget::compute_unified_prefix_state_slots(
            enable_prefix_cache,
            slot_bytes,
            free_after_rings,
            max_batch,
            min_kv,
            prefix_ratio,
        );
        let layout = self.swa_ring_layout(block_size, chunk_eff, max_batch, prefix_slots);
        let swa_fixed = layout.total_swa_fixed_bytes as u64;
        (
            kv_cache_bytes.saturating_sub(swa_fixed),
            swa_fixed,
            bpb,
            prefix_slots,
        )
    }
}

fn opt_usize(v: &Value, key: &str, default: usize) -> usize {
    v.get(key)
        .and_then(Value::as_u64)
        .map_or(default, |n| n as usize)
}

fn opt_f64(v: &Value, key: &str, default: f64) -> f64 {
    v.get(key).and_then(Value::as_f64).unwrap_or(default)
}

fn opt_bool(v: &Value, key: &str, default: bool) -> bool {
    v.get(key).and_then(Value::as_bool).unwrap_or(default)
}

pub(crate) fn apply_hy4_json_overrides(cfg: &mut ModelConfig, root: &Value, text: &Value) {
    if cfg.family != ModelFamily::HyV4Flash {
        return;
    }

    let num_layers = cfg.num_hidden_layers;
    let is_swa_layer: Vec<bool> =
        if let Some(arr) = text.get("layer_types").and_then(Value::as_array) {
            arr.iter()
                .map(|v| v.as_str() == Some("sliding_attention"))
                .collect()
        } else if let Some(arr) = text.get("swa_pattern").and_then(Value::as_array) {
            arr.iter().map(|v| v.as_i64() == Some(1)).collect()
        } else {
            (0..num_layers)
                .map(|i| !(i < 2 || (i - 1) % 4 == 0))
                .collect()
        };

    let is_dense_mlp_layer: Vec<bool> =
        if let Some(arr) = text.get("mlp_layer_types").and_then(Value::as_array) {
            arr.iter().map(|v| v.as_str() == Some("dense")).collect()
        } else {
            let first_k = opt_usize(text, "first_k_dense_replace", 1);
            (0..num_layers).map(|i| i < first_k).collect()
        };

    let q_lora_rank = opt_usize(text, "q_lora_rank", 1024);
    let kv_lora_rank = opt_usize(text, "kv_lora_rank", 512);
    let qk_nope_head_dim = opt_usize(text, "qk_nope_head_dim", 192);
    let qk_rope_head_dim = opt_usize(text, "qk_rope_head_dim", 64);
    let v_head_dim = opt_usize(text, "v_head_dim", 256);
    let sparse_num_heads = opt_usize(text, "num_attention_heads", 32);
    let swa_num_heads = opt_usize(text, "swa_num_attention_heads", 64);
    let sliding_window = opt_usize(text, "sliding_window", 512);

    let rope = text.get("rope_parameters");
    let sparse_rope_theta = rope
        .and_then(|r| {
            r.get("deepseek_sparse_attention")
                .or_else(|| r.get("indexed_attention"))
                .or_else(|| r.get("sparse_attention"))
        })
        .and_then(|r| r.get("rope_theta"))
        .and_then(Value::as_f64)
        .unwrap_or(10_000_000.0);
    let swa_rope_theta = rope
        .and_then(|r| r.get("sliding_attention"))
        .and_then(|r| r.get("rope_theta"))
        .and_then(Value::as_f64)
        .unwrap_or(10_000.0);

    // Parse MRoPE section from nested rope_parameters
    if cfg.mrope_section.is_none()
        && let Some(sec) = rope
            .and_then(|r| {
                r.get("deepseek_sparse_attention")
                    .or_else(|| r.get("sliding_attention"))
            })
            .and_then(|r| r.get("mrope_section"))
            .and_then(Value::as_array)
        && sec.len() == 3
        && let (Some(a), Some(b), Some(c)) = (sec[0].as_i64(), sec[1].as_i64(), sec[2].as_i64())
    {
        cfg.mrope_section = Some([a as i32, b as i32, c as i32]);
        cfg.mrope_interleaved = Some(true);
    }

    let engram_max_ngram_size = opt_usize(text, "engram_max_ngram_size", 3);
    let engram_n_head_per_ngram = opt_usize(text, "engram_n_head_per_ngram", 8);
    let engram_n_embed_per_ngram = opt_usize(text, "engram_n_embed_per_ngram", 768);
    let engram_head_dim = engram_n_embed_per_ngram / engram_n_head_per_ngram.max(1);
    let engram_pad_id = text
        .get("engram_pad_id")
        .and_then(Value::as_i64)
        .unwrap_or(120_002) as i32;
    let engram_seed = text.get("engram_seed").and_then(Value::as_u64).unwrap_or(0);

    let mut engram_layers = Vec::new();
    if let Some(ids) = text.get("engram_layer_ids").and_then(Value::as_array) {
        let groups = text.get("engram_layer_head_vocab_sizes");
        for id_v in ids {
            if let Some(cfg_id) = id_v.as_u64() {
                let cfg_id = cfg_id as usize;
                // Config uses 1-based layer IDs [2, 12, 22, 32] -> 0-based model.layers.{1, 11, 21, 31}.
                let layer_idx = cfg_id.saturating_sub(1);
                let mut primes = Vec::new();
                if let Some(orders) = groups
                    .and_then(|g| g.get(cfg_id.to_string()))
                    .and_then(Value::as_array)
                {
                    for order in orders {
                        if let Some(arr) = order.as_array() {
                            for p in arr {
                                if let Some(pv) = p.as_i64() {
                                    primes.push(pv);
                                }
                            }
                        }
                    }
                }
                engram_layers.push(Hy4EngramLayerSpec {
                    layer_idx,
                    config_layer_id: cfg_id,
                    primes,
                });
            }
        }
    }

    let dfly_num_layers = opt_usize(root, "dfly_num_hidden_layers", 0);
    let dfly_block_size = opt_usize(
        root,
        "dfly_block_size",
        if dfly_num_layers > 0 { 6 } else { 0 },
    );
    let dfly_intermediate_size = opt_usize(root, "dfly_intermediate_size", 9216);
    let dfly_mask_token_id = root
        .get("dfly_mask_token_id")
        .and_then(Value::as_i64)
        .unwrap_or(120_009) as i32;
    let dfly_target_kv_layers: Vec<usize> = root
        .get("dfly_target_kv_layers")
        .and_then(Value::as_array)
        .map(|a| {
            a.iter()
                .filter_map(Value::as_u64)
                .map(|v| v as usize)
                .collect()
        })
        .unwrap_or_default();
    let dfly_target_index_layers: Vec<usize> = root
        .get("dfly_target_index_layer")
        .or_else(|| root.get("dfly_target_index_layers"))
        .and_then(Value::as_array)
        .map(|a| {
            a.iter()
                .filter_map(Value::as_u64)
                .map(|v| v as usize)
                .collect()
        })
        .unwrap_or_else(|| dfly_target_kv_layers.clone());
    let dfly_target_index_topk = opt_usize(
        root,
        "dfly_target_index_topk",
        opt_usize(text, "compressed_indexer_group_topk", 512)
            .saturating_mul(opt_usize(text, "compressed_indexer_compress_ratio", 4)),
    );
    let dfly_sample_from_anchor = opt_bool(root, "dfly_sample_from_anchor", false);
    let dfly_use_fuse012 = opt_bool(root, "dfly_use_mtp_fuse012", false)
        || root.get("dfly_mtp_fusion").and_then(Value::as_str) == Some("fuse012");
    let dfly_enable_logit_correction = opt_bool(root, "dfly_enable_logit_correction", false);
    let dfly_logit_correction_rank = opt_usize(root, "dfly_logit_correction_rank", 128);
    let dfly_logit_correction_inter =
        opt_usize(root, "dfly_logit_correction_intermediate_size", 3072);
    let dfly_logit_correction_num_slots = opt_usize(
        root,
        "dfly_logit_correction_num_slots",
        if dfly_enable_logit_correction { 7 } else { 0 },
    );
    let dfly_enable_confidence_head = opt_bool(root, "dfly_enable_confidence_head", false);
    let dfly_confidence_head_with_lc = opt_bool(root, "dfly_confidence_head_with_lc", false);

    // Normalize top-level ModelConfig fields for shared engine/budget math:
    cfg.num_experts = opt_usize(text, "n_routed_experts", cfg.num_experts);
    cfg.num_experts_per_tok = opt_usize(text, "num_experts_per_tok", 16);
    cfg.moe_intermediate_size = opt_usize(text, "moe_intermediate_size", 1536);
    cfg.moe_latent_dim = opt_usize(text, "routed_expert_hidden_size", 1536);
    cfg.shared_expert_intermediate_size = cfg.moe_intermediate_size;
    cfg.moe_routed_scale = opt_f64(text, "routed_scaling_factor", 3.998) as f32;
    cfg.num_key_value_heads = 1; // MLA absorbed latent KV (1 latent head of dim 576)
    cfg.head_dim = kv_lora_rank + qk_rope_head_dim;
    cfg.rotary_dim = qk_rope_head_dim;
    cfg.rope_theta = sparse_rope_theta;
    cfg.attn_output_gate = opt_bool(text, "gated_mla", true);
    cfg.gemma_rms_norm = false;
    cfg.has_dflash2 = dfly_num_layers > 0;
    if dfly_num_layers > 0 {
        cfg.mtp_num_hidden_layers = dfly_num_layers;
    }

    cfg.hy4 = Some(Hy4FlashConfig {
        is_swa_layer,
        is_dense_mlp_layer,
        q_lora_rank,
        kv_lora_rank,
        qk_nope_head_dim,
        qk_rope_head_dim,
        v_head_dim,
        sparse_num_heads,
        swa_num_heads,
        sliding_window,
        sparse_rope_theta,
        swa_rope_theta,
        hc_mult: opt_usize(text, "hc_mult", 4),
        hc_magnitude: opt_f64(text, "hc_magnitude", 2.0) as f32,
        hc_eps: opt_f64(text, "hc_eps", 1e-6) as f32,
        swiglu_limit: opt_f64(text, "swiglu_limit", 10.0) as f32,
        sandwich_norm: opt_bool(text, "sandwich_norm", true),
        compressed_indexer_ratio: opt_usize(text, "compressed_indexer_compress_ratio", 4),
        compressed_indexer_num_heads: opt_usize(text, "compressed_indexer_num_attention_heads", 16),
        compressed_indexer_head_dim: opt_usize(text, "compressed_indexer_head_dim", 128),
        compressed_indexer_group_topk: opt_usize(text, "compressed_indexer_group_topk", 512),
        engram_max_ngram_size,
        engram_n_head_per_ngram,
        engram_head_dim,
        engram_pad_id,
        engram_seed,
        engram_layers,
        dfly_num_layers,
        dfly_block_size,
        dfly_intermediate_size,
        dfly_mask_token_id,
        dfly_target_kv_layers,
        dfly_target_index_layers,
        dfly_target_index_topk,
        dfly_sample_from_anchor,
        dfly_use_fuse012,
        dfly_enable_logit_correction,
        dfly_logit_correction_rank,
        dfly_logit_correction_inter,
        dfly_logit_correction_num_slots,
        dfly_enable_confidence_head,
        dfly_confidence_head_with_lc,
    });
}

pub(crate) fn resolve_hy4_spec(
    config: &crate::EngineConfig,
    model_cfg: &crate::ModelConfig,
    k: usize,
    n_layers: usize,
) -> (crate::AccelDecision<crate::SpecAccelPolicy>, usize) {
    let max_k = model_cfg
        .hy4
        .as_ref()
        .map_or(0, |h| h.dfly_block_size.saturating_sub(1));
    if model_cfg.has_dflash2 && max_k > 0 {
        let dk = k.min(max_k);
        let mode = if config.spec_dynamic && model_cfg.family.supports_dynamic_k() && dk > 1 {
            format!("dynamic K<={dk}")
        } else {
            format!("fixed K={dk}")
        };
        (
            crate::AccelDecision::active(
                crate::SpecAccelPolicy::DFlash2Parallel,
                format!("DFly-{dk} ({mode}) parallel block draft + {n_layers}L verify"),
            ),
            dk,
        )
    } else {
        (
            crate::AccelDecision::fallback(
                crate::SpecAccelPolicy::None,
                "no DFly draft layers present in checkpoint",
            ),
            0,
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::model_config::ModelConfig;

    #[test]
    fn parses_hy41_flash_config_and_kv_budget() {
        let mut layer_types = Vec::with_capacity(42);
        for i in 0..42 {
            if i < 2 || (i - 1) % 4 == 0 {
                layer_types.push("indexed_attention");
            } else {
                layer_types.push("sliding_attention");
            }
        }
        let mut mlp_types = vec!["moe"; 42];
        mlp_types[0] = "dense";
        let cfg_json = serde_json::json!({
            "architectures": ["HyV4FlashForConditionalGeneration"],
            "model_type": "hy_v4_flash",
            "vocab_size": 128000,
            "hidden_size": 3072,
            "intermediate_size": 10240,
            "num_hidden_layers": 42,
            "num_attention_heads": 64,
            "num_key_value_heads": 64,
            "rms_norm_eps": 1e-6,
            "layer_types": layer_types,
            "mlp_layer_types": mlp_types,
            "q_lora_rank": 1024,
            "kv_lora_rank": 512,
            "qk_nope_head_dim": 192,
            "qk_rope_head_dim": 64,
            "v_head_dim": 256,
            "swa_num_attention_heads": 32,
            "sliding_window": 4096,
            "n_routed_experts": 512,
            "num_experts_per_tok": 16,
            "moe_latent_dim": 1536,
            "moe_intermediate_size": 768,
            "engram_layer_ids": [2, 12, 22, 32],
            "engram_vocab_size": [131072, 131072],
            "dfly_num_hidden_layers": 5,
            "dfly_block_size": 8,
            "dfly_target_kv_layers": [26, 29, 32, 35, 38],
            "dfly_sample_from_anchor": true,
            "dfly_mtp_fusion": "fuse012",
            "dfly_enable_logit_correction": true,
            "dfly_logit_correction_rank": 128,
            "dfly_logit_correction_intermediate_size": 1024
        });
        let cfg = ModelConfig::from_json_value(&cfg_json).expect("parse hy41 config");
        assert_eq!(cfg.family, ModelFamily::HyV4Flash);
        let hy4 = cfg.hy4.as_ref().expect("hy4 subconfig present");
        assert_eq!(hy4.num_sparse_layers(), 12);
        assert_eq!(hy4.num_swa_layers(), 30);
        assert_eq!(hy4.engram_layers.len(), 4);
        assert_eq!(hy4.dfly_num_layers, 5);
        assert_eq!(hy4.dfly_block_size, 8);
        assert!(hy4.dfly_sample_from_anchor);
        assert!(hy4.dfly_enable_logit_correction);
        assert_eq!(hy4.dfly_logit_correction_rank, 128);
        // Sparse-only (12L) + indexer (12 * 4 * 128 * 2 = 12288):
        //   FP16:       12 * 16 * 1152 + 12288 = 233472 bytes/block
        //   fp8_ds_mla: 12 * 16 * 656  + 12288 = 138240 bytes/block
        //   INT8:       12 * 16 * 580  + 12288 = 123648 bytes/block
        assert_eq!(hy4.kv_bytes_per_block(42, 16, KvCodecKind::Fp16), 233_472);
        assert_eq!(
            hy4.kv_bytes_per_block(42, 16, KvCodecKind::Fp8E4m3),
            138_240
        );
        assert_eq!(
            hy4.kv_bytes_per_block(42, 16, KvCodecKind::Int8PerTokenHead),
            123_648
        );
        assert_eq!(Hy4FlashConfig::swa_active_rings(1), 2);
        assert_eq!(Hy4FlashConfig::swa_active_rings(4), 6);
        assert_eq!(hy4.dfly_target_index_layers, vec![26, 29, 32, 35, 38]);
        assert_eq!(hy4.dfly_target_index_topk, 2048);
    }

    #[test]
    fn hy4_tp4_active_sparse_host_kv_plans_full_1m_and_auto_expands() {
        use onecat_ops::DeviceInfo;

        use crate::config::EngineConfig;
        use crate::host_kv_budget::HostKvTierMode;
        use crate::plan::SM70ExecutionPlan;

        let mut layer_types = Vec::with_capacity(42);
        for i in 0..42 {
            if i < 2 || (i - 1) % 4 == 0 {
                layer_types.push("indexed_attention");
            } else {
                layer_types.push("sliding_attention");
            }
        }
        let mut mlp_types = vec!["moe"; 42];
        mlp_types[0] = "dense";
        let cfg_json = serde_json::json!({
            "architectures": ["HyV4FlashForConditionalGeneration"],
            "model_type": "hy_v4_flash",
            "quantization_config": {"quant_method": "awq", "bits": 4, "group_size": 32},
            "vocab_size": 120832,
            "hidden_size": 3072,
            "intermediate_size": 13824,
            "num_hidden_layers": 42,
            "num_attention_heads": 32,
            "num_key_value_heads": 32,
            "max_position_embeddings": 1048576,
            "rms_norm_eps": 1e-6,
            "layer_types": layer_types,
            "mlp_layer_types": mlp_types,
            "q_lora_rank": 1024,
            "kv_lora_rank": 512,
            "qk_nope_head_dim": 192,
            "qk_rope_head_dim": 64,
            "v_head_dim": 256,
            "swa_num_attention_heads": 64,
            "sliding_window": 512,
            "n_routed_experts": 512,
            "num_experts_per_tok": 16,
            "moe_latent_dim": 1536,
            "moe_intermediate_size": 768,
            "engram_layer_ids": [2, 12, 22, 32],
            "engram_vocab_size": [131072, 131072],
            "dfly_num_hidden_layers": 5,
            "dfly_block_size": 8,
            "dfly_target_kv_layers": [25, 29, 33, 37, 41],
            "dfly_target_index_layer": [25, 29, 33, 37, 41],
            "dfly_target_index_topk": 2048,
            "dfly_sample_from_anchor": true,
            "dfly_mtp_fusion": "fuse012",
            "dfly_enable_logit_correction": true,
            "dfly_logit_correction_rank": 128,
            "dfly_logit_correction_intermediate_size": 1024
        });
        let model = ModelConfig::from_json_value(&cfg_json).expect("parse hy41");
        assert!(ModelFamily::HyV4Flash.capabilities().supports_l2_hicache);

        let gib: u64 = 1024 * 1024 * 1024;
        let hw: Vec<DeviceInfo> = (0..4)
            .map(|id| DeviceInfo {
                device_id: id,
                sm_major: 7,
                sm_minor: 0,
                sm_count: 80,
                sm_clock_mhz: 1530,
                mem_clock_mhz: 877,
                total_vram_bytes: 32 * gib,
                free_vram_bytes: Some(31 * gib),
                nvlink_peers_mask: 0xF & !(1u32 << id),
                ecc_uncorrected: 0,
                name: "Tesla V100-SXM2-32GB".to_string(),
            })
            .collect();
        let mut cfg = EngineConfig {
            tp_size: 4,
            devices: vec![0, 1, 2, 3],
            max_concurrency: 1,
            max_context: 1_048_576,
            gpu_memory_util: 0.96,
            hicache_cpu_gb: 48.0,
            mtp_steps: 7,
            kv_codec: KvCodecKind::Fp8E4m3,
            ..EngineConfig::default()
        };
        let plan = SM70ExecutionPlan::resolve(&cfg, &hw, &model).expect("plan TP4 1M");
        assert_eq!(
            plan.host_kv.mode,
            HostKvTierMode::UnifiedActiveSparse,
            "vram={:?} host_kv={:?} dcp={} kv={:?}",
            plan.vram,
            plan.host_kv,
            plan.dcp_size,
            plan.kv_codec
        );
        assert!(plan.host_kv.total_capacity_tokens >= 1_048_576);
        assert_eq!(plan.max_context, 1_048_576);

        // Auto mode (max_context == 0) expands cleanly to post-load capacity at concurrency=1
        cfg.max_context = 0;
        cfg.hicache_cpu_gb = 0.0;
        let mut auto_plan = SM70ExecutionPlan::resolve(&cfg, &hw, &model).expect("plan TP4 auto");
        let expanded_blocks = (auto_plan.max_context / 16) + 5_000;
        let expanded_ctx = expanded_blocks * 16;
        auto_plan.expand_auto_context(&cfg, expanded_blocks, 1_048_576, expanded_ctx);
        assert_eq!(auto_plan.max_context, expanded_ctx);
    }
}
