// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// 1CatRT — Layer-type schedule parser for ModelConfig.

use anyhow::{Result, bail};
use serde_json::Value;

use crate::model_config::{LayerKind, ModelFamily};

pub(crate) fn parse_layer_types(
    root: &Value,
    text: &Value,
    num_layers: usize,
    family: ModelFamily,
    is_hybrid_qwen35: bool,
) -> Result<Vec<LayerKind>> {
    if let Some(arr) = text.get("layer_types").and_then(|v| v.as_array()) {
        if arr.len() != num_layers {
            bail!(
                "layer_types length {} does not match num_hidden_layers {}",
                arr.len(),
                num_layers
            );
        }
        let mut out = Vec::with_capacity(num_layers);
        for item in arr {
            let s = item.as_str().unwrap_or("full_attention");
            let kind = match s {
                "linear_attention" | "gdn" | "gdp" => LayerKind::LinearAttention,
                "full_attention" | "attention" | "sliding_attention" => LayerKind::FullAttention,
                "qsa" | "qsa_attention" | "sparse_attention" | "dsa" | "dsa_attention" => {
                    LayerKind::QsaAttention
                }
                "mla" | "mla_attention" | "deepseek_sparse_attention" | "indexed_attention" => {
                    LayerKind::MlaAttention
                }
                "moe_ffn" | "moe" => LayerKind::MoeFfn,
                "dense_ffn" | "ffn" | "mlp" => LayerKind::DenseFfn,
                other => bail!("unknown layer_type '{other}' in config.json"),
            };
            out.push(kind);
        }
        return Ok(out);
    }

    if family == ModelFamily::Mistral5
        && let Some(pat) = text
            .get("hybrid_layer_pattern")
            .or_else(|| root.get("hybrid_layer_pattern"))
            .and_then(Value::as_str)
        && !pat.is_empty()
    {
        return crate::mistral5_config::parse_hybrid_layer_pattern(pat, num_layers);
    }

    let interval = text
        .get("full_attention_interval")
        .and_then(Value::as_u64)
        .map_or(4, |x| x as usize)
        .max(1);
    Ok((0..num_layers)
        .map(|i| match (family, (i + 1).is_multiple_of(interval)) {
            (ModelFamily::Qwen35Dense, false) if is_hybrid_qwen35 => LayerKind::LinearAttention,
            (ModelFamily::Qwen4Moe | ModelFamily::Mistral5, true) => LayerKind::QsaAttention,
            (ModelFamily::Qwen4Moe | ModelFamily::Mistral5, false) => LayerKind::LinearAttention,
            (ModelFamily::DeepseekV41 | ModelFamily::GlmLoop | ModelFamily::HyV4Flash, _) => {
                LayerKind::MlaAttention
            }
            _ => LayerKind::FullAttention,
        })
        .collect())
}
