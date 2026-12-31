// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
//! Weight binding and arena loader for MiniCPM-o 5.5 VisionTower (`vpm` + `vit_merger` + `resampler`).

use anyhow::{Result, ensure};
use onecat_ops::{DevicePtr, OnecatDtype};
use onecat_weights::WeightArena;
use tracing::info;

use crate::minicpmo_preprocess::{
    MINICPMO_INSERT_LAYER_ID, MINICPMO_LAYER_NORM_EPS, MINICPMO_PATCH_SIZE,
};
use crate::minicpmo_vit::{
    AttentionWeights, BlockWeights, MiniCpmOVisionTower, ResamplerWeights, VitMergerWeights,
    has_minicpmo_vision_weights,
};
use crate::tower_types::{VisionLayerNormWeights, VisionLinear};

pub(crate) fn load_minicpmo_vision_tower(
    arena: &WeightArena,
) -> Result<Option<MiniCpmOVisionTower>> {
    if !has_minicpmo_vision_weights(arena) {
        return Ok(None);
    }
    // The 5.5 tower uses 16 heads of width 72. Width alone is ambiguous
    // (1152 is also divisible by 64), so bind the complete known layout.
    let hidden_size = 1152;
    let intermediate_size = 4304;
    let num_heads = 16;
    let head_dim = hidden_size / num_heads;
    let num_layers = 27;
    let num_patches_per_side = 70;
    let patch_size = MINICPMO_PATCH_SIZE;
    let patch_embed = bind_lin(
        arena,
        "vpm.embeddings.patch_embedding",
        hidden_size,
        3 * patch_size * patch_size,
    )?;
    let pos_table = bind_tensor(
        arena,
        "vpm.embeddings.position_embedding.weight",
        &[
            (num_patches_per_side * num_patches_per_side) as i64,
            hidden_size as i64,
        ],
    )?;
    ensure!(
        !arena.has(&format!(
            "vpm.encoder.layers.{num_layers}.self_attn.q_proj.weight"
        )),
        "unsupported MiniCPM-o encoder depth"
    );
    let mut blocks = Vec::with_capacity(num_layers);
    for i in 0..num_layers {
        let lp = format!("vpm.encoder.layers.{i}");
        blocks.push(BlockWeights {
            ln1: bind_ln(arena, &format!("{lp}.layer_norm1"), hidden_size)?,
            attention: bind_attention(arena, &lp, hidden_size)?,
            ln2: bind_ln(arena, &format!("{lp}.layer_norm2"), hidden_size)?,
            fc1: bind_lin(
                arena,
                &format!("{lp}.mlp.fc1"),
                intermediate_size,
                hidden_size,
            )?,
            fc2: bind_lin(
                arena,
                &format!("{lp}.mlp.fc2"),
                hidden_size,
                intermediate_size,
            )?,
        });
    }

    let wm_in = 4 * hidden_size;
    let wm_inter = 4 * intermediate_size;
    let vit_merger = VitMergerWeights {
        ln1: bind_ln(arena, "vpm.vit_merger.layer_norm1", hidden_size)?,
        attention: bind_attention(arena, "vpm.vit_merger", hidden_size)?,
        pre_norm: bind_ln(arena, "vpm.vit_merger.pre_norm", 4 * hidden_size)?,
        linear_1: bind_lin(arena, "vpm.vit_merger.linear_1", wm_inter, wm_in)?,
        linear_2: bind_lin(arena, "vpm.vit_merger.linear_2", hidden_size, wm_inter)?,
    };

    let post_ln = bind_ln(arena, "vpm.post_layernorm", hidden_size)?;
    let r_in = 4 * hidden_size;
    let r_mid = r_in;
    let text_hidden_size = 2048;
    let resampler = ResamplerWeights {
        pre_norm: bind_ln(arena, "resampler.mlp.0.pre_norm", 4 * hidden_size)?,
        linear_1: bind_lin(arena, "resampler.mlp.0.linear_1", r_mid, r_in)?,
        linear_2: bind_lin(arena, "resampler.mlp.0.linear_2", text_hidden_size, r_mid)?,
    };

    info!(
        layers = num_layers,
        hidden_size,
        intermediate_size,
        num_heads,
        head_dim,
        num_patches_per_side,
        text_hidden_size,
        "loaded SM70 MiniCPM-o 5.5 VisionTower (vpm + vit_merger + resampler)"
    );
    Ok(Some(MiniCpmOVisionTower {
        hidden_size,
        intermediate_size,
        num_heads,
        head_dim,
        patch_size,
        num_patches_per_side,
        insert_layer_id: MINICPMO_INSERT_LAYER_ID,
        text_hidden_size,
        layer_norm_eps: MINICPMO_LAYER_NORM_EPS,
        patch_embed,
        pos_table,
        blocks,
        vit_merger,
        post_ln,
        resampler,
    }))
}

fn bind_tensor(arena: &WeightArena, key: &str, shape: &[i64]) -> Result<DevicePtr> {
    let (meta, ptr) = arena.get(key)?;
    ensure!(
        meta.shape == shape
            && meta.dtype == OnecatDtype::ONECAT_DTYPE_FP16
            && meta.nbytes == 2 * shape.iter().product::<i64>() as u64,
        "expected FP16 {shape:?} for '{key}', got {:?} {:?}",
        meta.dtype,
        meta.shape
    );
    Ok(DevicePtr::from_raw(ptr))
}

fn bind_attention(arena: &WeightArena, prefix: &str, h: usize) -> Result<AttentionWeights> {
    let projection = |name: &str| bind_lin(arena, &format!("{prefix}.self_attn.{name}"), h, h);
    Ok(AttentionWeights {
        q_proj: projection("q_proj")?,
        k_proj: projection("k_proj")?,
        v_proj: projection("v_proj")?,
        out_proj: projection("out_proj")?,
    })
}

fn bind_ln(arena: &WeightArena, prefix: &str, width: usize) -> Result<VisionLayerNormWeights> {
    let shape = [width as i64];
    Ok(VisionLayerNormWeights {
        gamma: bind_tensor(arena, &format!("{prefix}.weight"), &shape)?,
        beta: Some(bind_tensor(arena, &format!("{prefix}.bias"), &shape)?),
    })
}

fn bind_lin(arena: &WeightArena, prefix: &str, out: usize, input: usize) -> Result<VisionLinear> {
    Ok(VisionLinear {
        weight: bind_tensor(
            arena,
            &format!("{prefix}.weight"),
            &[out as i64, input as i64],
        )?,
        bias: Some(bind_tensor(
            arena,
            &format!("{prefix}.bias"),
            &[out as i64],
        )?),
        out_features: out as i32,
        in_features: input as i32,
    })
}
