// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// 1CatRT — Per-layer Hy4 / Hy4.1-Flash Safetensors -> .1cw packing helpers
// (iHC, absorbed MLA W_uk/W_uv split, Compressed Indexer, Engram GPU weights, DFly2.1).

use anyhow::{Result, bail};

use crate::onecw_writer::OnecwWriter;
use crate::pack_ops::{bytes_to_f32, bytes_to_fp16, concat_rows};
use crate::pack_wna16_pack::{add_fp16_sharded, emit_rep_fp16_all, for_each_rank_parallel};
use crate::safetensors::SafetensorsSource;
use crate::source::WeightSource;

pub(crate) fn emit_rep_f32_all(
    writers: &mut [OnecwWriter],
    src: &SafetensorsSource,
    src_k: &str,
    dst_k: &str,
) -> Result<()> {
    let m = src
        .meta(src_k)
        .ok_or_else(|| anyhow::anyhow!("missing '{src_k}'"))?;
    let shape: Vec<i64> = m.shape.iter().map(|&d| d as i64).collect();
    let nbytes = (m.num_elements() * 4) as u64;
    let f32_bytes = if writers.iter().any(|w| !w.omits_replicated_bytes()) {
        Some(bytes_to_f32(m.dtype, &src.read_tensor_vec(src_k)?)?)
    } else {
        None
    };
    for writer in writers.iter_mut() {
        let data = (!writer.omits_replicated_bytes())
            .then_some(f32_bytes.as_deref())
            .flatten();
        writer.add_tensor(
            dst_k,
            data,
            "fp32",
            "row_major",
            shape.clone(),
            nbytes,
            true,
            1.0,
            false,
        )?;
    }
    Ok(())
}

pub(crate) fn emit_rep_i32_all(
    writers: &mut [OnecwWriter],
    src: &SafetensorsSource,
    src_k: &str,
    dst_k: &str,
) -> Result<()> {
    let m = src
        .meta(src_k)
        .ok_or_else(|| anyhow::anyhow!("missing '{src_k}'"))?;
    let shape: Vec<i64> = m.shape.iter().map(|&d| d as i64).collect();
    let raw = src.read_tensor_vec(src_k)?;
    let nbytes = raw.len() as u64;
    for writer in writers.iter_mut() {
        let data = (!writer.omits_replicated_bytes()).then_some(raw.as_slice());
        writer.add_tensor(
            dst_k,
            data,
            "i32",
            "row_major",
            shape.clone(),
            nbytes,
            true,
            1.0,
            false,
        )?;
    }
    Ok(())
}

pub(crate) fn emit_rep_fp16_stacked(
    writers: &mut [OnecwWriter],
    src: &SafetensorsSource,
    src_keys: &[String],
    dst_k: &str,
    stacked_shape: Vec<i64>,
) -> Result<()> {
    let need_bytes = writers.iter().any(|w| !w.omits_replicated_bytes());
    let mut parts = Vec::with_capacity(src_keys.len());
    let mut total_bytes = 0usize;
    for k in src_keys {
        let m = src
            .meta(k)
            .ok_or_else(|| anyhow::anyhow!("missing '{k}'"))?;
        total_bytes += m.num_elements() * 2;
        if need_bytes {
            parts.push(bytes_to_fp16(m.dtype, &src.read_tensor_vec(k)?)?);
        }
    }
    let joined = if need_bytes {
        let refs: Vec<&[u8]> = parts.iter().map(Vec::as_slice).collect();
        Some(concat_rows(&refs))
    } else {
        None
    };
    for writer in writers.iter_mut() {
        let data = (!writer.omits_replicated_bytes())
            .then_some(joined.as_deref())
            .flatten();
        writer.add_tensor(
            dst_k,
            data,
            "fp16",
            "row_major",
            stacked_shape.clone(),
            total_bytes as u64,
            true,
            1.0,
            false,
        )?;
    }
    Ok(())
}

/// Emits replicated MLA + iHC + Indexer + Dense/MoE-latent + Engram weights for one layer.
#[allow(clippy::too_many_arguments)]
pub(crate) fn emit_hy4_layer_replicated(
    writers: &mut [OnecwWriter],
    src: &SafetensorsSource,
    src_lp: &str,
    dst_lp: &str,
    is_swa: bool,
    is_dense_mlp: bool,
    has_engram: bool,
    hc_mult: usize,
    hidden_size: usize,
) -> Result<()> {
    // iHC (FP32)
    for (src_h, dst_h) in [("hc_attn_layer", "hc_attn"), ("hc_mlp_layer", "hc_mlp")] {
        for (sf, df) in [("hc_fn", "fn"), ("hc_scale", "scale"), ("hc_base", "base")] {
            emit_rep_f32_all(
                writers,
                src,
                &format!("{src_lp}.{src_h}.hc_pre.{sf}"),
                &format!("{dst_lp}.{dst_h}.{df}"),
            )?;
        }
    }

    // LayerNorms & MLA replicated projections (FP16)
    for suf in [
        "input_layernorm.weight",
        "post_attention_layernorm.weight",
        "self_attn.q_a_proj.weight",
        "self_attn.q_a_layernorm.weight",
        "self_attn.kv_a_proj_with_mqa.weight",
        "self_attn.kv_a_layernorm.weight",
        "self_attn.post_proj_norm.weight",
    ] {
        let sk = format!("{src_lp}.{suf}");
        if src.meta(&sk).is_some() {
            emit_rep_fp16_all(writers, src, &sk, &format!("{dst_lp}.{suf}"))?;
        }
    }

    // Compressed Indexer (sparse layers only)
    if !is_swa {
        for suf in [
            "query_projection.weight",
            "head_weight_projection.weight",
            "token_key_projection.weight",
            "token_key_norm.weight",
        ] {
            emit_rep_fp16_all(
                writers,
                src,
                &format!("{src_lp}.self_attn.compressed_indexer.{suf}"),
                &format!("{dst_lp}.self_attn.idx.{suf}"),
            )?;
        }
        for suf in [
            "key_value_projection.weight",
            "key_gate_projection.weight",
            "intra_group_ape",
            "key_norm.weight",
        ] {
            emit_rep_f32_all(
                writers,
                src,
                &format!("{src_lp}.self_attn.compressed_indexer.{suf}"),
                &format!("{dst_lp}.self_attn.idx.{suf}"),
            )?;
        }
    }

    // MLP replicated weights
    if is_dense_mlp {
        let pfn = format!("{src_lp}.mlp.post_fc2_norm.weight");
        if src.meta(&pfn).is_some() {
            emit_rep_fp16_all(
                writers,
                src,
                &pfn,
                &format!("{dst_lp}.mlp.post_fc2_norm.weight"),
            )?;
        }
    } else {
        emit_rep_fp16_all(
            writers,
            src,
            &format!("{src_lp}.mlp.gate.weight"),
            &format!("{dst_lp}.mlp.gate.weight"),
        )?;
        emit_rep_f32_all(
            writers,
            src,
            &format!("{src_lp}.mlp.gate.e_score_correction_bias"),
            &format!("{dst_lp}.mlp.gate.e_score_correction_bias"),
        )?;
        for suf in [
            "mlp.routed_expert_down_proj.weight",
            "mlp.routed_expert_up_proj.weight",
            "mlp.combine_output_norm.weight",
        ] {
            emit_rep_fp16_all(
                writers,
                src,
                &format!("{src_lp}.{suf}"),
                &format!("{dst_lp}.{suf}"),
            )?;
        }
    }

    // Engram replicated GPU tensors
    if has_engram {
        let ep = format!("{src_lp}.engram_layer");
        let dp = format!("{dst_lp}.engram");
        emit_rep_i32_all(
            writers,
            src,
            &format!("{ep}.lookup_table"),
            &format!("{dp}.lookup_table"),
        )?;
        emit_rep_fp16_all(
            writers,
            src,
            &format!("{ep}.unified_pre_gamma"),
            &format!("{dp}.unified_pre_gamma"),
        )?;
        emit_rep_fp16_all(
            writers,
            src,
            &format!("{ep}.value_proj.bias"),
            &format!("{dp}.value_proj.bias"),
        )?;
        let nk_keys: Vec<String> = (0..hc_mult)
            .map(|c| format!("{ep}.norm_key.{c}.weight"))
            .collect();
        let nq_keys: Vec<String> = (0..hc_mult)
            .map(|c| format!("{ep}.norm_query.{c}.weight"))
            .collect();
        let sc_keys: Vec<String> = (0..hc_mult)
            .map(|c| format!("{ep}.unified_per_hc_scales.{c}"))
            .collect();
        let kb_keys: Vec<String> = (0..hc_mult)
            .map(|c| format!("{ep}.key_projs.{c}.bias"))
            .collect();
        let h4_shape = vec![hc_mult as i64, hidden_size as i64];
        emit_rep_fp16_stacked(
            writers,
            src,
            &nk_keys,
            &format!("{dp}.norm_key"),
            h4_shape.clone(),
        )?;
        emit_rep_fp16_stacked(
            writers,
            src,
            &nq_keys,
            &format!("{dp}.norm_query"),
            h4_shape.clone(),
        )?;
        emit_rep_fp16_stacked(
            writers,
            src,
            &sc_keys,
            &format!("{dp}.unified_per_hc_scales"),
            h4_shape.clone(),
        )?;
        emit_rep_fp16_stacked(
            writers,
            src,
            &kb_keys,
            &format!("{dp}.key_projs_bias"),
            h4_shape,
        )?;
        let mut kvb_keys = kb_keys;
        kvb_keys.push(format!("{ep}.value_proj.bias"));
        emit_rep_fp16_stacked(
            writers,
            src,
            &kvb_keys,
            &format!("{dp}.kv_proj.bias"),
            vec![((hc_mult + 1) * hidden_size) as i64],
        )?;
    }
    Ok(())
}

/// Emits TP-sharded MLA attention weights (`q_b_proj`, `w_uk`, `w_uv`, `linear_gate`, `o_proj`, `sink`).
#[allow(clippy::too_many_arguments)]
pub(crate) fn pack_hy4_mla_sharded(
    writers: &mut [OnecwWriter],
    src: &SafetensorsSource,
    src_attn: &str,
    dst_attn: &str,
    num_heads: usize,
    qk_nope_dim: usize,
    qk_rope_dim: usize,
    v_head_dim: usize,
    kv_lora_rank: usize,
) -> Result<()> {
    let tp = writers.len();
    if !num_heads.is_multiple_of(tp) {
        bail!("Hy4 attention num_heads={num_heads} not divisible by tp={tp}");
    }
    let h_loc = num_heads / tp;
    let qk_dim = qk_nope_dim + qk_rope_dim;

    // 1. q_b_proj: row-sharded [H * qk_dim, q_lora_rank]
    pack_row_sharded_fp16(
        writers,
        src,
        &format!("{src_attn}.q_b_proj.weight"),
        &format!("{dst_attn}.q_b_proj.weight"),
    )?;

    // 2. linear_gate: row-sharded [H * v_head_dim, hidden_size]
    pack_row_sharded_fp16(
        writers,
        src,
        &format!("{src_attn}.linear_gate.weight"),
        &format!("{dst_attn}.linear_gate.weight"),
    )?;

    // 3. o_proj: col-sharded [hidden_size, H * v_head_dim]
    pack_col_sharded_fp16(
        writers,
        src,
        &format!("{src_attn}.o_proj.weight"),
        &format!("{dst_attn}.o_proj.weight"),
    )?;

    // 4. learnable_sink_param: sliced [H_loc] FP32
    let sink_k = format!("{src_attn}.learnable_sink_param");
    let sm = src
        .meta(&sink_k)
        .ok_or_else(|| anyhow::anyhow!("missing '{sink_k}'"))?;
    let sink_f32 = bytes_to_f32(sm.dtype, &src.read_tensor_vec(&sink_k)?)?;
    for_each_rank_parallel(writers, |rank, w| {
        let lo = rank * h_loc * 4;
        let hi = lo + h_loc * 4;
        w.add_tensor(
            format!("{dst_attn}.learnable_sink_param"),
            Some(&sink_f32[lo..hi]),
            "fp32",
            "row_major",
            vec![h_loc as i64],
            (h_loc * 4) as u64,
            false,
            1.0,
            false,
        )
    })?;

    // 5. kv_b_proj [H * (qk_nope_dim + v_head_dim), kv_lora_rank] -> split per local head into:
    //    w_uk [H_loc, qk_nope_dim, kv_lora_rank] FP16
    //    w_uv [H_loc, kv_lora_rank, v_head_dim] FP16 (transposed from [v_head_dim, kv_lora_rank]!)
    let kvb_k = format!("{src_attn}.kv_b_proj.weight");
    let kvbm = src
        .meta(&kvb_k)
        .ok_or_else(|| anyhow::anyhow!("missing '{kvb_k}'"))?;
    let kvb_fp16 = bytes_to_fp16(kvbm.dtype, &src.read_tensor_vec(&kvb_k)?)?;
    let head_rows = qk_nope_dim + v_head_dim;
    let row_bytes = kv_lora_rank * 2;
    let head_bytes = head_rows * row_bytes;
    let _ = qk_dim;

    for_each_rank_parallel(writers, |rank, w| {
        let mut w_uk = Vec::with_capacity(h_loc * qk_nope_dim * kv_lora_rank * 2);
        let mut w_uv = vec![0u8; h_loc * kv_lora_rank * v_head_dim * 2];
        for lh in 0..h_loc {
            let gh = rank * h_loc + lh;
            let h_off = gh * head_bytes;
            // w_uk: rows [0..qk_nope_dim], cols [0..kv_lora_rank]
            w_uk.extend_from_slice(&kvb_fp16[h_off..h_off + qk_nope_dim * row_bytes]);
            // w_uv: source [v_head_dim, kv_lora_rank] -> transpose to [kv_lora_rank, v_head_dim]
            let v_base = h_off + qk_nope_dim * row_bytes;
            let dst_base = lh * kv_lora_rank * v_head_dim * 2;
            for r in 0..v_head_dim {
                let src_r = v_base + r * row_bytes;
                for c in 0..kv_lora_rank {
                    let s_i = src_r + c * 2;
                    let d_i = dst_base + (c * v_head_dim + r) * 2;
                    w_uv[d_i] = kvb_fp16[s_i];
                    w_uv[d_i + 1] = kvb_fp16[s_i + 1];
                }
            }
        }
        add_fp16_sharded(
            w,
            format!("{dst_attn}.w_uk.weight"),
            &w_uk,
            vec![h_loc as i64, qk_nope_dim as i64, kv_lora_rank as i64],
        )?;
        add_fp16_sharded(
            w,
            format!("{dst_attn}.w_uv.weight"),
            &w_uv,
            vec![h_loc as i64, kv_lora_rank as i64, v_head_dim as i64],
        )
    })
}

/// Emits TP-sharded dense SwiGLU MLP (`gate_up_proj` row-sharded, `down_proj` col-sharded).
pub(crate) fn pack_hy4_dense_mlp_sharded(
    writers: &mut [OnecwWriter],
    src: &SafetensorsSource,
    src_mlp: &str,
    dst_mlp: &str,
) -> Result<()> {
    let tp = writers.len();
    let gk = format!("{src_mlp}.gate_proj.weight");
    let uk = format!("{src_mlp}.up_proj.weight");
    let gm = src
        .meta(&gk)
        .ok_or_else(|| anyhow::anyhow!("missing '{gk}'"))?;
    let um = src
        .meta(&uk)
        .ok_or_else(|| anyhow::anyhow!("missing '{uk}'"))?;
    let (inter, hidden) = (gm.shape[0], gm.shape[1]);
    if !inter.is_multiple_of(tp) {
        bail!("MLP inter={inter} not divisible by tp={tp}");
    }
    let inter_loc = inter / tp;
    let g_fp16 = bytes_to_fp16(gm.dtype, &src.read_tensor_vec(&gk)?)?;
    let u_fp16 = bytes_to_fp16(um.dtype, &src.read_tensor_vec(&uk)?)?;
    let row_b = hidden * 2;
    for_each_rank_parallel(writers, |rank, w| {
        let lo = rank * inter_loc * row_b;
        let hi = lo + inter_loc * row_b;
        let cat = concat_rows(&[&g_fp16[lo..hi], &u_fp16[lo..hi]]);
        add_fp16_sharded(
            w,
            format!("{dst_mlp}.gate_up_proj.weight"),
            &cat,
            vec![(2 * inter_loc) as i64, hidden as i64],
        )
    })?;
    pack_col_sharded_fp16(
        writers,
        src,
        &format!("{src_mlp}.down_proj.weight"),
        &format!("{dst_mlp}.down_proj.weight"),
    )
}

/// Emits TP-sharded Engram GPU weights:
///   - `lookup_per_head_norms` [local_heads, head_dim] FP16
///   - `kv_proj.weight` [(hc_mult + 1) * hidden_size, local_heads * head_dim] FP16
///     (stacked `[key_projs.0..hc_mult, value_proj]` sliced on input cols for single-GEMM + single-AR!)
#[allow(clippy::too_many_arguments)]
pub(crate) fn pack_hy4_engram_sharded(
    writers: &mut [OnecwWriter],
    src: &SafetensorsSource,
    src_ep: &str,
    dst_ep: &str,
    total_heads: usize,
    head_dim: usize,
    hc_mult: usize,
    hidden_size: usize,
) -> Result<()> {
    let tp = writers.len();
    if !total_heads.is_multiple_of(tp) {
        bail!("Engram total_heads={total_heads} not divisible by tp={tp}");
    }
    let local_heads = total_heads / tp;
    let total_in = total_heads * head_dim;
    let local_in = local_heads * head_dim;

    // Load all head norms [total_heads, head_dim]
    let mut head_norms = Vec::with_capacity(total_heads);
    for h in 0..total_heads {
        let k = format!("{src_ep}.lookup_per_head_norms.{h}.weight");
        let m = src
            .meta(&k)
            .ok_or_else(|| anyhow::anyhow!("missing '{k}'"))?;
        head_norms.push(bytes_to_fp16(m.dtype, &src.read_tensor_vec(&k)?)?);
    }

    // Load key_projs[0..hc_mult] + value_proj (each [hidden_size, total_in])
    let mut projs = Vec::with_capacity(hc_mult + 1);
    for c in 0..hc_mult {
        let k = format!("{src_ep}.key_projs.{c}.weight");
        let m = src
            .meta(&k)
            .ok_or_else(|| anyhow::anyhow!("missing '{k}'"))?;
        projs.push(bytes_to_fp16(m.dtype, &src.read_tensor_vec(&k)?)?);
    }
    {
        let k = format!("{src_ep}.value_proj.weight");
        let m = src
            .meta(&k)
            .ok_or_else(|| anyhow::anyhow!("missing '{k}'"))?;
        projs.push(bytes_to_fp16(m.dtype, &src.read_tensor_vec(&k)?)?);
    }

    let out_rows = (hc_mult + 1) * hidden_size;
    for_each_rank_parallel(writers, |rank, w| {
        let h_lo = rank * local_heads;
        let mut hn_buf = Vec::with_capacity(local_heads * head_dim * 2);
        for item in head_norms.iter().skip(h_lo).take(local_heads) {
            hn_buf.extend_from_slice(item);
        }
        add_fp16_sharded(
            w,
            format!("{dst_ep}.lookup_per_head_norms"),
            &hn_buf,
            vec![local_heads as i64, head_dim as i64],
        )?;

        let col_lo = rank * local_in * 2;
        let col_hi = col_lo + local_in * 2;
        let mut kv_buf = Vec::with_capacity(out_rows * local_in * 2);
        for p in &projs {
            for r in 0..hidden_size {
                let row_off = r * total_in * 2;
                kv_buf.extend_from_slice(&p[row_off + col_lo..row_off + col_hi]);
            }
        }
        add_fp16_sharded(
            w,
            format!("{dst_ep}.kv_proj.weight"),
            &kv_buf,
            vec![out_rows as i64, local_in as i64],
        )
    })
}

pub(crate) fn pack_row_sharded_fp16(
    writers: &mut [OnecwWriter],
    src: &SafetensorsSource,
    src_k: &str,
    dst_k: &str,
) -> Result<()> {
    let tp = writers.len();
    let m = src
        .meta(src_k)
        .ok_or_else(|| anyhow::anyhow!("missing '{src_k}'"))?;
    let (rows, cols) = (m.shape[0], m.shape[1]);
    if !rows.is_multiple_of(tp) {
        bail!("tensor '{src_k}' rows={rows} not divisible by tp={tp}");
    }
    let loc_rows = rows / tp;
    let fp16 = bytes_to_fp16(m.dtype, &src.read_tensor_vec(src_k)?)?;
    let row_b = cols * 2;
    for_each_rank_parallel(writers, |rank, w| {
        let lo = rank * loc_rows * row_b;
        let hi = lo + loc_rows * row_b;
        add_fp16_sharded(w, dst_k, &fp16[lo..hi], vec![loc_rows as i64, cols as i64])
    })
}

pub(crate) fn pack_col_sharded_fp16(
    writers: &mut [OnecwWriter],
    src: &SafetensorsSource,
    src_k: &str,
    dst_k: &str,
) -> Result<()> {
    let tp = writers.len();
    let m = src
        .meta(src_k)
        .ok_or_else(|| anyhow::anyhow!("missing '{src_k}'"))?;
    let (rows, cols) = (m.shape[0], m.shape[1]);
    if !cols.is_multiple_of(tp) {
        bail!("tensor '{src_k}' cols={cols} not divisible by tp={tp}");
    }
    let loc_cols = cols / tp;
    let fp16 = bytes_to_fp16(m.dtype, &src.read_tensor_vec(src_k)?)?;
    for_each_rank_parallel(writers, |rank, w| {
        let col_lo = rank * loc_cols * 2;
        let col_hi = col_lo + loc_cols * 2;
        let mut buf = Vec::with_capacity(rows * loc_cols * 2);
        for r in 0..rows {
            let off = r * cols * 2;
            buf.extend_from_slice(&fp16[off + col_lo..off + col_hi]);
        }
        add_fp16_sharded(w, dst_k, &buf, vec![rows as i64, loc_cols as i64])
    })
}
