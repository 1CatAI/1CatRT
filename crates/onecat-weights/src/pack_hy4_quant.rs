// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// 1CatRT — Polymorphic FP8 / NVFP4 / MXFP4 packing helpers for Hy4 / Hy4.1-Flash.

use anyhow::{Result, bail};

use crate::onecw_writer::OnecwWriter;
use crate::pack_ops::{bytes_to_f32, bytes_to_fp16, concat_rows};
use crate::pack_wna16_pack::{add_fp16_sharded, emit_rep_fp16_all, for_each_rank_parallel};
use crate::safetensors::SafetensorsSource;
use crate::source::WeightSource;

fn read_scalar_f32(src: &SafetensorsSource, key: &str) -> Result<f32> {
    if let Some(m) = src.meta(key) {
        let raw = bytes_to_f32(m.dtype, &src.read_tensor_vec(key)?)?;
        if raw.len() >= 4 {
            return Ok(f32::from_le_bytes([raw[0], raw[1], raw[2], raw[3]]));
        }
    }
    Ok(1.0)
}

fn emit_rep_raw(
    writers: &mut [OnecwWriter],
    dst_k: &str,
    bytes: &[u8],
    dtype: &str,
    layout: &str,
    shape: Vec<i64>,
    global_scale: f32,
) -> Result<()> {
    let nbytes = bytes.len() as u64;
    for w in writers.iter_mut() {
        let data = (!w.omits_replicated_bytes()).then_some(bytes);
        w.add_tensor(
            dst_k,
            data,
            dtype,
            layout,
            shape.clone(),
            nbytes,
            true,
            global_scale,
            false,
        )?;
    }
    Ok(())
}

fn slice_cols_bytes(data: &[u8], rows: usize, cols_bytes: usize, rank: usize, tp: usize) -> Vec<u8> {
    let col_loc = cols_bytes / tp;
    let col_off = rank * col_loc;
    let mut out = Vec::with_capacity(rows * col_loc);
    for r in 0..rows {
        let s = r * cols_bytes + col_off;
        out.extend_from_slice(&data[s..s + col_loc]);
    }
    out
}

/// Emits a replicated linear weight in FP8_BLOCK32, NVFP4_RAW, or FP16 depending on source keys.
pub(crate) fn emit_rep_linear(
    writers: &mut [OnecwWriter],
    src: &SafetensorsSource,
    src_prefix: &str,
    dst_prefix: &str,
) -> Result<()> {
    let fp8_sc = format!("{src_prefix}.weight_scale_inv");
    if let Some(sm) = src.meta(&fp8_sc) {
        let wk = format!("{src_prefix}.weight");
        let wm = src
            .meta(&wk)
            .ok_or_else(|| anyhow::anyhow!("missing {wk}"))?;
        let w_bytes = src.read_tensor_vec(&wk)?;
        let s_bytes = bytes_to_f32(sm.dtype, &src.read_tensor_vec(&fp8_sc)?)?;
        let w_shape: Vec<i64> = wm.shape.iter().map(|&d| d as i64).collect();
        let s_shape: Vec<i64> = sm.shape.iter().map(|&d| d as i64).collect();
        emit_rep_raw(
            writers,
            &format!("{dst_prefix}.weight"),
            &w_bytes,
            "fp8_e4m3",
            "fp8_block32",
            w_shape,
            1.0,
        )?;
        emit_rep_raw(
            writers,
            &format!("{dst_prefix}.weight_scale_inv"),
            &s_bytes,
            "fp32",
            "row_major",
            s_shape,
            1.0,
        )?;
        return Ok(());
    }

    let nv_pk = format!("{src_prefix}.weight_packed");
    if let Some(cm) = src.meta(&nv_pk) {
        let sk = format!("{src_prefix}.weight_scale");
        let sm = src
            .meta(&sk)
            .ok_or_else(|| anyhow::anyhow!("missing {sk}"))?;
        let c_bytes = src.read_tensor_vec(&nv_pk)?;
        let s_bytes = src.read_tensor_vec(&sk)?;
        let gs = read_scalar_f32(src, &format!("{src_prefix}.weight_scale_2"))?;
        let c_shape: Vec<i64> = cm.shape.iter().map(|&d| d as i64).collect();
        let s_shape: Vec<i64> = sm.shape.iter().map(|&d| d as i64).collect();
        emit_rep_raw(
            writers,
            &format!("{dst_prefix}.weight_packed"),
            &c_bytes,
            "nvfp4_e2m1",
            "nvfp4_raw",
            c_shape,
            gs,
        )?;
        emit_rep_raw(
            writers,
            &format!("{dst_prefix}.weight_scale"),
            &s_bytes,
            "fp8_e4m3",
            "row_major",
            s_shape,
            1.0,
        )?;
        return Ok(());
    }

    emit_rep_fp16_all(
        writers,
        src,
        &format!("{src_prefix}.weight"),
        &format!("{dst_prefix}.weight"),
    )
}

/// Emits a row-sharded linear weight `[N, K] -> [N/tp, K]` in FP8_BLOCK32, NVFP4_RAW, or FP16.
pub(crate) fn pack_row_sharded_linear(
    writers: &mut [OnecwWriter],
    src: &SafetensorsSource,
    src_prefix: &str,
    dst_prefix: &str,
) -> Result<()> {
    let tp = writers.len();
    let fp8_sc = format!("{src_prefix}.weight_scale_inv");
    if let Some(sm) = src.meta(&fp8_sc) {
        let wk = format!("{src_prefix}.weight");
        let wm = src
            .meta(&wk)
            .ok_or_else(|| anyhow::anyhow!("missing {wk}"))?;
        let (n, k) = (wm.shape[0], wm.shape[1]);
        let (sn, sk) = (sm.shape[0], sm.shape[1]);
        if !n.is_multiple_of(tp) || !sn.is_multiple_of(tp) {
            bail!("FP8 row shard {wk} [{n},{k}] / scales [{sn},{sk}] not divisible by tp={tp}");
        }
        let w_bytes = src.read_tensor_vec(&wk)?;
        let s_bytes = bytes_to_f32(sm.dtype, &src.read_tensor_vec(&fp8_sc)?)?;
        let n_loc = n / tp;
        let sn_loc = sn / tp;
        let w_chunk = n_loc * k;
        let s_chunk = sn_loc * sk * 4;
        return for_each_rank_parallel(writers, |rank, w| {
            let w_slice = &w_bytes[rank * w_chunk..(rank + 1) * w_chunk];
            let s_slice = &s_bytes[rank * s_chunk..(rank + 1) * s_chunk];
            w.add_tensor(
                format!("{dst_prefix}.weight"),
                Some(w_slice),
                "fp8_e4m3",
                "fp8_block32",
                vec![n_loc as i64, k as i64],
                w_slice.len() as u64,
                false,
                1.0,
                false,
            )?;
            w.add_tensor(
                format!("{dst_prefix}.weight_scale_inv"),
                Some(s_slice),
                "fp32",
                "row_major",
                vec![sn_loc as i64, sk as i64],
                s_slice.len() as u64,
                false,
                1.0,
                false,
            )
        });
    }

    let nv_pk = format!("{src_prefix}.weight_packed");
    if let Some(cm) = src.meta(&nv_pk) {
        let sk = format!("{src_prefix}.weight_scale");
        let sm = src
            .meta(&sk)
            .ok_or_else(|| anyhow::anyhow!("missing {sk}"))?;
        let (n, k_half) = (cm.shape[0], cm.shape[1]);
        let k_grp = sm.shape[1];
        if !n.is_multiple_of(tp) {
            bail!("NVFP4 row shard {nv_pk} N={n} not divisible by tp={tp}");
        }
        let c_bytes = src.read_tensor_vec(&nv_pk)?;
        let s_bytes = src.read_tensor_vec(&sk)?;
        let gs = read_scalar_f32(src, &format!("{src_prefix}.weight_scale_2"))?;
        let n_loc = n / tp;
        let c_chunk = n_loc * k_half;
        let s_chunk = n_loc * k_grp;
        return for_each_rank_parallel(writers, |rank, w| {
            let c_slice = &c_bytes[rank * c_chunk..(rank + 1) * c_chunk];
            let s_slice = &s_bytes[rank * s_chunk..(rank + 1) * s_chunk];
            w.add_tensor(
                format!("{dst_prefix}.weight_packed"),
                Some(c_slice),
                "nvfp4_e2m1",
                "nvfp4_raw",
                vec![n_loc as i64, k_half as i64],
                c_slice.len() as u64,
                false,
                gs,
                false,
            )?;
            w.add_tensor(
                format!("{dst_prefix}.weight_scale"),
                Some(s_slice),
                "fp8_e4m3",
                "row_major",
                vec![n_loc as i64, k_grp as i64],
                s_slice.len() as u64,
                false,
                1.0,
                false,
            )
        });
    }

    crate::pack_hy4_layers::pack_row_sharded_fp16(
        writers,
        src,
        &format!("{src_prefix}.weight"),
        &format!("{dst_prefix}.weight"),
    )
}

/// Emits a col-sharded linear weight `[N, K] -> [N, K/tp]` in FP8_BLOCK32, NVFP4_RAW, or FP16.
pub(crate) fn pack_col_sharded_linear(
    writers: &mut [OnecwWriter],
    src: &SafetensorsSource,
    src_prefix: &str,
    dst_prefix: &str,
) -> Result<()> {
    let tp = writers.len();
    let fp8_sc = format!("{src_prefix}.weight_scale_inv");
    if let Some(sm) = src.meta(&fp8_sc) {
        let wk = format!("{src_prefix}.weight");
        let wm = src
            .meta(&wk)
            .ok_or_else(|| anyhow::anyhow!("missing {wk}"))?;
        let (n, k) = (wm.shape[0], wm.shape[1]);
        let (sn, sk) = (sm.shape[0], sm.shape[1]);
        if !k.is_multiple_of(tp) || !sk.is_multiple_of(tp) {
            bail!("FP8 col shard {wk} [{n},{k}] / scales [{sn},{sk}] not divisible by tp={tp}");
        }
        let w_bytes = src.read_tensor_vec(&wk)?;
        let s_bytes = bytes_to_f32(sm.dtype, &src.read_tensor_vec(&fp8_sc)?)?;
        let k_loc = k / tp;
        let sk_loc = sk / tp;
        return for_each_rank_parallel(writers, |rank, w| {
            let w_col = slice_cols_bytes(&w_bytes, n, k, rank, tp);
            let s_col = slice_cols_bytes(&s_bytes, sn, sk * 4, rank, tp);
            w.add_tensor(
                format!("{dst_prefix}.weight"),
                Some(&w_col),
                "fp8_e4m3",
                "fp8_block32",
                vec![n as i64, k_loc as i64],
                w_col.len() as u64,
                false,
                1.0,
                false,
            )?;
            w.add_tensor(
                format!("{dst_prefix}.weight_scale_inv"),
                Some(&s_col),
                "fp32",
                "row_major",
                vec![sn as i64, sk_loc as i64],
                s_col.len() as u64,
                false,
                1.0,
                false,
            )
        });
    }

    let nv_pk = format!("{src_prefix}.weight_packed");
    if let Some(cm) = src.meta(&nv_pk) {
        let sk = format!("{src_prefix}.weight_scale");
        let sm = src
            .meta(&sk)
            .ok_or_else(|| anyhow::anyhow!("missing {sk}"))?;
        let (n, k_half) = (cm.shape[0], cm.shape[1]);
        let k_grp = sm.shape[1];
        if !k_half.is_multiple_of(tp) || !k_grp.is_multiple_of(tp) {
            bail!("NVFP4 col shard {nv_pk} K/2={k_half}, G={k_grp} not divisible by tp={tp}");
        }
        let c_bytes = src.read_tensor_vec(&nv_pk)?;
        let s_bytes = src.read_tensor_vec(&sk)?;
        let gs = read_scalar_f32(src, &format!("{src_prefix}.weight_scale_2"))?;
        let kh_loc = k_half / tp;
        let kg_loc = k_grp / tp;
        return for_each_rank_parallel(writers, |rank, w| {
            let c_col = slice_cols_bytes(&c_bytes, n, k_half, rank, tp);
            let s_col = slice_cols_bytes(&s_bytes, n, k_grp, rank, tp);
            w.add_tensor(
                format!("{dst_prefix}.weight_packed"),
                Some(&c_col),
                "nvfp4_e2m1",
                "nvfp4_raw",
                vec![n as i64, kh_loc as i64],
                c_col.len() as u64,
                false,
                gs,
                false,
            )?;
            w.add_tensor(
                format!("{dst_prefix}.weight_scale"),
                Some(&s_col),
                "fp8_e4m3",
                "row_major",
                vec![n as i64, kg_loc as i64],
                s_col.len() as u64,
                false,
                1.0,
                false,
            )
        });
    }

    crate::pack_hy4_layers::pack_col_sharded_fp16(
        writers,
        src,
        &format!("{src_prefix}.weight"),
        &format!("{dst_prefix}.weight"),
    )
}

/// Emits TP-sharded dense SwiGLU MLP (`gate_up_proj` + `down_proj`) in FP8_BLOCK32 or FP16.
pub(crate) fn pack_hy4_dense_mlp_linear(
    writers: &mut [OnecwWriter],
    src: &SafetensorsSource,
    src_mlp: &str,
    dst_mlp: &str,
) -> Result<()> {
    let tp = writers.len();
    let g_sc = format!("{src_mlp}.gate_proj.weight_scale_inv");
    if let Some(gsm) = src.meta(&g_sc) {
        let gk = format!("{src_mlp}.gate_proj.weight");
        let uk = format!("{src_mlp}.up_proj.weight");
        let u_sc = format!("{src_mlp}.up_proj.weight_scale_inv");
        let gm = src.meta(&gk).ok_or_else(|| anyhow::anyhow!("missing {gk}"))?;
        let usm = src.meta(&u_sc).ok_or_else(|| anyhow::anyhow!("missing {u_sc}"))?;
        let (inter, hidden) = (gm.shape[0], gm.shape[1]);
        let (sn, sk) = (gsm.shape[0], gsm.shape[1]);
        if !inter.is_multiple_of(tp) || !sn.is_multiple_of(tp) {
            bail!("FP8 dense MLP {gk} [{inter},{hidden}] / scales [{sn},{sk}] not divisible by tp={tp}");
        }
        let g_w = src.read_tensor_vec(&gk)?;
        let u_w = src.read_tensor_vec(&uk)?;
        let g_s = bytes_to_f32(gsm.dtype, &src.read_tensor_vec(&g_sc)?)?;
        let u_s = bytes_to_f32(usm.dtype, &src.read_tensor_vec(&u_sc)?)?;
        let i_loc = inter / tp;
        let sn_loc = sn / tp;
        let w_chunk = i_loc * hidden;
        let s_chunk = sn_loc * sk * 4;
        for_each_rank_parallel(writers, |rank, w| {
            let gw = &g_w[rank * w_chunk..(rank + 1) * w_chunk];
            let uw = &u_w[rank * w_chunk..(rank + 1) * w_chunk];
            let cat_w = concat_rows(&[gw, uw]);
            let gs = &g_s[rank * s_chunk..(rank + 1) * s_chunk];
            let us = &u_s[rank * s_chunk..(rank + 1) * s_chunk];
            let cat_s = concat_rows(&[gs, us]);
            w.add_tensor(
                format!("{dst_mlp}.gate_up_proj.weight"),
                Some(&cat_w),
                "fp8_e4m3",
                "fp8_block32",
                vec![(2 * i_loc) as i64, hidden as i64],
                cat_w.len() as u64,
                false,
                1.0,
                false,
            )?;
            w.add_tensor(
                format!("{dst_mlp}.gate_up_proj.weight_scale_inv"),
                Some(&cat_s),
                "fp32",
                "row_major",
                vec![(2 * sn_loc) as i64, sk as i64],
                cat_s.len() as u64,
                false,
                1.0,
                false,
            )
        })?;
        return pack_col_sharded_linear(
            writers,
            src,
            &format!("{src_mlp}.down_proj"),
            &format!("{dst_mlp}.down_proj"),
        );
    }

    // Default FP16 dense MLP
    let gk = format!("{src_mlp}.gate_proj.weight");
    let uk = format!("{src_mlp}.up_proj.weight");
    let gm = src.meta(&gk).ok_or_else(|| anyhow::anyhow!("missing {gk}"))?;
    let um = src.meta(&uk).ok_or_else(|| anyhow::anyhow!("missing {uk}"))?;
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
    pack_col_sharded_linear(
        writers,
        src,
        &format!("{src_mlp}.down_proj"),
        &format!("{dst_mlp}.down_proj"),
    )
}

/// Packs 512E NVFP4 routed experts (`gate_proj/up_proj/down_proj.{weight_packed,weight_scale,weight_scale_2}`)
/// into TP-sharded stacked `[E, 2*I_loc, H/2]` and `[E, H, I_loc/2]` `.1cw` tensors.
pub(crate) fn pack_hy4_nvfp4_moe_layer(
    writers: &mut [OnecwWriter],
    src: &SafetensorsSource,
    src_lp: &str,
    dst_lp: &str,
    num_experts: usize,
) -> Result<()> {
    let tp = writers.len();
    let e0_g = format!("{src_lp}.mlp.experts.0.gate_proj.weight_packed");
    let gm0 = src.meta(&e0_g).ok_or_else(|| anyhow::anyhow!("missing {e0_g}"))?;
    let inter = gm0.shape[0];
    let h_half = gm0.shape[1];
    let h = h_half * 2;
    let h_grp = h / 16;
    if !inter.is_multiple_of(tp) || !(inter / tp).is_multiple_of(32) {
        bail!("NVFP4 MoE inter={inter} tp={tp} requires inter/tp multiple of 32");
    }
    let i_loc = inter / tp;
    let i_half = inter / 2;
    let i_grp = inter / 16;
    let ih_loc = i_loc / 2;
    let ig_loc = i_loc / 16;

    let mut w13_c: Vec<Vec<u8>> = (0..tp).map(|_| Vec::with_capacity(num_experts * 2 * i_loc * h_half)).collect();
    let mut w13_s: Vec<Vec<u8>> = (0..tp).map(|_| Vec::with_capacity(num_experts * 2 * i_loc * h_grp)).collect();
    let mut w2_c: Vec<Vec<u8>> = (0..tp).map(|_| Vec::with_capacity(num_experts * h * ih_loc)).collect();
    let mut w2_s: Vec<Vec<u8>> = (0..tp).map(|_| Vec::with_capacity(num_experts * h * ig_loc)).collect();
    let mut w13_gs = Vec::with_capacity(num_experts * 4);
    let mut w2_gs = Vec::with_capacity(num_experts * 4);

    for e in 0..num_experts {
        let ep = format!("{src_lp}.mlp.experts.{e}");
        let gc = src.read_tensor_vec(&format!("{ep}.gate_proj.weight_packed"))?;
        let gs = src.read_tensor_vec(&format!("{ep}.gate_proj.weight_scale"))?;
        let uc = src.read_tensor_vec(&format!("{ep}.up_proj.weight_packed"))?;
        let us = src.read_tensor_vec(&format!("{ep}.up_proj.weight_scale"))?;
        let g2 = read_scalar_f32(src, &format!("{ep}.gate_proj.weight_scale_2"))?;
        let u2 = read_scalar_f32(src, &format!("{ep}.up_proj.weight_scale_2"))?;
        if (g2 - u2).abs() > 1e-6 * g2.abs().max(1e-6) {
            bail!("NVFP4 expert {e} gate/up global scales differ: {g2} vs {u2}");
        }
        w13_gs.extend_from_slice(&g2.to_le_bytes());

        let dc = src.read_tensor_vec(&format!("{ep}.down_proj.weight_packed"))?;
        let ds = src.read_tensor_vec(&format!("{ep}.down_proj.weight_scale"))?;
        let d2 = read_scalar_f32(src, &format!("{ep}.down_proj.weight_scale_2"))?;
        w2_gs.extend_from_slice(&d2.to_le_bytes());

        for r in 0..tp {
            let c_lo = r * i_loc * h_half;
            let c_hi = c_lo + i_loc * h_half;
            w13_c[r].extend_from_slice(&gc[c_lo..c_hi]);
            w13_c[r].extend_from_slice(&uc[c_lo..c_hi]);
            let s_lo = r * i_loc * h_grp;
            let s_hi = s_lo + i_loc * h_grp;
            w13_s[r].extend_from_slice(&gs[s_lo..s_hi]);
            w13_s[r].extend_from_slice(&us[s_lo..s_hi]);

            let dc_r = slice_cols_bytes(&dc, h, i_half, r, tp);
            let ds_r = slice_cols_bytes(&ds, h, i_grp, r, tp);
            w2_c[r].extend_from_slice(&dc_r);
            w2_s[r].extend_from_slice(&ds_r);
        }
    }

    let ep_dst = format!("{dst_lp}.mlp.experts");
    for_each_rank_parallel(writers, |rank, w| {
        w.add_tensor(
            format!("{ep_dst}.w13.nvfp4_codes"),
            Some(&w13_c[rank]),
            "nvfp4_e2m1",
            "nvfp4_raw",
            vec![num_experts as i64, (2 * i_loc) as i64, h_half as i64],
            w13_c[rank].len() as u64,
            false,
            1.0,
            false,
        )?;
        w.add_tensor(
            format!("{ep_dst}.w13.nvfp4_scales"),
            Some(&w13_s[rank]),
            "fp8_e4m3",
            "row_major",
            vec![num_experts as i64, (2 * i_loc) as i64, h_grp as i64],
            w13_s[rank].len() as u64,
            false,
            1.0,
            false,
        )?;
        w.add_tensor(
            format!("{ep_dst}.w13.nvfp4_gscales"),
            Some(&w13_gs),
            "fp32",
            "row_major",
            vec![num_experts as i64],
            w13_gs.len() as u64,
            false,
            1.0,
            false,
        )?;
        w.add_tensor(
            format!("{ep_dst}.w2.nvfp4_codes"),
            Some(&w2_c[rank]),
            "nvfp4_e2m1",
            "nvfp4_raw",
            vec![num_experts as i64, h as i64, ih_loc as i64],
            w2_c[rank].len() as u64,
            false,
            1.0,
            false,
        )?;
        w.add_tensor(
            format!("{ep_dst}.w2.nvfp4_scales"),
            Some(&w2_s[rank]),
            "fp8_e4m3",
            "row_major",
            vec![num_experts as i64, h as i64, ig_loc as i64],
            w2_s[rank].len() as u64,
            false,
            1.0,
            false,
        )?;
        w.add_tensor(
            format!("{ep_dst}.w2.nvfp4_gscales"),
            Some(&w2_gs),
            "fp32",
            "row_major",
            vec![num_experts as i64],
            w2_gs.len() as u64,
            false,
            1.0,
            false,
        )
    })
}

/// Packs 512E MXFP4 routed experts (`gate_proj/up_proj/down_proj.{blocks,scales}`)
/// into TP-sharded stacked `[E, 2*I_loc, H/2]` and `[E, H, I_loc/2]` `.1cw` tensors.
pub(crate) fn pack_hy4_mxfp4_moe_layer(
    writers: &mut [OnecwWriter],
    src: &SafetensorsSource,
    src_lp: &str,
    dst_lp: &str,
    num_experts: usize,
) -> Result<()> {
    let tp = writers.len();
    let e0_g = format!("{src_lp}.mlp.experts.0.gate_proj.blocks");
    let gm0 = src.meta(&e0_g).ok_or_else(|| anyhow::anyhow!("missing {e0_g}"))?;
    let inter = gm0.shape[0];
    let h_half = gm0.shape[1];
    let h = h_half * 2;
    let h_grp = h / 32;
    if !inter.is_multiple_of(tp) || !(inter / tp).is_multiple_of(32) {
        bail!("MXFP4 MoE inter={inter} tp={tp} requires inter/tp multiple of 32");
    }
    let i_loc = inter / tp;
    let i_half = inter / 2;
    let i_grp = inter / 32;
    let ih_loc = i_loc / 2;
    let ig_loc = i_loc / 32;

    let mut w13_c: Vec<Vec<u8>> = (0..tp).map(|_| Vec::with_capacity(num_experts * 2 * i_loc * h_half)).collect();
    let mut w13_s: Vec<Vec<u8>> = (0..tp).map(|_| Vec::with_capacity(num_experts * 2 * i_loc * h_grp)).collect();
    let mut w2_c: Vec<Vec<u8>> = (0..tp).map(|_| Vec::with_capacity(num_experts * h * ih_loc)).collect();
    let mut w2_s: Vec<Vec<u8>> = (0..tp).map(|_| Vec::with_capacity(num_experts * h * ig_loc)).collect();

    for e in 0..num_experts {
        let ep = format!("{src_lp}.mlp.experts.{e}");
        let gc = src.read_tensor_vec(&format!("{ep}.gate_proj.blocks"))?;
        let gs = src.read_tensor_vec(&format!("{ep}.gate_proj.scales"))?;
        let uc = src.read_tensor_vec(&format!("{ep}.up_proj.blocks"))?;
        let us = src.read_tensor_vec(&format!("{ep}.up_proj.scales"))?;
        let dc = src.read_tensor_vec(&format!("{ep}.down_proj.blocks"))?;
        let ds = src.read_tensor_vec(&format!("{ep}.down_proj.scales"))?;

        for r in 0..tp {
            let c_lo = r * i_loc * h_half;
            let c_hi = c_lo + i_loc * h_half;
            w13_c[r].extend_from_slice(&gc[c_lo..c_hi]);
            w13_c[r].extend_from_slice(&uc[c_lo..c_hi]);
            let s_lo = r * i_loc * h_grp;
            let s_hi = s_lo + i_loc * h_grp;
            w13_s[r].extend_from_slice(&gs[s_lo..s_hi]);
            w13_s[r].extend_from_slice(&us[s_lo..s_hi]);

            let dc_r = slice_cols_bytes(&dc, h, i_half, r, tp);
            let ds_r = slice_cols_bytes(&ds, h, i_grp, r, tp);
            w2_c[r].extend_from_slice(&dc_r);
            w2_s[r].extend_from_slice(&ds_r);
        }
    }

    let ep_dst = format!("{dst_lp}.mlp.experts");
    for_each_rank_parallel(writers, |rank, w| {
        w.add_tensor(
            format!("{ep_dst}.w13.mxfp4_blocks"),
            Some(&w13_c[rank]),
            "mxfp4_e2m1",
            "row_major",
            vec![num_experts as i64, (2 * i_loc) as i64, h_half as i64],
            w13_c[rank].len() as u64,
            false,
            1.0,
            false,
        )?;
        w.add_tensor(
            format!("{ep_dst}.w13.mxfp4_scales"),
            Some(&w13_s[rank]),
            "uint8",
            "row_major",
            vec![num_experts as i64, (2 * i_loc) as i64, h_grp as i64],
            w13_s[rank].len() as u64,
            false,
            1.0,
            false,
        )?;
        w.add_tensor(
            format!("{ep_dst}.w2.mxfp4_blocks"),
            Some(&w2_c[rank]),
            "mxfp4_e2m1",
            "row_major",
            vec![num_experts as i64, h as i64, ih_loc as i64],
            w2_c[rank].len() as u64,
            false,
            1.0,
            false,
        )?;
        w.add_tensor(
            format!("{ep_dst}.w2.mxfp4_scales"),
            Some(&w2_s[rank]),
            "uint8",
            "row_major",
            vec![num_experts as i64, h as i64, ig_loc as i64],
            w2_s[rank].len() as u64,
            false,
            1.0,
            false,
        )
    })
}
