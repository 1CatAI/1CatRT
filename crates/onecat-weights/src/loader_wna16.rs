// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// 1CatRT — Load-time 2D/3D WNA16 (W4A16/W8A16) group-size inference and SM70 AWQ_QPN GPU repacking.

use std::collections::HashMap;

use anyhow::Result;
use onecat_ops::linear::{self as ops_linear, Wna16RepackArgs};
use onecat_ops::mem as ops_mem;
use onecat_ops::{
    DeviceBuffer, DeviceMutPtr, DevicePtr, OnecatDtype, OnecatQuantLayout, Session, stream_sync,
};
use tracing::{debug, warn};

use crate::format::OnecwTensorMeta;
use crate::loader::LoadedTensor;
use crate::loader_io::is_unsupported;

/// Infers `quant_group_size` for every WNA16 `*.qweight` tensor from its companion `*.scales`
/// shape.
pub(crate) fn infer_wna16_group_sizes(
    ordered_metas: &[OnecwTensorMeta],
    tensors: &mut HashMap<String, LoadedTensor>,
) {
    for tm in ordered_metas {
        let Some(prefix) = tm.name.strip_suffix(".qweight") else {
            continue;
        };
        let Some(lt) = tensors.get(&tm.name) else {
            continue;
        };
        if !matches!(
            lt.dtype,
            OnecatDtype::ONECAT_DTYPE_INT4_AWQ
                | OnecatDtype::ONECAT_DTYPE_INT4_GPTQ
                | OnecatDtype::ONECAT_DTYPE_W8A16
        ) || (lt.shape.len() != 2 && lt.shape.len() != 3)
        {
            continue;
        }
        let is_3d = lt.shape.len() == 3;
        let k = if is_3d { lt.shape[2] } else { lt.shape[1] };
        if k <= 0 {
            continue;
        }
        let scales_name = format!("{prefix}.scales");
        let Some(sc) = tensors.get(&scales_name) else {
            continue;
        };
        let num_groups = if is_3d {
            if sc.shape.len() == 3 {
                if sc.layout == OnecatQuantLayout::ONECAT_LAYOUT_AWQ_QPN {
                    sc.shape[1]
                } else {
                    sc.shape[2]
                }
            } else {
                0
            }
        } else if sc.shape.len() == 2 {
            if sc.layout == OnecatQuantLayout::ONECAT_LAYOUT_AWQ_QPN {
                sc.shape[0]
            } else {
                sc.shape[1]
            }
        } else if sc.shape.len() == 1 {
            1
        } else {
            0
        };
        if num_groups > 0
            && k % num_groups == 0
            && let Some(t) = tensors.get_mut(&tm.name)
        {
            t.quant_group_size = (k / num_groups) as i32;
        }
    }
}

/// Repacks every eligible `ONECAT_LAYOUT_ROW_MAJOR` WNA16 (`qweight`, `scales`, optional `qzeros`)
/// tuple with `k % 8 == 0 && eff_group % 8 == 0` into `ONECAT_LAYOUT_AWQ_QPN` in-place inside
/// the VRAM Weight Arena using temporary staging buffers.
pub(crate) fn repack_wna16_in_arena(
    sess: &Session,
    arena: &DeviceBuffer,
    ordered_metas: &[OnecwTensorMeta],
    tensors: &mut HashMap<String, LoadedTensor>,
    strict_plan: bool,
) -> Result<usize> {
    struct Wna16RepackItem {
        qw_name: String,
        sc_name: String,
        qz_name: Option<String>,
        qw_offset: usize,
        qw_slice_bytes: usize,
        sc_offset: usize,
        sc_slice_bytes: usize,
        qz_offset: usize,
        qz_slice_bytes: usize,
        num_experts: usize,
        n: i32,
        k: i32,
        bits: i32,
        group_size: i32,
        has_zero_point: bool,
        zeros_are_fp16: bool,
    }

    let mut items = Vec::new();
    let mut max_qw = 0usize;
    let mut max_sc = 0usize;
    let mut max_qz = 0usize;
    for tm in ordered_metas {
        let Some(prefix) = tm.name.strip_suffix(".qweight") else {
            continue;
        };
        let Some(lt) = tensors.get(&tm.name) else {
            continue;
        };
        let bits = match lt.dtype {
            OnecatDtype::ONECAT_DTYPE_INT4_AWQ | OnecatDtype::ONECAT_DTYPE_INT4_GPTQ => 4,
            OnecatDtype::ONECAT_DTYPE_W8A16 => 8,
            _ => continue,
        };
        if lt.layout != OnecatQuantLayout::ONECAT_LAYOUT_ROW_MAJOR {
            continue;
        }
        let (num_experts, n, k_raw) = match lt.shape.as_slice() {
            [n, k] => (1usize, *n as i32, *k as i32),
            [e, n, k] if *e > 0 => (*e as usize, *n as i32, *k as i32),
            _ => continue,
        };
        let shape_elems = (num_experts as u64)
            .saturating_mul(n.max(0) as u64)
            .saturating_mul(k_raw.max(0) as u64);
        let k = if bits == 4 && shape_elems == lt.nbytes {
            k_raw * 2
        } else {
            k_raw
        };
        let sc_name = format!("{prefix}.scales");
        let Some(sc) = tensors.get(&sc_name) else {
            continue;
        };
        let ng = match sc.shape.as_slice() {
            [_, g] if *g > 0 => *g as i32,
            [_, _, g] if *g > 0 => *g as i32,
            _ => 1,
        };
        let group_size = if lt.quant_group_size > 0 {
            lt.quant_group_size
        } else {
            k / ng.max(1)
        };
        if n <= 0
            || k <= 0
            || k % 8 != 0
            || group_size <= 0
            || k % group_size != 0
            || group_size % 8 != 0
        {
            debug!(
                name = %tm.name,
                n,
                k,
                group_size,
                "keeping ROW_MAJOR for unaligned WNA16 projection"
            );
            continue;
        }
        let qz_key = format!("{prefix}.qzeros");
        let (qz_name, qz_offset, qz_nbytes, has_zero_point, zeros_are_fp16) =
            match tensors.get(&qz_key) {
                Some(qz) => (
                    Some(qz_key),
                    qz.offset as usize,
                    qz.nbytes as usize,
                    true,
                    qz.dtype == OnecatDtype::ONECAT_DTYPE_FP16,
                ),
                None => (None, 0, 0, false, false),
            };
        let qw_slice_bytes = (lt.nbytes as usize) / num_experts;
        let sc_slice_bytes = (sc.nbytes as usize) / num_experts;
        let qz_slice_bytes = qz_nbytes / num_experts;
        if qw_slice_bytes * num_experts != lt.nbytes as usize
            || sc_slice_bytes * num_experts != sc.nbytes as usize
            || qz_slice_bytes * num_experts != qz_nbytes
        {
            continue;
        }
        max_qw = max_qw.max(qw_slice_bytes);
        max_sc = max_sc.max(sc_slice_bytes);
        max_qz = max_qz.max(qz_slice_bytes);
        items.push(Wna16RepackItem {
            qw_name: tm.name.clone(),
            sc_name,
            qz_name,
            qw_offset: lt.offset as usize,
            qw_slice_bytes,
            sc_offset: sc.offset as usize,
            sc_slice_bytes,
            qz_offset,
            qz_slice_bytes,
            num_experts,
            n,
            k,
            bits,
            group_size,
            has_zero_point,
            zeros_are_fp16,
        });
    }
    if items.is_empty() {
        return Ok(0);
    }

    let stage_qw = sess.alloc_buffer(max_qw)?;
    let stage_sc = sess.alloc_buffer(max_sc)?;
    let stage_qz = sess.alloc_buffer(max_qz)?;
    let stream = sess.compute_stream();
    let mut repacked = 0usize;
    let mut unsupported = false;
    for item in &items {
        for e in 0..item.num_experts {
            let raw_qw =
                DeviceMutPtr::from_buf_offset(arena, item.qw_offset + e * item.qw_slice_bytes);
            let raw_sc =
                DeviceMutPtr::from_buf_offset(arena, item.sc_offset + e * item.sc_slice_bytes);
            let (raw_qz, dst_qz) = if item.has_zero_point {
                (
                    DeviceMutPtr::from_buf_offset(arena, item.qz_offset + e * item.qz_slice_bytes),
                    DeviceMutPtr::from_buf(&stage_qz),
                )
            } else {
                (DeviceMutPtr::null(), DeviceMutPtr::null())
            };
            let args = Wna16RepackArgs {
                src_qweight: raw_qw.as_const(),
                src_scales: raw_sc.as_const(),
                src_qzeros: raw_qz.as_const(),
                dst_qweight: DeviceMutPtr::from_buf(&stage_qw),
                dst_scales: DeviceMutPtr::from_buf(&stage_sc),
                dst_qzeros: dst_qz,
                n: item.n,
                k: item.k,
                bits: item.bits,
                group_size: item.group_size,
                has_zero_point: item.has_zero_point,
                zeros_are_fp16: item.zeros_are_fp16,
            };
            match ops_linear::repack_wna16_to_qpn(sess, &args, stream) {
                Ok(()) => {
                    ops_mem::memcpy_d2d_async(
                        raw_qw,
                        DevicePtr::from_buf(&stage_qw),
                        item.qw_slice_bytes,
                        stream,
                    )?;
                    ops_mem::memcpy_d2d_async(
                        raw_sc,
                        DevicePtr::from_buf(&stage_sc),
                        item.sc_slice_bytes,
                        stream,
                    )?;
                    if item.has_zero_point {
                        ops_mem::memcpy_d2d_async(
                            raw_qz,
                            DevicePtr::from_buf(&stage_qz),
                            item.qz_slice_bytes,
                            stream,
                        )?;
                    }
                }
                Err(err) if !strict_plan && is_unsupported(&err) => {
                    warn!(
                        name = %item.qw_name,
                        "onecat_repack_wna16_to_qpn returned UNSUPPORTED; keeping ROW_MAJOR"
                    );
                    unsupported = true;
                    break;
                }
                Err(err) => return Err(err),
            }
        }
        if unsupported {
            break;
        }
        if let Some(t) = tensors.get_mut(&item.qw_name) {
            t.layout = OnecatQuantLayout::ONECAT_LAYOUT_AWQ_QPN;
        }
        if let Some(t) = tensors.get_mut(&item.sc_name) {
            t.layout = OnecatQuantLayout::ONECAT_LAYOUT_AWQ_QPN;
            if t.shape.len() == 2 {
                t.shape.swap(0, 1);
            } else if t.shape.len() == 3 {
                t.shape.swap(1, 2);
            }
        }
        if let Some(ref qz_name) = item.qz_name
            && let Some(t) = tensors.get_mut(qz_name)
        {
            t.layout = OnecatQuantLayout::ONECAT_LAYOUT_AWQ_QPN;
            if t.shape.len() == 2 {
                t.shape.swap(0, 1);
            } else if t.shape.len() == 3 {
                t.shape.swap(1, 2);
            }
        }
        repacked += 1;
    }
    stream_sync(stream)?;
    Ok(repacked)
}
