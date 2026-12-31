// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// 1CatRT — Hy4 / Hy4.1-Flash weight and scratch type definitions.

use std::ffi::c_void;
use std::ptr;

use anyhow::Result;
use onecat_ops::mla as ops_mla;
use onecat_ops::{
    DeviceBuffer, DeviceMutPtr, DevicePtr, OnecatMlaLatentAttnDesc, OnecatMlaLatentAttnFp8DsDesc,
    OnecatMlaLatentAttnI8Desc, OnecatQuantLayout, OnecatStream, Session,
};
use onecat_plan::KvCodecKind;

use crate::LinearWeight;

pub(super) struct Hy4IhcWeights {
    pub(super) fn_w: DevicePtr,  // [2*C, C*H] or [C, C*H] FP32
    pub(super) scale: DevicePtr, // [2] or [1] FP32
    pub(super) base: DevicePtr,  // [2*C] or [C] FP32
}

pub(super) struct Hy4IndexerWeights {
    pub(super) q_proj: DevicePtr,     // [16*128, 1024] FP16
    pub(super) head_w: DevicePtr,     // [16, 3072] FP16
    pub(super) tok_k_proj: DevicePtr, // [128, 3072] FP16
    pub(super) tok_k_norm: DevicePtr, // [128] FP16
    pub(super) k_val: DevicePtr,      // [128, 128] FP32
    pub(super) k_gate: DevicePtr,     // [128, 128] FP32
    pub(super) ape: DevicePtr,        // [4, 128] FP32
    pub(super) k_norm: DevicePtr,     // [128] FP32
}

pub(super) struct Hy4MlaWeights {
    pub(super) q_a_proj: LinearWeight,    // [1024, 3072] FP16/FP8/NVFP4
    pub(super) q_a_norm: DevicePtr,       // [1024] FP16
    pub(super) q_b_proj: LinearWeight,    // [H_loc * 256, 1024] FP16/FP8/NVFP4
    pub(super) kv_a_proj: LinearWeight,   // [576, 3072] FP16/FP8/NVFP4
    pub(super) kv_a_norm: DevicePtr,      // [512] FP16
    pub(super) w_uk: DevicePtr,           // [H_loc, 192, 512] FP16
    pub(super) w_uv: DevicePtr,           // [H_loc, 512, 256] FP16
    pub(super) linear_gate: LinearWeight, // [H_loc * 256, 3072] FP16/FP8/NVFP4
    pub(super) o_proj: LinearWeight,      // [3072, H_loc * 256] FP16/FP8/NVFP4
    pub(super) post_proj_norm: DevicePtr, // [3072] FP16
    pub(super) sink: DevicePtr,           // [H_loc] FP32
    pub(super) indexer: Option<Hy4IndexerWeights>,
}

pub(super) enum Hy4SharedExpertWeights {
    Linear {
        gate_up: LinearWeight, // [2 * inter_loc, 3072] FP16/FP8/NVFP4
        down: LinearWeight,    // [3072, inter_loc] FP16/FP8/NVFP4
    },
    W8A16 {
        gate_up_qweight: DevicePtr, // [2 * inter_loc, 3072] W8A16 u8b128
        gate_up_scales: DevicePtr,  // [2 * inter_loc, 3072/g] or [3072/g, 2 * inter_loc] FP16
        gate_up_layout: OnecatQuantLayout,
        gate_up_group_size: i32,
        down_qweight: DevicePtr, // [3072, inter_loc] W8A16 u8b128
        down_scales: DevicePtr,  // [3072, inter_loc/g] or [inter_loc/g, 3072] FP16
        down_layout: OnecatQuantLayout,
        down_group_size: i32,
    },
}

pub(super) enum SparseKvStorage {
    Fp16(Vec<DeviceBuffer>),
    Int8 {
        codes: Vec<DeviceBuffer>,
        scales: Vec<DeviceBuffer>,
    },
    Fp8DsMla(Vec<DeviceBuffer>),
}

impl SparseKvStorage {
    #[inline]
    pub(super) fn num_layers(&self) -> usize {
        match self {
            Self::Fp16(v) | Self::Fp8DsMla(v) => v.len(),
            Self::Int8 { codes, .. } => codes.len(),
        }
    }

    #[inline]
    pub(super) fn layer_data_mut_ptr(&self, layer_idx: usize) -> *mut c_void {
        match self {
            Self::Fp16(v) | Self::Fp8DsMla(v) => v[layer_idx].as_mut_ptr(),
            Self::Int8 { codes, .. } => codes[layer_idx].as_mut_ptr(),
        }
    }

    #[inline]
    pub(super) fn layer_scale_mut_ptr(&self, layer_idx: usize) -> *mut f32 {
        match self {
            Self::Int8 { scales, .. } => scales[layer_idx].as_mut_ptr().cast::<f32>(),
            Self::Fp16(_) | Self::Fp8DsMla(_) => ptr::null_mut(),
        }
    }

    pub(super) fn alloc(
        sess: &Session,
        kv_codec: KvCodecKind,
        num_sparse: usize,
        kv_alloc_blocks: usize,
        data_bytes_per_page: usize,
        scale_bytes_per_page: usize,
        stream: OnecatStream,
    ) -> Result<Self> {
        match kv_codec {
            KvCodecKind::Fp8E4m3 => {
                let mut bufs = Vec::with_capacity(num_sparse);
                for _ in 0..num_sparse {
                    bufs.push(sess.alloc_zeroed(kv_alloc_blocks * data_bytes_per_page, stream)?);
                }
                Ok(Self::Fp8DsMla(bufs))
            }
            KvCodecKind::Int8PerTokenHead => {
                let mut codes = Vec::with_capacity(num_sparse);
                let mut scales = Vec::with_capacity(num_sparse);
                for _ in 0..num_sparse {
                    codes.push(sess.alloc_zeroed(kv_alloc_blocks * data_bytes_per_page, stream)?);
                    scales.push(sess.alloc_zeroed(kv_alloc_blocks * scale_bytes_per_page, stream)?);
                }
                Ok(Self::Int8 { codes, scales })
            }
            _ => {
                let mut bufs = Vec::with_capacity(num_sparse);
                for _ in 0..num_sparse {
                    bufs.push(sess.alloc_zeroed(kv_alloc_blocks * data_bytes_per_page, stream)?);
                }
                Ok(Self::Fp16(bufs))
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn run_mla_attn(
        &self,
        s_slot: usize,
        q_fp16: DevicePtr,
        block_table: *const i32,
        token_to_seq: *const i32,
        positions: *const i32,
        topk_indices: *const i32,
        attn_sink_fp32: *const f32,
        out_fp16: DeviceMutPtr,
        workspace: &DeviceBuffer,
        num_tokens: i32,
        num_q_heads: i32,
        max_blocks_per_seq: i32,
        block_size: i32,
        topk: i32,
        softmax_scale: f32,
        stream: OnecatStream,
    ) -> Result<()> {
        match self {
            Self::Fp16(caches) => ops_mla::attn_mla_latent_fp16(
                &OnecatMlaLatentAttnDesc {
                    q_fp16: q_fp16.as_ptr(),
                    kv_cache_fp16: caches[s_slot].as_ptr(),
                    extra_kv_fp16: ptr::null(),
                    block_table,
                    token_to_seq,
                    positions,
                    topk_indices,
                    attn_sink_fp32,
                    out_fp16: out_fp16.as_mut_ptr(),
                    workspace: workspace.as_mut_ptr(),
                    workspace_bytes: workspace.len(),
                    num_tokens,
                    num_q_heads,
                    max_blocks_per_seq,
                    block_size,
                    window_size: 0,
                    topk,
                    extra_kv_width: 0,
                    softmax_scale,
                },
                stream,
            ),
            Self::Int8 { codes, scales } => ops_mla::attn_mla_latent_i8(
                &OnecatMlaLatentAttnI8Desc {
                    q_fp16: q_fp16.as_ptr(),
                    kv_cache_i8: codes[s_slot].as_ptr().cast::<i8>(),
                    kv_scales_fp32: scales[s_slot].as_ptr().cast::<f32>(),
                    extra_kv_fp16: ptr::null(),
                    block_table,
                    token_to_seq,
                    positions,
                    topk_indices,
                    attn_sink_fp32,
                    out_fp16: out_fp16.as_mut_ptr(),
                    workspace: workspace.as_mut_ptr(),
                    workspace_bytes: workspace.len(),
                    num_tokens,
                    num_q_heads,
                    max_blocks_per_seq,
                    block_size,
                    window_size: 0,
                    topk,
                    extra_kv_width: 0,
                    softmax_scale,
                },
                stream,
            ),
            Self::Fp8DsMla(caches) => ops_mla::attn_mla_latent_fp8_ds(
                &OnecatMlaLatentAttnFp8DsDesc {
                    q_fp16: q_fp16.as_ptr(),
                    kv_cache_fp8_ds: caches[s_slot].as_ptr().cast::<u8>(),
                    extra_kv_fp16: ptr::null(),
                    block_table,
                    token_to_seq,
                    positions,
                    topk_indices,
                    attn_sink_fp32,
                    out_fp16: out_fp16.as_mut_ptr(),
                    workspace: workspace.as_mut_ptr(),
                    workspace_bytes: workspace.len(),
                    num_tokens,
                    num_q_heads,
                    max_blocks_per_seq,
                    block_size,
                    window_size: 0,
                    topk,
                    extra_kv_width: 0,
                    softmax_scale,
                },
                stream,
            ),
        }
    }
}

pub(super) enum Hy4RoutedExperts {
    Wna16 {
        w13_qweight: DevicePtr,
        w13_scales: DevicePtr,
        w13_qzeros: Option<DevicePtr>,
        w2_qweight: DevicePtr,
        w2_scales: DevicePtr,
        w2_qzeros: Option<DevicePtr>,
        wna16_layout: OnecatQuantLayout,
        bits: i32,
        group_size: i32,
        has_zp: bool,
        zeros_are_fp16: bool,
    },
    Nvfp4 {
        w13_codes: DevicePtr,
        w13_scales: DevicePtr,
        w13_gscales: DevicePtr,
        w2_codes: DevicePtr,
        w2_scales: DevicePtr,
        w2_gscales: DevicePtr,
        vec4_interleaved: bool,
    },
    Mxfp4QpnGu {
        w13_codes: DevicePtr,
        w13_scales: DevicePtr,
        w13_gscales: DeviceBuffer,
        w2_codes: DevicePtr,
        w2_scales: DevicePtr,
        w2_gscales: DeviceBuffer,
    },
}

pub(super) struct Hy4LatentMoeWeights {
    pub(super) gate: DevicePtr,         // [512, 3072] FP16
    pub(super) router_bias: DevicePtr,  // [512] FP32
    pub(super) down_proj: LinearWeight, // [1536, 3072] FP16/FP8/NVFP4
    pub(super) up_proj: LinearWeight,   // [3072, 1536] FP16/FP8/NVFP4
    pub(super) experts: Hy4RoutedExperts,
    pub(super) shared: Hy4SharedExpertWeights,
    pub(super) combine_output_norm: DevicePtr, // [3072] FP16
    pub(super) inter_local: i32,
}

pub(super) enum Hy4MlpWeights {
    Dense {
        gate_up: LinearWeight,    // [2 * inter_loc, 3072] FP16/FP8/NVFP4
        down: LinearWeight,       // [3072, inter_loc] FP16/FP8/NVFP4
        post_fc2_norm: DevicePtr, // [3072] FP16
        inter_local: i32,
    },
    LatentMoe(Box<Hy4LatentMoeWeights>),
}

pub(super) struct Hy4EngramGpuWeights {
    pub(super) lookup_per_head_norms: DevicePtr, // [local_heads, head_dim] FP16
    pub(super) kv_proj: DevicePtr,               // [5 * 3072, local_heads * head_dim] FP16
    pub(super) kv_proj_bias: DevicePtr,          // [5 * 3072] FP16
    pub(super) norm_key: DevicePtr,              // [4, 3072] FP16
    pub(super) norm_query: DevicePtr,            // [4, 3072] FP16
    pub(super) pre_gamma: DevicePtr,             // [3072] FP16
    pub(super) per_hc_scales: DevicePtr,         // [4, 3072] FP16
    pub(super) local_heads: i32,
    pub(super) head_dim: i32,
    pub(super) channel_idx: usize,
}

pub(super) struct Hy4LayerWeights {
    pub(super) is_swa: bool,
    pub(super) sparse_slot: Option<usize>,
    pub(super) swa_slot: Option<usize>,
    pub(super) num_local_heads: i32,
    pub(super) hc_attn: Hy4IhcWeights,
    pub(super) hc_mlp: Hy4IhcWeights,
    pub(super) input_layernorm: DevicePtr,
    pub(super) post_attention_layernorm: DevicePtr,
    pub(super) attn: Hy4MlaWeights,
    pub(super) mlp: Hy4MlpWeights,
    pub(super) engram: Option<Hy4EngramGpuWeights>,
}
