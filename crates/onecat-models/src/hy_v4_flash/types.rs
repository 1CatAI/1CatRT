// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// 1CatRT — Hy4 / Hy4.1-Flash weight and scratch type definitions.

use onecat_ops::{DeviceBuffer, DevicePtr, OnecatQuantLayout};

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

pub(super) struct Hy4Scratch {
    pub(super) d_streams: DeviceBuffer,    // [max_tok, 4, H] FP16
    pub(super) d_block_in: DeviceBuffer,   // [max_tok, H] FP16
    pub(super) d_block_out: DeviceBuffer,  // [max_tok, H] FP16
    pub(super) d_post_gates: DeviceBuffer, // [max_tok, 4] FP32
    // Attention scratch
    pub(super) d_q_c: DeviceBuffer,         // [max_tok, 1024] FP16
    pub(super) d_q_b: DeviceBuffer,         // [max_tok, max_h_loc * 256] FP16
    pub(super) d_q_nope_t: DeviceBuffer,    // [max_h_loc, max_tok, 192] FP16
    pub(super) d_q_pe: DeviceBuffer,        // [max_tok, max_h_loc, 64] FP16
    pub(super) d_q_latent: DeviceBuffer,    // [max_tok, max_h_loc, 512] FP16
    pub(super) d_q_full: DeviceBuffer,      // [max_tok, max_h_loc, 576] FP16
    pub(super) d_kv_a: DeviceBuffer,        // [max_tok, 576] FP16
    pub(super) d_kv_c: DeviceBuffer,        // [max_tok, 512] FP16
    pub(super) d_k_pe: DeviceBuffer,        // [max_tok, 64] FP16
    pub(super) d_attn_latent: DeviceBuffer, // [max_tok, max_h_loc, 512] FP16
    pub(super) d_attn_v: DeviceBuffer,      // [max_tok, max_h_loc * 256] FP16
    pub(super) d_attn_gate: DeviceBuffer,   // [max_tok, max_h_loc * 256] FP16
    // Compressed indexer scratch
    pub(super) d_idx_q: DeviceBuffer,    // [max_tok, 16 * 128] FP16
    pub(super) d_idx_hw: DeviceBuffer,   // [max_tok, 16] FP16
    pub(super) d_idx_ktok: DeviceBuffer, // [max_tok, 128] FP16
    pub(super) d_idx_scores: DeviceBuffer, // [max_tok, max_groups] FP32
    pub(super) d_topk_indices: DeviceBuffer, // [max_tok, 2048] i32
    // MLP / LatentMoE scratch
    pub(super) d_dense_gu: DeviceBuffer, // [max_tok, 2 * dense_inter_loc] FP16
    pub(super) d_dense_act: DeviceBuffer, // [max_tok, dense_inter_loc] FP16
    pub(super) d_moe_latent_in: DeviceBuffer, // [max_tok, 1536] FP16
    pub(super) d_moe_latent_out: DeviceBuffer, // [max_tok, 1536] FP16
    pub(super) d_topk_ids: DeviceBuffer, // [max_tok, 16] i32
    pub(super) d_topk_weights: DeviceBuffer, // [max_tok, 16] FP32
    // Engram staging scratch
    pub(super) d_eng_embed: DeviceBuffer, // [max_tok, local_heads * 96] FP16
    pub(super) d_eng_kv: DeviceBuffer,    // [max_tok, 5 * H] FP16
    pub(super) d_eng_keys: DeviceBuffer,  // [max_tok, 4 * H] FP16
    pub(super) d_eng_val: DeviceBuffer,   // [max_tok, H] FP16
    // Shared general workspace (MoE WNA16 + Split-K MLA + LM head)
    pub(super) d_moe_out_f32: Option<DeviceBuffer>,
    pub(super) d_workspace: DeviceBuffer,
}
