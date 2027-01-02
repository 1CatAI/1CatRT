// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// 1CatRT — Phase-Aliased Hy4 / Hy4.1-Flash Activation & Workspace Scratch.
// Zero unsafe. Zero production `.unwrap()/.expect()`.
//
// Engram (Phase A), MLA Attention + Compressed Indexer (Phase B: B1 rope-join then B2 attn/out),
// and Dense MLP / LatentMoE (Phase C) execute strictly sequentially on one CUDA stream.
// Aliasing their disjoint intermediates inside one `d_phase_pool` plus capping `d_idx_scores`
// to 32 MiB reclaims ~850–980 MiB/GPU at long context with zero perf or quality impact.

use anyhow::Result;
use onecat_ops::{DeviceBuffer, DeviceMutPtr, DevicePtr, OnecatStream, Session};

/// Hard ceiling for the tiled compressed-indexer FP32 score buffer (`32 MiB` = `8,388,608` floats).
/// Yields `tile = 256` up to 128K context, `tile = 64` at 512K, and `tile = 32` at 1M context.
pub(super) const IDX_SCORES_MAX_BYTES: usize = 32 * 1024 * 1024;
const ALIGN: usize = 256;

#[inline]
const fn align_up(n: usize) -> usize {
    n.next_multiple_of(ALIGN)
}

pub(super) fn compute_inv_freq(rope_dim: usize, theta: f64) -> Vec<f32> {
    (0..(rope_dim / 2))
        .map(|i| (1.0f64 / theta.powf((2 * i) as f64 / (rope_dim as f64))) as f32)
        .collect()
}

#[derive(Debug, Clone, Copy)]
pub(super) struct Hy4ScratchLayout {
    pub(super) phase_pool_bytes: usize,
    pub(super) idx_scores_elems: usize,
    // Phase A (Engram)
    pub(super) off_eng_embed: usize,
    pub(super) off_eng_kv: usize,
    pub(super) off_eng_keys: usize,
    pub(super) off_eng_val: usize,
    // Phase B persistent (Q/KV + Indexer + TopK)
    pub(super) off_q_c: usize,
    pub(super) off_q_full: usize,
    pub(super) off_idx_scores: usize,
    pub(super) off_topk_indices: usize,
    // Phase B1 (dead once mla_interleaved_rope_join finishes)
    pub(super) off_q_b: usize,
    pub(super) off_q_nope_t: usize,
    pub(super) off_q_pe: usize,
    pub(super) off_q_latent: usize,
    pub(super) off_kv_a: usize,
    pub(super) off_kv_c: usize,
    pub(super) off_k_pe: usize,
    // Phase B2 (written only after mla_interleaved_rope_join finishes)
    pub(super) off_idx_q: usize,
    pub(super) off_idx_hw: usize,
    pub(super) off_idx_ktok: usize,
    pub(super) off_attn_latent: usize,
    pub(super) off_attn_v: usize,
    pub(super) off_attn_gate: usize,
    // Phase C (Dense MLP / LatentMoE)
    pub(super) off_dense_gu: usize,
    pub(super) off_dense_act: usize,
    pub(super) off_moe_latent_in: usize,
    pub(super) off_moe_latent_out: usize,
    pub(super) off_topk_ids: usize,
    pub(super) off_topk_weights: usize,
}

#[derive(Debug, Clone, Copy)]
pub(super) struct Hy4ScratchDims {
    pub(super) max_step_tokens: usize,
    pub(super) hidden_size: usize,
    pub(super) hc_mult: usize,
    pub(super) q_lora_rank: usize,
    pub(super) kv_lora_rank: usize,
    pub(super) qk_nope_head_dim: usize,
    pub(super) qk_rope_head_dim: usize,
    pub(super) v_head_dim: usize,
    pub(super) max_h_loc: usize,
    pub(super) idx_num_heads: usize,
    pub(super) idx_head_dim: usize,
    pub(super) idx_topk_width: usize,
    pub(super) max_idx_groups: usize,
    pub(super) dense_inter_loc: usize,
    pub(super) moe_latent_dim: usize,
    pub(super) num_experts_per_tok: usize,
    pub(super) local_eng_heads: usize,
    pub(super) eng_head_dim: usize,
}

impl Hy4ScratchLayout {
    pub(super) fn compute(d: Hy4ScratchDims) -> Self {
        let t = d.max_step_tokens.max(1);
        let kv_dim = d.kv_lora_rank + d.qk_rope_head_dim;
        let qk_dim = d.qk_nope_head_dim + d.qk_rope_head_dim;

        // Phase A (Engram)
        let mut pa = 0usize;
        let take = |cur: &mut usize, bytes: usize| -> usize {
            let off = *cur;
            *cur += align_up(bytes.max(ALIGN));
            off
        };
        let off_eng_embed = take(&mut pa, t * d.local_eng_heads * d.eng_head_dim * 2);
        let off_eng_kv = take(&mut pa, t * (d.hc_mult + 1) * d.hidden_size * 2);
        let off_eng_keys = take(&mut pa, t * d.hc_mult * d.hidden_size * 2);
        let off_eng_val = take(&mut pa, t * d.hidden_size * 2);

        // Phase B persistent
        let mut pb = 0usize;
        let off_q_c = take(&mut pb, t * d.q_lora_rank * 2);
        let off_q_full = take(&mut pb, t * d.max_h_loc * kv_dim * 2);
        let raw_idx_bytes = t.min(super::IDX_SCORE_TILE) * d.max_idx_groups.max(1) * 4;
        let idx_scores_bytes = raw_idx_bytes.min(IDX_SCORES_MAX_BYTES).max(d.max_idx_groups.max(1) * 4);
        let idx_scores_elems = idx_scores_bytes / 4;
        let off_idx_scores = take(&mut pb, idx_scores_bytes);
        let off_topk_indices = take(&mut pb, t * d.idx_topk_width * 4);

        // Phase B1 (pre-RoPE-join)
        let mut pb1 = pb;
        let off_q_b = take(&mut pb1, t * d.max_h_loc * qk_dim * 2);
        let off_q_nope_t = take(&mut pb1, t * d.max_h_loc * d.qk_nope_head_dim * 2);
        let off_q_pe = take(&mut pb1, t * d.max_h_loc * d.qk_rope_head_dim * 2);
        let off_q_latent = take(&mut pb1, t * d.max_h_loc * d.kv_lora_rank * 2);
        let off_kv_a = take(&mut pb1, t * kv_dim * 2);
        let off_kv_c = take(&mut pb1, t * d.kv_lora_rank * 2);
        let off_k_pe = take(&mut pb1, t * d.qk_rope_head_dim * 2);

        // Phase B2 (post-RoPE-join: indexer + attention output + value proj + gate)
        let mut pb2 = pb;
        let off_idx_q = take(&mut pb2, t * d.idx_num_heads * d.idx_head_dim * 2);
        let off_idx_hw = take(&mut pb2, t * d.idx_num_heads * 2);
        let off_idx_ktok = take(&mut pb2, t * d.idx_head_dim * 2);
        let off_attn_latent = take(&mut pb2, t * d.max_h_loc * d.kv_lora_rank * 2);
        let off_attn_v = take(&mut pb2, t * d.max_h_loc * d.v_head_dim * 2);
        let off_attn_gate = take(&mut pb2, t * d.max_h_loc * d.v_head_dim * 2);

        // Phase C (MLP / LatentMoE)
        let mut pc = 0usize;
        let off_dense_gu = take(&mut pc, t * 2 * d.dense_inter_loc * 2);
        let off_dense_act = take(&mut pc, t * d.dense_inter_loc * 2);
        let off_moe_latent_in = take(&mut pc, t * d.moe_latent_dim * 2);
        let off_moe_latent_out = take(&mut pc, t * d.moe_latent_dim * 2);
        let off_topk_ids = take(&mut pc, t * d.num_experts_per_tok * 4);
        let off_topk_weights = take(&mut pc, t * d.num_experts_per_tok * 4);

        let phase_pool_bytes = pa.max(pb1).max(pb2).max(pc);
        Self {
            phase_pool_bytes,
            idx_scores_elems,
            off_eng_embed,
            off_eng_kv,
            off_eng_keys,
            off_eng_val,
            off_q_c,
            off_q_full,
            off_idx_scores,
            off_topk_indices,
            off_q_b,
            off_q_nope_t,
            off_q_pe,
            off_q_latent,
            off_kv_a,
            off_kv_c,
            off_k_pe,
            off_idx_q,
            off_idx_hw,
            off_idx_ktok,
            off_attn_latent,
            off_attn_v,
            off_attn_gate,
            off_dense_gu,
            off_dense_act,
            off_moe_latent_in,
            off_moe_latent_out,
            off_topk_ids,
            off_topk_weights,
        }
    }
}

pub(super) struct Hy4Scratch {
    pub(super) d_streams: DeviceBuffer,
    pub(super) d_block_in: DeviceBuffer,
    pub(super) d_block_out: DeviceBuffer,
    pub(super) d_post_gates: DeviceBuffer,
    pub(super) d_phase_pool: DeviceBuffer,
    pub(super) layout: Hy4ScratchLayout,
    pub(super) d_moe_out_f32: Option<DeviceBuffer>,
    pub(super) d_workspace: DeviceBuffer,
}

impl Hy4Scratch {
    pub(super) fn alloc(
        sess: &Session,
        dims: Hy4ScratchDims,
        ws_bytes: usize,
        has_mxfp4_moe: bool,
        stream: OnecatStream,
    ) -> Result<Self> {
        let t = dims.max_step_tokens;
        let h = dims.hidden_size;
        let layout = Hy4ScratchLayout::compute(dims);
        let d_moe_out_f32 = if has_mxfp4_moe {
            Some(sess.alloc_zeroed(t * dims.moe_latent_dim * 4, stream)?)
        } else {
            None
        };
        Ok(Self {
            d_streams: sess.alloc_buffer(t * dims.hc_mult * h * 2)?,
            d_block_in: sess.alloc_buffer(t * h * 2)?,
            d_block_out: sess.alloc_buffer(t * h * 2)?,
            d_post_gates: sess.alloc_buffer(t * dims.hc_mult * 4)?,
            d_phase_pool: sess.alloc_buffer(layout.phase_pool_bytes)?,
            layout,
            d_moe_out_f32,
            d_workspace: sess.alloc_buffer(ws_bytes)?,
        })
    }

    #[inline]
    pub(super) fn idx_score_tile_for_groups(&self, max_groups: i32) -> usize {
        let g = max_groups.max(1) as usize;
        (self.layout.idx_scores_elems / g).clamp(1, super::IDX_SCORE_TILE)
    }

    #[inline]
    fn ptr(&self, off: usize) -> DevicePtr {
        DevicePtr::from_buf_offset(&self.d_phase_pool, off)
    }

    #[inline]
    fn mut_ptr(&self, off: usize) -> DeviceMutPtr {
        DeviceMutPtr::from_buf_offset(&self.d_phase_pool, off)
    }

    #[inline] pub(super) fn eng_embed(&self) -> DevicePtr { self.ptr(self.layout.off_eng_embed) }
    #[inline] pub(super) fn eng_embed_mut(&self) -> DeviceMutPtr { self.mut_ptr(self.layout.off_eng_embed) }
    #[inline] pub(super) fn eng_kv(&self) -> DevicePtr { self.ptr(self.layout.off_eng_kv) }
    #[inline] pub(super) fn eng_kv_mut(&self) -> DeviceMutPtr { self.mut_ptr(self.layout.off_eng_kv) }
    #[inline] pub(super) fn eng_keys(&self) -> DevicePtr { self.ptr(self.layout.off_eng_keys) }
    #[inline] pub(super) fn eng_keys_mut(&self) -> DeviceMutPtr { self.mut_ptr(self.layout.off_eng_keys) }
    #[inline] pub(super) fn eng_val(&self) -> DevicePtr { self.ptr(self.layout.off_eng_val) }
    #[inline] pub(super) fn eng_val_mut(&self) -> DeviceMutPtr { self.mut_ptr(self.layout.off_eng_val) }

    #[inline] pub(super) fn q_c(&self) -> DevicePtr { self.ptr(self.layout.off_q_c) }
    #[inline] pub(super) fn q_c_mut(&self) -> DeviceMutPtr { self.mut_ptr(self.layout.off_q_c) }
    #[inline] pub(super) fn q_full(&self) -> DevicePtr { self.ptr(self.layout.off_q_full) }
    #[inline] pub(super) fn q_full_mut(&self) -> DeviceMutPtr { self.mut_ptr(self.layout.off_q_full) }
    #[inline] pub(super) fn q_full_at(&self, byte_off: usize) -> DevicePtr { self.ptr(self.layout.off_q_full + byte_off) }
    #[inline] pub(super) fn idx_scores_mut(&self) -> DeviceMutPtr { self.mut_ptr(self.layout.off_idx_scores) }
    #[inline] pub(super) fn topk_indices(&self) -> DevicePtr { self.ptr(self.layout.off_topk_indices) }
    #[inline] pub(super) fn topk_indices_at(&self, byte_off: usize) -> DevicePtr { self.ptr(self.layout.off_topk_indices + byte_off) }
    #[inline] pub(super) fn topk_indices_mut_at(&self, byte_off: usize) -> DeviceMutPtr { self.mut_ptr(self.layout.off_topk_indices + byte_off) }

    #[inline] pub(super) fn q_b(&self) -> DevicePtr { self.ptr(self.layout.off_q_b) }
    #[inline] pub(super) fn q_b_mut(&self) -> DeviceMutPtr { self.mut_ptr(self.layout.off_q_b) }
    #[inline] pub(super) fn q_nope_t(&self) -> DevicePtr { self.ptr(self.layout.off_q_nope_t) }
    #[inline] pub(super) fn q_nope_t_mut(&self) -> DeviceMutPtr { self.mut_ptr(self.layout.off_q_nope_t) }
    #[inline] pub(super) fn q_pe(&self) -> DevicePtr { self.ptr(self.layout.off_q_pe) }
    #[inline] pub(super) fn q_pe_mut(&self) -> DeviceMutPtr { self.mut_ptr(self.layout.off_q_pe) }
    #[inline] pub(super) fn q_latent(&self) -> DevicePtr { self.ptr(self.layout.off_q_latent) }
    #[inline] pub(super) fn q_latent_mut(&self) -> DeviceMutPtr { self.mut_ptr(self.layout.off_q_latent) }
    #[inline] pub(super) fn kv_a(&self) -> DevicePtr { self.ptr(self.layout.off_kv_a) }
    #[inline] pub(super) fn kv_a_mut(&self) -> DeviceMutPtr { self.mut_ptr(self.layout.off_kv_a) }
    #[inline] pub(super) fn kv_c(&self) -> DevicePtr { self.ptr(self.layout.off_kv_c) }
    #[inline] pub(super) fn kv_c_mut(&self) -> DeviceMutPtr { self.mut_ptr(self.layout.off_kv_c) }
    #[inline] pub(super) fn k_pe(&self) -> DevicePtr { self.ptr(self.layout.off_k_pe) }
    #[inline] pub(super) fn k_pe_mut(&self) -> DeviceMutPtr { self.mut_ptr(self.layout.off_k_pe) }

    #[inline] pub(super) fn idx_q_at(&self, byte_off: usize) -> DevicePtr { self.ptr(self.layout.off_idx_q + byte_off) }
    #[inline] pub(super) fn idx_q_mut(&self) -> DeviceMutPtr { self.mut_ptr(self.layout.off_idx_q) }
    #[inline] pub(super) fn idx_hw_at(&self, byte_off: usize) -> DevicePtr { self.ptr(self.layout.off_idx_hw + byte_off) }
    #[inline] pub(super) fn idx_hw_mut(&self) -> DeviceMutPtr { self.mut_ptr(self.layout.off_idx_hw) }
    #[inline] pub(super) fn idx_ktok(&self) -> DevicePtr { self.ptr(self.layout.off_idx_ktok) }
    #[inline] pub(super) fn idx_ktok_mut(&self) -> DeviceMutPtr { self.mut_ptr(self.layout.off_idx_ktok) }
    #[inline] pub(super) fn attn_latent(&self) -> DevicePtr { self.ptr(self.layout.off_attn_latent) }
    #[inline] pub(super) fn attn_latent_mut(&self) -> DeviceMutPtr { self.mut_ptr(self.layout.off_attn_latent) }
    #[inline] pub(super) fn attn_latent_mut_at(&self, byte_off: usize) -> DeviceMutPtr { self.mut_ptr(self.layout.off_attn_latent + byte_off) }
    #[inline] pub(super) fn attn_v(&self) -> DevicePtr { self.ptr(self.layout.off_attn_v) }
    #[inline] pub(super) fn attn_v_mut(&self) -> DeviceMutPtr { self.mut_ptr(self.layout.off_attn_v) }
    #[inline] pub(super) fn attn_gate(&self) -> DevicePtr { self.ptr(self.layout.off_attn_gate) }
    #[inline] pub(super) fn attn_gate_mut(&self) -> DeviceMutPtr { self.mut_ptr(self.layout.off_attn_gate) }

    #[inline] pub(super) fn dense_gu(&self) -> DevicePtr { self.ptr(self.layout.off_dense_gu) }
    #[inline] pub(super) fn dense_gu_mut(&self) -> DeviceMutPtr { self.mut_ptr(self.layout.off_dense_gu) }
    #[inline] pub(super) fn dense_act(&self) -> DevicePtr { self.ptr(self.layout.off_dense_act) }
    #[inline] pub(super) fn dense_act_mut(&self) -> DeviceMutPtr { self.mut_ptr(self.layout.off_dense_act) }
    #[inline] pub(super) fn moe_latent_in(&self) -> DevicePtr { self.ptr(self.layout.off_moe_latent_in) }
    #[inline] pub(super) fn moe_latent_in_mut(&self) -> DeviceMutPtr { self.mut_ptr(self.layout.off_moe_latent_in) }
    #[inline] pub(super) fn moe_latent_out(&self) -> DevicePtr { self.ptr(self.layout.off_moe_latent_out) }
    #[inline] pub(super) fn moe_latent_out_mut(&self) -> DeviceMutPtr { self.mut_ptr(self.layout.off_moe_latent_out) }
    #[inline] pub(super) fn topk_ids(&self) -> DevicePtr { self.ptr(self.layout.off_topk_ids) }
    #[inline] pub(super) fn topk_ids_mut(&self) -> DeviceMutPtr { self.mut_ptr(self.layout.off_topk_ids) }
    #[inline] pub(super) fn topk_weights(&self) -> DevicePtr { self.ptr(self.layout.off_topk_weights) }
    #[inline] pub(super) fn topk_weights_mut(&self) -> DeviceMutPtr { self.mut_ptr(self.layout.off_topk_weights) }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn phase_pool_layout_reclaims_vram_and_keeps_disjoint_ranges() {
        let dims = Hy4ScratchDims {
            max_step_tokens: 4096,
            hidden_size: 3072,
            hc_mult: 4,
            q_lora_rank: 1024,
            kv_lora_rank: 512,
            qk_nope_head_dim: 192,
            qk_rope_head_dim: 64,
            v_head_dim: 256,
            max_h_loc: 16,
            idx_num_heads: 16,
            idx_head_dim: 128,
            idx_topk_width: 2048,
            max_idx_groups: 262_144, // 1M context / 4
            dense_inter_loc: 3456,
            moe_latent_dim: 1536,
            num_experts_per_tok: 16,
            local_eng_heads: 4,
            eng_head_dim: 96,
        };
        let l = Hy4ScratchLayout::compute(dims);
        // Must stay <= 320 MiB at 4K chunk + 1M context (vs ~1.12 GiB unaliased!)
        assert!(
            l.phase_pool_bytes <= 320 * 1024 * 1024,
            "got {} MiB",
            l.phase_pool_bytes / (1024 * 1024)
        );
        // B1 and B2 start at the same aligned offset strictly after persistent B buffers
        assert_eq!(l.off_q_b, l.off_idx_q);
        assert!(l.off_q_b >= l.off_topk_indices + 4096 * 2048 * 4);
        assert_eq!(l.idx_scores_elems, IDX_SCORES_MAX_BYTES / 4);
        assert_eq!((l.idx_scores_elems / 262_144).clamp(1, 256), 32);
        assert_eq!((l.idx_scores_elems / 32_768).clamp(1, 256), 256);
    }
}
