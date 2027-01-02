// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// 1Cat-vLLM 2.0.0 — SM70 DSpark-Tree8 (2-branch 8-node speculative verification helpers).

use anyhow::Result;
use onecat_ops::mem as ops_mem;
use onecat_ops::mla as ops_mla;
use onecat_ops::{
    DeviceBuffer, DeviceMutPtr, DevicePtr, OnecatC2PoolNormDesc, OnecatPagedLatentInt8WriteDesc,
    OnecatRopeTailDesc, OnecatStream, Session,
};

use super::DeepseekV41Rank;
use super::types::{DSPARK_VERIFY_K, DSV41_RMS_EPS, DSV41_WIN_RING_LEN};

/// Total verify nodes per sequence in 2-branch Tree-8 mode (fits inside SM70 M<=8/16 HMMA tiles).
/// Layout: [root, d0_a, d1_a, d2_a, d3_a, d4_a, d0_b, d1_b]
pub const DSPARK_TREE8_K: usize = 8;

/// Maximum concurrent sequences supported in Tree-8 mode (B=1 M=8, B=2 M=16).
pub const DSPARK_TREE8_MAX_BATCH: usize = 2;

/// Number of draft tokens packed per sequence in Tree-8 mode (5 on Branch A + 2 on Branch B).
pub const DSPARK_TREE8_DRAFTS: usize = 7;

/// Per-node ancestor bitmasks (bits 0..7) for the 8-node 2-branch tree:
/// - Branch A: 0 -> 1 -> 2 -> 3 -> 4 -> 5
/// - Branch B: 0 -> 6 -> 7
pub const TREE8_ANCESTOR_MASKS: [u32; DSPARK_TREE8_K] = [
    0x001, // node 0: {0}
    0x003, // node 1: {0, 1}
    0x007, // node 2: {0, 1, 2}
    0x00F, // node 3: {0, 1, 2, 3}
    0x01F, // node 4: {0, 1, 2, 3, 4}
    0x03F, // node 5: {0, 1, 2, 3, 4, 5}
    0x041, // node 6: {0, 6}
    0x0C1, // node 7: {0, 6, 7}
];

/// Relative position offset from root (`first_pos`) for each node in Tree-8.
pub const TREE8_REL_POS: [i32; DSPARK_TREE8_K] = [0, 1, 2, 3, 4, 5, 1, 2];

/// Parent node index for each node in Tree-8 (-1 for root).
pub const TREE8_PARENT: [i32; DSPARK_TREE8_K] = [-1, 0, 1, 2, 3, 4, 0, 6];

/// Returns the ordered tree node indices `[0, ...]` from root to `win_node_idx` (`0..=7`).
#[inline]
pub fn tree8_path_nodes(win_node_idx: usize) -> &'static [usize] {
    match win_node_idx {
        0 => &[0],
        1 => &[0, 1],
        2 => &[0, 1, 2],
        3 => &[0, 1, 2, 3],
        4 => &[0, 1, 2, 3, 4],
        5 => &[0, 1, 2, 3, 4, 5],
        6 => &[0, 6],
        7 => &[0, 6, 7],
        _ => &[0],
    }
}

/// Matches 8 verified/sampled target tokens against the 8-node 2-branch tree inputs
/// `[root, d0_a, d1_a, d2_a, d3_a, d4_a, d0_b, d1_b]`.
pub fn tree8_match_path(input_tokens: &[i32], sampled: &[i32]) -> (usize, usize, [i32; 6]) {
    let mut out = [0i32; 6];
    if input_tokens.len() < DSPARK_TREE8_K || sampled.len() < DSPARK_TREE8_K {
        if let Some(&t0) = sampled.first() {
            out[0] = t0;
        }
        return (1, 0, out);
    }
    let t1 = sampled[0];
    out[0] = t1;
    // Branch A: root -> 1 -> 2 -> 3 -> 4 -> 5
    if t1 == input_tokens[1] {
        let mut acc = 1usize;
        let mut cur_node = 1usize;
        while cur_node < 6 {
            let next_tok = sampled[cur_node];
            out[acc] = next_tok;
            acc += 1;
            if cur_node < 5 && next_tok == input_tokens[cur_node + 1] {
                cur_node += 1;
            } else {
                break;
            }
        }
        return (acc, cur_node, out);
    }
    // Branch B: root -> 6 -> 7
    if t1 == input_tokens[6] {
        let t2 = sampled[6];
        out[1] = t2;
        if t2 == input_tokens[7] {
            out[2] = sampled[7];
            return (3, 7, out);
        }
        return (2, 6, out);
    }
    (1, 0, out)
}

pub(super) struct Tree8Buffers {
    pub(super) d_tree8_masks: DeviceBuffer,
    pub(super) d_tree8_qstart_b: DeviceBuffer,
    pub(super) d_tree8_t2s_zero: DeviceBuffer,
    pub(super) tree_kv_saves: Vec<DeviceBuffer>,
    pub(super) tree_c2_kv_saves: Vec<DeviceBuffer>,
    pub(super) tree_c2_sc_saves: Vec<DeviceBuffer>,
    pub(super) tree_comp1_saves: Vec<DeviceBuffer>,
}

pub(super) fn alloc_tree8_buffers(
    sess: &Session,
    num_layers: usize,
    num_c2_states: usize,
    tree8_on: bool,
    stream: OnecatStream,
) -> Result<Tree8Buffers> {
    let d_tree8_masks = sess.alloc_zeroed(DSPARK_TREE8_K * DSPARK_TREE8_MAX_BATCH * 4, stream)?;
    let mut mask_host = [0u32; DSPARK_TREE8_K * DSPARK_TREE8_MAX_BATCH];
    mask_host[..DSPARK_TREE8_K].copy_from_slice(&TREE8_ANCESTOR_MASKS);
    mask_host[DSPARK_TREE8_K..].copy_from_slice(&TREE8_ANCESTOR_MASKS);
    d_tree8_masks.copy_from_host_slice(&mask_host, stream)?;

    // Packed query_start_loc pairs: [0, 1] @0B, [0, 2] @8B, [0, 6] @16B
    let d_tree8_qstart_b = sess.alloc_zeroed(6 * 4, stream)?;
    d_tree8_qstart_b.copy_from_host_slice(&[0i32, 1, 0, 2, 0, 6], stream)?;
    let d_tree8_t2s_zero = sess.alloc_zeroed(DSPARK_TREE8_K * 4, stream)?;

    let mut tree_kv_saves = Vec::new();
    let mut tree_c2_kv_saves = Vec::new();
    let mut tree_c2_sc_saves = Vec::new();
    let mut tree_comp1_saves = Vec::new();
    if tree8_on {
        for _ in 0..num_layers {
            tree_kv_saves.push(
                sess.alloc_zeroed(DSPARK_TREE8_MAX_BATCH * DSPARK_TREE8_K * 512 * 2, stream)?,
            );
        }
        for _ in 0..num_c2_states {
            tree_c2_kv_saves.push(sess.alloc_zeroed(DSPARK_TREE8_MAX_BATCH * 2 * 512 * 4, stream)?);
            tree_c2_sc_saves.push(sess.alloc_zeroed(DSPARK_TREE8_MAX_BATCH * 2 * 512 * 4, stream)?);
        }
        for _ in 0..num_layers {
            tree_comp1_saves.push(sess.alloc_zeroed(DSPARK_TREE8_MAX_BATCH * 2 * 512 * 2, stream)?);
        }
    }
    Ok(Tree8Buffers {
        d_tree8_masks,
        d_tree8_qstart_b,
        d_tree8_t2s_zero,
        tree_kv_saves,
        tree_c2_kv_saves,
        tree_c2_sc_saves,
        tree_comp1_saves,
    })
}

impl DeepseekV41Rank {
    /// Commits winning Tree-8 path KV ring rows (always), Engram tree history (always),
    /// and Branch-B C2 + compressed KV cache (only when `win_node_idx >= 6`) for B in 1..=2.
    pub(super) fn commit_tree8_accept(
        &mut self,
        state_slots: &[i32],
        win_node_indices: &[i32],
        stream: OnecatStream,
    ) -> Result<()> {
        let n = state_slots
            .len()
            .min(win_node_indices.len())
            .min(DSPARK_TREE8_MAX_BATCH);
        if n == 0 {
            return Ok(());
        }
        let max_slot = self.dummy_state_slot as usize;
        let row_bytes = 512 * 2;
        let ring_len = DSV41_WIN_RING_LEN as usize;
        let ring_slot_bytes = ring_len * row_bytes;
        let state_bytes = 2 * 512 * 4;
        let max_blocks = self.tree8_last_max_blocks;
        let mut win_nodes = [0usize; DSPARK_TREE8_MAX_BATCH];

        for s in 0..n {
            let slot = state_slots[s];
            let win_node = (win_node_indices[s].max(0) as usize).min(DSPARK_TREE8_K - 1);
            win_nodes[s] = win_node;
            if slot < 0 || (slot as usize) > max_slot {
                continue;
            }
            let first_pos = self.tree8_last_first_pos[s].max(0) as usize;
            let path = tree8_path_nodes(win_node);

            // 1. Commit winning path KV rows into every layer's FP16 sliding window ring.
            for (layer_idx, ring) in self.win_ring_caches.iter().enumerate() {
                if let Some(save_buf) = self.tree_kv_saves.get(layer_idx) {
                    let dst_slot_base = (slot as usize) * ring_slot_bytes;
                    for (step_i, &node_idx) in path.iter().enumerate() {
                        let ring_pos = (first_pos + step_i) % ring_len;
                        let src_off = (s * DSPARK_TREE8_K + node_idx) * row_bytes;
                        let dst_off = dst_slot_base + ring_pos * row_bytes;
                        if src_off + row_bytes <= save_buf.len()
                            && dst_off + row_bytes <= ring.len()
                        {
                            ops_mem::memcpy_d2d_async(
                                DeviceMutPtr::from_buf_offset(ring, dst_off),
                                DevicePtr::from_buf_offset(save_buf, src_off),
                                row_bytes,
                                stream,
                            )?;
                        }
                    }
                }
            }

            // 2. Commit C2 partial states & compressed KV cache.
            if win_node < DSPARK_VERIFY_K {
                for c2_idx in 0..self.c2_partial_states.len() {
                    let hist_buf = &self.c2_slot_hists[c2_idx];
                    let ps_buf = &self.c2_partial_states[c2_idx];
                    let src_off = ((slot as usize) * DSPARK_VERIFY_K + win_node) * state_bytes;
                    let dst_off = (slot as usize) * state_bytes;
                    if src_off + state_bytes <= hist_buf.len()
                        && dst_off + state_bytes <= ps_buf.len()
                    {
                        ops_mem::memcpy_d2d_async(
                            DeviceMutPtr::from_buf_offset(ps_buf, dst_off),
                            DevicePtr::from_buf_offset(hist_buf, src_off),
                            state_bytes,
                            stream,
                        )?;
                    }
                }
            } else {
                let branch_b_len = (win_node - 5) as i32; // 1 for node 6, 2 for node 7
                for c2_idx in 0..self.c2_partial_states.len() {
                    let hist_buf = &self.c2_slot_hists[c2_idx];
                    let ps_buf = &self.c2_partial_states[c2_idx];
                    let src_off = ((slot as usize) * DSPARK_VERIFY_K) * state_bytes; // node 0
                    let dst_off = (slot as usize) * state_bytes;
                    if src_off + state_bytes <= hist_buf.len()
                        && dst_off + state_bytes <= ps_buf.len()
                    {
                        ops_mem::memcpy_d2d_async(
                            DeviceMutPtr::from_buf_offset(ps_buf, dst_off),
                            DevicePtr::from_buf_offset(hist_buf, src_off),
                            state_bytes,
                            stream,
                        )?;
                    }
                }
                let tok_b_off = s * DSPARK_TREE8_K + 6;
                let pos_b = DevicePtr::from_buf_offset(&self.step_io.d_positions, tok_b_off * 4)
                    .as_typed_ptr::<i32>();
                let t2s_b_kv =
                    DevicePtr::from_buf_offset(&self.step_io.d_token_to_seq, tok_b_off * 4)
                        .as_typed_ptr::<i32>();
                let t2s_b_c2 = DevicePtr::from_buf(&self.d_tree8_t2s_zero).as_typed_ptr::<i32>();
                let qst_off = if branch_b_len == 1 { 0 } else { 8 };
                let qst_b = DevicePtr::from_buf_offset(&self.d_tree8_qstart_b, qst_off)
                    .as_typed_ptr::<i32>();
                let slot_ptr = DevicePtr::from_buf_offset(&self.step_io.d_state_slots, s * 4)
                    .as_typed_ptr::<i32>();
                let c2_save_off = s * 2 * 512 * 4;
                let c1_save_off = s * 2 * row_bytes;
                for layer in &self.layers {
                    let Some(comp) = &layer.compressor else {
                        continue;
                    };
                    if layer.ratio == 2 {
                        let Some(c2_slot) = comp.c2_state_slot else {
                            continue;
                        };
                        if let (Some(kv_s), Some(sc_s)) = (
                            self.tree_c2_kv_saves.get(c2_slot),
                            self.tree_c2_sc_saves.get(c2_slot),
                        ) {
                            ops_mla::attn_c2_pool_norm_fp16(
                                &OnecatC2PoolNormDesc {
                                    kv_fp32: DevicePtr::from_buf_offset(kv_s, c2_save_off)
                                        .as_typed_ptr::<f32>(),
                                    score_fp32: DevicePtr::from_buf_offset(sc_s, c2_save_off)
                                        .as_typed_ptr::<f32>(),
                                    norm_w_fp16: comp.norm_weight.as_ptr(),
                                    positions: pos_b,
                                    token_to_seq: t2s_b_c2,
                                    query_start_loc: qst_b,
                                    state_slots: slot_ptr,
                                    partial_state_fp32: DeviceMutPtr::from_buf(
                                        &self.c2_partial_states[c2_slot],
                                    )
                                    .as_typed_mut_ptr::<f32>(),
                                    out_fp16: self.d_comp_latent.as_mut_ptr(),
                                    num_seqs: 1,
                                    num_tokens: branch_b_len,
                                    eps: DSV41_RMS_EPS,
                                },
                                stream,
                            )?;
                        }
                    } else if let Some(c1_save) = self.tree_comp1_saves.get(comp.comp_cache_slot) {
                        ops_mem::memcpy_d2d_async(
                            DeviceMutPtr::from_buf(&self.d_comp_latent),
                            DevicePtr::from_buf_offset(c1_save, c1_save_off),
                            (branch_b_len as usize) * row_bytes,
                            stream,
                        )?;
                    } else {
                        continue;
                    }
                    let pos_off = -(layer.ratio - 1);
                    ops_mla::rope_apply_tail64_fp16(
                        &OnecatRopeTailDesc {
                            x_inout: self.d_comp_latent.as_mut_ptr(),
                            cos_sin_cache: DevicePtr::from_buf(&self.compressed_rope_cache)
                                .as_typed_ptr::<f32>(),
                            positions: pos_b,
                            num_tokens: branch_b_len,
                            num_heads: 1,
                            head_dim: 512,
                            max_position: self.max_rope_pos,
                            pos_offset: pos_off,
                            inverse: false,
                        },
                        stream,
                    )?;
                    ops_mla::attn_paged_latent_write_int8(
                        &OnecatPagedLatentInt8WriteDesc {
                            src_fp16: self.d_comp_latent.as_ptr(),
                            kv_cache_i8: self.comp_kv_i8[comp.comp_cache_slot].as_mut_ptr(),
                            kv_scales_fp32: DeviceMutPtr::from_buf(
                                &self.comp_kv_scales[comp.comp_cache_slot],
                            )
                            .as_typed_mut_ptr::<f32>(),
                            block_table: DevicePtr::from_buf(&self.step_io.d_block_table)
                                .as_typed_ptr::<i32>(),
                            token_to_seq: t2s_b_kv,
                            positions: pos_b,
                            num_tokens: branch_b_len,
                            max_blocks_per_seq: max_blocks,
                            block_size: self.block_size,
                            ratio: layer.ratio,
                            dim: 512,
                            dcp_size: self.dcp_size as i32,
                            dcp_rank: self.dcp_rank as i32,
                            virtual_dummy_block: self.dummy_kv_block,
                            phys_dummy_block: self.phys_dummy_kv_block,
                        },
                        stream,
                    )?;
                }
            }
        }

        // 3. Commit exact Engram 3-token history along each winning tree path.
        if !self.engram_channels.is_empty() {
            for channel in &self.engram_channels {
                channel.host.commit_verify_accept_tree8(
                    self.rank,
                    &state_slots[..n],
                    &win_nodes[..n],
                );
            }
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn capture_tree8_greedy_tail_graphs(
        &mut self,
        sess: &Session,
        tp_comm: Option<&onecat_ops::Comm>,
        tp_barrier: Option<&std::sync::Barrier>,
        captured: &[usize],
        max_slots: usize,
        max_tokens: usize,
        stream: OnecatStream,
    ) -> Result<()> {
        use super::dspark_ctx::dspark_greedy_tail_graph_key;
        use super::types::{DSPARK_BLOCK_SIZE, DSPARK_MAX_DRAFT_BATCH, DSPARK_NOISE_TOKEN_ID};
        use onecat_ops::mem as ops_mem;
        use onecat_ops::spec as ops_spec;

        let vk = DSPARK_TREE8_K;
        for b in 1..=DSPARK_TREE8_MAX_BATCH {
            let count = b * vk;
            if !captured.contains(&b) || b > max_slots || count > max_tokens {
                continue;
            }
            let tail_key = dspark_greedy_tail_graph_key(b, vk);
            let run_tail = |rank_self: &Self| -> Result<()> {
                let dspark = rank_self.dspark_ref()?;
                ops_spec::spec_tree8_greedy_pack_meta(
                    &ops_spec::SpecTree8GreedyPackMetaArgs {
                        verify_tokens: DevicePtr::from_buf(&rank_self.lm_head.d_verify_tokens),
                        input_tokens: DevicePtr::from_buf(&rank_self.step_io.d_token_ids),
                        positions: DevicePtr::from_buf(&rank_self.step_io.d_positions),
                        state_slots: DevicePtr::from_buf(&rank_self.step_io.d_state_slots),
                        out_ctx_slots: DeviceMutPtr::from_buf(&dspark.d_ctx_slots),
                        out_ctx_positions: DeviceMutPtr::from_buf(&dspark.d_ctx_positions),
                        out_draft_meta: DeviceMutPtr::from_buf(&dspark.d_draft_meta),
                        actual_b: b as i32,
                        run_b: b as i32,
                        draft_block_size: DSPARK_BLOCK_SIZE as i32,
                        max_draft_batch: DSPARK_MAX_DRAFT_BATCH as i32,
                        dummy_state_slot: rank_self.dummy_state_slot,
                        noise_token_id: DSPARK_NOISE_TOKEN_ID,
                    },
                    stream,
                )?;
                rank_self.run_dspark_ctx_commit_raw(sess, tp_comm, count as i32, stream)?;
                rank_self.run_dspark_draft_forward_raw(sess, tp_comm, b, DSPARK_BLOCK_SIZE, stream)
            };
            run_tail(self)?;
            ops_mem::stream_sync(stream)?;
            if let Some(bar) = tp_barrier {
                bar.wait();
            }
            let cap_res = (|| -> Result<()> {
                self.dspark_ref()?.draft_runner.begin_capture(stream)?;
                run_tail(self)?;
                self.dspark_ref()?
                    .draft_runner
                    .end_capture_bucket(tail_key, stream)?;
                Ok(())
            })();
            if let Some(bar) = tp_barrier {
                bar.wait();
            }
            if let Err(e) = cap_res {
                tracing::warn!(
                    rank = self.rank,
                    bucket = b,
                    verify_k = vk,
                    error = %e,
                    "DSpark5 Tree-8 fused greedy tail CUDA Graph capture failed; using split graphs"
                );
                break;
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tree8_match_branch_a_and_b() {
        let inp = [10, 20, 21, 22, 23, 24, 30, 31];
        let samp_a = [20, 21, 99, 0, 0, 0, 0, 0];
        let (cnt, node, toks) = tree8_match_path(&inp, &samp_a);
        assert_eq!((cnt, node), (3, 2));
        assert_eq!(&toks[..cnt], &[20, 21, 99]);
        assert_eq!(tree8_path_nodes(node), &[0, 1, 2]);

        let samp_afull = [20, 21, 22, 23, 24, 88, 0, 0];
        let (cnt, node, toks) = tree8_match_path(&inp, &samp_afull);
        assert_eq!((cnt, node), (6, 5));
        assert_eq!(&toks[..cnt], &[20, 21, 22, 23, 24, 88]);

        let samp_b1 = [30, 0, 0, 0, 0, 0, 77, 0];
        let (cnt, node, toks) = tree8_match_path(&inp, &samp_b1);
        assert_eq!((cnt, node), (2, 6));
        assert_eq!(&toks[..cnt], &[30, 77]);
        assert_eq!(tree8_path_nodes(node), &[0, 6]);

        let samp_b2 = [30, 0, 0, 0, 0, 0, 31, 66];
        let (cnt, node, toks) = tree8_match_path(&inp, &samp_b2);
        assert_eq!((cnt, node), (3, 7));
        assert_eq!(&toks[..cnt], &[30, 31, 66]);
        assert_eq!(tree8_path_nodes(node), &[0, 6, 7]);

        let samp_miss = [55, 0, 0, 0, 0, 0, 0, 0];
        let (cnt, node, toks) = tree8_match_path(&inp, &samp_miss);
        assert_eq!((cnt, node), (1, 0));
        assert_eq!(&toks[..cnt], &[55]);
    }
}
