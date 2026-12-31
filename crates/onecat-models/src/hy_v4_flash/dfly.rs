// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// 1CatRT — Hy4 / Hy4.1-Flash DFly2.1 Parallel-Block Speculative Drafter + Verify + Sync.
// Zero unsafe. Zero production `.unwrap()/.expect()`.

use std::ptr;

use anyhow::{Result, bail};
use onecat_ops::linear as ops_linear;
use onecat_ops::lm_head as ops_lm_head;
use onecat_ops::mem as ops_mem;
use onecat_ops::norm_hc as ops_norm;
use onecat_ops::tensor as ops_tensor;
use onecat_ops::{
    Comm, DeviceMutPtr, DevicePtr, GraphCache, OnecatChannelGateAddDesc, OnecatGemmFp16Desc,
    OnecatRmsNormDesc, OnecatStream, Session,
};

use crate::blocks::SpecRoundHelpers;
use crate::{MtpRoundInput, MtpSyncInput, StepInput};

use super::HyV4FlashRank;
use super::dfly_graph::{
    broadcast_dfly_step_topk, commit_dfly_seq_topk, dfly_reduce_argmax, draft_graph_key,
    run_or_capture_graph, upload_dfly_block_table, upload_dfly_query_block, verify_graph_key,
    verify_indexer_bucket,
};
use super::engram::stage_engram_verify_parallel;
use super::mlp_moe::gemm_fp16_simple;

impl HyV4FlashRank {
    /// Saves post-`model.norm` backbone hidden state into `dfly.d_seq_hidden[slot]`.
    pub(super) fn dfly_prefill_sync_impl(
        &mut self,
        input: &StepInput,
        stream: OnecatStream,
    ) -> Result<()> {
        let Some(ref mut dfly) = self.dfly else {
            return Ok(());
        };
        let num_seqs = input.num_seqs.max(0) as usize;
        let row_bytes = (self.hidden_size as usize) * 2;
        let idx_thresh =
            (self.hy4.compressed_indexer_group_topk * self.hy4.compressed_indexer_ratio) as i32;
        let captured_topk = input.max_kv_len > idx_thresh;
        let topk_bytes = dfly.target_index_topk * 4;
        for s in 0..num_seqs {
            if !input.mtp_produces_output.get(s).copied().unwrap_or(false) {
                continue;
            }
            let slot = input.mtp_seq_slots.get(s).copied().unwrap_or(-1);
            if slot < 0 || (slot as usize) >= dfly.max_batch {
                continue;
            }
            let Some(&src_tok) = input.logit_token_indices.get(s) else {
                continue;
            };
            if src_tok < 0 || src_tok >= input.num_tokens {
                continue;
            }
            let slot_u = slot as usize;
            ops_mem::memcpy_d2d_async(
                DeviceMutPtr::from_buf_offset(&dfly.d_seq_hidden, slot_u * row_bytes),
                DevicePtr::from_buf_offset(
                    &self.scratch.d_block_in,
                    (src_tok as usize) * row_bytes,
                ),
                row_bytes,
                stream,
            )?;
            if captured_topk {
                commit_dfly_seq_topk(&dfly.d_seq_topk, &dfly.d_cand_topk, slot_u, s, topk_bytes, stream)?;
                dfly.seq_topk_valid[slot_u] = true;
            } else {
                dfly.seq_topk_valid[slot_u] = false;
            }
        }
        Ok(())
    }

    /// Executes DFly2.1 parallel-block draft (`K <= 7` with low-rank logit correction)
    /// followed by backbone Target Verify (`B * (K + 1)` tokens with exact Engram lookback).
    pub(super) fn execute_dfly_round_impl(
        &mut self,
        sess: &Session,
        comm: Option<&Comm>,
        graph_cache: &GraphCache,
        round: &MtpRoundInput,
        _bucket_size: Option<usize>,
        stream: OnecatStream,
    ) -> Result<(Vec<i32>, Vec<i32>)> {
        let (max_k, max_b, p2p_primed) = match self.dfly.as_ref() {
            Some(d) => (d.steps, d.max_batch, d.p2p_primed),
            None => bail!("Hy4 DFly2.1 drafter not active"),
        };
        let actual_b = round.num_seqs as usize;
        let k = round.mtp_steps as usize;
        let k1 = k + 1;
        if actual_b == 0 || actual_b > max_b || k == 0 || k > max_k {
            bail!(
                "invalid Hy4 DFly round: num_seqs={actual_b}, k={k} (max_b={max_b}, max_k={max_k})"
            );
        }

        // Prime 1-hop P2P-LL top1x handle once before any CUDA Graph capture.
        if !p2p_primed {
            let _ = self.lm_head.ensure_p2p_ll_ready(comm, false)?;
            if let Some(ref mut d) = self.dfly {
                d.p2p_primed = true;
            }
        }
        let can_graph = self.enable_cudagraph && comm.is_none_or(|c| c.is_local_p2p());
        let bt_stride = round.max_blocks_per_seq as usize;
        let dfly_bt_stride = if can_graph {
            self.step_io.max_blocks_per_seq_cap
        } else {
            bt_stride.max(1)
        };

        // 1. Upload shared block_table for DFly attention reading backbone KV caches.
        upload_dfly_block_table(
            &self.step_io.d_block_table,
            &round.block_table,
            actual_b,
            bt_stride,
            dfly_bt_stride,
            stream,
        )?;

        // 2. Run DFly2.1 parallel-block proposal (`B * k` tokens -> `drafts [B * k]`).
        let drafts = self.run_dfly_proposal(
            sess,
            comm,
            graph_cache,
            round,
            actual_b,
            k,
            dfly_bt_stride,
            can_graph,
            stream,
        )?;

        // 3. Snapshot Engram lookback tails before Target Verify, then stage Verify N-grams in parallel.
        let verify_total = actual_b * k1;
        let mut verify_seq_toks = Vec::with_capacity(actual_b);
        let mut verify_slots = Vec::with_capacity(actual_b);
        for b in 0..actual_b {
            let mut seq_v = Vec::with_capacity(k1);
            seq_v.push(round.last_accepted_tokens[b]);
            seq_v.extend_from_slice(&drafts[b * k..(b + 1) * k]);
            verify_seq_toks.push(seq_v);
            let slot = round
                .state_slots
                .get(b)
                .copied()
                .filter(|&s| s >= 0)
                .or_else(|| round.mtp_seq_slots.get(b).copied().filter(|&s| s >= 0))
                .unwrap_or(b as i32) as usize;
            verify_slots.push(slot);
        }
        let engram_snap = stage_engram_verify_parallel(
            &mut self.engram_channels,
            &verify_slots,
            &verify_seq_toks,
            &self.engram_d_raw,
            &self.engram_d_scales,
            &self.engram_d_owned,
            &self.engram_d_valid,
            stream,
        )?;
        if let Some(ref mut dfly) = self.dfly {
            dfly.engram_snap = engram_snap;
            dfly.verify_tokens_snap = verify_seq_toks;
        }

        // 4. Stage Verify metadata + SWA ring, then run 42-Layer Verify + LM Head (CUDA Graph).
        let (dst_stride, _) = self.step_io.upload_mtp_verify_round(
            round,
            &drafts,
            actual_b,
            can_graph,
            self.active_dummy_kv_block(),
            self.block_size,
            self.dummy_state_slot,
            self.graph_max_kv_len,
            stream,
        )?;
        if let Some(ref mut swa) = self.swa_ring {
            swa.stage_mtp_verify_k1(round, actual_b, k1, dst_stride, stream)?;
        }
        if let Some(ref mut tkv) = self.tiered_kv {
            tkv.stage_dfly_verify(actual_b, k1, &round.base_kv_lens);
        }

        let idx_thresh =
            (self.hy4.compressed_indexer_group_topk * self.hy4.compressed_indexer_ratio) as i32;
        let (idx_bucket, graph_kv_len) = if can_graph {
            verify_indexer_bucket(round.max_kv_len, idx_thresh, self.graph_max_kv_len)
        } else {
            (0, round.max_kv_len)
        };
        let tiered_overflow = self.tiered_kv.as_ref().is_some_and(|t| t.is_overflow_active());
        if let Some(ref mut d) = self.dfly {
            d.last_verify_captured_topk = graph_kv_len > idx_thresh;
        }
        let v_key = verify_graph_key(
            actual_b,
            k,
            idx_bucket,
            round.materialize_logits,
            self.step_io.has_active_mrope,
            tiered_overflow,
        );
        let (v_seen, v_failed) = match self.dfly.as_ref() {
            Some(d) => (
                d.graph_seen.contains(&v_key),
                d.graph_failed.contains(&v_key),
            ),
            None => (false, true),
        };
        let (new_seen, new_failed) = run_or_capture_graph(
            graph_cache,
            v_key,
            can_graph,
            v_seen,
            v_failed,
            self.rank,
            "verify",
            stream,
            || {
                self.forward_backbone_to_hidden(
                    sess,
                    comm,
                    actual_b as i32,
                    verify_total as i32,
                    graph_kv_len,
                    dst_stride as i32,
                    false,
                    None,
                    stream,
                )?;
                let ws_ptr = DeviceMutPtr::from_buf(&self.scratch.d_workspace);
                let ws_bytes = self.scratch.d_workspace.len();
                if round.materialize_logits {
                    self.lm_head.project_logits_only(
                        sess,
                        DevicePtr::from_buf(&self.scratch.d_block_in),
                        verify_total as i32,
                        ws_ptr,
                        ws_bytes,
                        0,
                        0,
                        stream,
                    )
                } else {
                    self.lm_head.run_qpn8_certify_argmax(
                        sess,
                        comm,
                        DevicePtr::from_buf(&self.scratch.d_block_in),
                        verify_total as i32,
                        DeviceMutPtr::from_buf(&self.lm_head.d_verify_tokens),
                        false,
                        ws_ptr,
                        ws_bytes,
                        stream,
                    )
                }
            },
        )?;
        if let Some(ref mut d) = self.dfly {
            if new_seen {
                d.graph_seen.insert(v_key);
            }
            if new_failed {
                d.graph_failed.insert(v_key);
            }
        }

        if round.materialize_logits {
            return Ok((drafts, vec![0i32; verify_total]));
        }
        let mut verify_tokens = vec![0i32; verify_total];
        self.lm_head
            .d_verify_tokens
            .copy_to_host_slice(&mut verify_tokens, stream)?;
        ops_mem::stream_sync(stream)?;
        Ok((drafts, verify_tokens))
    }

    /// Commits accepted backbone hidden state into `dfly.d_seq_hidden` and rolls back
    /// Engram lookback tails to include ONLY the accepted verify tokens.
    pub(super) fn execute_dfly_sync_impl(
        &mut self,
        sync: &MtpSyncInput,
        stream: OnecatStream,
    ) -> Result<()> {
        if let Some(ref mut swa) = self.swa_ring {
            swa.commit_mtp_sync(&sync.accept_indices);
        }
        let Some(ref mut dfly) = self.dfly else {
            return Ok(());
        };
        let num_seqs = sync.num_seqs.max(0) as usize;
        let k = sync.mtp_steps.max(0) as usize;
        let k1 = k + 1;
        let row_bytes = (self.hidden_size as usize) * 2;
        let topk_bytes = dfly.target_index_topk * 4;
        for s in 0..num_seqs {
            let slot = sync.mtp_seq_slots.get(s).copied().unwrap_or(-1);
            let acc_idx = SpecRoundHelpers::clamped_accept_index(&sync.accept_indices, s, k);
            if slot >= 0 && (slot as usize) < dfly.max_batch {
                let slot_u = slot as usize;
                let src_row = s * k1 + acc_idx;
                ops_mem::memcpy_d2d_async(
                    DeviceMutPtr::from_buf_offset(&dfly.d_seq_hidden, slot_u * row_bytes),
                    DevicePtr::from_buf_offset(&self.scratch.d_block_in, src_row * row_bytes),
                    row_bytes,
                    stream,
                )?;
                if dfly.last_verify_captured_topk {
                    commit_dfly_seq_topk(&dfly.d_seq_topk, &dfly.d_cand_topk, slot_u, src_row, topk_bytes, stream)?;
                    dfly.seq_topk_valid[slot_u] = true;
                } else {
                    dfly.seq_topk_valid[slot_u] = false;
                }
            }
            // Restore pre-verify Engram tail and advance strictly by accepted tokens `[0..=acc_idx]`.
            if let Some(v_toks) = dfly.verify_tokens_snap.get(s) {
                let keep = (acc_idx + 1).min(v_toks.len());
                for (c_idx, ch) in self.engram_channels.iter_mut().enumerate() {
                    if let Some(&(eng_slot, old_hist)) =
                        dfly.engram_snap.get(c_idx).and_then(|v| v.get(s))
                    {
                        ch.restore_and_advance_slot(eng_slot, old_hist, &v_toks[..keep]);
                    }
                }
            }
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn run_dfly_proposal(
        &mut self,
        sess: &Session,
        comm: Option<&Comm>,
        graph_cache: &GraphCache,
        round: &MtpRoundInput,
        b: usize,
        w: usize,
        bt_stride: usize,
        can_graph: bool,
        stream: OnecatStream,
    ) -> Result<Vec<i32>> {
        let dfly = self
            .dfly
            .as_ref()
            .ok_or_else(|| anyhow::anyhow!("Hy4 DFly2.1 drafter missing"))?;
        let h = self.hidden_size;
        let h_u = h as usize;
        let bw = b * w;
        let row_bytes = h_u * 2;

        // Build and upload query block `[B, W]`: `[anchor, mask_id, ..., mask_id]` at `base_kv_len + 0..W`
        upload_dfly_query_block(dfly, round, b, w, stream)?;

        let max_base_kv = round.base_kv_lens.iter().take(b).copied().max().unwrap_or(0);
        let use_sparse_dfly = max_base_kv > (dfly.target_index_topk as i32)
            && round.mtp_seq_slots.iter().take(b).all(|&slot| {
                slot >= 0 && dfly.seq_topk_valid.get(slot as usize).copied().unwrap_or(false)
            });
        if use_sparse_dfly {
            broadcast_dfly_step_topk(
                &dfly.d_step_topk,
                &dfly.d_seq_topk,
                &round.mtp_seq_slots,
                b,
                w,
                dfly.target_index_topk * 4,
                stream,
            )?;
        }

        // Gather committed target hidden `[B, H]` into `d_target_h`.
        for (seq, &slot) in round.mtp_seq_slots.iter().enumerate().take(b) {
            if slot < 0 || (slot as usize) >= dfly.max_batch {
                bail!("Hy4 DFly mtp_seq_slot {slot} out of bounds");
            }
            ops_mem::memcpy_d2d_async(
                DeviceMutPtr::from_buf_offset(&dfly.d_target_h, seq * row_bytes),
                DevicePtr::from_buf_offset(&dfly.d_seq_hidden, (slot as usize) * row_bytes),
                row_bytes,
                stream,
            )?;
        }

        // Stage initial prev_toks BEFORE graph capture/launch so step 0 reads live anchors.
        dfly.d_prev_toks
            .copy_from_host_slice(&round.last_accepted_tokens[..b], stream)?;

        let tiered_overflow = self.tiered_kv.as_ref().is_some_and(|t| t.is_overflow_active());
        let d_key = draft_graph_key(b, w, use_sparse_dfly, tiered_overflow);
        let d_seen = dfly.graph_seen.contains(&d_key);
        let d_failed = dfly.graph_failed.contains(&d_key);
        let (new_seen, new_failed) = run_or_capture_graph(
            graph_cache,
            d_key,
            can_graph,
            d_seen,
            d_failed,
            self.rank,
            "draft",
            stream,
            || self.run_dfly_proposal_gpu(sess, comm, b, w, bt_stride, use_sparse_dfly, stream),
        )?;
        if let Some(ref mut d) = self.dfly {
            if new_seen {
                d.graph_seen.insert(d_key);
            }
            if new_failed {
                d.graph_failed.insert(d_key);
            }
        }

        // Single D2H readback of all `W * B` draft tokens, transposed to `[B, W]`
        let dfly = self
            .dfly
            .as_ref()
            .ok_or_else(|| anyhow::anyhow!("Hy4 DFly2.1 drafter missing"))?;
        let mut sm = vec![0i32; bw];
        dfly.d_drafts_sm.copy_to_host_slice(&mut sm, stream)?;
        ops_mem::stream_sync(stream)?;
        let mut drafts = vec![0i32; bw];
        for seq in 0..b {
            for step in 0..w {
                drafts[seq * w + step] = sm[step * b + seq];
            }
        }
        Ok(drafts)
    }

    #[allow(clippy::too_many_arguments)]
    fn run_dfly_proposal_gpu(
        &self,
        sess: &Session,
        comm: Option<&Comm>,
        b: usize,
        w: usize,
        bt_stride: usize,
        use_sparse_dfly: bool,
        stream: OnecatStream,
    ) -> Result<()> {
        let dfly = self
            .dfly
            .as_ref()
            .ok_or_else(|| anyhow::anyhow!("Hy4 DFly2.1 drafter missing"))?;
        let h = self.hidden_size;
        let h_u = h as usize;
        let bw = b * w;
        let row_bytes = h_u * 2;

        // Embed `[B * W]` tokens -> `d_blocks [B * W, H]`.
        ops_tensor::embedding_lookup_fp16(
            DevicePtr::from_buf(&dfly.d_tokens),
            self.embed_tokens,
            DeviceMutPtr::from_buf(&dfly.d_blocks),
            bw as i32,
            h,
            self.vocab_size,
            stream,
        )?;

        // Extract anchor embeddings `blocks[:, 0]` -> `d_anchor_h [B, H]`.
        for seq in 0..b {
            ops_mem::memcpy_d2d_async(
                DeviceMutPtr::from_buf_offset(&dfly.d_anchor_h, seq * row_bytes),
                DevicePtr::from_buf_offset(&dfly.d_blocks, (seq * w) * row_bytes),
                row_bytes,
                stream,
            )?;
        }

        // DFlyFusion (`fuse012`): `fused = eh_proj(cat(enorm(anchor), hnorm(target_hidden)))`
        ops_norm::rms_norm_fp16(
            &OnecatRmsNormDesc {
                input: dfly.d_anchor_h.as_ptr(),
                weight: dfly.fusion.enorm.as_ptr(),
                output: dfly.d_norm_a.as_mut_ptr(),
                num_tokens: b as i32,
                hidden_size: h,
                eps: self.rms_eps,
                gemma_style: false,
                ..Default::default()
            },
            stream,
        )?;
        ops_norm::rms_norm_fp16(
            &OnecatRmsNormDesc {
                input: dfly.d_target_h.as_ptr(),
                weight: dfly.fusion.hnorm.as_ptr(),
                output: dfly.d_norm_b.as_mut_ptr(),
                num_tokens: b as i32,
                hidden_size: h,
                eps: self.rms_eps,
                gemma_style: false,
                ..Default::default()
            },
            stream,
        )?;
        ops_tensor::concat_2way_fp16(
            DevicePtr::from_buf(&dfly.d_norm_a),
            DevicePtr::from_buf(&dfly.d_norm_b),
            DeviceMutPtr::from_buf(&dfly.d_concat),
            b as i32,
            h,
            h,
            stream,
        )?;
        gemm_fp16_simple(
            sess,
            dfly.d_concat.as_ptr(),
            dfly.fusion.eh_proj.as_ptr(),
            dfly.d_fused.as_mut_ptr(),
            b as i32,
            h,
            2 * h,
            0.0,
            stream,
        )?;
        ops_norm::channel_gate_add_fp16(
            &OnecatChannelGateAddDesc {
                dst_inout_fp16: dfly.d_blocks.as_mut_ptr(),
                src_fp16: dfly.d_fused.as_ptr(),
                gate0_fp32: dfly.fusion.gate.as_typed_ptr::<f32>(),
                gate1_fp32: dfly
                    .fusion
                    .gate1
                    .map_or(ptr::null(), |p| p.as_typed_ptr::<f32>()),
                gate2_fp32: dfly
                    .fusion
                    .gate2
                    .map_or(ptr::null(), |p| p.as_typed_ptr::<f32>()),
                batch_size: b as i32,
                block_width: w as i32,
                hidden_size: h,
            },
            stream,
        )?;

        // 5 DFly Transformer Layers (each reads backbone KV of `target_kv_layers[d]` + own `d_extra_kv`)
        let bw_i = bw as i32;
        for d in 0..dfly.layers.len() {
            self.run_dfly_layer(
                sess,
                comm,
                d,
                b as i32,
                bw_i,
                w as i32,
                bt_stride as i32,
                self.graph_max_kv_len,
                use_sparse_dfly,
                stream,
            )?;
        }

        // Final norm -> `d_norm [B * W, H]`
        ops_norm::rms_norm_fp16(
            &OnecatRmsNormDesc {
                input: dfly.d_blocks.as_ptr(),
                weight: dfly.final_norm.as_ptr(),
                output: dfly.d_norm.as_mut_ptr(),
                num_tokens: bw_i,
                hidden_size: h,
                eps: self.rms_eps,
                gemma_style: false,
                ..Default::default()
            },
            stream,
        )?;

        // Gather slot-major `[W, B, H]` -> `d_slot_h` (`dst[i] = d_norm[d_perm_idx[i]]`)
        ops_tensor::embedding_lookup_fp16(
            DevicePtr::from_buf(&dfly.d_perm_idx),
            DevicePtr::from_buf(&dfly.d_norm),
            DeviceMutPtr::from_buf(&dfly.d_slot_h),
            bw_i,
            h,
            bw_i,
            stream,
        )?;

        // Compute base local logits `[W * B, V_loc]` in ONE GEMM using target FP16 LM head
        let lm_w = self
            .lm_head
            .weight
            .as_fp16_ptr()
            .ok_or_else(|| anyhow::anyhow!("Hy4 DFly requires FP16 target LM head weight"))?;
        let v_loc = self.lm_head.vocab_local;
        gemm_fp16_simple(
            sess,
            dfly.d_slot_h.as_ptr(),
            lm_w.as_ptr(),
            dfly.d_base_logits.as_mut_ptr(),
            bw_i,
            v_loc,
            h,
            0.0,
            stream,
        )?;

        // Autoregressive low-rank logit correction loop (`step = 0..w`; `d_prev_toks` pre-staged)
        let lc = &dfly.logit_correction;
        let b_i = b as i32;
        let lc_inter = lc.inter_size;
        let lc_rank = lc.rank;
        let step_h_bytes = b * h_u * 2;
        let step_logits_bytes = b * (v_loc as usize) * 2;

        for step in 0..w {
            let slot_h_ptr = DevicePtr::from_buf_offset(&dfly.d_slot_h, step * step_h_bytes);
            ops_tensor::embedding_lookup_fp16(
                DevicePtr::from_buf(&dfly.d_prev_toks),
                self.embed_tokens,
                DeviceMutPtr::from_buf(&dfly.d_prev_emb),
                b_i,
                h,
                self.vocab_size,
                stream,
            )?;
            ops_norm::rms_norm_fp16(
                &OnecatRmsNormDesc {
                    input: slot_h_ptr.as_ptr(),
                    weight: lc.hidden_norm.as_ptr(),
                    output: dfly.d_norm_a.as_mut_ptr(),
                    num_tokens: b_i,
                    hidden_size: h,
                    eps: self.rms_eps,
                    gemma_style: false,
                    ..Default::default()
                },
                stream,
            )?;
            ops_norm::rms_norm_fp16(
                &OnecatRmsNormDesc {
                    input: dfly.d_prev_emb.as_ptr(),
                    weight: lc.embed_norm.as_ptr(),
                    output: dfly.d_norm_b.as_mut_ptr(),
                    num_tokens: b_i,
                    hidden_size: h,
                    eps: self.rms_eps,
                    gemma_style: false,
                    ..Default::default()
                },
                stream,
            )?;
            ops_tensor::concat_2way_fp16(
                DevicePtr::from_buf(&dfly.d_norm_a),
                DevicePtr::from_buf(&dfly.d_norm_b),
                DeviceMutPtr::from_buf(&dfly.d_concat),
                b_i,
                h,
                h,
                stream,
            )?;
            gemm_fp16_simple(
                sess,
                dfly.d_concat.as_ptr(),
                lc.gate_proj.as_ptr(),
                dfly.d_lc_gate.as_mut_ptr(),
                b_i,
                lc_inter,
                2 * h,
                0.0,
                stream,
            )?;
            gemm_fp16_simple(
                sess,
                dfly.d_concat.as_ptr(),
                lc.up_proj.as_ptr(),
                dfly.d_lc_up.as_mut_ptr(),
                b_i,
                lc_inter,
                2 * h,
                0.0,
                stream,
            )?;
            ops_tensor::concat_2way_fp16(
                DevicePtr::from_buf(&dfly.d_lc_gate),
                DevicePtr::from_buf(&dfly.d_lc_up),
                DeviceMutPtr::from_buf(&dfly.d_lc_gu),
                b_i,
                lc_inter,
                lc_inter,
                stream,
            )?;
            ops_norm::silu_and_mul_fp16(
                DevicePtr::from_buf(&dfly.d_lc_gu),
                DeviceMutPtr::from_buf(&dfly.d_lc_act),
                b_i,
                lc_inter,
                0.0,
                stream,
            )?;
            gemm_fp16_simple(
                sess,
                dfly.d_lc_act.as_ptr(),
                lc.down_proj.as_ptr(),
                dfly.d_lc_low.as_mut_ptr(),
                b_i,
                lc_rank,
                lc_inter,
                0.0,
                stream,
            )?;

            // Accumulate `slot_scale[step] * (low @ out_proj_local^T)` directly into `base_logits[step]`
            let scale = lc.slot_scales.get(step).copied().unwrap_or(1.0);
            let step_logits_mut =
                DeviceMutPtr::from_buf_offset(&dfly.d_base_logits, step * step_logits_bytes);
            ops_linear::gemm_fp16(
                sess,
                &OnecatGemmFp16Desc {
                    a: dfly.d_lc_low.as_ptr(),
                    b: lc.out_proj_local.as_ptr(),
                    bias: ptr::null(),
                    c: step_logits_mut.as_mut_ptr(),
                    m: b_i,
                    n: v_loc,
                    k: lc_rank,
                    alpha: scale,
                    beta: 1.0,
                    out_fp32: false,
                    accumulate_fp32: true,
                },
                stream,
            )?;

            // Vocab-parallel greedy argmax over corrected local logits
            let step_logits_ro =
                DevicePtr::from_buf_offset(&dfly.d_base_logits, step * step_logits_bytes);
            if self.tp_size == 1 {
                ops_lm_head::argmax_fp16(
                    step_logits_ro,
                    DeviceMutPtr::from_buf(&dfly.d_prev_toks),
                    b_i,
                    v_loc,
                    false,
                    stream,
                )?;
            } else {
                ops_lm_head::local_argmax_fp16(
                    step_logits_ro,
                    DeviceMutPtr::from_buf(&dfly.d_local_v),
                    DeviceMutPtr::from_buf(&dfly.d_local_id),
                    b_i,
                    v_loc,
                    self.lm_head.vocab_offset,
                    stream,
                )?;
                dfly_reduce_argmax(
                    &self.lm_head,
                    comm,
                    self.tp_size,
                    &dfly.d_local_v,
                    &dfly.d_local_id,
                    &dfly.d_gath_v,
                    &dfly.d_gath_id,
                    &dfly.d_prev_toks,
                    b_i,
                    stream,
                )?;
            }
            ops_mem::memcpy_d2d_async(
                DeviceMutPtr::from_buf_offset(&dfly.d_drafts_sm, step * b * 4),
                DevicePtr::from_buf(&dfly.d_prev_toks),
                b * 4,
                stream,
            )?;
        }

        Ok(())
    }
}
