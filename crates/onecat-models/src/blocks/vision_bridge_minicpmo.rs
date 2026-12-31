// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// 1CatRT V2 — MiniCPM-o 5.5 ViT-27L + vit_merger + resampler VisionBridge state & scatter helper (0 unsafe).
//
// Supports arbitrary combinations of raw RGB images/video frames (encoded via SM70 `MiniCpmOVisionTower`)
// AND `precomputed_embeds_fp16` (e.g., streaming APM audio embeddings) in the same prefill step.

use anyhow::{Result, bail};
use onecat_ops::mem as ops_mem;
use onecat_ops::vision as ops_vision;
use onecat_ops::{DeviceBuffer, DeviceMutPtr, DevicePtr, OnecatStream, Session};
use onecat_vision::{MiniCpmOVisionTower, RgbImage};
use onecat_weights::WeightArena;

use crate::VisionStepInput;

pub(super) struct MiniCpmOBridgeState {
    tower: MiniCpmOVisionTower,
    d_embeds: Option<DeviceBuffer>,
    d_positions: Option<DeviceBuffer>,
}

impl MiniCpmOBridgeState {
    pub(super) fn try_from_arena(arena: &WeightArena) -> Result<Option<Self>> {
        Ok(MiniCpmOVisionTower::from_arena(arena)?.map(|tower| Self {
            tower,
            d_embeds: None,
            d_positions: None,
        }))
    }

    pub(super) fn prepare_prefill(
        &mut self,
        sess: &Session,
        vision_inputs: &[VisionStepInput],
        expected_text_hidden: i32,
        stream: OnecatStream,
    ) -> Result<i32> {
        if self.tower.text_hidden_size as i32 != expected_text_hidden {
            bail!(
                "MiniCpmOVisionTower text_hidden_size ({}) != model hidden_size ({expected_text_hidden})",
                self.tower.text_hidden_size
            );
        }
        let h = expected_text_hidden as usize;
        let mut img_positions: Vec<i32> = Vec::new();
        let mut img_refs: Vec<&RgbImage> = Vec::new();
        let mut pre_positions: Vec<i32> = Vec::new();
        let mut pre_embeds: Vec<u16> = Vec::new();

        for vi in vision_inputs {
            if let Some(pre) = vi.precomputed_embeds_fp16.as_deref() {
                let n_tok = vi.step_token_positions.len();
                if pre.len() != n_tok.saturating_mul(h) {
                    bail!(
                        "MiniCpmOBridgeState precomputed_embeds_fp16 len {} != {} * {h}",
                        pre.len(),
                        n_tok
                    );
                }
                pre_positions.extend_from_slice(&vi.step_token_positions);
                pre_embeds.extend_from_slice(pre);
            } else {
                img_positions.extend_from_slice(&vi.step_token_positions);
                if !vi.video_frames.is_empty() {
                    for f in &vi.video_frames {
                        img_refs.push(f.as_ref());
                    }
                } else {
                    img_refs.push(&vi.image);
                }
            }
        }

        let total_tokens = img_positions.len() + pre_positions.len();
        if total_tokens == 0 {
            return Ok(0);
        }

        let img = if img_positions.is_empty() {
            None
        } else {
            let (embeds, tokens) = self.tower.encode_images(sess, &img_refs, stream)?;
            if tokens != img_positions.len() {
                bail!(
                    "MiniCPM-o produced {tokens} image tokens for {} positions",
                    img_positions.len()
                );
            }
            Some(embeds)
        };
        // Keep the tower buffer directly for image-only prompts. Mixed prompts need
        // one contiguous scatter source with image positions followed by audio positions.
        let embeds = if pre_positions.is_empty() {
            img.ok_or_else(|| anyhow::anyhow!("missing image embeddings"))?
        } else {
            let img_bytes = img_positions.len() * h * 2;
            let combined = sess.alloc_buffer(img_bytes + pre_embeds.len() * 2)?;
            if let Some(img) = &img {
                ops_mem::memcpy_d2d_async(
                    DeviceMutPtr::from_buf(&combined),
                    DevicePtr::from_buf(img),
                    img_bytes,
                    stream,
                )?;
            }
            ops_mem::memcpy_h2d_slice_async(
                DeviceMutPtr::from_buf_offset(&combined, img_bytes),
                &pre_embeds,
                stream,
            )?;
            combined
        };
        img_positions.extend(pre_positions);
        let positions = sess.alloc_buffer(std::mem::size_of_val(img_positions.as_slice()))?;
        positions.copy_from_host_slice(&img_positions, stream)?;
        self.d_embeds = Some(embeds);
        self.d_positions = Some(positions);
        Ok(total_tokens as i32)
    }

    pub(super) fn scatter(
        &self,
        pending_tokens: i32,
        text_embeds_inout: DeviceMutPtr,
        num_text_tokens: i32,
        expected_text_hidden: i32,
        stream: OnecatStream,
    ) -> Result<()> {
        if pending_tokens > 0
            && let (Some(emb), Some(pos)) = (&self.d_embeds, &self.d_positions)
        {
            ops_vision::scatter_embed_fp16(
                DevicePtr::from_buf(emb),
                DevicePtr::from_buf(pos),
                text_embeds_inout,
                pending_tokens,
                num_text_tokens,
                expected_text_hidden,
                stream,
            )?;
        }
        Ok(())
    }
}
