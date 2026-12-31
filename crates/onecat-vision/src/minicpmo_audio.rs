// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// 1CatRT V2 — Pure-SM70 MiniCPM-o 5.5 Streaming Audio Encoder (`apm` 24L Whisper-medium +
// `audio_projection_layer` + `AvgPool1d(5)` + 30s streaming KV cache).

use std::path::Path;
use std::time::Instant;

use anyhow::{Result, bail};
use onecat_ops::attention::paged_attention;
use onecat_ops::mem as ops_mem;
use onecat_ops::norm_hc as ops_hc;
use onecat_ops::vision as ops_vision;
use onecat_ops::{
    DeviceBuffer, DeviceMutPtr, DevicePtr, OnecatKvCodec, OnecatPagedAttnDesc,
    OnecatVisionSdpaDesc, Session,
};
use onecat_weights::{RawSafetensorsStore, f16_to_f32, f32_to_f16};
use tracing::info;

use crate::audio_tower::{gemm_fp16_bias, run_layernorm};
use crate::audio_tower_load::{WhisperLayerWeights, transpose_conv1d_weight_for_gemm, upload_fp16};
pub use crate::minicpmo_audio_mel::MiniCpmOStreamingMel;
use crate::minicpmo_audio_mel::{build_conv1_im2col_zero, read_st_fp16, upload_st_fp16};

pub const MINICPMO_AUDIO_MELS: usize = 80;
pub const MINICPMO_AUDIO_D_MODEL: usize = 1024;
pub const MINICPMO_AUDIO_LAYERS: usize = 24;
pub const MINICPMO_AUDIO_HEADS: usize = 16;
pub const MINICPMO_AUDIO_HEAD_DIM: usize = 64;
pub const MINICPMO_AUDIO_FFN_DIM: usize = 4096;
pub const MINICPMO_AUDIO_MAX_POS: usize = 1500;
const MINICPMO_AUDIO_KV_CAP: usize = 1504; // 94 * 16 aligned for paged_attention
const MINICPMO_AUDIO_PAGE_BLOCK: usize = 16;
const MINICPMO_AUDIO_MAX_BLOCKS: usize = MINICPMO_AUDIO_KV_CAP / MINICPMO_AUDIO_PAGE_BLOCK;
pub const MINICPMO_AUDIO_POOL_STEP: usize = 5;
pub const MINICPMO_AUDIO_TEXT_HIDDEN: usize = 2048;

struct MiniCpmOAudioWeights {
    conv1_w: DeviceBuffer,
    conv1_b: DeviceBuffer,
    conv2_w: DeviceBuffer,
    conv2_b: DeviceBuffer,
    embed_pos: DeviceBuffer,
    layers: Vec<WhisperLayerWeights>,
    final_ln_w: DeviceBuffer,
    final_ln_b: DeviceBuffer,
    proj1_w: DeviceBuffer,
    proj1_b: DeviceBuffer,
    proj2_w: DeviceBuffer,
    proj2_b: DeviceBuffer,
    text_hidden: usize,
}

struct MiniCpmOAudioWorkspace {
    d_im2col1: DeviceBuffer,
    d_h1: DeviceBuffer,
    d_im2col2: DeviceBuffer,
    d_cnn_out: DeviceBuffer,
    d_hidden: DeviceBuffer,
    d_norm: DeviceBuffer,
    d_q: DeviceBuffer,
    d_k: DeviceBuffer,
    d_v: DeviceBuffer,
    d_attn_out: DeviceBuffer,
    d_ffn: DeviceBuffer,
    d_cu_seqlens: DeviceBuffer,
    d_block_table: DeviceBuffer,
    d_seq_lens: DeviceBuffer,
    d_attn_ws: DeviceBuffer,
    d_proj_mid: DeviceBuffer,
    d_proj_out: DeviceBuffer,
    d_k_cache: Vec<DeviceBuffer>,
    d_v_cache: Vec<DeviceBuffer>,
}

impl MiniCpmOAudioWorkspace {
    fn alloc(sess: &Session, text_hidden: usize) -> Result<Self> {
        let max_t_mel = MINICPMO_AUDIO_MAX_POS * 2;
        let max_t_enc = MINICPMO_AUDIO_KV_CAP;
        let d = MINICPMO_AUDIO_D_MODEL;
        let mut d_k_cache = Vec::with_capacity(MINICPMO_AUDIO_LAYERS);
        let mut d_v_cache = Vec::with_capacity(MINICPMO_AUDIO_LAYERS);
        for _ in 0..MINICPMO_AUDIO_LAYERS {
            d_k_cache.push(sess.alloc_buffer(max_t_enc * d * 2)?);
            d_v_cache.push(sess.alloc_buffer(max_t_enc * d * 2)?);
        }
        let bt: Vec<i32> = (0..MINICPMO_AUDIO_MAX_BLOCKS as i32).collect();
        let d_block_table = sess.alloc_buffer(bt.len() * 4)?;
        d_block_table.copy_from_host_slice(&bt, sess.compute_stream())?;
        Ok(Self {
            d_im2col1: sess.alloc_buffer(max_t_mel * MINICPMO_AUDIO_MELS * 3 * 2)?,
            d_h1: sess.alloc_buffer(max_t_mel * d * 2)?,
            d_im2col2: sess.alloc_buffer(max_t_enc * d * 3 * 2)?,
            d_cnn_out: sess.alloc_buffer(max_t_enc * d * 2)?,
            d_hidden: sess.alloc_buffer(max_t_enc * d * 2)?,
            d_norm: sess.alloc_buffer(max_t_enc * d * 2)?,
            d_q: sess.alloc_buffer(max_t_enc * d * 2)?,
            d_k: sess.alloc_buffer(max_t_enc * d * 2)?,
            d_v: sess.alloc_buffer(max_t_enc * d * 2)?,
            d_attn_out: sess.alloc_buffer(max_t_enc * d * 2)?,
            d_ffn: sess.alloc_buffer(max_t_enc * MINICPMO_AUDIO_FFN_DIM * 2)?,
            d_cu_seqlens: sess.alloc_buffer(2 * 4)?,
            d_block_table,
            d_seq_lens: sess.alloc_buffer(4)?,
            d_attn_ws: sess.alloc_buffer(256 * 1024)?,
            d_proj_mid: sess.alloc_buffer(max_t_enc * text_hidden * 2)?,
            d_proj_out: sess.alloc_buffer(max_t_enc * text_hidden * 2)?,
            d_k_cache,
            d_v_cache,
        })
    }
}

/// Pure-SM70 GPU streaming Audio Tower for MiniCPM-o 5.5 (`apm.*` + `audio_projection_layer.*`).
pub struct MiniCpmOAudioTower {
    sess: Session,
    weights: MiniCpmOAudioWeights,
    ws: MiniCpmOAudioWorkspace,
    kv_len: usize,
}

impl MiniCpmOAudioTower {
    /// Loads `apm.*` and `audio_projection_layer.*` from a MiniCPM-o 5.5 HF checkpoint directory
    /// onto `device_id` (e.g. GPU 0 in TP2+TP2).
    pub fn load(device_id: i32, model_dir: &Path) -> Result<Self> {
        let t0 = Instant::now();
        let sess = Session::new(device_id)?;
        let stream = sess.compute_stream();
        let store = RawSafetensorsStore::open(model_dir)?;

        let d = MINICPMO_AUDIO_D_MODEL;
        let f = MINICPMO_AUDIO_FFN_DIM;
        let text_hidden = MINICPMO_AUDIO_TEXT_HIDDEN;
        let load = |key: &str, shape: &[usize]| upload_st_fp16(&sess, &store, key, shape, stream);
        let conv = |key: &str, channels: usize| -> Result<DeviceBuffer> {
            let raw = read_st_fp16(&store, key, &[d, channels, 3])?;
            let transposed = transpose_conv1d_weight_for_gemm(&raw, d, channels, 3)?;
            upload_fp16(&sess, &transposed, stream)
        };
        let mut layers = Vec::with_capacity(MINICPMO_AUDIO_LAYERS);
        for i in 0..MINICPMO_AUDIO_LAYERS {
            let layer =
                |suffix: &str, shape: &[usize]| load(&format!("apm.layers.{i}.{suffix}"), shape);
            layers.push(WhisperLayerWeights {
                self_attn_ln_w: layer("self_attn_layer_norm.weight", &[d])?,
                self_attn_ln_b: layer("self_attn_layer_norm.bias", &[d])?,
                q_w: layer("self_attn.q_proj.weight", &[d, d])?,
                q_b: layer("self_attn.q_proj.bias", &[d])?,
                k_w: layer("self_attn.k_proj.weight", &[d, d])?,
                v_w: layer("self_attn.v_proj.weight", &[d, d])?,
                v_b: layer("self_attn.v_proj.bias", &[d])?,
                out_w: layer("self_attn.out_proj.weight", &[d, d])?,
                out_b: layer("self_attn.out_proj.bias", &[d])?,
                final_ln_w: layer("final_layer_norm.weight", &[d])?,
                final_ln_b: layer("final_layer_norm.bias", &[d])?,
                fc1_w: layer("fc1.weight", &[f, d])?,
                fc1_b: layer("fc1.bias", &[f])?,
                fc2_w: layer("fc2.weight", &[d, f])?,
                fc2_b: layer("fc2.bias", &[d])?,
            });
        }
        let weights = MiniCpmOAudioWeights {
            conv1_w: conv("apm.conv1.weight", MINICPMO_AUDIO_MELS)?,
            conv1_b: load("apm.conv1.bias", &[d])?,
            conv2_w: conv("apm.conv2.weight", d)?,
            conv2_b: load("apm.conv2.bias", &[d])?,
            embed_pos: load("apm.embed_positions.weight", &[MINICPMO_AUDIO_MAX_POS, d])?,
            layers,
            final_ln_w: load("apm.layer_norm.weight", &[d])?,
            final_ln_b: load("apm.layer_norm.bias", &[d])?,
            proj1_w: load("audio_projection_layer.linear1.weight", &[text_hidden, d])?,
            proj1_b: load("audio_projection_layer.linear1.bias", &[text_hidden])?,
            proj2_w: load(
                "audio_projection_layer.linear2.weight",
                &[text_hidden, text_hidden],
            )?,
            proj2_b: load("audio_projection_layer.linear2.bias", &[text_hidden])?,
            text_hidden,
        };
        let ws = MiniCpmOAudioWorkspace::alloc(&sess, text_hidden)?;
        onecat_ops::linear::load_gemm_code(&sess, stream)?;
        ops_mem::stream_sync(stream)?;
        info!(
            device_id,
            layers = MINICPMO_AUDIO_LAYERS,
            d_model = MINICPMO_AUDIO_D_MODEL,
            text_hidden,
            elapsed_ms = t0.elapsed().as_millis() as u64,
            "loaded SM70 MiniCPM-o 5.5 Streaming AudioTower (apm + audio_projection_layer)"
        );
        Ok(Self {
            sess,
            weights,
            ws,
            kv_len: 0,
        })
    }

    pub fn reset_cache(&mut self) {
        self.kv_len = 0;
    }

    pub fn kv_len(&self) -> usize {
        self.kv_len
    }

    pub fn text_hidden(&self) -> usize {
        self.weights.text_hidden
    }

    /// Encodes one streaming mel chunk `[80, t_mel]` using persistent GPU KV cache and returns
    /// `(fp16_embeds [n_tokens * text_hidden], n_tokens)` after `AvgPool1d(5, 5)`.
    pub fn encode_mel_chunk(
        &mut self,
        log_mel: &[f32],
        t_mel: usize,
        prefix_extra_frames: usize,
        suffix_extra_frames: usize,
        use_cache: bool,
    ) -> Result<(Vec<u16>, usize)> {
        if t_mel == 0
            || t_mel > MINICPMO_AUDIO_MAX_POS * 2
            || log_mel.len() != MINICPMO_AUDIO_MELS * t_mel
        {
            bail!(
                "invalid MiniCPM-o mel chunk: len={} t_mel={t_mel}",
                log_mel.len()
            );
        }
        let d = MINICPMO_AUDIO_D_MODEL;
        let stream = self.sess.compute_stream();

        // 1. Conv1 (k=3, s=1, pad=1) + erf GELU -> Conv2 (k=3, s=2, pad=1) + erf GELU.
        let im2col1 = build_conv1_im2col_zero(log_mel, t_mel, MINICPMO_AUDIO_MELS);
        self.ws.d_im2col1.copy_from_host_slice(&im2col1, stream)?;
        gemm_fp16_bias(
            &self.sess,
            DevicePtr::from_buf(&self.ws.d_im2col1),
            DevicePtr::from_buf(&self.weights.conv1_w),
            Some(DevicePtr::from_buf(&self.weights.conv1_b)),
            DeviceMutPtr::from_buf(&self.ws.d_h1),
            t_mel as i32,
            d as i32,
            (MINICPMO_AUDIO_MELS * 3) as i32,
            0.0,
            stream,
        )?;
        ops_vision::mgv_gelu_erf_fp16(
            DevicePtr::from_buf(&self.ws.d_h1),
            DeviceMutPtr::from_buf(&self.ws.d_h1),
            (t_mel * d) as i64,
            stream,
        )?;

        let t_cnn = t_mel.div_ceil(2);
        ops_vision::conv1d_im2col_s2_fp16(
            DevicePtr::from_buf(&self.ws.d_h1),
            DeviceMutPtr::from_buf(&self.ws.d_im2col2),
            t_mel as i32,
            t_cnn as i32,
            d as i32,
            stream,
        )?;
        gemm_fp16_bias(
            &self.sess,
            DevicePtr::from_buf(&self.ws.d_im2col2),
            DevicePtr::from_buf(&self.weights.conv2_w),
            Some(DevicePtr::from_buf(&self.weights.conv2_b)),
            DeviceMutPtr::from_buf(&self.ws.d_cnn_out),
            t_cnn as i32,
            d as i32,
            (d * 3) as i32,
            0.0,
            stream,
        )?;
        ops_vision::mgv_gelu_erf_fp16(
            DevicePtr::from_buf(&self.ws.d_cnn_out),
            DeviceMutPtr::from_buf(&self.ws.d_cnn_out),
            (t_cnn * d) as i64,
            stream,
        )?;

        // 2. Trim extra CNN context frames -> copy into d_hidden[0..t_cur].
        let pre_rm = prefix_extra_frames.div_ceil(2);
        let suf_rm = suffix_extra_frames.div_ceil(2);
        let end_idx = t_cnn.saturating_sub(suf_rm);
        if end_idx <= pre_rm {
            return Ok((Vec::new(), 0));
        }
        let t_cur = end_idx - pre_rm;
        ops_mem::memcpy_d2d_async(
            DeviceMutPtr::from_buf(&self.ws.d_hidden),
            DevicePtr::from_buf_offset(&self.ws.d_cnn_out, pre_rm * d * 2),
            t_cur * d * 2,
            stream,
        )?;

        // 3. Streaming KV length reset guard (>= 1500 frames = 30s) + sinusoidal pos embed.
        let past_len = if use_cache {
            if self.kv_len + t_cur >= MINICPMO_AUDIO_MAX_POS {
                self.kv_len = 0;
            }
            self.kv_len
        } else {
            0
        };
        ops_hc::add_fp16(
            DevicePtr::from_buf(&self.ws.d_hidden),
            DevicePtr::from_buf_offset(&self.weights.embed_pos, past_len * d * 2),
            DeviceMutPtr::from_buf(&self.ws.d_hidden),
            (t_cur * d) as i64,
            stream,
        )?;

        let total_kv = past_len + t_cur;
        let cu = [0i32, t_cur as i32];
        self.ws.d_cu_seqlens.copy_from_host_slice(&cu, stream)?;
        if past_len > 0 {
            self.ws
                .d_seq_lens
                .copy_from_host_slice(&[total_kv as i32], stream)?;
        }
        let scale = 1.0f32 / (MINICPMO_AUDIO_HEAD_DIM as f32).sqrt();

        // 4. 24 Whisper-medium blocks with streaming bidirectional KV cache.
        for (l, layer) in self.weights.layers.iter().enumerate() {
            run_layernorm(
                DevicePtr::from_buf(&self.ws.d_hidden),
                DevicePtr::from_buf(&layer.self_attn_ln_w),
                DevicePtr::from_buf(&layer.self_attn_ln_b),
                DeviceMutPtr::from_buf(&self.ws.d_norm),
                t_cur as i32,
                d as i32,
                stream,
            )?;
            gemm_fp16_bias(
                &self.sess,
                DevicePtr::from_buf(&self.ws.d_norm),
                DevicePtr::from_buf(&layer.q_w),
                Some(DevicePtr::from_buf(&layer.q_b)),
                DeviceMutPtr::from_buf(&self.ws.d_q),
                t_cur as i32,
                d as i32,
                d as i32,
                0.0,
                stream,
            )?;
            let k_dst = if use_cache {
                DeviceMutPtr::from_buf_offset(&self.ws.d_k_cache[l], past_len * d * 2)
            } else {
                DeviceMutPtr::from_buf(&self.ws.d_k)
            };
            let v_dst = if use_cache {
                DeviceMutPtr::from_buf_offset(&self.ws.d_v_cache[l], past_len * d * 2)
            } else {
                DeviceMutPtr::from_buf(&self.ws.d_v)
            };
            gemm_fp16_bias(
                &self.sess,
                DevicePtr::from_buf(&self.ws.d_norm),
                DevicePtr::from_buf(&layer.k_w),
                None,
                k_dst,
                t_cur as i32,
                d as i32,
                d as i32,
                0.0,
                stream,
            )?;
            gemm_fp16_bias(
                &self.sess,
                DevicePtr::from_buf(&self.ws.d_norm),
                DevicePtr::from_buf(&layer.v_w),
                Some(DevicePtr::from_buf(&layer.v_b)),
                v_dst,
                t_cur as i32,
                d as i32,
                d as i32,
                0.0,
                stream,
            )?;

            if past_len == 0 {
                let k_src = if use_cache {
                    DevicePtr::from_buf(&self.ws.d_k_cache[l])
                } else {
                    DevicePtr::from_buf(&self.ws.d_k)
                };
                let v_src = if use_cache {
                    DevicePtr::from_buf(&self.ws.d_v_cache[l])
                } else {
                    DevicePtr::from_buf(&self.ws.d_v)
                };
                ops_vision::varlen_sdpa(
                    &OnecatVisionSdpaDesc {
                        q: DevicePtr::from_buf(&self.ws.d_q).as_ptr(),
                        k: k_src.as_ptr(),
                        v: v_src.as_ptr(),
                        cu_seqlens: DevicePtr::from_buf(&self.ws.d_cu_seqlens)
                            .as_typed_ptr::<i32>(),
                        output: DeviceMutPtr::from_buf(&self.ws.d_attn_out).as_mut_ptr(),
                        total_tokens: t_cur as i32,
                        num_images: 1,
                        num_heads: MINICPMO_AUDIO_HEADS as i32,
                        head_dim: MINICPMO_AUDIO_HEAD_DIM as i32,
                        softmax_scale: scale,
                    },
                    stream,
                )?;
            } else {
                paged_attention(
                    &self.sess,
                    &OnecatPagedAttnDesc {
                        q: self.ws.d_q.as_ptr(),
                        k_cache: self.ws.d_k_cache[l].as_ptr(),
                        v_cache: self.ws.d_v_cache[l].as_ptr(),
                        k_scales: std::ptr::null(),
                        v_scales: std::ptr::null(),
                        block_table: self.ws.d_block_table.as_ptr().cast(),
                        seq_lens: self.ws.d_seq_lens.as_ptr().cast(),
                        query_start_loc: self.ws.d_cu_seqlens.as_ptr().cast(),
                        output: self.ws.d_attn_out.as_mut_ptr(),
                        workspace: self.ws.d_attn_ws.as_mut_ptr(),
                        workspace_bytes: self.ws.d_attn_ws.len(),
                        num_seqs: 1,
                        num_tokens: t_cur as i32,
                        max_q_len: t_cur as i32,
                        max_kv_len: total_kv as i32,
                        max_blocks_per_seq: MINICPMO_AUDIO_MAX_BLOCKS as i32,
                        num_q_heads: MINICPMO_AUDIO_HEADS as i32,
                        num_kv_heads: MINICPMO_AUDIO_HEADS as i32,
                        head_dim: MINICPMO_AUDIO_HEAD_DIM as i32,
                        block_size: MINICPMO_AUDIO_PAGE_BLOCK as i32,
                        sliding_window: 0,
                        softmax_scale: scale,
                        kv_codec: OnecatKvCodec::ONECAT_KV_FP16,
                        is_causal: false,
                    },
                    stream,
                )?;
            }

            gemm_fp16_bias(
                &self.sess,
                DevicePtr::from_buf(&self.ws.d_attn_out),
                DevicePtr::from_buf(&layer.out_w),
                Some(DevicePtr::from_buf(&layer.out_b)),
                DeviceMutPtr::from_buf(&self.ws.d_hidden),
                t_cur as i32,
                d as i32,
                d as i32,
                1.0,
                stream,
            )?;
            run_layernorm(
                DevicePtr::from_buf(&self.ws.d_hidden),
                DevicePtr::from_buf(&layer.final_ln_w),
                DevicePtr::from_buf(&layer.final_ln_b),
                DeviceMutPtr::from_buf(&self.ws.d_norm),
                t_cur as i32,
                d as i32,
                stream,
            )?;
            gemm_fp16_bias(
                &self.sess,
                DevicePtr::from_buf(&self.ws.d_norm),
                DevicePtr::from_buf(&layer.fc1_w),
                Some(DevicePtr::from_buf(&layer.fc1_b)),
                DeviceMutPtr::from_buf(&self.ws.d_ffn),
                t_cur as i32,
                MINICPMO_AUDIO_FFN_DIM as i32,
                d as i32,
                0.0,
                stream,
            )?;
            ops_vision::mgv_gelu_erf_fp16(
                DevicePtr::from_buf(&self.ws.d_ffn),
                DeviceMutPtr::from_buf(&self.ws.d_ffn),
                (t_cur * MINICPMO_AUDIO_FFN_DIM) as i64,
                stream,
            )?;
            gemm_fp16_bias(
                &self.sess,
                DevicePtr::from_buf(&self.ws.d_ffn),
                DevicePtr::from_buf(&layer.fc2_w),
                Some(DevicePtr::from_buf(&layer.fc2_b)),
                DeviceMutPtr::from_buf(&self.ws.d_hidden),
                t_cur as i32,
                d as i32,
                MINICPMO_AUDIO_FFN_DIM as i32,
                1.0,
                stream,
            )?;
        }

        if use_cache {
            self.kv_len = total_kv;
        }

        // 5. Final LayerNorm -> audio_projection_layer (linear1 -> ReLU -> linear2) -> AvgPool1d(5).
        let th = self.weights.text_hidden;
        run_layernorm(
            DevicePtr::from_buf(&self.ws.d_hidden),
            DevicePtr::from_buf(&self.weights.final_ln_w),
            DevicePtr::from_buf(&self.weights.final_ln_b),
            DeviceMutPtr::from_buf(&self.ws.d_norm),
            t_cur as i32,
            d as i32,
            stream,
        )?;
        gemm_fp16_bias(
            &self.sess,
            DevicePtr::from_buf(&self.ws.d_norm),
            DevicePtr::from_buf(&self.weights.proj1_w),
            Some(DevicePtr::from_buf(&self.weights.proj1_b)),
            DeviceMutPtr::from_buf(&self.ws.d_proj_mid),
            t_cur as i32,
            th as i32,
            d as i32,
            0.0,
            stream,
        )?;
        ops_vision::relu_fp16(&self.ws.d_proj_mid, t_cur * th, stream)?;
        gemm_fp16_bias(
            &self.sess,
            DevicePtr::from_buf(&self.ws.d_proj_mid),
            DevicePtr::from_buf(&self.weights.proj2_w),
            Some(DevicePtr::from_buf(&self.weights.proj2_b)),
            DeviceMutPtr::from_buf(&self.ws.d_proj_out),
            t_cur as i32,
            th as i32,
            th as i32,
            0.0,
            stream,
        )?;

        let proj_host = ops_mem::read_device_vec::<u16>(
            DevicePtr::from_buf(&self.ws.d_proj_out),
            t_cur * th,
            stream,
        )?;
        let n_tok = t_cur / MINICPMO_AUDIO_POOL_STEP;
        let mut pooled = vec![0u16; n_tok * th];
        let inv_step = 1.0f32 / (MINICPMO_AUDIO_POOL_STEP as f32);
        for tok in 0..n_tok {
            let base_f = tok * MINICPMO_AUDIO_POOL_STEP;
            let dst = &mut pooled[tok * th..(tok + 1) * th];
            for c in 0..th {
                let mut acc = 0.0f32;
                for k in 0..MINICPMO_AUDIO_POOL_STEP {
                    acc += f16_to_f32(proj_host[(base_f + k) * th + c]);
                }
                dst[c] = f32_to_f16(acc * inv_step);
            }
        }
        Ok((pooled, n_tok))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    #[ignore = "requires a V100 and MINICPMO_MODEL_DIR"]
    fn streaming_audio_resets_between_sessions() -> Result<()> {
        let dir = std::env::var_os("MINICPMO_MODEL_DIR")
            .ok_or_else(|| anyhow::anyhow!("set MINICPMO_MODEL_DIR"))?;
        let mut tower = MiniCpmOAudioTower::load(0, Path::new(&dir))?;
        let mut mel = MiniCpmOStreamingMel::default();
        let mut first = None;
        for _ in 0..2 {
            mel.reset();
            tower.reset_cache();
            assert_eq!(tower.kv_len(), 0);
            for i in 0..2 {
                let pcm: Vec<_> = (0..mel.required_chunk_samples())
                    .map(|n| (n as f32 * (0.07 + i as f32 * 0.02)).sin() * 0.1)
                    .collect();
                let (m, frames, pre, post) = mel.push_chunk(&pcm, false)?;
                let (out, tokens) = tower.encode_mel_chunk(&m, frames, pre, post, true)?;
                assert_eq!((tokens, out.len()), (10, 10 * 2048));
                assert!(out.iter().all(|&v| f16_to_f32(v).is_finite()));
                assert!(out.iter().any(|&v| f16_to_f32(v).abs() > 0.001));
                if i == 0 {
                    assert_eq!(first.get_or_insert_with(|| out.clone()), &out);
                } else {
                    assert_ne!(first.as_ref(), Some(&out));
                }
            }
        }
        Ok(())
    }
}
