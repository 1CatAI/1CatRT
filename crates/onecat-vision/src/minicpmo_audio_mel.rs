// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
//! Streaming log-mel processor and weight helpers for MiniCPM-o 5.5 AudioTower (0 unsafe).

use anyhow::{Context, Result, bail};
use onecat_ops::{DeviceBuffer, OnecatStream, Session};
use onecat_weights::{RawSafetensorsStore, RawStDtype};

use crate::audio::{AudioMelConfig, DEFAULT_AUDIO_SAMPLE_RATE, WhisperMelExtractor};
use crate::audio_tower_load::{bf16_to_f16_bits, f32_to_f16_bits, upload_fp16};
use crate::minicpmo_audio::MINICPMO_AUDIO_MELS;

/// Cache stable mel frames and recompute only the boundary of the rolling PCM window.
pub struct MiniCpmOStreamingMel {
    buffer: Vec<f32>,
    /// Cached raw `log10(mel)` for stable frames `[0..cached_stable_t]`, layout `[t * 80 + m]`.
    cached_log10: Vec<f64>,
    cached_stable_t: usize,
    extractor: WhisperMelExtractor,
    last_emitted_t: usize,
    base_t: usize,
    chunk_count: usize,
    is_first: bool,
    sample_rate: u32,
    n_fft: usize,
    hop_length: usize,
    chunk_samples: usize,
    first_chunk_samples: usize,
    chunk_frames: usize,
    cnn_redundancy_frames: usize,
    trigger_samples: usize,
    stride_samples: usize,
}

impl Default for MiniCpmOStreamingMel {
    fn default() -> Self {
        Self::new(1000, 1035, 20)
    }
}

impl MiniCpmOStreamingMel {
    pub fn new(chunk_ms: usize, first_chunk_ms: usize, cnn_redundancy_ms: usize) -> Self {
        let sr = DEFAULT_AUDIO_SAMPLE_RATE as usize;
        let hop = 160usize;
        let chunk_samples = (chunk_ms * sr) / 1000;
        let raw_first = (first_chunk_ms * sr) / 1000;
        let first_chunk_samples = ((raw_first / hop) * hop).max(hop);
        let cnn_redundancy_frames = (cnn_redundancy_ms * sr / 1000) / hop;
        Self {
            buffer: Vec::new(),
            cached_log10: Vec::new(),
            cached_stable_t: 0,
            extractor: WhisperMelExtractor::new(&AudioMelConfig::whisper_80()),
            last_emitted_t: 0,
            base_t: 0,
            chunk_count: 0,
            is_first: true,
            sample_rate: DEFAULT_AUDIO_SAMPLE_RATE,
            n_fft: 400,
            hop_length: hop,
            chunk_samples,
            first_chunk_samples,
            chunk_frames: chunk_samples / hop,
            cnn_redundancy_frames,
            trigger_samples: 30 * sr,
            stride_samples: 10 * sr,
        }
    }

    pub fn reset(&mut self) {
        self.buffer.clear();
        self.cached_log10.clear();
        self.cached_stable_t = 0;
        self.last_emitted_t = 0;
        self.base_t = 0;
        self.chunk_count = 0;
        self.is_first = true;
    }

    pub fn required_chunk_samples(&self) -> usize {
        if self.is_first {
            self.first_chunk_samples
        } else {
            self.chunk_samples
        }
    }

    /// Appends 16 kHz mono PCM samples and extracts the next streaming mel slice
    /// `(log_mel_80xT, t_frames, prefix_extra, suffix_extra)`.
    pub fn push_chunk(
        &mut self,
        pcm_16k: &[f32],
        is_last: bool,
    ) -> Result<(Vec<f32>, usize, usize, usize)> {
        let chunk_idx = self.chunk_count;
        self.chunk_count += 1;
        self.buffer.extend_from_slice(pcm_16k);
        self.maybe_slide_buffer();

        if self.buffer.len() < self.n_fft {
            self.is_first = false;
            return Ok((Vec::new(), 0, 0, 0));
        }

        let t_full = (self.buffer.len() / self.hop_length).max(1);
        let half_win = self.n_fft / 2;
        let stable_t = if self.buffer.len() >= half_win {
            ((self.buffer.len() - half_win) / self.hop_length + 1).min(t_full)
        } else {
            0
        };

        // Incrementally compute ONLY newly stabilized STFT frames (O(chunk_frames) constant time!).
        if stable_t > self.cached_stable_t {
            self.cached_log10
                .resize(stable_t * MINICPMO_AUDIO_MELS, 0.0);
            for t in self.cached_stable_t..stable_t {
                let dst =
                    &mut self.cached_log10[t * MINICPMO_AUDIO_MELS..(t + 1) * MINICPMO_AUDIO_MELS];
                self.extractor.compute_frame_log10(&self.buffer, t, dst);
            }
            self.cached_stable_t = stable_t;
        }

        // Compute the 1-2 right-edge reflected frames temporarily without polluting cache.
        let tail_count = t_full.saturating_sub(stable_t);
        let mut tail_log10 = vec![0.0f64; tail_count * MINICPMO_AUDIO_MELS];
        for (i, t) in (stable_t..t_full).enumerate() {
            let dst = &mut tail_log10[i * MINICPMO_AUDIO_MELS..(i + 1) * MINICPMO_AUDIO_MELS];
            self.extractor.compute_frame_log10(&self.buffer, t, dst);
        }

        let stable_global = self.base_t + stable_t;
        let core_start_g = self.last_emitted_t;
        let core_end_g = core_start_g + self.chunk_frames;
        let req_stable_g = core_end_g + self.cnn_redundancy_frames;
        self.is_first = false;

        if stable_global < req_stable_g && !is_last {
            return Ok((Vec::new(), 0, 0, 0));
        }

        let floor_log = if self.buffer.len() < 5 * (self.sample_rate as usize) {
            -10.0f64
        } else {
            let mut max_log = f64::NEG_INFINITY;
            for &v in &self.cached_log10 {
                if v > max_log {
                    max_log = v;
                }
            }
            for &v in &tail_log10 {
                if v > max_log {
                    max_log = v;
                }
            }
            if max_log.is_finite() {
                max_log - 8.0
            } else {
                -10.0
            }
        };

        let emit_start_g = core_start_g.saturating_sub(self.cnn_redundancy_frames);
        let emit_end_g = core_end_g + self.cnn_redundancy_frames;
        let emit_start = emit_start_g.saturating_sub(self.base_t).min(t_full);
        let emit_end = emit_end_g
            .saturating_sub(self.base_t)
            .min(t_full)
            .max(emit_start);
        let out_t = emit_end - emit_start;
        self.last_emitted_t = core_end_g;

        let mut slice = vec![0.0f32; MINICPMO_AUDIO_MELS * out_t];
        for (rel_t, t) in (emit_start..emit_end).enumerate() {
            let frame_row = if t < stable_t {
                &self.cached_log10[t * MINICPMO_AUDIO_MELS..(t + 1) * MINICPMO_AUDIO_MELS]
            } else {
                let ti = t - stable_t;
                &tail_log10[ti * MINICPMO_AUDIO_MELS..(ti + 1) * MINICPMO_AUDIO_MELS]
            };
            for (m, &lg) in frame_row.iter().enumerate() {
                slice[m * out_t + rel_t] = ((lg.max(floor_log) + 4.0) / 4.0) as f32;
            }
        }
        let prefix_extra = if chunk_idx == 0 {
            0
        } else {
            self.cnn_redundancy_frames
        };
        let suffix_extra = if is_last {
            0
        } else {
            self.cnn_redundancy_frames
        };
        Ok((slice, out_t, prefix_extra, suffix_extra))
    }

    fn maybe_slide_buffer(&mut self) {
        let len = self.buffer.len();
        if len < self.trigger_samples {
            return;
        }
        let min_keep = self.sample_rate as usize;
        let guard = min_keep.min(len.saturating_sub(self.stride_samples));
        let max_drop = len.saturating_sub(guard);
        let drop_n = (self.stride_samples.min(max_drop) / self.hop_length) * self.hop_length;
        if drop_n > 0 {
            let drop_frames = drop_n / self.hop_length;
            self.buffer.drain(..drop_n);
            self.base_t += drop_frames;
            if drop_frames >= self.cached_stable_t {
                self.cached_log10.clear();
                self.cached_stable_t = 0;
            } else {
                self.cached_log10.drain(..drop_frames * MINICPMO_AUDIO_MELS);
                self.cached_stable_t -= drop_frames;
                // Left-edge frames 0 and 1 now reflect off index 0 of the slid buffer; recompute them.
                let left_reflected = 2.min(self.cached_stable_t);
                for t in 0..left_reflected {
                    let dst = &mut self.cached_log10
                        [t * MINICPMO_AUDIO_MELS..(t + 1) * MINICPMO_AUDIO_MELS];
                    self.extractor.compute_frame_log10(&self.buffer, t, dst);
                }
            }
        }
    }
}

pub(crate) fn build_conv1_im2col_zero(log_mel: &[f32], t_mel: usize, n_mels: usize) -> Vec<u16> {
    let row_len = 3 * n_mels;
    let mut out = vec![0u16; t_mel * row_len];
    for t in 0..t_mel {
        let row = &mut out[t * row_len..(t + 1) * row_len];
        for (k_idx, dt) in [-1isize, 0, 1].into_iter().enumerate() {
            let src_t = (t as isize) + dt;
            if src_t >= 0 && (src_t as usize) < t_mel {
                let st = src_t as usize;
                let dst = &mut row[k_idx * n_mels..(k_idx + 1) * n_mels];
                for m in 0..n_mels {
                    dst[m] = f32_to_f16_bits(log_mel[m * t_mel + st]);
                }
            }
        }
    }
    out
}

pub(crate) fn read_st_fp16(
    store: &RawSafetensorsStore,
    key: &str,
    shape: &[usize],
) -> Result<Vec<u16>> {
    let meta = store
        .meta(key)
        .with_context(|| format!("missing MiniCPM-o audio tensor '{key}'"))?;
    if meta.shape != shape {
        bail!(
            "invalid audio tensor '{key}' shape {:?}, expected {shape:?}",
            meta.shape
        );
    }
    let raw = store.read_tensor(key)?;
    if raw.len()
        != shape.iter().product::<usize>()
            * if matches!(meta.dtype, RawStDtype::F32) {
                4
            } else {
                2
            }
    {
        bail!("invalid audio tensor '{key}' payload length");
    }
    match meta.dtype {
        RawStDtype::F16 => Ok(raw
            .chunks_exact(2)
            .map(|c| u16::from_le_bytes([c[0], c[1]]))
            .collect()),
        RawStDtype::Bf16 => Ok(raw
            .chunks_exact(2)
            .map(|c| bf16_to_f16_bits(u16::from_le_bytes([c[0], c[1]])))
            .collect()),
        RawStDtype::F32 => Ok(raw
            .chunks_exact(4)
            .map(|c| f32_to_f16_bits(f32::from_le_bytes([c[0], c[1], c[2], c[3]])))
            .collect()),
        other => bail!("unsupported dtype {other:?} for audio tensor '{key}'"),
    }
}

pub(crate) fn upload_st_fp16(
    sess: &Session,
    store: &RawSafetensorsStore,
    key: &str,
    shape: &[usize],
    stream: OnecatStream,
) -> Result<DeviceBuffer> {
    upload_fp16(sess, &read_st_fp16(store, key, shape)?, stream)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn streaming_mel_produces_exact_1s_chunks_with_redundancy() {
        let mut mel = MiniCpmOStreamingMel::default();
        assert_eq!(mel.required_chunk_samples(), 16_480);
        let first = vec![0.01f32; mel.required_chunk_samples()];
        let (feats0, t0, pre0, suf0) = mel.push_chunk(&first, false).unwrap();
        assert_eq!(t0, 102);
        assert_eq!(feats0.len(), 80 * 102);
        assert_eq!((pre0, suf0), (0, 2));

        let next = vec![0.01f32; mel.required_chunk_samples()];
        let (feats1, t1, pre1, suf1) = mel.push_chunk(&next, false).unwrap();
        assert_eq!(t1, 104);
        assert_eq!(feats1.len(), 80 * 104);
        assert_eq!((pre1, suf1), (2, 2));
    }

    #[test]
    fn incremental_streaming_mel_is_bit_exact_to_full_buffer_and_post_slide() {
        use crate::audio::{DecodedAudio, extract_log_mel_with_floor};

        let mut inc = MiniCpmOStreamingMel::new(1000, 1035, 20);
        // Shorten slide trigger to 6s (stride 2s) so we also test post-slide left-edge recomputation.
        inc.trigger_samples = 6 * 16_000;
        inc.stride_samples = 2 * 16_000;

        let mut full_buf: Vec<f32> = Vec::new();
        let mut base_t = 0usize;
        let mut last_emitted = 0usize;
        let mut sample_idx = 0usize;
        for chunk_i in 0..8 {
            let req = inc.required_chunk_samples();
            let pcm: Vec<f32> = (0..req)
                .map(|i| {
                    let t = (sample_idx + i) as f32 / 16_000.0;
                    0.3 * (2.0 * std::f32::consts::PI * (330.0 + 40.0 * (chunk_i as f32)) * t).sin()
                })
                .collect();
            sample_idx += req;

            let is_last = chunk_i == 7;
            let (got, got_t, _, _) = inc.push_chunk(&pcm, is_last).unwrap();

            full_buf.extend_from_slice(&pcm);
            if full_buf.len() >= 6 * 16_000 {
                let drop_n = 2 * 16_000;
                full_buf.drain(..drop_n);
                base_t += drop_n / 160;
            }
            let floor = if full_buf.len() < 5 * 16_000 {
                Some(-10.0)
            } else {
                None
            };
            let ref_audio = DecodedAudio {
                samples: full_buf.clone(),
                sample_rate: 16_000,
                source_sample_rate: 16_000,
                source_channels: 1,
                duration_secs: full_buf.len() as f64 / 16_000.0,
            };
            let ref_mel =
                extract_log_mel_with_floor(&ref_audio, &AudioMelConfig::whisper_80(), floor)
                    .unwrap();
            let emit_start = last_emitted.saturating_sub(2).saturating_sub(base_t);
            let emit_end = (last_emitted + 100 + 2)
                .saturating_sub(base_t)
                .min(ref_mel.num_frames);
            last_emitted += 100;
            let ref_t = emit_end - emit_start;
            assert_eq!(got_t, ref_t, "chunk {chunk_i} frame count mismatch");
            for m in 0..80 {
                for r in 0..ref_t {
                    let gv = got[m * got_t + r];
                    let rv = ref_mel.log_mel[m * ref_mel.num_frames + emit_start + r];
                    assert_eq!(
                        gv.to_bits(),
                        rv.to_bits(),
                        "chunk {chunk_i} bin {m} frame {r} bit mismatch: got={gv} ref={rv}"
                    );
                }
            }
        }
    }
}
