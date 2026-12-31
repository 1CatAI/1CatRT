// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// 1CatRT — Hy4 / Hy4.1-Flash Host-Offloaded Multi-Head FP8 Engram Runtime.
// Zero unsafe. Zero production `.unwrap()/.expect()`.

use std::path::Path;

use anyhow::{Result, bail};
use onecat_ops::{DeviceBuffer, DeviceMutPtr, OnecatStream, PinnedBuf};
use onecat_plan::{Hy4EngramLayerSpec, Hy4FlashConfig};
use onecat_weights::{SafetensorsSource, WeightSource};

use crate::StepInput;

// ============================================================================
// Bit-exact NumPy `SeedSequence + PCG64 + integers(0, bound, dtype=int64)`
// ============================================================================

const INIT_A: u32 = 0x43b0_d7e5;
const MULT_A: u32 = 0x931e_8875;
const INIT_B: u32 = 0x8b51_f9dd;
const MULT_B: u32 = 0x58f3_8ded;
const MIX_MULT_L: u32 = 0xca01_f9dd;
const MIX_MULT_R: u32 = 0x4973_f715;
const XSHIFT: u32 = 16;

fn seed_sequence_generate_u32(seed: u64, n_words: usize) -> Vec<u32> {
    let entropy: Vec<u32> = if seed == 0 {
        vec![0]
    } else if seed <= u32::MAX as u64 {
        vec![seed as u32]
    } else {
        vec![seed as u32, (seed >> 32) as u32]
    };

    let mut hash_const = INIT_A;
    let mut hashmix = |value: u32| -> u32 {
        let mut v = value ^ hash_const;
        hash_const = hash_const.wrapping_mul(MULT_A);
        v = v.wrapping_mul(hash_const);
        v ^ (v >> XSHIFT)
    };
    let mix = |x: u32, y: u32| -> u32 {
        let res = MIX_MULT_L
            .wrapping_mul(x)
            .wrapping_sub(MIX_MULT_R.wrapping_mul(y));
        res ^ (res >> XSHIFT)
    };

    let mut mixer = [0u32; 4];
    for (i, slot) in mixer.iter_mut().enumerate() {
        *slot = hashmix(entropy.get(i).copied().unwrap_or(0));
    }
    for i_src in 0..4 {
        for i_dst in 0..4 {
            if i_src != i_dst {
                mixer[i_dst] = mix(mixer[i_dst], hashmix(mixer[i_src]));
            }
        }
    }
    for &ent in entropy.iter().skip(4) {
        for slot in &mut mixer {
            *slot = mix(*slot, hashmix(ent));
        }
    }

    let mut hash_b = INIT_B;
    let mut out = Vec::with_capacity(n_words);
    for i in 0..n_words {
        let mut dv = mixer[i % 4] ^ hash_b;
        hash_b = hash_b.wrapping_mul(MULT_B);
        dv = dv.wrapping_mul(hash_b);
        dv ^= dv >> XSHIFT;
        out.push(dv);
    }
    out
}

struct NumpyPcg64 {
    state: u128,
    inc: u128,
}

impl NumpyPcg64 {
    const MULT: u128 = 0x2360_ed05_1fc6_5da4_4385_df64_9fcc_f645;

    fn from_seed(seed: u64) -> Self {
        let w = seed_sequence_generate_u32(seed, 8);
        let u64s = [
            (w[0] as u64) | ((w[1] as u64) << 32),
            (w[2] as u64) | ((w[3] as u64) << 32),
            (w[4] as u64) | ((w[5] as u64) << 32),
            (w[6] as u64) | ((w[7] as u64) << 32),
        ];
        let init_state = ((u64s[0] as u128) << 64) | (u64s[1] as u128);
        let init_seq = ((u64s[2] as u128) << 64) | (u64s[3] as u128);
        let inc = (init_seq << 1) | 1;
        let mut rng = Self { state: 0, inc };
        rng.step();
        rng.state = rng.state.wrapping_add(init_state);
        rng.step();
        rng
    }

    #[inline]
    fn step(&mut self) {
        self.state = self.state.wrapping_mul(Self::MULT).wrapping_add(self.inc);
    }

    #[inline]
    fn next_u64(&mut self) -> u64 {
        self.step();
        // PCG-XSL-RR-128/64 (NumPy PCG64 output function)
        let xored = ((self.state >> 64) as u64) ^ (self.state as u64);
        let rot = (self.state >> 122) as u32;
        xored.rotate_right(rot)
    }

    /// Matches NumPy `Generator.integers(0, high, dtype=np.int64)` (`random_bounded_uint64`, Lemire).
    fn next_bounded_u64(&mut self, bound: u64) -> u64 {
        if bound <= 1 {
            return 0;
        }
        let mut m = (self.next_u64() as u128) * (bound as u128);
        let mut l = m as u64;
        if l < bound {
            let t = bound.wrapping_neg() % bound;
            while l < t {
                m = (self.next_u64() as u128) * (bound as u128);
                l = m as u64;
            }
        }
        (m >> 64) as u64
    }
}

pub(crate) fn compute_engram_multipliers(
    seed: u64,
    config_layer_id: usize,
    compressed_vocab_size: usize,
    max_ngram_size: usize,
) -> Vec<i64> {
    let csize = compressed_vocab_size.max(1) as i64;
    let bound = ((i64::MAX / csize) / 2).max(1) as u64;
    let mut rng = NumpyPcg64::from_seed(seed.wrapping_add(10007u64 * (config_layer_id as u64)));
    (0..max_ngram_size)
        .map(|_| (rng.next_bounded_u64(bound) as i64) * 2 + 1)
        .collect()
}

// ============================================================================
// Per-rank Host-RAM FP8 Engram Table & Per-Step Gather Staging
// ============================================================================

pub(super) struct Hy4EngramChannel {
    pub(super) head_start: usize,
    pub(super) local_heads: usize,
    pub(super) head_dim: usize,
    pub(super) vocab_start: i64,
    pub(super) local_rows: usize,
    pub(super) pad_token_id: i32,
    pub(super) max_ngram_size: usize,
    pub(super) heads_per_order: usize,
    pub(super) token_map: Vec<i32>,
    pub(super) multipliers: Vec<i64>,
    pub(super) primes: Vec<i64>,
    pub(super) offsets: Vec<i64>,
    // Host-RAM slice owned by this TP rank: [local_rows * head_dim] FP8 E4M3 + [local_rows * 2] BF16 scales
    pub(super) weights_fp8: Vec<u8>,
    pub(super) scales_bf16: Vec<u8>,
    // Pinned host staging buffers for fast async H2D
    pub(super) h_raw: PinnedBuf<u8>,
    pub(super) h_scales: PinnedBuf<u8>,
    pub(super) h_owned: PinnedBuf<u8>,
    pub(super) h_valid: PinnedBuf<u8>,
    // Per-sequence-slot lookback history (last `max_ngram_size - 1` tokens)
    pub(super) slot_history: Vec<[i32; 2]>,
}

impl Hy4EngramChannel {
    #[allow(clippy::too_many_arguments)]
    pub(super) fn load(
        pack_dir: &Path,
        model_dir: &Path,
        spec: &Hy4EngramLayerSpec,
        hy4: &Hy4FlashConfig,
        token_map: Vec<i32>,
        rank: usize,
        tp_size: usize,
        max_step_tokens: usize,
        max_slots: usize,
    ) -> Result<Self> {
        let total_heads = spec.primes.len();
        if total_heads == 0 || !total_heads.is_multiple_of(tp_size) {
            bail!(
                "Hy4 Engram layer {} primes len={total_heads} not divisible by tp={tp_size}",
                spec.layer_idx
            );
        }
        let local_heads = total_heads / tp_size;
        let head_start = rank * local_heads;
        let head_end = head_start + local_heads;

        let mut offsets = Vec::with_capacity(total_heads);
        let mut acc = 0i64;
        for &p in &spec.primes {
            offsets.push(acc);
            acc += p;
        }
        let vocab_start = offsets[head_start];
        let vocab_end = if head_end < total_heads {
            offsets[head_end]
        } else {
            acc
        };
        let local_rows = (vocab_end - vocab_start) as usize;
        let head_dim = hy4.engram_head_dim;

        let max_mapped = token_map.iter().copied().max().unwrap_or(0).max(0) as usize;
        let multipliers = compute_engram_multipliers(
            hy4.engram_seed,
            spec.config_layer_id,
            max_mapped + 1,
            hy4.engram_max_ngram_size,
        );

        // Locate FP8 Engram shard in pack_dir or model_dir
        let fname = format!("hy4-engram-fp8-{:02}.safetensors", spec.layer_idx);
        let shard_path = if pack_dir.join(&fname).is_file() {
            pack_dir.join(&fname)
        } else if model_dir.join(&fname).is_file() {
            model_dir.join(&fname)
        } else {
            bail!(
                "Hy4 Engram FP8 shard '{fname}' not found in '{}' or '{}'",
                pack_dir.display(),
                model_dir.display()
            );
        };

        let sf = SafetensorsSource::open(&shard_path)?;
        let w_key = format!(
            "model.layers.{}.engram_layer.multi_head_embedding.embedding.weight",
            spec.layer_idx
        );
        let s_key = format!("{w_key}_scale_inv");
        let weights_fp8 = sf.read_row_slice(&w_key, vocab_start as usize, local_rows)?;
        let scales_bf16 = sf.read_row_slice(&s_key, vocab_start as usize, local_rows)?;
        if weights_fp8.len() != local_rows * head_dim || scales_bf16.len() != local_rows * 2 {
            bail!(
                "Hy4 Engram shard '{}' unexpected slice sizes: w={} (want {}), s={} (want {})",
                shard_path.display(),
                weights_fp8.len(),
                local_rows * head_dim,
                scales_bf16.len(),
                local_rows * 2
            );
        }

        let max_rows = max_step_tokens * local_heads;
        Ok(Self {
            head_start,
            local_heads,
            head_dim,
            vocab_start,
            local_rows,
            pad_token_id: hy4.engram_pad_id,
            max_ngram_size: hy4.engram_max_ngram_size,
            heads_per_order: hy4.engram_n_head_per_ngram,
            token_map,
            multipliers,
            primes: spec.primes.clone(),
            offsets,
            weights_fp8,
            scales_bf16,
            h_raw: PinnedBuf::filled(max_rows * head_dim, 0u8)?,
            h_scales: PinnedBuf::filled(max_rows * 2, 0u8)?,
            h_owned: PinnedBuf::filled(max_rows, 0u8)?,
            h_valid: PinnedBuf::filled(max_step_tokens, 0u8)?,
            slot_history: vec![[hy4.engram_pad_id; 2]; max_slots.max(1)],
        })
    }

    /// Computes exact rolling n-gram hashes for `input`, gathers local FP8 rows + BF16 scales
    /// into pinned host staging, updates per-slot lookback history, and enqueues async H2D.
    pub(super) fn prepare_step_host(&mut self, input: &StepInput, padded_tokens: usize) -> usize {
        let num_tokens = padded_tokens.max(input.num_tokens.max(0) as usize);
        if num_tokens == 0 {
            return 0;
        }
        let pad_id = self.pad_token_id;
        let pad_mapped = self.token_map.get(pad_id as usize).copied().unwrap_or(0) as i64;
        let map_len = self.token_map.len() as i32;
        let hd = self.head_dim;
        let lh = self.local_heads;

        let raw_dst = self.h_raw.as_mut_slice();
        let sc_dst = self.h_scales.as_mut_slice();
        let own_dst = self.h_owned.as_mut_slice();
        let val_dst = self.h_valid.as_mut_slice();

        // Zero padded tail validity
        for v in &mut val_dst[..num_tokens] {
            *v = 0;
        }
        for o in &mut own_dst[..num_tokens * lh] {
            *o = 0;
        }

        let num_seqs =
            (input.num_seqs.max(0) as usize).min(input.query_start_loc.len().saturating_sub(1));
        for seq in 0..num_seqs {
            let t_start = input.query_start_loc[seq] as usize;
            let t_end =
                (input.query_start_loc[seq + 1] as usize).min(input.num_tokens.max(0) as usize);
            let slot = input
                .state_slots
                .get(seq)
                .copied()
                .unwrap_or(seq as i32)
                .max(0) as usize;
            let slot_idx = slot.min(self.slot_history.len().saturating_sub(1));

            // Reset history at position 0 or apply prefix-cache/PD seed when provided
            if let Some(seed) = input.engram_prefix_seeds.get(seq) {
                let s1 = if seed[1] >= 0 { seed[1] } else { pad_id };
                let s2 = if seed[2] >= 0 { seed[2] } else { pad_id };
                self.slot_history[slot_idx] = [s1, s2];
            } else if t_start < t_end && input.positions.get(t_start).copied().unwrap_or(0) == 0 {
                self.slot_history[slot_idx] = [pad_id, pad_id];
            }
            let hist = self.slot_history[slot_idx];

            #[allow(clippy::needless_range_loop)]
            for t in t_start..t_end {
                let tok_id = input.token_ids[t];
                if tok_id == pad_id {
                    val_dst[t] = 0;
                    continue;
                }
                val_dst[t] = 1;

                let mut rolling = 0i64;
                for shift in 0..self.max_ngram_size {
                    let id = if t >= t_start + shift {
                        input.token_ids[t - shift]
                    } else {
                        let col = (self.max_ngram_size - 1) + (t - t_start) - shift;
                        hist[col.min(1)]
                    };
                    let mapped = if id >= 0 && id < map_len {
                        self.token_map[id as usize] as i64
                    } else {
                        pad_mapped
                    };
                    rolling ^= mapped.wrapping_mul(self.multipliers[shift]);

                    if shift > 0 {
                        let c_lo = (shift - 1) * self.heads_per_order;
                        let c_hi = shift * self.heads_per_order;
                        for col in c_lo..c_hi {
                            if col >= self.head_start && col < self.head_start + lh {
                                let local_h = col - self.head_start;
                                let p = self.primes[col];
                                let rem = rolling.rem_euclid(p);
                                let global_idx = rem + self.offsets[col];
                                let local_idx = global_idx - self.vocab_start;
                                let row_id = t * lh + local_h;
                                if local_idx >= 0 && (local_idx as usize) < self.local_rows {
                                    let li = local_idx as usize;
                                    own_dst[row_id] = 1;
                                    raw_dst[row_id * hd..(row_id + 1) * hd]
                                        .copy_from_slice(&self.weights_fp8[li * hd..(li + 1) * hd]);
                                    sc_dst[row_id * 2..(row_id + 1) * 2]
                                        .copy_from_slice(&self.scales_bf16[li * 2..(li + 1) * 2]);
                                }
                            }
                        }
                    }
                }
            }

            // Update lookback history for next step
            if t_end > t_start {
                let len = t_end - t_start;
                if len >= 2 {
                    self.slot_history[slot_idx] =
                        [input.token_ids[t_end - 2], input.token_ids[t_end - 1]];
                } else {
                    self.slot_history[slot_idx] = [hist[1], input.token_ids[t_end - 1]];
                }
            }
        }

        num_tokens
    }

    pub(super) fn upload_prepared(
        &self,
        num_tokens: usize,
        d_raw: DeviceMutPtr,
        d_scales: DeviceMutPtr,
        d_owned: DeviceMutPtr,
        d_valid: DeviceMutPtr,
        stream: OnecatStream,
    ) -> Result<()> {
        if num_tokens == 0 {
            return Ok(());
        }
        let rows = num_tokens * self.local_heads;
        let hd = self.head_dim;
        onecat_ops::mem::memcpy_h2d_raw_bytes(d_raw, &self.h_raw.as_slice()[..rows * hd], stream)?;
        onecat_ops::mem::memcpy_h2d_raw_bytes(
            d_scales,
            &self.h_scales.as_slice()[..rows * 2],
            stream,
        )?;
        onecat_ops::mem::memcpy_h2d_raw_bytes(d_owned, &self.h_owned.as_slice()[..rows], stream)?;
        onecat_ops::mem::memcpy_h2d_raw_bytes(
            d_valid,
            &self.h_valid.as_slice()[..num_tokens],
            stream,
        )?;
        Ok(())
    }

    pub(super) fn prepare_dummy_capture(
        &mut self,
        bucket_size: usize,
        d_owned: DeviceMutPtr,
        d_valid: DeviceMutPtr,
        stream: OnecatStream,
    ) -> Result<()> {
        let rows = bucket_size * self.local_heads;
        self.h_owned.as_mut_slice()[..rows].fill(0);
        self.h_valid.as_mut_slice()[..bucket_size].fill(0);
        onecat_ops::mem::memcpy_h2d_raw_bytes(d_owned, &self.h_owned.as_slice()[..rows], stream)?;
        onecat_ops::mem::memcpy_h2d_raw_bytes(
            d_valid,
            &self.h_valid.as_slice()[..bucket_size],
            stream,
        )?;
        Ok(())
    }

    pub(super) fn snapshot_slots(&self, slots: &[usize]) -> Vec<(usize, [i32; 2])> {
        let cap = self.slot_history.len().saturating_sub(1);
        slots
            .iter()
            .map(|&s| {
                let idx = s.min(cap);
                (idx, self.slot_history[idx])
            })
            .collect()
    }

    pub(super) fn restore_and_advance_slot(
        &mut self,
        slot_idx: usize,
        old_hist: [i32; 2],
        accepted_tokens: &[i32],
    ) {
        if slot_idx >= self.slot_history.len() {
            return;
        }
        let mut h = old_hist;
        for &tok in accepted_tokens {
            h = [h[1], tok];
        }
        self.slot_history[slot_idx] = h;
    }

    pub(super) fn prepare_verify_host(
        &mut self,
        slots: &[usize],
        seq_tokens: &[Vec<i32>],
    ) -> usize {
        let total: usize = seq_tokens.iter().map(Vec::len).sum();
        if total == 0 {
            return 0;
        }
        let pad_id = self.pad_token_id;
        let pad_mapped = self.token_map.get(pad_id as usize).copied().unwrap_or(0) as i64;
        let map_len = self.token_map.len() as i32;
        let hd = self.head_dim;
        let lh = self.local_heads;
        let cap = self.slot_history.len().saturating_sub(1);

        let raw_dst = self.h_raw.as_mut_slice();
        let sc_dst = self.h_scales.as_mut_slice();
        let own_dst = self.h_owned.as_mut_slice();
        let val_dst = self.h_valid.as_mut_slice();
        val_dst[..total].fill(0);
        own_dst[..total * lh].fill(0);

        let mut t_cur = 0usize;
        for (seq, toks) in seq_tokens.iter().enumerate() {
            let slot_idx = slots.get(seq).copied().unwrap_or(seq).min(cap);
            let hist = self.slot_history[slot_idx];
            for (local_t, &tok_id) in toks.iter().enumerate() {
                let t = t_cur + local_t;
                if tok_id == pad_id {
                    val_dst[t] = 0;
                    continue;
                }
                val_dst[t] = 1;
                let mut rolling = 0i64;
                for shift in 0..self.max_ngram_size {
                    let id = if local_t >= shift {
                        toks[local_t - shift]
                    } else {
                        let col = (self.max_ngram_size - 1) + local_t - shift;
                        hist[col.min(1)]
                    };
                    let mapped = if id >= 0 && id < map_len {
                        self.token_map[id as usize] as i64
                    } else {
                        pad_mapped
                    };
                    rolling ^= mapped.wrapping_mul(self.multipliers[shift]);
                    if shift > 0 {
                        let c_lo = (shift - 1) * self.heads_per_order;
                        let c_hi = shift * self.heads_per_order;
                        for col in c_lo..c_hi {
                            if col >= self.head_start && col < self.head_start + lh {
                                let local_h = col - self.head_start;
                                let p = self.primes[col];
                                let global_idx = rolling.rem_euclid(p) + self.offsets[col];
                                let local_idx = global_idx - self.vocab_start;
                                let row_id = t * lh + local_h;
                                if local_idx >= 0 && (local_idx as usize) < self.local_rows {
                                    let li = local_idx as usize;
                                    own_dst[row_id] = 1;
                                    raw_dst[row_id * hd..(row_id + 1) * hd]
                                        .copy_from_slice(&self.weights_fp8[li * hd..(li + 1) * hd]);
                                    sc_dst[row_id * 2..(row_id + 1) * 2]
                                        .copy_from_slice(&self.scales_bf16[li * 2..(li + 1) * 2]);
                                }
                            }
                        }
                    }
                }
            }
            t_cur += toks.len();
        }
        total
    }
}

#[allow(clippy::too_many_arguments)]
pub(super) fn stage_engram_step_parallel(
    channels: &mut [Hy4EngramChannel],
    input: &StepInput,
    padded_tokens: usize,
    d_raw: &[DeviceBuffer],
    d_scales: &[DeviceBuffer],
    d_owned: &[DeviceBuffer],
    d_valid: &[DeviceBuffer],
    stream: OnecatStream,
) -> Result<()> {
    let num_tokens = padded_tokens.max(input.num_tokens.max(0) as usize);
    if channels.is_empty() || num_tokens == 0 {
        return Ok(());
    }
    if channels.len() > 1 {
        std::thread::scope(|scope| {
            for ch in channels.iter_mut() {
                scope.spawn(move || {
                    let _ = ch.prepare_step_host(input, padded_tokens);
                });
            }
        });
    } else {
        channels[0].prepare_step_host(input, padded_tokens);
    }
    for (i, ch) in channels.iter().enumerate() {
        ch.upload_prepared(
            num_tokens,
            DeviceMutPtr::from_buf(&d_raw[i]),
            DeviceMutPtr::from_buf(&d_scales[i]),
            DeviceMutPtr::from_buf(&d_owned[i]),
            DeviceMutPtr::from_buf(&d_valid[i]),
            stream,
        )?;
    }
    Ok(())
}

pub(super) type EngramChannelSnap = Vec<(usize, [i32; 2])>;

#[allow(clippy::too_many_arguments)]
pub(super) fn stage_engram_verify_parallel(
    channels: &mut [Hy4EngramChannel],
    slots: &[usize],
    seq_tokens: &[Vec<i32>],
    d_raw: &[DeviceBuffer],
    d_scales: &[DeviceBuffer],
    d_owned: &[DeviceBuffer],
    d_valid: &[DeviceBuffer],
    stream: OnecatStream,
) -> Result<Vec<EngramChannelSnap>> {
    let mut snaps = Vec::with_capacity(channels.len());
    for ch in channels.iter() {
        snaps.push(ch.snapshot_slots(slots));
    }
    let total: usize = seq_tokens.iter().map(Vec::len).sum();
    if channels.is_empty() || total == 0 {
        return Ok(snaps);
    }
    if channels.len() > 1 {
        std::thread::scope(|scope| {
            for ch in channels.iter_mut() {
                scope.spawn(move || {
                    let _ = ch.prepare_verify_host(slots, seq_tokens);
                });
            }
        });
    } else {
        channels[0].prepare_verify_host(slots, seq_tokens);
    }
    for (i, ch) in channels.iter().enumerate() {
        ch.upload_prepared(
            total,
            DeviceMutPtr::from_buf(&d_raw[i]),
            DeviceMutPtr::from_buf(&d_scales[i]),
            DeviceMutPtr::from_buf(&d_owned[i]),
            DeviceMutPtr::from_buf(&d_valid[i]),
            stream,
        )?;
    }
    Ok(snaps)
}

#[cfg(test)]
mod tests {
    use super::compute_engram_multipliers;

    #[test]
    fn numpy_pcg64_multipliers_match_python_bit_for_bit() {
        assert_eq!(
            compute_engram_multipliers(0, 2, 120832, 3),
            vec![62742304940187, 30423196829293, 18572685455693]
        );
        assert_eq!(
            compute_engram_multipliers(0, 12, 120832, 3),
            vec![14914883044181, 34286046113571, 64984968118255]
        );
        assert_eq!(
            compute_engram_multipliers(0, 22, 120832, 3),
            vec![55936119470901, 16503611365097, 42923563806405]
        );
        assert_eq!(
            compute_engram_multipliers(0, 32, 120832, 3),
            vec![22327550282255, 12835476264597, 17227194522967]
        );
    }
}
