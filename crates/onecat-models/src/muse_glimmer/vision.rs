// SPDX-License-Identifier: Apache-2.0
// Muse-Glimmer 1.5 pictures: the vision sidecar arena, staging of a prefill step's pictures, the
// SM70 tower (`onecat_vision::muse_glimmer_vit`) on cache misses, and the scatter of the projected
// embeddings over the `<|patch|>` rows after the weightless embedding norm.
//
// On when the pack directory holds `vision_tp{N}/` and `ONECAT_VISION` is not `0` / `off`; the
// sidecar is made at start by the CLI (`ensure_muse_glimmer_vision_pack`) when vision is on.

use std::path::{Path, PathBuf};

use anyhow::{Result, anyhow, bail};
use onecat_ops::mem as ops_mem;
use onecat_ops::vision as ops_vision;
use onecat_ops::{Comm, DeviceBuffer, DeviceMutPtr, DevicePtr, OnecatStream, Session};
use onecat_vision::muse_glimmer_vit::{MuseGlimmerVisionTower, MuseGlimmerVisionWorkspace};
use onecat_weights::pack_muse_glimmer_vision::{
    MuseGlimmerVisionMeta, muse_glimmer_vision_dir, parse_muse_glimmer_vision_meta,
    vision_switched_on,
};
use onecat_weights::{LoadOptions, OnecwFile, WeightArena};
use tracing::{info, warn};

use crate::blocks::vision_bridge::{VisionCacheKey, VisionEmbedCache};
use crate::{StepInput, VisionStepInput};

use onecat_vision::muse_glimmer_vit::muse_glimmer_max_image_tokens as max_image_tokens;

fn picture_key(
    vi: &VisionStepInput,
    num_tokens: i32,
    cell: usize,
    limit: usize,
) -> Result<Option<VisionCacheKey>> {
    if !vi.video_frames.is_empty() {
        bail!("Muse-Glimmer vision on 1Cat V2 takes pictures, not video");
    }
    if !vi
        .step_token_positions
        .iter()
        .any(|&p| (0..num_tokens).contains(&p))
    {
        return Ok(None);
    }
    let img = &vi.image;
    if cell == 0 || !img.height.is_multiple_of(cell) || !img.width.is_multiple_of(cell) {
        bail!(
            "Muse-Glimmer picture {}x{} is not a multiple of {cell}",
            img.height,
            img.width
        );
    }
    let (mh, mw) = (img.height / cell, img.width / cell);
    let tokens = mh
        .checked_mul(mw)
        .ok_or_else(|| anyhow!("Muse-Glimmer picture size overflow"))?;
    if tokens > limit {
        bail!("Muse-Glimmer picture has {tokens} merged tokens, maximum is {limit}");
    }
    if vi.step_token_positions.len() != tokens {
        bail!(
            "Muse-Glimmer picture has {} prompt rows for {tokens} merged tokens",
            vi.step_token_positions.len()
        );
    }
    Ok(Some(VisionCacheKey {
        content_hash: vi.content_hash,
        grid_thw: [1, mh as i32, mw as i32],
    }))
}

struct LoadedVisionTower {
    arena: WeightArena,
    tower: MuseGlimmerVisionTower,
    ws: MuseGlimmerVisionWorkspace,
}

pub(super) struct MuseGlimmerVisionState {
    loaded: Option<LoadedVisionTower>,
    on_demand: bool,
    vision_dir: PathBuf,
    rank: usize,
    tp: usize,
    meta: MuseGlimmerVisionMeta,
    max_tokens: usize,
    weight_bytes: usize,
    cache: VisionEmbedCache,
    pending: Vec<(VisionStepInput, VisionCacheKey)>,
    d_embeds: Option<DeviceBuffer>,
    cap_embeds: usize,
    d_pos: Option<DeviceBuffer>,
    cap_pos: usize,
    dump_dir: Option<String>,
}

impl LoadedVisionTower {
    fn open(
        sess: &Session,
        dir: &Path,
        rank: usize,
        tp: usize,
        stream: OnecatStream,
    ) -> Result<Self> {
        let arena = WeightArena::load_rank(sess, None, dir, rank, tp, &LoadOptions::default())?;
        let tower = MuseGlimmerVisionTower::from_arena(&arena, rank, tp, stream)?;
        Ok(Self {
            arena,
            tower,
            ws: MuseGlimmerVisionWorkspace::default(),
        })
    }
}

impl MuseGlimmerVisionState {
    /// Loads the sidecar when vision is on and it exists. Returns the state, the bytes the KV
    /// budget must leave for its scratch, and the sidecar's weight bytes.
    pub(super) fn load(
        sess: &Session,
        pack_dir: &Path,
        rank: usize,
        tp: usize,
        on_demand: bool,
        stream: OnecatStream,
    ) -> Result<Option<(Self, usize, usize)>> {
        if !vision_switched_on() {
            if rank == 0 {
                info!("Muse-Glimmer vision off (ONECAT_VISION)");
            }
            return Ok(None);
        }
        let dir = muse_glimmer_vision_dir(pack_dir, tp);
        if !dir.join(format!("rank{rank}.1cw")).is_file() {
            if rank == 0 {
                warn!(dir = %dir.display(), "Muse-Glimmer vision sidecar not found; pictures are refused");
            }
            return Ok(None);
        }
        let dump_dir = std::env::var("ONECAT_GLIMMER_VISION_DUMP")
            .ok()
            .filter(|_| rank == 0);
        // Only the manifest and small JSON tensor are read on the host in deferred mode.
        let (loaded, meta, weight_bytes) = if on_demand {
            let shard = OnecwFile::open(&dir.join(format!("rank{rank}.1cw")))?;
            let bytes = shard
                .read_tensor_bytes("mgv.meta_json")?
                .ok_or_else(|| anyhow!("missing Muse-Glimmer vision metadata on rank {rank}"))?;
            (
                None,
                parse_muse_glimmer_vision_meta(&bytes)?,
                usize::try_from(shard.manifest().arena_bytes)?,
            )
        } else {
            let loaded = LoadedVisionTower::open(sess, &dir, rank, tp, stream)?;
            let meta = loaded.tower.meta.clone();
            let bytes = loaded.arena.arena_bytes();
            (Some(loaded), meta, bytes)
        };
        if meta.tp_size != tp
            || tp == 0
            || meta.merge_size == 0
            || meta.patch_size == 0
            || meta.text_hidden_size == 0
        {
            bail!("invalid Muse-Glimmer vision sidecar dimensions for tp {tp}");
        }
        let max_tokens = max_image_tokens();
        let rows = max_tokens * meta.merge_size * meta.merge_size;
        // Include the cached FP16 scatter buffer, positions and small indexing buffers.
        let staging = max_tokens * (meta.text_hidden_size * 2 + 4) + rows * 8 + 16;
        let ws_bytes =
            MuseGlimmerVisionWorkspace::bytes_for_meta(&meta, rows) + staging.max(64 << 20);
        if rank == 0 {
            info!(
                weights_mib = weight_bytes >> 20,
                scratch_mib = ws_bytes >> 20,
                max_image_tokens = max_tokens,
                on_demand,
                "Muse-Glimmer vision on"
            );
        }
        Ok(Some((
            Self {
                loaded,
                on_demand,
                vision_dir: dir,
                rank,
                tp,
                meta,
                max_tokens,
                weight_bytes,
                cache: VisionEmbedCache::default(),
                pending: Vec::new(),
                d_embeds: None,
                cap_embeds: 0,
                d_pos: None,
                cap_pos: 0,
                dump_dir,
            },
            ws_bytes,
            weight_bytes,
        )))
    }

    pub(super) fn stage_and_ensure(
        &mut self,
        sess: &Session,
        input: &StepInput,
        stream: OnecatStream,
    ) -> Result<()> {
        self.clear_pending();
        if input.is_pure_decode || input.vision_inputs.is_empty() {
            return Ok(());
        }
        let result = self.prepare_pictures(sess, &input.vision_inputs, input.num_tokens, stream);
        if result.is_err() {
            self.clear_pending();
        }
        result
    }

    fn prepare_pictures(
        &mut self,
        sess: &Session,
        inputs: &[VisionStepInput],
        num_tokens: i32,
        stream: OnecatStream,
    ) -> Result<()> {
        let th = self.meta.text_hidden_size;
        let cell = self.meta.patch_size * self.meta.merge_size;
        let mut peak = 0;
        let mut needs_tower = false;
        for vi in inputs {
            let Some(key) = picture_key(vi, num_tokens, cell, self.max_tokens)? else {
                continue;
            };
            let tokens = vi.step_token_positions.len();
            peak = peak.max(tokens);
            needs_tower |= !self.cache.contains_exact(key, tokens * th);
            self.pending.push((vi.clone(), key));
        }
        if peak == 0 {
            return Ok(());
        }
        if peak > self.cap_pos {
            self.d_pos = Some(sess.alloc_buffer(peak * 4)?);
            self.cap_pos = peak;
        }
        if peak * th > self.cap_embeds {
            self.d_embeds = Some(sess.alloc_buffer(peak * th * 2)?);
            self.cap_embeds = peak * th;
        }
        if needs_tower {
            if self.loaded.is_none() {
                let t0 = std::time::Instant::now();
                let loaded =
                    LoadedVisionTower::open(sess, &self.vision_dir, self.rank, self.tp, stream)?;
                if loaded.tower.meta != self.meta || loaded.arena.arena_bytes() != self.weight_bytes
                {
                    bail!("Muse-Glimmer vision sidecar changed after KV sizing");
                }
                self.loaded = Some(loaded);
                if self.rank == 0 {
                    info!(
                        load_ms = t0.elapsed().as_secs_f64() * 1000.0,
                        "Muse-Glimmer vision loaded on-demand"
                    );
                }
            }
            let loaded = self
                .loaded
                .as_mut()
                .ok_or_else(|| anyhow!("Muse-Glimmer vision tower not loaded"))?;
            // An earlier miss may evict a later hit. Size for all pictures in this step.
            let mut max_windows = 0;
            for (vi, _) in &self.pending {
                let (_, _, windows) = loaded
                    .tower
                    .dims_for_image(vi.image.height, vi.image.width)
                    .ok_or_else(|| anyhow!("invalid Muse-Glimmer picture dimensions"))?;
                max_windows = max_windows.max(windows);
            }
            let rows = peak * self.meta.merge_size * self.meta.merge_size;
            loaded
                .ws
                .ensure_for_dims(sess, &loaded.tower, rows, peak, max_windows)?;
        }
        Ok(())
    }

    pub(super) fn clear_pending(&mut self) {
        self.pending.clear();
        if self.on_demand {
            self.loaded = None;
            self.d_embeds = None;
            self.cap_embeds = 0;
            self.d_pos = None;
            self.cap_pos = 0;
        }
    }

    /// Encodes the staged pictures that touch this step (cache misses only) and writes their
    /// embeddings over the `<|patch|>` rows of `d_rows` (`[num_tokens, text_hidden]` FP16).
    pub(super) fn encode_and_scatter(
        &mut self,
        sess: &Session,
        comm: Option<&Comm>,
        d_rows: DeviceMutPtr,
        num_tokens: i32,
        stream: OnecatStream,
    ) -> Result<()> {
        if self.pending.is_empty() || num_tokens <= 0 {
            return Ok(());
        }
        let res = self.encode_and_scatter_inner(sess, comm, d_rows, num_tokens, stream);
        if self.on_demand {
            // A failed encode can still have work in flight. Release hit-only staging too.
            let sync = if res.is_err() {
                ops_mem::stream_sync(stream)
            } else {
                Ok(())
            };
            let unloaded = self.loaded.is_some();
            self.clear_pending();
            if unloaded && self.rank == 0 {
                info!("Muse-Glimmer vision unloaded after on-demand encode");
            }
            res?;
            return sync;
        }
        res
    }

    fn encode_and_scatter_inner(
        &mut self,
        sess: &Session,
        comm: Option<&Comm>,
        d_rows: DeviceMutPtr,
        num_tokens: i32,
        stream: OnecatStream,
    ) -> Result<()> {
        let pending = std::mem::take(&mut self.pending);
        let th = self.meta.text_hidden_size;
        let ms = self.meta.merge_size;
        for (vi, key) in pending {
            let img = vi.image.as_ref();
            let tokens = vi.step_token_positions.len();
            let [_, mh, mw] = key.grid_thw.map(|v| v as usize);
            let cached = self.cache.get(key).filter(|c| c.len() == tokens * th);
            let src = if let Some(host) = cached {
                let d = self
                    .d_embeds
                    .as_ref()
                    .ok_or_else(|| anyhow!("vision embeds buffer missing"))?;
                d.copy_from_host_slice(host, stream)?;
                DevicePtr::from_buf(d)
            } else {
                let t0 = std::time::Instant::now();
                let loaded = self
                    .loaded
                    .as_mut()
                    .ok_or_else(|| anyhow!("Muse-Glimmer vision tower not loaded"))?;
                let (out, produced) =
                    loaded
                        .tower
                        .encode(sess, comm, &mut loaded.ws, img, stream)?;
                if produced != tokens {
                    bail!("Muse-Glimmer tower gave {produced} tokens for {tokens}");
                }
                let rank = loaded.tower.rank;
                if self.cache.max_entries() > 0 || self.dump_dir.is_some() {
                    let mut host = vec![0u16; tokens * th];
                    ops_mem::memcpy_d2h_slice_async(&mut host, out, stream)?;
                    ops_mem::stream_sync(stream)?;
                    if rank == 0 {
                        let bad = host.iter().filter(|&&b| (b & 0x7C00) == 0x7C00).count();
                        info!(
                            grid = format!("{}x{}", mh * ms, mw * ms),
                            tokens,
                            ms = t0.elapsed().as_secs_f64() * 1000.0,
                            non_finite = bad,
                            "Muse-Glimmer picture encoded"
                        );
                    }
                    if let Some(dir) = &self.dump_dir {
                        let path = format!("{dir}/mgv_{:016x}_{}x{}.f16", vi.content_hash, mh, mw);
                        let bytes: Vec<u8> = host.iter().flat_map(|v| v.to_le_bytes()).collect();
                        if let Err(e) = std::fs::write(&path, bytes) {
                            warn!(error = %e, path, "vision dump failed");
                        }
                    }
                    if tokens * th * 2 <= self.cache.max_bytes() {
                        self.cache.insert(key, tokens, th, host);
                    }
                }
                out
            };
            let pos = self
                .d_pos
                .as_ref()
                .ok_or_else(|| anyhow!("vision positions buffer missing"))?;
            pos.copy_from_host_slice(&vi.step_token_positions, stream)?;
            ops_vision::scatter_embed_fp16(
                src,
                DevicePtr::from_buf(pos),
                d_rows,
                tokens as i32,
                num_tokens,
                th as i32,
                stream,
            )?;
            // The next picture may overwrite the tower's output or the position list.
            ops_mem::stream_sync(stream)?;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use onecat_vision::RgbImage;
    use std::sync::Arc;

    fn picture() -> VisionStepInput {
        VisionStepInput {
            image: Arc::new(RgbImage {
                width: 64,
                height: 32,
                data: vec![0; 64 * 32 * 3],
            }),
            video_frames: Vec::new(),
            content_hash: 42,
            grid_thw: None,
            step_token_positions: vec![-1, -1],
            precomputed_embeds_fp16: None,
        }
    }

    #[test]
    fn first_chunk_before_image_skips_tower_then_reuses_full_grid() -> Result<()> {
        let mut vi = picture();
        assert_eq!(picture_key(&vi, 64, 32, 2)?, None);
        vi.step_token_positions = vec![64, 65];
        assert_eq!(picture_key(&vi, 64, 32, 2)?, None);
        vi.step_token_positions = vec![63, -1];
        let key = picture_key(&vi, 64, 32, 2)?.unwrap();
        assert_eq!(key.grid_thw, [1, 1, 2]);
        let mut cache = VisionEmbedCache::default();
        assert!(!cache.contains_exact(key, 8));
        assert!(cache.insert(key, 2, 4, vec![0; 8]));
        vi.step_token_positions = vec![-1, 0];
        let next = picture_key(&vi, 64, 32, 2)?.unwrap();
        assert!(cache.contains_exact(next, 8));
        assert!(!cache.contains_exact(next, 4));
        assert_eq!((cache.cache_hits(), cache.cache_misses()), (0, 0));
        Ok(())
    }

    #[test]
    fn first_video_returns_unsupported_media_error_without_a_tower() {
        let mut vi = picture();
        vi.video_frames.push(vi.image.clone());
        assert!(
            picture_key(&vi, 64, 32, 2)
                .unwrap_err()
                .to_string()
                .contains("not video")
        );
    }

    #[test]
    fn reject_rows_beyond_reserved_image_capacity() {
        let mut vi = picture();
        vi.step_token_positions = vec![1, 2];
        assert!(picture_key(&vi, 64, 32, 1).is_err());
        vi.step_token_positions.pop();
        assert!(picture_key(&vi, 64, 32, 2).is_err());
    }
}
