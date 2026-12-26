// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Minimal GLP v3 (GGUF Layer Projection) loader and device state for Mistral 5.
// Zero `unsafe`, zero `.unwrap()`, opt-in via `ONECAT_GLP_VECTOR=<path.gguf>`.

use std::collections::HashMap;
use std::path::Path;

use anyhow::{Context, Result, bail, ensure};
use onecat_ops::{DeviceBuffer, DevicePtr, Session};

/// Device-resident orthonormal GLP v3 basis vectors plus a live scalar `alpha` device word.
pub(super) struct GlpSteering {
    d_vecs: DeviceBuffer,
    d_alpha: DeviceBuffer,
    layer_offsets: HashMap<usize, usize>,
    pub(super) rank: i32,
}

fn rd_u32(buf: &[u8], pos: &mut usize) -> Result<u32> {
    let end = pos.checked_add(4).context("GGUF u32 overflow")?;
    let bytes: [u8; 4] = buf
        .get(*pos..end)
        .context("GGUF truncated u32")?
        .try_into()
        .context("GGUF bad u32 slice")?;
    *pos = end;
    Ok(u32::from_le_bytes(bytes))
}

fn rd_u64(buf: &[u8], pos: &mut usize) -> Result<u64> {
    let end = pos.checked_add(8).context("GGUF u64 overflow")?;
    let bytes: [u8; 8] = buf
        .get(*pos..end)
        .context("GGUF truncated u64")?
        .try_into()
        .context("GGUF bad u64 slice")?;
    *pos = end;
    Ok(u64::from_le_bytes(bytes))
}

fn rd_str(buf: &[u8], pos: &mut usize) -> Result<String> {
    let len = usize::try_from(rd_u64(buf, pos)?).context("GGUF string length overflow")?;
    let end = pos.checked_add(len).context("GGUF string overflow")?;
    let slice = buf.get(*pos..end).context("GGUF truncated string")?;
    *pos = end;
    std::str::from_utf8(slice)
        .map(str::to_owned)
        .context("GGUF invalid UTF-8 string")
}

fn skip_val(buf: &[u8], pos: &mut usize, vtype: u32) -> Result<()> {
    match vtype {
        0 | 1 | 7 => *pos = pos.checked_add(1).context("GGUF val overflow")?,
        2 | 3 => *pos = pos.checked_add(2).context("GGUF val overflow")?,
        4..=6 => *pos = pos.checked_add(4).context("GGUF val overflow")?,
        10..=12 => *pos = pos.checked_add(8).context("GGUF val overflow")?,
        8 => {
            let _ = rd_str(buf, pos)?;
        }
        9 => {
            let et = rd_u32(buf, pos)?;
            let cnt = rd_u64(buf, pos)?;
            for _ in 0..cnt {
                skip_val(buf, pos, et)?;
            }
        }
        other => bail!("GGUF unsupported metadata value type {other}"),
    }
    Ok(())
}

fn parse_direction_key(name: &str) -> Option<(usize, usize)> {
    let rest = name.strip_prefix("direction.")?;
    let mut parts = rest.split('.');
    let layer = parts.next()?.parse::<usize>().ok()?;
    let rank_idx = match parts.next() {
        None => 0usize,
        Some(r) => r.parse::<usize>().ok()?,
    };
    if parts.next().is_some() {
        return None;
    }
    Some((layer, rank_idx))
}

impl GlpSteering {
    /// Loads a GLP v3 GGUF control vector when `ONECAT_GLP_VECTOR` is set.
    /// Initial strength is read from `ONECAT_GLP_ALPHA` (defaults to `0.0`).
    pub(super) fn from_env(
        sess: &Session,
        expected_hidden: usize,
        num_blocks: usize,
    ) -> Result<Option<Self>> {
        let Ok(path_str) = std::env::var("ONECAT_GLP_VECTOR") else {
            return Ok(None);
        };
        let path_str = path_str.trim();
        if path_str.is_empty() {
            return Ok(None);
        }
        let alpha: f32 = std::env::var("ONECAT_GLP_ALPHA")
            .ok()
            .and_then(|s| s.trim().parse::<f32>().ok())
            .unwrap_or(0.0);
        Self::load_gguf(
            Path::new(path_str),
            sess,
            expected_hidden,
            num_blocks,
            alpha,
        )
        .map(Some)
    }

    fn load_gguf(
        path: &Path,
        sess: &Session,
        expected_hidden: usize,
        num_blocks: usize,
        alpha: f32,
    ) -> Result<Self> {
        let raw = std::fs::read(path)
            .with_context(|| format!("failed to read GLP GGUF {}", path.display()))?;
        ensure!(
            raw.get(0..4) == Some(b"GGUF"),
            "not a GGUF file: {}",
            path.display()
        );
        let mut pos = 4usize;
        let ver = rd_u32(&raw, &mut pos)?;
        ensure!(ver == 2 || ver == 3, "unsupported GGUF version {ver}");
        let n_tensors = rd_u64(&raw, &mut pos)?;
        let n_kv = rd_u64(&raw, &mut pos)?;
        let mut alignment = 32usize;
        let mut glp_rank: Option<usize> = None;
        for _ in 0..n_kv {
            let key = rd_str(&raw, &mut pos)?;
            let vtype = rd_u32(&raw, &mut pos)?;
            if key == "general.alignment" && vtype == 4 {
                alignment = rd_u32(&raw, &mut pos)? as usize;
            } else if key == "glp.rank" && (vtype == 4 || vtype == 5) {
                glp_rank = Some(rd_u32(&raw, &mut pos)? as usize);
            } else if key == "glp.rank" && vtype == 10 {
                glp_rank = Some(rd_u64(&raw, &mut pos)? as usize);
            } else if key == "glp.mode" && vtype == 8 {
                let mode = rd_str(&raw, &mut pos)?;
                ensure!(
                    mode == "project",
                    "GLP loader only supports mode='project' (got '{mode}')"
                );
            } else {
                skip_val(&raw, &mut pos, vtype)?;
            }
        }
        let mut entries: Vec<(usize, usize, u64)> = Vec::new();
        let mut max_rank_idx = 0usize;
        for _ in 0..n_tensors {
            let name = rd_str(&raw, &mut pos)?;
            let ndims = rd_u32(&raw, &mut pos)?;
            let mut dims = Vec::with_capacity(ndims as usize);
            for _ in 0..ndims {
                dims.push(rd_u64(&raw, &mut pos)? as usize);
            }
            let ttype = rd_u32(&raw, &mut pos)?;
            let off = rd_u64(&raw, &mut pos)?;
            let (layer, r_idx) = parse_direction_key(&name)
                .with_context(|| format!("unexpected GLP tensor name '{name}'"))?;
            ensure!(
                ttype == 0 && dims.as_slice() == [expected_hidden],
                "tensor '{name}' must be FP32 [{expected_hidden}], got type={ttype} dims={dims:?}"
            );
            ensure!(
                layer < num_blocks,
                "GLP layer {layer} out of bounds for {num_blocks} blocks"
            );
            max_rank_idx = max_rank_idx.max(r_idx);
            entries.push((layer, r_idx, off));
        }
        let rank = glp_rank.unwrap_or(max_rank_idx + 1);
        ensure!(
            (1..=8).contains(&rank),
            "unsupported GLP rank {rank} (expected 1..=8)"
        );
        let align = alignment.max(1);
        let data_off = pos.div_ceil(align) * align;
        let vec_bytes = expected_hidden * 4;
        let mut layers: Vec<usize> = entries.iter().map(|e| e.0).collect();
        layers.sort_unstable();
        layers.dedup();
        let mut layer_offsets = HashMap::with_capacity(layers.len());
        let mut packed = vec![0u8; layers.len() * rank * vec_bytes];
        for (idx, &layer) in layers.iter().enumerate() {
            layer_offsets.insert(layer, idx * rank * vec_bytes);
        }
        for (layer, r_idx, off) in entries {
            ensure!(r_idx < rank, "GLP tensor rank index {r_idx} >= rank {rank}");
            let base = layer_offsets[&layer] + r_idx * vec_bytes;
            let src_start = data_off
                .checked_add(usize::try_from(off).context("GGUF offset overflow")?)
                .context("GGUF data offset overflow")?;
            let src_end = src_start
                .checked_add(vec_bytes)
                .context("GGUF tensor end overflow")?;
            let src = raw
                .get(src_start..src_end)
                .with_context(|| format!("GLP tensor truncated at layer {layer} rank {r_idx}"))?;
            packed[base..base + vec_bytes].copy_from_slice(src);
        }
        let stream = sess.compute_stream();
        let d_vecs = sess.alloc_buffer(packed.len())?;
        d_vecs.copy_from_host_slice(&packed, stream)?;
        let d_alpha = sess.alloc_buffer(4)?;
        d_alpha.copy_from_host_slice(&alpha.to_le_bytes(), stream)?;
        onecat_ops::mem::stream_sync(stream)?;
        tracing::info!(
            path = %path.display(),
            layers = layers.len(),
            rank,
            hidden_size = expected_hidden,
            alpha,
            bytes = packed.len(),
            "loaded GLP v3 projective steering vectors (wide-residual read before RMSNorm)"
        );
        Ok(Self {
            d_vecs,
            d_alpha,
            layer_offsets,
            rank: rank as i32,
        })
    }

    #[inline]
    pub(super) fn layer_vecs(&self, layer_idx: usize) -> Option<DevicePtr> {
        let &off = self.layer_offsets.get(&layer_idx)?;
        Some(DevicePtr::from_raw(
            self.d_vecs.as_ptr().wrapping_byte_add(off),
        ))
    }

    #[inline]
    pub(super) fn alpha_ptr(&self) -> DevicePtr {
        DevicePtr::from_buf(&self.d_alpha)
    }
}
