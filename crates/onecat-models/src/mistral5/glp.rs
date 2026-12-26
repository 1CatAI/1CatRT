// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Minimal GLP v3 (GGUF Layer Projection) loader and device state for Mistral 5.
// Zero `unsafe`, zero `.unwrap()`, opt-in via `ONECAT_GLP_VECTOR=<path.gguf>`.

use std::collections::{HashMap, HashSet};
use std::path::Path;

use anyhow::{Context, Result, bail, ensure};
use onecat_ops::{DeviceBuffer, DevicePtr, Session};

const MAX_GLP_FILE_BYTES: u64 = 64 * 1024 * 1024;
const MAX_GLP_ALIGNMENT: usize = 4096;
const MAX_GLP_RANK: usize = 8;

/// Device-resident orthonormal GLP v3 basis vectors plus a live scalar `alpha` device word.
pub(super) struct GlpSteering {
    d_vecs: DeviceBuffer,
    d_alpha: DeviceBuffer,
    layer_offsets: HashMap<usize, usize>,
    pub(super) rank: i32,
}

#[derive(Debug)]
struct ParsedGlp {
    packed: Vec<u8>,
    layer_offsets: HashMap<usize, usize>,
    num_layers: usize,
    rank: usize,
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

fn parse_alpha_env(val: Option<&str>) -> Result<f32> {
    let Some(raw) = val.map(str::trim).filter(|s| !s.is_empty()) else {
        return Ok(0.0);
    };
    let alpha: f32 = raw
        .parse()
        .with_context(|| format!("invalid ONECAT_GLP_ALPHA '{raw}'"))?;
    ensure!(
        alpha.is_finite(),
        "ONECAT_GLP_ALPHA must be finite (got '{raw}')"
    );
    Ok(alpha)
}

fn parse_gguf_bytes(raw: &[u8], expected_hidden: usize, num_blocks: usize) -> Result<ParsedGlp> {
    ensure!(expected_hidden > 0, "expected_hidden must be > 0");
    ensure!(
        raw.len() as u64 <= MAX_GLP_FILE_BYTES,
        "GLP GGUF exceeds {MAX_GLP_FILE_BYTES}-byte limit (got {} bytes)",
        raw.len()
    );
    ensure!(raw.get(0..4) == Some(b"GGUF"), "not a GGUF file");
    let mut pos = 4usize;
    let ver = rd_u32(raw, &mut pos)?;
    ensure!(ver == 2 || ver == 3, "unsupported GGUF version {ver}");
    let n_tensors = rd_u64(raw, &mut pos)?;
    let n_kv = rd_u64(raw, &mut pos)?;
    ensure!(n_tensors > 0, "GLP GGUF contains zero tensors");

    let mut alignment = 32usize;
    let mut glp_rank: Option<usize> = None;
    let mut glp_mode: Option<String> = None;
    for _ in 0..n_kv {
        let key = rd_str(raw, &mut pos)?;
        let vtype = rd_u32(raw, &mut pos)?;
        match key.as_str() {
            "general.alignment" => {
                ensure!(
                    vtype == 4,
                    "general.alignment must be u32 (got type {vtype})"
                );
                alignment = rd_u32(raw, &mut pos)? as usize;
                ensure!(
                    (1..=MAX_GLP_ALIGNMENT).contains(&alignment) && alignment.is_power_of_two(),
                    "invalid general.alignment {alignment}"
                );
            }
            "glp.rank" => {
                ensure!(glp_rank.is_none(), "duplicate glp.rank metadata key");
                let r = match vtype {
                    4 | 5 => rd_u32(raw, &mut pos)? as usize,
                    10 => usize::try_from(rd_u64(raw, &mut pos)?).context("glp.rank overflow")?,
                    other => bail!("glp.rank must be integer (got type {other})"),
                };
                glp_rank = Some(r);
            }
            "glp.mode" => {
                ensure!(glp_mode.is_none(), "duplicate glp.mode metadata key");
                ensure!(vtype == 8, "glp.mode must be string (got type {vtype})");
                glp_mode = Some(rd_str(raw, &mut pos)?);
            }
            _ => skip_val(raw, &mut pos, vtype)?,
        }
    }

    let mode = glp_mode.context("GLP GGUF missing required metadata key 'glp.mode'")?;
    ensure!(
        mode == "project",
        "GLP loader only supports mode='project' (got '{mode}')"
    );

    let mut entries: Vec<(usize, usize, u64)> = Vec::new();
    let mut seen: HashSet<(usize, usize)> = HashSet::new();
    let mut max_rank_idx = 0usize;
    let n_tensors_usize = usize::try_from(n_tensors).context("GGUF tensor count overflow")?;
    for _ in 0..n_tensors_usize {
        let name = rd_str(raw, &mut pos)?;
        let ndims = rd_u32(raw, &mut pos)?;
        let mut dims = Vec::with_capacity(ndims as usize);
        for _ in 0..ndims {
            dims.push(usize::try_from(rd_u64(raw, &mut pos)?).context("GGUF dim overflow")?);
        }
        let ttype = rd_u32(raw, &mut pos)?;
        let off = rd_u64(raw, &mut pos)?;
        let (layer, r_idx) = parse_direction_key(&name)
            .with_context(|| format!("unexpected GLP tensor name '{name}'"))?;
        ensure!(
            ttype == 0 && dims.as_slice() == [expected_hidden],
            "tensor '{name}' must be FP32 [{expected_hidden}], got type={ttype} dims={dims:?}"
        );
        ensure!(
            layer < num_blocks,
            "GLP layer {layer} out of bounds for {num_blocks} slots"
        );
        ensure!(
            seen.insert((layer, r_idx)),
            "duplicate GLP tensor slot layer={layer} rank={r_idx}"
        );
        max_rank_idx = max_rank_idx.max(r_idx);
        entries.push((layer, r_idx, off));
    }

    let rank = glp_rank.unwrap_or(max_rank_idx + 1);
    ensure!(
        (1..=MAX_GLP_RANK).contains(&rank),
        "unsupported GLP rank {rank} (expected 1..={MAX_GLP_RANK})"
    );
    let data_off = pos
        .checked_add(alignment - 1)
        .context("GGUF data offset overflow")?
        / alignment
        * alignment;
    let vec_bytes = expected_hidden
        .checked_mul(4)
        .context("GLP vector byte size overflow")?;

    let mut layers: Vec<usize> = entries.iter().map(|e| e.0).collect();
    layers.sort_unstable();
    layers.dedup();
    ensure!(!layers.is_empty(), "GLP GGUF contains zero layers");

    // Fail closed if any layer is missing any rank slot 0..rank.
    for &layer in &layers {
        for r_idx in 0..rank {
            ensure!(
                seen.contains(&(layer, r_idx)),
                "GLP GGUF missing slot layer={layer} rank={r_idx} (expected complete 0..{rank})"
            );
        }
    }

    let layer_bytes = rank
        .checked_mul(vec_bytes)
        .context("GLP layer byte size overflow")?;
    let total_bytes = layers
        .len()
        .checked_mul(layer_bytes)
        .context("GLP packed buffer overflow")?;
    let mut layer_offsets = HashMap::with_capacity(layers.len());
    let mut packed = vec![0u8; total_bytes];
    for (idx, &layer) in layers.iter().enumerate() {
        layer_offsets.insert(layer, idx * layer_bytes);
    }

    for (layer, r_idx, off) in entries {
        ensure!(
            r_idx < rank,
            "GLP tensor rank index {r_idx} >= declared rank {rank}"
        );
        let rel = usize::try_from(off).context("GGUF offset overflow")?;
        ensure!(
            rel.is_multiple_of(alignment),
            "GLP tensor offset {rel} not aligned to {alignment} at layer {layer} rank {r_idx}"
        );
        let src_start = data_off
            .checked_add(rel)
            .context("GGUF data offset overflow")?;
        let src_end = src_start
            .checked_add(vec_bytes)
            .context("GGUF tensor end overflow")?;
        let src = raw
            .get(src_start..src_end)
            .with_context(|| format!("GLP tensor truncated at layer {layer} rank {r_idx}"))?;
        for (i, chunk) in src.chunks_exact(4).enumerate() {
            let v = f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
            ensure!(
                v.is_finite(),
                "GLP tensor contains non-finite value at layer {layer} rank {r_idx} elem {i}"
            );
        }
        let base = layer_offsets[&layer] + r_idx * vec_bytes;
        packed[base..base + vec_bytes].copy_from_slice(src);
    }

    Ok(ParsedGlp {
        packed,
        layer_offsets,
        num_layers: layers.len(),
        rank,
    })
}

impl GlpSteering {
    /// Loads a GLP v3 GGUF control vector when `ONECAT_GLP_VECTOR` is set and
    /// `ONECAT_GLP_ALPHA` is non-zero. At `alpha == 0.0`, returns `Ok(None)` so
    /// the engine takes the exact same execution plan and fused prefill path as
    /// when `ONECAT_GLP_VECTOR` is unset.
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
        let alpha_env = std::env::var("ONECAT_GLP_ALPHA").ok();
        let alpha = parse_alpha_env(alpha_env.as_deref())?;
        if alpha == 0.0 {
            tracing::info!(
                path = %path_str,
                "ONECAT_GLP_ALPHA=0.0: bypassing GLP steering load for exact baseline parity"
            );
            return Ok(None);
        }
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
        let meta = std::fs::metadata(path)
            .with_context(|| format!("failed to stat GLP GGUF {}", path.display()))?;
        ensure!(
            meta.len() <= MAX_GLP_FILE_BYTES,
            "GLP GGUF {} exceeds {MAX_GLP_FILE_BYTES}-byte limit (got {} bytes)",
            path.display(),
            meta.len()
        );
        let raw = std::fs::read(path)
            .with_context(|| format!("failed to read GLP GGUF {}", path.display()))?;
        let parsed = parse_gguf_bytes(&raw, expected_hidden, num_blocks)
            .with_context(|| format!("invalid GLP GGUF {}", path.display()))?;

        let stream = sess.compute_stream();
        let d_vecs = sess.alloc_buffer(parsed.packed.len())?;
        d_vecs.copy_from_host_slice(&parsed.packed, stream)?;
        let d_alpha = sess.alloc_buffer(4)?;
        d_alpha.copy_from_host_slice(&alpha.to_le_bytes(), stream)?;
        onecat_ops::mem::stream_sync(stream)?;
        tracing::info!(
            path = %path.display(),
            layers = parsed.num_layers,
            rank = parsed.rank,
            hidden_size = expected_hidden,
            alpha,
            bytes = parsed.packed.len(),
            "loaded GLP v3 projective steering vectors (wide-residual read before RMSNorm)"
        );
        Ok(Self {
            d_vecs,
            d_alpha,
            layer_offsets: parsed.layer_offsets,
            rank: parsed.rank as i32,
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

#[cfg(test)]
mod tests {
    use super::*;

    fn push_str(buf: &mut Vec<u8>, s: &str) {
        buf.extend_from_slice(&(s.len() as u64).to_le_bytes());
        buf.extend_from_slice(s.as_bytes());
    }

    fn build_gguf(mode: Option<&str>, rank: Option<u32>, tensors: &[(&str, Vec<f32>)]) -> Vec<u8> {
        let mut buf = Vec::new();
        buf.extend_from_slice(b"GGUF");
        buf.extend_from_slice(&3u32.to_le_bytes());
        buf.extend_from_slice(&(tensors.len() as u64).to_le_bytes());
        let n_kv = usize::from(mode.is_some()) + usize::from(rank.is_some());
        buf.extend_from_slice(&(n_kv as u64).to_le_bytes());
        if let Some(m) = mode {
            push_str(&mut buf, "glp.mode");
            buf.extend_from_slice(&8u32.to_le_bytes());
            push_str(&mut buf, m);
        }
        if let Some(r) = rank {
            push_str(&mut buf, "glp.rank");
            buf.extend_from_slice(&4u32.to_le_bytes());
            buf.extend_from_slice(&r.to_le_bytes());
        }
        let mut off = 0u64;
        for (name, vals) in tensors {
            push_str(&mut buf, name);
            buf.extend_from_slice(&1u32.to_le_bytes());
            buf.extend_from_slice(&(vals.len() as u64).to_le_bytes());
            buf.extend_from_slice(&0u32.to_le_bytes()); // F32
            buf.extend_from_slice(&off.to_le_bytes());
            let bytes = vals.len() * 4;
            let padded = bytes.div_ceil(32) * 32;
            off += padded as u64;
        }
        let data_off = buf.len().div_ceil(32) * 32;
        buf.resize(data_off, 0);
        for (_, vals) in tensors {
            let start = buf.len();
            for v in vals {
                buf.extend_from_slice(&v.to_le_bytes());
            }
            let padded = (buf.len() - start).div_ceil(32) * 32;
            buf.resize(start + padded, 0);
        }
        buf
    }

    #[test]
    fn parses_valid_rank2_gguf() {
        let g = build_gguf(
            Some("project"),
            Some(2),
            &[
                ("direction.10", vec![1.0, 0.0, 0.0, 0.0]),
                ("direction.10.1", vec![0.0, 1.0, 0.0, 0.0]),
            ],
        );
        let parsed = parse_gguf_bytes(&g, 4, 40).expect("valid gguf");
        assert_eq!(parsed.num_layers, 1);
        assert_eq!(parsed.rank, 2);
        assert_eq!(parsed.packed.len(), 32);
    }

    #[test]
    fn rejects_missing_mode_and_wrong_mode() {
        let no_mode = build_gguf(None, Some(1), &[("direction.1", vec![1.0; 4])]);
        assert!(parse_gguf_bytes(&no_mode, 4, 10).is_err());
        let bad_mode = build_gguf(Some("add"), Some(1), &[("direction.1", vec![1.0; 4])]);
        assert!(parse_gguf_bytes(&bad_mode, 4, 10).is_err());
    }

    #[test]
    fn rejects_duplicate_and_missing_slots() {
        let dup = build_gguf(
            Some("project"),
            Some(1),
            &[
                ("direction.2", vec![1.0; 4]),
                ("direction.2.0", vec![0.0; 4]),
            ],
        );
        assert!(parse_gguf_bytes(&dup, 4, 10).is_err());
        let missing = build_gguf(Some("project"), Some(2), &[("direction.2", vec![1.0; 4])]);
        assert!(parse_gguf_bytes(&missing, 4, 10).is_err());
    }

    #[test]
    fn rejects_nonfinite_values_and_bad_alpha() {
        let nan_vec = build_gguf(
            Some("project"),
            Some(1),
            &[("direction.0", vec![0.0, f32::NAN, 0.0, 0.0])],
        );
        assert!(parse_gguf_bytes(&nan_vec, 4, 10).is_err());
        assert_eq!(parse_alpha_env(None).expect("default"), 0.0);
        assert_eq!(parse_alpha_env(Some("0.0")).expect("zero"), 0.0);
        assert!(parse_alpha_env(Some("nan")).is_err());
        assert!(parse_alpha_env(Some("inf")).is_err());
    }
}
