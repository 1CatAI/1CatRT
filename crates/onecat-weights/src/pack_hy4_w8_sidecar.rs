// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// 1CatRT — Pure-Rust verified reader & packer for the optional Hy4/Hy4.1-Flash
// W8 shared-expert sidecar (`hy4-v100-shared-w8.safetensors`, group_size=32,
// symmetric INT8 -> biased u8b128 W8A16). Zero unsafe. Zero `.unwrap()`.

use std::collections::BTreeMap;
use std::fs::{self, File};
use std::io::Read;
use std::path::Path;

use anyhow::{Context, Result, bail};
use tracing::info;

use crate::onecw_writer::OnecwWriter;
use crate::pack_wna16::{Wna16Linear, concat_wna16, emit_wna16};
use crate::pack_wna16_pack::for_each_rank_parallel;
use crate::safetensors::SafetensorsSource;
use crate::source::{SourceDtype, WeightSource};

pub const HY4_W8_SHARED_SIDECAR_NAME: &str = "hy4-v100-shared-w8.safetensors";
const SIDECAR_FORMAT: &str = "hy4-v100-shared-w8";
const SIDECAR_VERSION: &str = "1";
const SIDECAR_GROUP_SIZE: usize = 32;
const MAX_SAFETENSORS_HEADER_BYTES: u64 = 100_000_000;

/// Verified handle over an optional `hy4-v100-shared-w8.safetensors` sidecar.
pub(crate) struct Hy4W8SharedSidecar {
    src: SafetensorsSource,
}

impl Hy4W8SharedSidecar {
    /// Opens and verifies `model_path/hy4-v100-shared-w8.safetensors` if present.
    ///
    /// Returns `Ok(None)` when the checkpoint does not ship a sidecar, and fails fast if
    /// the sidecar exists but its format, version, group size, or `checkpoint_content`
    /// SHA-256 does not match `model_path`.
    pub(crate) fn open_verified(
        model_path: &Path,
        model_src: &SafetensorsSource,
    ) -> Result<Option<Self>> {
        if !model_path.is_dir() {
            return Ok(None);
        }
        let path = model_path.join(HY4_W8_SHARED_SIDECAR_NAME);
        if !path.is_file() {
            return Ok(None);
        }
        let src = SafetensorsSource::open(&path)
            .with_context(|| format!("failed to open Hy4 W8 sidecar '{}'", path.display()))?;
        let meta = src.metadata();
        let format = meta.get("format").map(String::as_str);
        let version = meta.get("version").map(String::as_str);
        let group_size = meta.get("group_size").map(String::as_str);
        if format != Some(SIDECAR_FORMAT)
            || version != Some(SIDECAR_VERSION)
            || group_size != Some("32")
        {
            bail!(
                "unsupported Hy4 W8 shared sidecar format in '{}' (format={:?}, version={:?}, group_size={:?})",
                path.display(),
                format,
                version,
                group_size
            );
        }
        let expected = meta.get("checkpoint_content").map(String::as_str);
        let actual = checkpoint_content_sha256(model_path)?;
        if expected == Some(actual.as_str()) {
            info!(
                sidecar = %path.display(),
                checkpoint_content = %actual,
                "verified Hy4 W8 shared-expert sidecar via checkpoint_content (w8b-gptq-g32-int8-sym)"
            );
        } else if let Some(expected_shared) = meta.get("shared_source_sha256").map(String::as_str)
            && shared_source_sha256(model_src)? == expected_shared
        {
            info!(
                sidecar = %path.display(),
                shared_source_sha256 = %expected_shared,
                "verified Hy4 W8 shared-expert sidecar via shared_source_sha256 (checkpoint metadata JSON changed after sidecar build)"
            );
        } else {
            bail!(
                "Hy4 W8 shared sidecar '{}' was built for checkpoint_content {:?}, but '{}' hashes to '{}'",
                path.display(),
                expected,
                model_path.display(),
                actual
            );
        }
        Ok(Some(Self { src }))
    }

    /// Returns `true` when the sidecar provides all 3 shared-expert projections for `layer`.
    pub(crate) fn has_layer(&self, layer: usize) -> bool {
        let base = format!("model.layers.{layer}.mlp.shared_experts");
        ["gate_proj", "up_proj", "down_proj"].iter().all(|proj| {
            self.src.meta(&format!("{base}.{proj}.w8_codes")).is_some()
                && self.src.meta(&format!("{base}.{proj}.w8_scales")).is_some()
        })
    }

    /// Packs layer `layer`'s shared expert (`gate_up_proj` + `down_proj`) from the W8 sidecar
    /// into canonical symmetric `w8a16` (`u8b128`, `group_size=32`, no zero-point) `.1cw` tensors.
    pub(crate) fn pack_layer(
        &self,
        writers: &mut [OnecwWriter],
        layer: usize,
        prepack_qpn: bool,
    ) -> Result<()> {
        let tp_size = writers.len();
        let src_base = format!("model.layers.{layer}.mlp.shared_experts");
        let dst_base = format!("layers.{layer}.mlp.shared_expert");

        let gate = self.read_linear(&format!("{src_base}.gate_proj"))?;
        let up = self.read_linear(&format!("{src_base}.up_proj"))?;
        let down = self.read_linear(&format!("{src_base}.down_proj"))?;

        if gate.n != up.n || gate.k != up.k {
            bail!(
                "Hy4 W8 sidecar layer {layer} gate/up shape mismatch: [{},{}] vs [{},{}]",
                gate.n,
                gate.k,
                up.n,
                up.k
            );
        }
        if !gate.n.is_multiple_of(tp_size) {
            bail!(
                "Hy4 W8 sidecar layer {layer} shared gate/up rows={} not divisible by tp={tp_size}",
                gate.n
            );
        }
        if !down.k.is_multiple_of(tp_size * SIDECAR_GROUP_SIZE) {
            bail!(
                "Hy4 W8 sidecar layer {layer} shared down_proj K={} not divisible by tp*{}={}",
                down.k,
                SIDECAR_GROUP_SIZE,
                tp_size * SIDECAR_GROUP_SIZE
            );
        }

        let inter_loc = gate.n / tp_size;
        let down_col_loc = down.k / tp_size;
        for_each_rank_parallel(writers, |rank, writer| {
            let fused_gu = concat_wna16(&[
                &gate.slice_rows(rank * inter_loc, inter_loc)?,
                &up.slice_rows(rank * inter_loc, inter_loc)?,
            ])?;
            emit_wna16(
                writer,
                &format!("{dst_base}.gate_up_proj"),
                &fused_gu,
                prepack_qpn,
            )?;

            let down_slice = down
                .slice_cols(rank * down_col_loc, down_col_loc)?
                .ok_or_else(|| {
                    anyhow::anyhow!(
                        "Hy4 W8 sidecar layer {layer} down_proj col slice [{}, +{}] misaligned",
                        rank * down_col_loc,
                        down_col_loc
                    )
                })?;
            emit_wna16(
                writer,
                &format!("{dst_base}.down_proj"),
                &down_slice,
                prepack_qpn,
            )
        })
    }

    fn read_linear(&self, prefix: &str) -> Result<Wna16Linear> {
        let codes_key = format!("{prefix}.w8_codes");
        let scales_key = format!("{prefix}.w8_scales");
        let cm = self
            .src
            .meta(&codes_key)
            .ok_or_else(|| anyhow::anyhow!("missing sidecar tensor '{codes_key}'"))?;
        let sm = self
            .src
            .meta(&scales_key)
            .ok_or_else(|| anyhow::anyhow!("missing sidecar tensor '{scales_key}'"))?;
        if cm.dtype != SourceDtype::I8 || cm.shape.len() != 2 {
            bail!(
                "sidecar tensor '{codes_key}' expected 2D I8, got {:?} {:?}",
                cm.dtype,
                cm.shape
            );
        }
        if sm.dtype != SourceDtype::F16 || sm.shape.len() != 2 {
            bail!(
                "sidecar tensor '{scales_key}' expected 2D F16, got {:?} {:?}",
                sm.dtype,
                sm.shape
            );
        }
        let (n, k) = (cm.shape[0], cm.shape[1]);
        if k == 0 || !k.is_multiple_of(SIDECAR_GROUP_SIZE) {
            bail!(
                "sidecar tensor '{codes_key}' K={k} must be a non-zero multiple of {SIDECAR_GROUP_SIZE}"
            );
        }
        let ng = k / SIDECAR_GROUP_SIZE;
        if sm.shape[0] != n || sm.shape[1] != ng {
            bail!(
                "sidecar scales '{scales_key}' shape {:?} != expected [{n}, {ng}]",
                sm.shape
            );
        }

        // Convert signed int8 [-128, 127] to canonical u8b128 [0, 255] via XOR 0x80
        // so `w = scale * (float(q_u8) - 128.0)` matches `wna16_common.cuh` bit-for-bit.
        let mut qweight = self.src.read_tensor_vec(&codes_key)?;
        for b in &mut qweight {
            *b ^= 0x80;
        }
        let scale_bytes = self.src.read_tensor_vec(&scales_key)?;
        let mut scales = Vec::with_capacity(n * ng);
        for chunk in scale_bytes.chunks_exact(2) {
            scales.push(u16::from_le_bytes([chunk[0], chunk[1]]));
        }
        Ok(Wna16Linear {
            qweight,
            scales,
            qzeros: None,
            n,
            k,
            bits: 8,
            group_size: SIDECAR_GROUP_SIZE as i32,
            dtype_str: "w8a16",
        })
    }
}

/// Computes the Hy4 checkpoint content hash matching `vllm/models/hy_v4_flash/sm70/w8_sidecar.py`:
/// hashes sorted top-level `.json` file contents and `.safetensors` `[size, sha256(header)]`
/// pairs (skipping `hy4-v100-shared-w8.safetensors`), serialized with Python `json.dumps(..., sort_keys=True)`.
pub fn checkpoint_content_sha256(checkpoint: &Path) -> Result<String> {
    enum Entry {
        Json(String),
        Safetensors(u64, String),
    }

    let mut files: BTreeMap<String, Entry> = BTreeMap::new();
    for entry in fs::read_dir(checkpoint)
        .with_context(|| format!("failed to scan checkpoint '{}'", checkpoint.display()))?
    {
        let entry = entry?;
        let path = entry.path();
        let Some(name) = entry.file_name().to_str().map(str::to_owned) else {
            continue;
        };
        if name == HY4_W8_SHARED_SIDECAR_NAME {
            continue;
        }
        if name.ends_with(".json") {
            let bytes =
                fs::read(&path).with_context(|| format!("failed to read '{}'", path.display()))?;
            files.insert(name, Entry::Json(sha256_hex(&bytes)));
        } else if name.ends_with(".safetensors") {
            let meta = fs::metadata(&path)
                .with_context(|| format!("failed to stat '{}'", path.display()))?;
            let mut f = File::open(&path)
                .with_context(|| format!("failed to open '{}'", path.display()))?;
            let mut len_buf = [0u8; 8];
            f.read_exact(&mut len_buf).with_context(|| {
                format!(
                    "failed to read safetensors header len in '{}'",
                    path.display()
                )
            })?;
            let hdr_len = u64::from_le_bytes(len_buf);
            if hdr_len == 0 || hdr_len >= MAX_SAFETENSORS_HEADER_BYTES {
                bail!(
                    "invalid safetensors header length {hdr_len} in '{}'",
                    path.display()
                );
            }
            let mut hdr = vec![0u8; hdr_len as usize];
            f.read_exact(&mut hdr).with_context(|| {
                format!("failed to read safetensors header in '{}'", path.display())
            })?;
            files.insert(name, Entry::Safetensors(meta.len(), sha256_hex(&hdr)));
        }
    }

    // Format identically to Python `json.dumps(files, sort_keys=True)` (`", "` / `": "`).
    let mut json_buf = String::from("{");
    for (idx, (k, v)) in files.iter().enumerate() {
        if idx > 0 {
            json_buf.push_str(", ");
        }
        let escaped_k = serde_json::to_string(k)?;
        json_buf.push_str(&escaped_k);
        json_buf.push_str(": ");
        match v {
            Entry::Json(h) => {
                json_buf.push('"');
                json_buf.push_str(h);
                json_buf.push('"');
            }
            Entry::Safetensors(sz, h) => {
                json_buf.push('[');
                json_buf.push_str(&sz.to_string());
                json_buf.push_str(", \"");
                json_buf.push_str(h);
                json_buf.push_str("\"]");
            }
        }
    }
    json_buf.push('}');
    Ok(sha256_hex(json_buf.as_bytes()))
}

/// Streaming pure-Rust FIPS 180-4 SHA-256 hasher (zero external dependencies).
struct Sha256 {
    h: [u32; 8],
    buf: [u8; 64],
    buf_len: usize,
    total_bytes: u64,
}

impl Sha256 {
    const K: [u32; 64] = [
        0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4,
        0xab1c5ed5, 0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe,
        0x9bdc06a7, 0xc19bf174, 0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f,
        0x4a7484aa, 0x5cb0a9dc, 0x76f988da, 0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7,
        0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967, 0x27b70a85, 0x2e1b2138, 0x4d2c6dfc,
        0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85, 0xa2bfe8a1, 0xa81a664b,
        0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070, 0x19a4c116,
        0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
        0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7,
        0xc67178f2,
    ];

    fn new() -> Self {
        Self {
            h: [
                0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a, 0x510e527f, 0x9b05688c, 0x1f83d9ab,
                0x5be0cd19,
            ],
            buf: [0u8; 64],
            buf_len: 0,
            total_bytes: 0,
        }
    }

    fn compress(h: &mut [u32; 8], block: &[u8; 64]) {
        let mut w = [0u32; 64];
        for (i, word) in block.chunks_exact(4).enumerate() {
            w[i] = u32::from_be_bytes([word[0], word[1], word[2], word[3]]);
        }
        for i in 16..64 {
            let s0 = w[i - 15].rotate_right(7) ^ w[i - 15].rotate_right(18) ^ (w[i - 15] >> 3);
            let s1 = w[i - 2].rotate_right(17) ^ w[i - 2].rotate_right(19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16]
                .wrapping_add(s0)
                .wrapping_add(w[i - 7])
                .wrapping_add(s1);
        }
        let [mut a, mut b, mut c, mut d, mut e, mut f, mut g, mut hh] = *h;
        for (&k_i, &w_i) in Self::K.iter().zip(w.iter()) {
            let s1 = e.rotate_right(6) ^ e.rotate_right(11) ^ e.rotate_right(25);
            let ch = (e & f) ^ ((!e) & g);
            let t1 = hh
                .wrapping_add(s1)
                .wrapping_add(ch)
                .wrapping_add(k_i)
                .wrapping_add(w_i);
            let s0 = a.rotate_right(2) ^ a.rotate_right(13) ^ a.rotate_right(22);
            let maj = (a & b) ^ (a & c) ^ (b & c);
            let t2 = s0.wrapping_add(maj);
            hh = g;
            g = f;
            f = e;
            e = d.wrapping_add(t1);
            d = c;
            c = b;
            b = a;
            a = t1.wrapping_add(t2);
        }
        for (dst, add) in h.iter_mut().zip([a, b, c, d, e, f, g, hh]) {
            *dst = dst.wrapping_add(add);
        }
    }

    fn update(&mut self, mut data: &[u8]) {
        self.total_bytes = self.total_bytes.wrapping_add(data.len() as u64);
        if self.buf_len > 0 {
            let take = (64 - self.buf_len).min(data.len());
            self.buf[self.buf_len..self.buf_len + take].copy_from_slice(&data[..take]);
            self.buf_len += take;
            data = &data[take..];
            if self.buf_len == 64 {
                let blk = self.buf;
                Self::compress(&mut self.h, &blk);
                self.buf_len = 0;
            }
        }
        let mut chunks = data.chunks_exact(64);
        for chunk in &mut chunks {
            if let Ok(arr) = <[u8; 64]>::try_from(chunk) {
                Self::compress(&mut self.h, &arr);
            }
        }
        let rem = chunks.remainder();
        if !rem.is_empty() {
            self.buf[..rem.len()].copy_from_slice(rem);
            self.buf_len = rem.len();
        }
    }

    fn finish_hex(mut self) -> String {
        let bit_len = self.total_bytes.wrapping_mul(8);
        self.buf[self.buf_len] = 0x80;
        self.buf_len += 1;
        if self.buf_len > 56 {
            self.buf[self.buf_len..64].fill(0);
            let blk = self.buf;
            Self::compress(&mut self.h, &blk);
            self.buf_len = 0;
        }
        self.buf[self.buf_len..56].fill(0);
        self.buf[56..64].copy_from_slice(&bit_len.to_be_bytes());
        let blk = self.buf;
        Self::compress(&mut self.h, &blk);

        let mut out = String::with_capacity(64);
        for word in self.h {
            for shift in (0..8).rev() {
                let nib = ((word >> (shift * 4)) & 0xF) as u8;
                out.push(if nib < 10 {
                    (b'0' + nib) as char
                } else {
                    (b'a' + nib - 10) as char
                });
            }
        }
        out
    }
}

/// Pure-Rust FIPS 180-4 SHA-256 returning lowercase 64-char hex digest.
pub(crate) fn sha256_hex(msg: &[u8]) -> String {
    let mut h = Sha256::new();
    h.update(msg);
    h.finish_hex()
}

/// Computes `shared_source_sha256` matching `tools/hy4/qpack_shared_sidecar.py:shared_source`.
pub fn shared_source_sha256(src: &SafetensorsSource) -> Result<String> {
    let mut layers: Vec<usize> = Vec::new();
    for name in src.tensor_names() {
        if let Some(rest) = name.strip_prefix("model.layers.")
            && let Some(idx_str) = rest.strip_suffix(".mlp.shared_experts.down_proj.weight")
            && let Ok(idx) = idx_str.parse::<usize>()
        {
            layers.push(idx);
        }
    }
    layers.sort_unstable();
    layers.dedup();
    let mut hasher = Sha256::new();
    for layer in layers {
        for proj in ["gate_proj", "up_proj", "down_proj"] {
            let name = format!("model.layers.{layer}.mlp.shared_experts.{proj}.weight");
            let meta = src
                .meta(&name)
                .ok_or_else(|| anyhow::anyhow!("missing source shared-expert tensor '{name}'"))?;
            let dt = match meta.dtype {
                SourceDtype::Bf16 => "torch.bfloat16",
                SourceDtype::F16 => "torch.float16",
                SourceDtype::F32 => "torch.float32",
                other => bail!("unexpected shared-expert dtype {other:?} for '{name}'"),
            };
            let shape_str = meta
                .shape
                .iter()
                .map(usize::to_string)
                .collect::<Vec<_>>()
                .join(", ");
            let header = format!("{name}|{dt}|[{shape_str}]|");
            hasher.update(header.as_bytes());
            let bytes = src.read_tensor_vec(&name)?;
            hasher.update(&bytes);
        }
    }
    Ok(hasher.finish_hex())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::gguf_dequant::f32_to_f16;
    use crate::pack_wna16::dequant_wna16_to_f32;
    use serde_json::json;

    fn write_safetensors(
        path: &Path,
        metadata: Option<serde_json::Value>,
        tensors: &[(&str, &str, &[usize], &[u8])],
    ) {
        let mut hdr = serde_json::Map::new();
        if let Some(m) = metadata {
            hdr.insert("__metadata__".to_string(), m);
        }
        let mut data = Vec::new();
        for &(name, dtype, shape, bytes) in tensors {
            let start = data.len();
            data.extend_from_slice(bytes);
            let end = data.len();
            hdr.insert(
                name.to_string(),
                json!({ "dtype": dtype, "shape": shape, "data_offsets": [start, end] }),
            );
        }
        let hdr_bytes = serde_json::to_vec(&serde_json::Value::Object(hdr)).unwrap();
        let mut out = Vec::with_capacity(8 + hdr_bytes.len() + data.len());
        out.extend_from_slice(&(hdr_bytes.len() as u64).to_le_bytes());
        out.extend_from_slice(&hdr_bytes);
        out.extend_from_slice(&data);
        fs::write(path, out).unwrap();
    }

    #[test]
    fn sha256_matches_nist_vectors() {
        assert_eq!(
            sha256_hex(b""),
            "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"
        );
        assert_eq!(
            sha256_hex(b"abc"),
            "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
        );
    }

    #[test]
    fn sidecar_verifies_checkpoint_hash_and_packs_tp4_u8b128() {
        let tmp =
            std::env::temp_dir().join(format!("onecat_hy4_w8_sidecar_test_{}", std::process::id()));
        let _ = fs::remove_dir_all(&tmp);
        fs::create_dir_all(&tmp).unwrap();

        fs::write(tmp.join("config.json"), b"{\"model_type\":\"hy_v4_flash\"}").unwrap();
        write_safetensors(
            &tmp.join("model.safetensors"),
            None,
            &[("x", "F16", &[2], &[0, 0, 0, 0])],
        );

        let ckpt_hash = checkpoint_content_sha256(&tmp).unwrap();

        // Build synthetic layer 1 shared expert: inter=128, hidden=64 (tp=4 -> inter_loc=32, down K_loc=32)
        let (inter, hidden) = (128usize, 64usize);
        let gu_codes: Vec<u8> = (0..(inter * hidden))
            .map(|i| (((i * 17) % 251) as i32 - 125) as i8 as u8)
            .collect();
        let gu_scales_u16: Vec<u16> = (0..(inter * (hidden / 32)))
            .map(|i| f32_to_f16(0.01 + 0.001 * (i % 7) as f32))
            .collect();
        let gu_scales: Vec<u8> = gu_scales_u16.iter().flat_map(|u| u.to_le_bytes()).collect();

        let dn_codes: Vec<u8> = (0..(hidden * inter))
            .map(|i| (((i * 29) % 251) as i32 - 125) as i8 as u8)
            .collect();
        let dn_scales_u16: Vec<u16> = (0..(hidden * (inter / 32)))
            .map(|i| f32_to_f16(0.02 + 0.001 * (i % 5) as f32))
            .collect();
        let dn_scales: Vec<u8> = dn_scales_u16.iter().flat_map(|u| u.to_le_bytes()).collect();

        let meta = json!({
            "format": "hy4-v100-shared-w8",
            "version": "1",
            "group_size": "32",
            "checkpoint_content": ckpt_hash,
        });
        write_safetensors(
            &tmp.join(HY4_W8_SHARED_SIDECAR_NAME),
            Some(meta),
            &[
                (
                    "model.layers.1.mlp.shared_experts.gate_proj.w8_codes",
                    "I8",
                    &[inter, hidden],
                    &gu_codes,
                ),
                (
                    "model.layers.1.mlp.shared_experts.gate_proj.w8_scales",
                    "F16",
                    &[inter, hidden / 32],
                    &gu_scales,
                ),
                (
                    "model.layers.1.mlp.shared_experts.up_proj.w8_codes",
                    "I8",
                    &[inter, hidden],
                    &gu_codes,
                ),
                (
                    "model.layers.1.mlp.shared_experts.up_proj.w8_scales",
                    "F16",
                    &[inter, hidden / 32],
                    &gu_scales,
                ),
                (
                    "model.layers.1.mlp.shared_experts.down_proj.w8_codes",
                    "I8",
                    &[hidden, inter],
                    &dn_codes,
                ),
                (
                    "model.layers.1.mlp.shared_experts.down_proj.w8_scales",
                    "F16",
                    &[hidden, inter / 32],
                    &dn_scales,
                ),
            ],
        );

        let model_src = SafetensorsSource::open(&tmp).unwrap();
        let sc = Hy4W8SharedSidecar::open_verified(&tmp, &model_src)
            .unwrap()
            .expect("sidecar should open");
        assert!(sc.has_layer(1));
        assert!(!sc.has_layer(2));

        // Verify u8b128 dequant equals signed i8 * scale exactly.
        let gate_w = sc
            .read_linear("model.layers.1.mlp.shared_experts.gate_proj")
            .unwrap();
        let deq = dequant_wna16_to_f32(&gate_w);
        for r in 0..inter {
            for c in 0..hidden {
                let q_i8 = gu_codes[r * hidden + c] as i8 as f32;
                let s = crate::gguf_dequant::f16_to_f32(gu_scales_u16[r * (hidden / 32) + c / 32]);
                let diff = (deq[r * hidden + c] - q_i8 * s).abs();
                assert!(diff < 1e-6, "mismatch at ({r},{c}): diff={diff}");
            }
        }

        // Pack into 4 rank writers and verify shapes.
        let out_dir = tmp.join("packed");
        fs::create_dir_all(&out_dir).unwrap();
        let mut writers: Vec<OnecwWriter> = (0..4)
            .map(|r| {
                OnecwWriter::create(
                    out_dir.join(format!("rank{r}.1cw")),
                    r as u32,
                    4,
                    4,
                    1,
                    "HyV4FlashForConditionalGeneration",
                    true,
                    false,
                )
                .unwrap()
            })
            .collect();
        sc.pack_layer(&mut writers, 1, false).unwrap();
        for w in writers {
            let stats = w.finish().unwrap();
            assert!(stats.tensor_count == 4);
        }

        // Tamper config.json -> open_verified must reject stale sidecar.
        fs::write(tmp.join("config.json"), b"{\"model_type\":\"tampered\"}").unwrap();
        assert!(Hy4W8SharedSidecar::open_verified(&tmp, &model_src).is_err());

        let _ = fs::remove_dir_all(&tmp);
    }
}
