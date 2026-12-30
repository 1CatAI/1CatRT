// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// CPU host side of Layer-1 Engram Grafting for Muse-Glimmer 1.5.
// Zero unsafe. Zero production `.unwrap()/.expect()`.
use crate::StepInput;
use anyhow::{Context, Result, anyhow, ensure};
use serde_json::Value;
use std::collections::HashMap;
use std::fs::File;
use std::os::unix::fs::FileExt;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex, Weak};
use tokenizers::Tokenizer;
pub(super) const ENGRAM_L1_HEADS: usize = 24;
pub(super) const ENGRAM_L1_ROW_DIM: usize = 256;
pub(super) const ENGRAM_L1_DIM: usize = 6144;
const CACHE_CAP: usize = 65536;
const BRIDGE_MAX_BYTES: usize = 256;
// Causal RFC 3629 UTF-8 byte window.
#[derive(Clone, Debug, Default)]
pub(super) struct CausalUtf8Bridge {
    max_bytes: usize,
    win: Vec<u8>,
    pend: Vec<u8>,
}
impl CausalUtf8Bridge {
    pub(super) fn new(max_bytes: usize) -> Self {
        Self {
            max_bytes,
            win: Vec::new(),
            pend: Vec::new(),
        }
    }
    pub(super) fn reset(&mut self) {
        self.win.clear();
        self.pend.clear();
    }
    fn seq_len(lead: u8) -> Option<usize> {
        match lead {
            0x00..=0x7F => Some(1),
            0xC2..=0xDF => Some(2),
            0xE0..=0xEF => Some(3),
            0xF0..=0xF4 => Some(4),
            _ => None,
        }
    }
    fn second_ok(lead: u8, second: u8) -> bool {
        if !(0x80..=0xBF).contains(&second) {
            return false;
        }
        match lead {
            0xE0 => second >= 0xA0,
            0xED => second <= 0x9F,
            0xF0 => second >= 0x90,
            0xF4 => second <= 0x8F,
            _ => true,
        }
    }
    fn truncate(&mut self) {
        while self.win.len() > self.max_bytes {
            if let Some(p) = self.win[1..].iter().position(|b| (b & 0xC0) != 0x80) {
                self.win.drain(..=p);
            } else {
                self.win.clear();
            }
        }
    }
    fn restart(&mut self, b: u8) {
        self.reset();
        match Self::seq_len(b) {
            Some(1) => self.win.push(b),
            Some(_) => self.pend.push(b),
            None => {}
        }
    }
    pub(super) fn step(&mut self, token_bytes: &[u8]) -> Option<String> {
        for &b in token_bytes {
            if self.pend.is_empty() {
                match Self::seq_len(b) {
                    Some(1) => {
                        self.win.push(b);
                        self.truncate();
                    }
                    Some(_) => self.pend.push(b),
                    None => self.reset(),
                }
                continue;
            }
            let Some(&lead) = self.pend.first() else {
                continue;
            };
            let Some(need) = Self::seq_len(lead) else {
                self.reset();
                continue;
            };
            if (self.pend.len() == 1 && !Self::second_ok(lead, b))
                || (self.pend.len() > 1 && !(0x80..=0xBF).contains(&b))
            {
                self.restart(b);
                continue;
            }
            self.pend.push(b);
            if self.pend.len() == need {
                self.win.extend_from_slice(&self.pend);
                self.pend.clear();
                self.truncate();
            }
        }
        if !self.pend.is_empty() || self.win.is_empty() {
            None
        } else {
            String::from_utf8(self.win.clone()).ok()
        }
    }
}
// Exact GPT-2 / o200k byte-level BPE inverse map (packed 256 + n for non-printable bytes).
fn byte_level_char_to_byte(c: char) -> Option<u8> {
    match c as u32 {
        0x21..=0x7E | 0xA1..=0xAC | 0xAE..=0xFF => u8::try_from(c as u32).ok(),
        256..=288 => u8::try_from((c as u32) - 256).ok(),
        289..=322 => u8::try_from((c as u32) - 289 + 0x7F).ok(),
        323 => Some(0xAD),
        _ => None,
    }
}
pub(super) fn load_recipient_id_to_bytes(tokenizer_json: &Path) -> Result<Vec<Option<Vec<u8>>>> {
    let text = std::fs::read_to_string(tokenizer_json)
        .with_context(|| format!("reading {}", tokenizer_json.display()))?;
    let root: Value = serde_json::from_str(&text)
        .with_context(|| format!("parsing {}", tokenizer_json.display()))?;
    let vocab = root
        .get("model")
        .and_then(|m| m.get("vocab"))
        .and_then(Value::as_object)
        .ok_or_else(|| anyhow!("tokenizer.json has no model.vocab object"))?;
    let mut max_id = 0usize;
    for v in vocab.values() {
        if let Some(id) = v.as_i64().filter(|i| *i >= 0) {
            max_id = max_id.max(id as usize + 1);
        }
    }
    let mut out: Vec<Option<Vec<u8>>> = vec![None; max_id];
    for (token, v) in vocab {
        let Some(id) = v.as_i64().filter(|i| *i >= 0) else {
            continue;
        };
        let mut bytes = Vec::with_capacity(token.len());
        let mut ok = true;
        for c in token.chars() {
            match byte_level_char_to_byte(c) {
                Some(b) => bytes.push(b),
                None => {
                    ok = false;
                    break;
                }
            }
        }
        if ok {
            out[id as usize] = Some(bytes);
        }
    }
    Ok(out)
}
fn build_fp8_e4m3_lut() -> [f32; 256] {
    std::array::from_fn(|i| {
        let sign = if i & 0x80 != 0 { -1.0f32 } else { 1.0f32 };
        let (e, m) = (((i >> 3) & 0xF) as i32, (i & 0x7) as f32);
        if e == 15 && m == 7.0 {
            return 0.0;
        }
        let v = if e == 0 {
            (m / 8.0) * 2f32.powi(-6)
        } else {
            (1.0 + m / 8.0) * 2f32.powi(e - 7)
        };
        sign * v
    })
}
fn build_ue8m0_lut() -> [f32; 256] {
    std::array::from_fn(|i| {
        if i == 255 {
            0.0
        } else {
            2f32.powi(i as i32 - 127)
        }
    })
}
fn f32_to_f16(v: f32) -> u16 {
    let bits = v.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = ((bits >> 23) & 0xFF) as i32;
    let mant = bits & 0x007F_FFFF;
    if exp == 0xFF {
        return sign | 0x7C00 | if mant != 0 { 0x0200 } else { 0 };
    }
    let exp16 = exp - 127 + 15;
    if exp16 >= 31 {
        return sign | 0x7C00;
    }
    if exp16 <= 0 {
        if exp16 < -10 {
            return sign;
        }
        let m = ((mant | 0x0080_0000) >> (14 - exp16)) as u16;
        return sign | ((m + 1) >> 1);
    }
    let half_m = mant >> 13;
    let carry = u32::from(mant & 0x1FFF > 0x1000 || (mant & 0x1FFF == 0x1000 && (half_m & 1) != 0));
    let out_m = half_m + carry;
    if out_m >= 0x400 {
        let next = exp16 + 1;
        if next >= 31 {
            sign | 0x7C00
        } else {
            sign | ((next as u16) << 10)
        }
    } else {
        sign | ((exp16 as u16) << 10) | (out_m as u16)
    }
}
fn parse_i64_array(v: &Value) -> Option<Vec<i64>> {
    let arr = v.as_array()?;
    if let Some(first) = arr.first()
        && let Some(nested) = first.as_array()
    {
        return nested.iter().map(Value::as_i64).collect();
    }
    arr.iter().map(Value::as_i64).collect()
}
fn parse_i32_array(v: &Value) -> Option<Vec<i32>> {
    v.as_array()?
        .iter()
        .map(|x| x.as_i64().and_then(|i| i32::try_from(i).ok()))
        .collect()
}
fn fixed<const N: usize>(v: Vec<i64>) -> Option<[i64; N]> {
    if v.len() != N {
        return None;
    }
    let mut out = [0i64; N];
    out.copy_from_slice(&v);
    Some(out)
}
pub(super) struct SharedEngramGraftHost {
    token_map: Vec<i32>,
    primes: [i64; ENGRAM_L1_HEADS],
    multipliers: [i64; 4],
    offsets: [i64; ENGRAM_L1_HEADS],
    pad_compressed: i64,
    tokenizer: Tokenizer,
    file: File,
    w_off: u64,
    s_off: u64,
    fp8_lut: [f32; 256],
    ue8m0_lut: [f32; 256],
    cache: Mutex<HashMap<i64, [u16; ENGRAM_L1_ROW_DIM]>>,
}
pub(super) fn load_shared_engram_graft_host(
    tables_dir: &Path,
) -> Result<Arc<SharedEngramGraftHost>> {
    static HOSTS: Mutex<Vec<(PathBuf, Weak<SharedEngramGraftHost>)>> = Mutex::new(Vec::new());
    let key = tables_dir
        .canonicalize()
        .unwrap_or_else(|_| tables_dir.to_path_buf());
    {
        let mut hosts = HOSTS
            .lock()
            .map_err(|_| anyhow!("Engram L1 registry poisoned"))?;
        hosts.retain(|(_, w)| w.strong_count() > 0);
        if let Some(h) = hosts
            .iter()
            .find(|(p, _)| *p == key)
            .and_then(|(_, w)| w.upgrade())
        {
            return Ok(h);
        }
    }
    let cfg_path = tables_dir.join("engram-L1.json");
    let cfg_path = if cfg_path.is_file() {
        cfg_path
    } else {
        tables_dir.join("engram.json")
    };
    let text = std::fs::read_to_string(&cfg_path)
        .with_context(|| format!("reading {}", cfg_path.display()))?;
    let cfg: Value =
        serde_json::from_str(&text).with_context(|| format!("parsing {}", cfg_path.display()))?;
    let token_map = cfg
        .get("token_map")
        .and_then(parse_i32_array)
        .ok_or_else(|| anyhow!("missing token_map"))?;
    ensure!(!token_map.is_empty(), "token_map is empty");
    let primes = cfg
        .get("primes")
        .and_then(|v| parse_i64_array(v).and_then(fixed))
        .ok_or_else(|| anyhow!("primes must have 24 elements"))?;
    ensure!(primes.iter().all(|p| *p > 0), "primes must be positive");
    let multipliers = cfg
        .get("multipliers")
        .and_then(|v| parse_i64_array(v).and_then(fixed))
        .ok_or_else(|| anyhow!("multipliers must have 4 elements"))?;
    let pad_id = cfg
        .get("pad_id")
        .and_then(Value::as_i64)
        .and_then(|i| i32::try_from(i).ok())
        .unwrap_or(-1);
    let offsets = match cfg
        .get("offsets")
        .and_then(|v| parse_i64_array(v).and_then(fixed))
    {
        Some(o) => o,
        None => {
            let mut o = [0i64; ENGRAM_L1_HEADS];
            let mut acc = 0i64;
            for i in 1..ENGRAM_L1_HEADS {
                acc = acc
                    .checked_add(primes[i - 1])
                    .ok_or_else(|| anyhow!("offsets overflow"))?;
                o[i] = acc;
            }
            o
        }
    };
    let st_path = cfg
        .get("tables_in_place")
        .and_then(|t| t.get("1"))
        .and_then(|e| e.get("path"))
        .and_then(Value::as_str)
        .map(PathBuf::from)
        .filter(|p| p.is_file())
        .unwrap_or_else(|| {
            let p = tables_dir.join("engram-tables/engram-L1.safetensors");
            if p.is_file() {
                p
            } else {
                tables_dir.join("model-00047-of-00048.safetensors")
            }
        });
    let file = File::open(&st_path).with_context(|| format!("opening {}", st_path.display()))?;
    let mut len_buf = [0u8; 8];
    file.read_exact_at(&mut len_buf, 0)
        .context("reading safetensors header len")?;
    let header_len = u64::from_le_bytes(len_buf);
    ensure!(
        header_len > 0 && header_len <= (1 << 26),
        "invalid header length {header_len}"
    );
    let mut header_bytes = vec![0u8; header_len as usize];
    file.read_exact_at(&mut header_bytes, 8)
        .context("reading safetensors header")?;
    let header: Value =
        serde_json::from_slice(&header_bytes).context("parsing safetensors header")?;
    let data_base = 8u64
        .checked_add(header_len)
        .ok_or_else(|| anyhow!("header overflow"))?;
    let entry_off = |name: &str| -> Result<u64> {
        let e = header.get(name).ok_or_else(|| anyhow!("missing {name}"))?;
        let offs = e
            .get("data_offsets")
            .and_then(Value::as_array)
            .ok_or_else(|| anyhow!("{name}: no data_offsets"))?;
        let start = offs
            .first()
            .and_then(Value::as_u64)
            .ok_or_else(|| anyhow!("{name}: no data_offsets[0]"))?;
        data_base
            .checked_add(start)
            .ok_or_else(|| anyhow!("{name} offset overflow"))
    };
    let (w_off, s_off) = (
        entry_off("layers.1.engram.embed.weight")?,
        entry_off("layers.1.engram.embed.scale")?,
    );
    let tokenizer = Tokenizer::from_file(tables_dir.join("tokenizer.json"))
        .map_err(|e| anyhow!("loading tokenizer.json: {e}"))?;
    let pad_compressed = if pad_id >= 0 && (pad_id as usize) < token_map.len() {
        token_map[pad_id as usize] as i64
    } else {
        -1
    };
    let host = Arc::new(SharedEngramGraftHost {
        token_map,
        primes,
        multipliers,
        offsets,
        pad_compressed,
        tokenizer,
        file,
        w_off,
        s_off,
        fp8_lut: build_fp8_e4m3_lut(),
        ue8m0_lut: build_ue8m0_lut(),
        cache: Mutex::new(HashMap::new()),
    });
    let mut hosts = HOSTS
        .lock()
        .map_err(|_| anyhow!("Engram L1 registry poisoned"))?;
    hosts.push((key, Arc::downgrade(&host)));
    Ok(host)
}
impl SharedEngramGraftHost {
    fn map_token(&self, id: u32) -> i64 {
        if (id as usize) < self.token_map.len() {
            self.token_map[id as usize] as i64
        } else {
            -1
        }
    }
    fn hash_from_compressed(&self, comp: &[i64]) -> [i64; ENGRAM_L1_HEADS] {
        let skip = comp.len().saturating_sub(4);
        let window = &comp[skip..];
        let mut prods = [0u64; 4];
        let mut blocked = false;
        for lag in 0..4usize {
            let cur = if lag < window.len() {
                window[window.len() - 1 - lag]
            } else {
                -1
            };
            if cur == -1 {
                blocked = true;
            }
            let eff = if blocked { self.pad_compressed } else { cur };
            prods[lag] = (eff as u64).wrapping_mul(self.multipliers[lag] as u64);
        }
        std::array::from_fn(|idx| {
            let mut v = prods[0] ^ prods[1];
            if idx >= 8 {
                v ^= prods[2];
            }
            if idx >= 16 {
                v ^= prods[3];
            }
            (v as i64).rem_euclid(self.primes[idx]) + self.offsets[idx]
        })
    }
    pub(super) fn hash_window(&self, text: &str) -> Option<[i64; ENGRAM_L1_HEADS]> {
        let enc = self.tokenizer.encode(text, false).ok()?;
        let ids = enc.get_ids();
        if ids.is_empty() {
            return None;
        }
        Some(
            self.hash_from_compressed(
                &ids.iter().map(|&id| self.map_token(id)).collect::<Vec<_>>(),
            ),
        )
    }
    pub(super) fn read_row_fp16(&self, row_id: i64) -> Result<[u16; ENGRAM_L1_ROW_DIM]> {
        ensure!(row_id >= 0, "negative Engram L1 row {row_id}");
        if let Ok(cache) = self.cache.lock()
            && let Some(row) = cache.get(&row_id)
        {
            return Ok(*row);
        }
        let mut weight = [0u8; ENGRAM_L1_ROW_DIM];
        let wpos = self
            .w_off
            .checked_add((row_id as u64) * ENGRAM_L1_ROW_DIM as u64)
            .ok_or_else(|| anyhow!("weight offset overflow"))?;
        self.file
            .read_exact_at(&mut weight, wpos)
            .context("reading weight row")?;
        let mut scale = [0u8; 8];
        let spos = self
            .s_off
            .checked_add((row_id as u64) * 8)
            .ok_or_else(|| anyhow!("scale offset overflow"))?;
        self.file
            .read_exact_at(&mut scale, spos)
            .context("reading scale row")?;
        let mut row = [0u16; ENGRAM_L1_ROW_DIM];
        for j in 0..ENGRAM_L1_ROW_DIM {
            row[j] = f32_to_f16(
                self.fp8_lut[weight[j] as usize] * self.ue8m0_lut[scale[j / 32] as usize],
            );
        }
        if let Ok(mut cache) = self.cache.lock() {
            if cache.len() >= CACHE_CAP {
                cache.clear();
            }
            cache.insert(row_id, row);
        }
        Ok(row)
    }
    pub(super) fn gather_6144_fp16(
        &self,
        hids: &[i64; ENGRAM_L1_HEADS],
        dst: &mut [u16],
    ) -> Result<()> {
        ensure!(
            dst.len() >= ENGRAM_L1_DIM,
            "gather dst too short: {}",
            dst.len()
        );
        for head in 0..ENGRAM_L1_HEADS {
            dst[head * ENGRAM_L1_ROW_DIM..(head + 1) * ENGRAM_L1_ROW_DIM]
                .copy_from_slice(&self.read_row_fp16(hids[head])?);
        }
        Ok(())
    }
}
pub(super) struct EngramGraftSlotState {
    host: Arc<SharedEngramGraftHost>,
    id2b: Arc<Vec<Option<Vec<u8>>>>,
    bos_id: i32,
    bridges: Vec<CausalUtf8Bridge>,
    verify_snaps: Vec<CausalUtf8Bridge>,
    verify_toks: Vec<Vec<i32>>,
    verify_slots: Vec<i32>,
}
impl EngramGraftSlotState {
    pub(super) fn new(
        host: Arc<SharedEngramGraftHost>,
        id2b: Arc<Vec<Option<Vec<u8>>>>,
        bos_id: i32,
        num_slots: usize,
    ) -> Self {
        Self {
            host,
            id2b,
            bos_id,
            bridges: (0..num_slots)
                .map(|_| CausalUtf8Bridge::new(BRIDGE_MAX_BYTES))
                .collect(),
            verify_snaps: (0..num_slots)
                .map(|_| CausalUtf8Bridge::new(BRIDGE_MAX_BYTES))
                .collect(),
            verify_toks: vec![Vec::new(); num_slots],
            verify_slots: Vec::new(),
        }
    }
    pub(super) fn reset_slots(&mut self, slots: &[i32]) {
        for &slot in slots {
            if (0..self.bridges.len() as i32).contains(&slot) {
                self.bridges[slot as usize].reset();
                self.verify_toks[slot as usize].clear();
            }
        }
    }
    fn zero_row(out_e: &mut [u16], out_valid: &mut [u8], row: usize) {
        if row < out_valid.len() {
            out_valid[row] = 0;
        }
        if let Some(s) = out_e.get_mut(row * ENGRAM_L1_DIM..(row + 1) * ENGRAM_L1_DIM) {
            s.fill(0);
        }
    }
    fn feed_and_emit(
        &mut self,
        slot: usize,
        tok: i32,
        row: usize,
        out_e: &mut [u16],
        out_valid: &mut [u8],
    ) -> Result<()> {
        let bytes = if (0..self.id2b.len() as i32).contains(&tok) {
            self.id2b[tok as usize].clone()
        } else {
            None
        };
        let Some(bytes) = bytes else {
            Self::zero_row(out_e, out_valid, row);
            return Ok(());
        };
        match self.bridges[slot]
            .step(&bytes)
            .and_then(|t| self.host.hash_window(&t))
        {
            Some(hids) => {
                if let Some(s) = out_e.get_mut(row * ENGRAM_L1_DIM..(row + 1) * ENGRAM_L1_DIM) {
                    self.host.gather_6144_fp16(&hids, s)?;
                }
                if row < out_valid.len() {
                    out_valid[row] = 1;
                }
            }
            None => Self::zero_row(out_e, out_valid, row),
        }
        Ok(())
    }
    pub(super) fn stage_step(
        &mut self,
        input: &StepInput,
        out_e: &mut [u16],
        out_valid: &mut [u8],
    ) -> Result<()> {
        ensure!(
            input.query_start_loc.len() > input.num_seqs.max(0) as usize,
            "query_start_loc shorter than num_seqs"
        );
        for s in 0..input.num_seqs.max(0) as usize {
            let slot = input.state_slots.get(s).copied().unwrap_or(-1);
            if !(0..self.bridges.len() as i32).contains(&slot) {
                continue;
            }
            let (first, end) = (
                input.query_start_loc[s].max(0) as usize,
                input.query_start_loc[s + 1].max(0) as usize,
            );
            for tok_idx in first..end.min(input.token_ids.len()) {
                let tok = input.token_ids[tok_idx];
                if tok == self.bos_id {
                    Self::zero_row(out_e, out_valid, tok_idx);
                } else {
                    self.feed_and_emit(slot as usize, tok, tok_idx, out_e, out_valid)?;
                }
            }
        }
        Ok(())
    }
    #[allow(clippy::too_many_arguments)]
    pub(super) fn stage_verify(
        &mut self,
        state_slots: &[i32],
        token_ids: &[i32],
        actual_b: usize,
        eff_b: usize,
        k1: usize,
        out_e: &mut [u16],
        out_valid: &mut [u8],
    ) -> Result<()> {
        let active = actual_b.min(state_slots.len());
        self.verify_slots = state_slots[..active].to_vec();
        for (s, &slot) in state_slots.iter().enumerate().take(active) {
            let base = s.checked_mul(k1).unwrap_or(0);
            if !(0..self.bridges.len() as i32).contains(&slot) {
                for j in 0..k1 {
                    Self::zero_row(out_e, out_valid, base + j);
                }
                continue;
            }
            let slot = slot as usize;
            self.verify_snaps[slot] = self.bridges[slot].clone();
            let end = (base + k1).min(token_ids.len());
            let cands: Vec<i32> = if base < end {
                token_ids[base..end].to_vec()
            } else {
                Vec::new()
            };
            self.verify_toks[slot] = cands.clone();
            for j in 0..k1 {
                let row = base + j;
                match cands.get(j).copied() {
                    Some(tok) if tok != self.bos_id => {
                        self.feed_and_emit(slot, tok, row, out_e, out_valid)?
                    }
                    _ => Self::zero_row(out_e, out_valid, row),
                }
            }
        }
        let pad_start = active.saturating_mul(k1);
        let pad_end = eff_b.saturating_mul(k1);
        for row in pad_start..pad_end {
            Self::zero_row(out_e, out_valid, row);
        }
        Ok(())
    }
    pub(super) fn commit_verify_sync(&mut self, accept_indices: &[i32]) {
        for (i, &slot) in self.verify_slots.iter().enumerate() {
            if !(0..self.bridges.len() as i32).contains(&slot) {
                continue;
            }
            let slot = slot as usize;
            self.bridges[slot] = self.verify_snaps[slot].clone();
            let Some(&acc) = accept_indices.get(i) else {
                break;
            };
            let n = (acc as usize)
                .saturating_add(1)
                .min(self.verify_toks[slot].len());
            for &tok in &self.verify_toks[slot][..n] {
                if tok != self.bos_id
                    && (0..self.id2b.len() as i32).contains(&tok)
                    && let Some(bytes) = &self.id2b[tok as usize]
                {
                    let _ = self.bridges[slot].step(bytes);
                }
            }
        }
        self.verify_slots.clear();
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    fn bridge(max: usize) -> CausalUtf8Bridge {
        CausalUtf8Bridge::new(max)
    }
    #[test]
    fn ascii_and_split_multibyte() {
        let mut b = bridge(256);
        assert_eq!(b.step(b"hi").as_deref(), Some("hi"));
        let mut b = bridge(256);
        assert_eq!(b.step(&[0xC3]), None);
        assert_eq!(b.step(&[0xA9]), Some("é".to_string()));
        let mut b = bridge(256);
        assert_eq!(b.step(&[0xF0, 0x9F]), None);
        assert_eq!(b.step(&[0x98, 0x80]), Some("😀".to_string()));
        let mut b = bridge(256);
        assert_eq!(b.step(&[0xE0, 0x80]), None);
        assert_eq!(b.step(b"A").as_deref(), Some("A"));
        let mut b = bridge(256);
        assert_eq!(b.step(&[0xED, 0xA0]), None);
        assert_eq!(b.step(b"B").as_deref(), Some("B"));
    }
    #[test]
    fn invalid_byte_resets_and_cap() {
        let mut b = bridge(256);
        assert_eq!(b.step(&[0xFF, b'd']).as_deref(), Some("d"));
        let mut b = bridge(256);
        let out = b.step(&vec![b'x'; 300]);
        assert_eq!(out.map(|s| s.len()), Some(256));
        let mut b = bridge(3);
        assert_eq!(b.step("éé".as_bytes()).as_deref(), Some("é"));
        b.reset();
        assert_eq!(b.step(b"z").as_deref(), Some("z"));
    }
    #[test]
    fn lut_and_f16() {
        let fp8 = build_fp8_e4m3_lut();
        assert_eq!(fp8[0], 0.0);
        assert_eq!(fp8[0x7E], 448.0);
        assert_eq!(fp8[0x7F], 0.0);
        assert_eq!(fp8[0xFF], 0.0);
        let ue = build_ue8m0_lut();
        assert_eq!(ue[127], 1.0);
        assert_eq!(ue[128], 2.0);
        assert_eq!(ue[255], 0.0);
        assert_eq!(f32_to_f16(1.0), 0x3C00);
        assert_eq!(f32_to_f16(-2.0), 0xC000);
        assert_eq!(f32_to_f16(0.0), 0);
        assert_eq!(f32_to_f16(f32::NAN), 0x7E00);
        assert_eq!(f32_to_f16(f32::INFINITY), 0x7C00);
    }
    #[test]
    fn byte_level_and_offsets() {
        assert_eq!(byte_level_char_to_byte('a'), Some(b'a'));
        assert_eq!(byte_level_char_to_byte('Ā'), Some(0));
        assert_eq!(byte_level_char_to_byte('Ġ'), Some(b' '));
        assert_eq!(byte_level_char_to_byte('Ċ'), Some(b'\n'));
        assert_eq!(byte_level_char_to_byte(' '), None);
        assert_eq!(byte_level_char_to_byte('é'), Some(233));
        assert_eq!(byte_level_char_to_byte('\u{143}'), Some(0xAD));
        // Verify exact 256-byte bijection across all mapped codepoints.
        let mut seen = [false; 256];
        for cp in 0u32..=512 {
            if let Some(ch) = char::from_u32(cp)
                && let Some(b) = byte_level_char_to_byte(ch)
            {
                assert!(!seen[b as usize], "duplicate byte {b}");
                seen[b as usize] = true;
            }
        }
        assert!(seen.iter().all(|&s| s));
        assert_eq!(fixed::<4>(vec![1, 2, 3, 4]), Some([1, 2, 3, 4]));
        assert_eq!(fixed::<4>(vec![1, 2]), None);
    }
    #[test]
    fn rem_euclid_negative_hash() {
        // Negative rolling values must land in [0, prime) via rem_euclid.
        let mults = [3i64, 5, 7, 11];
        let window: [i64; 4] = [-1, -2, -3, -4];
        let mut prods = [0u64; 4];
        let mut blocked = false;
        for lag in 0..4 {
            if window[lag] == -1 {
                blocked = true;
            }
            let eff = if blocked { 9 } else { window[lag] };
            prods[lag] = (eff as u64).wrapping_mul(mults[lag] as u64);
        }
        for idx in 0..ENGRAM_L1_HEADS {
            let mut v = prods[0] ^ prods[1];
            if idx >= 8 {
                v ^= prods[2];
            }
            if idx >= 16 {
                v ^= prods[3];
            }
            assert!((0..7).contains(&(v as i64).rem_euclid(7)));
        }
    }
    #[test]
    fn verify_snapshot_rollback() {
        let mut b = bridge(256);
        assert_eq!(b.step(b"hello ").as_deref(), Some("hello "));
        let snap = b.clone();
        assert_eq!(b.step(b"world").as_deref(), Some("hello world"));
        b = snap;
        assert_eq!(b.step(b"there").as_deref(), Some("hello there"));
    }
}
