// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// 1CatRT V2 — Offline QSA-indexer training dump.
//
// `ONETCAT_DUMP_DIR=<dir>` enables capture: every PREFILL step copies the
// attention-input hidden state (BF16 bits as u16) of each full-attention layer
// into a per-process buffer; capturing the highest full-attention layer of the
// step completes the set and writes `dump_<n>.bin` + `dump_<n>.json`.
//
// Decode steps (max_q_len == 1) are skipped — training uses prefill states.
// A long prompt split into several prefill chunks writes one file per chunk;
// the caller concatenates chunks belonging to the same request in order.
// Because capture performs a synchronous D2H copy, dump builds must be served
// with `--no-cudagraph` (and `--gpu-memory-util 0.98` to keep KV blocks).

use std::collections::BTreeMap;
use std::fs;
use std::path::PathBuf;
use std::sync::{Mutex, OnceLock};

use anyhow::Result;
use onecat_ops::{DevicePtr, OnecatStream};
use onecat_ops::mem as ops_mem;

struct DumpState {
    dir: PathBuf,
    next: usize,
    buf: BTreeMap<usize, Vec<u16>>,
}

static DUMP: OnceLock<Option<Mutex<DumpState>>> = OnceLock::new();

fn dump_state() -> Option<&'static Mutex<DumpState>> {
    DUMP
        .get_or_init(|| {
            std::env::var("ONETCAT_DUMP_DIR")
                .ok()
                .filter(|s| !s.is_empty())
                .map(|dir| {
                    Mutex::new(DumpState {
                        dir: PathBuf::from(dir),
                        next: 0,
                        buf: BTreeMap::new(),
                    })
                })
        })
        .as_ref()
}

/// Captures `src[0 .. num_tokens*hidden]` (BF16 bits) for `layer` when the dump is
/// active and this is a prefill step. When `layer == last_layer` (the last
/// full-attention layer, captured last within the step), the complete per-layer
/// blob is written to `dump_<n>.bin` + `dump_<n>.json` and the buffer resets.
pub fn maybe_capture(
    layer: usize,
    src: DevicePtr,
    num_tokens: usize,
    hidden: usize,
    max_q_len: i32,
    last_layer: usize,
    stream: OnecatStream,
) -> Result<()> {
    let Some(m) = dump_state() else { return Ok(()) };
    if max_q_len <= 1 {
        return Ok(()) // decode step — training wants prefill states only
    }
    let data = ops_mem::read_device_vec::<u16>(src, num_tokens * hidden, stream)?;
    let mut c = m.lock().unwrap();
    c.buf.entry(layer).or_default().extend_from_slice(&data);
    if layer == last_layer {
        let mut blob: Vec<u16> = Vec::new();
        let mut meta: Vec<(usize, usize)> = Vec::new();
        for (l, v) in c.buf.iter() {
            meta.push((*l, v.len()));
            blob.extend_from_slice(v);
        }
        let idx = c.next;
        c.next += 1;
        fs::create_dir_all(&c.dir)?;
        let bytes: Vec<u8> = blob.iter().flat_map(|w| w.to_le_bytes()).collect();
        fs::write(c.dir.join(format!("dump_{idx:04}.bin")), &bytes)?;
        fs::write(
            c.dir.join(format!("dump_{idx:04}.json")),
            format!("{{\"layers\": {:?}, \"hidden\": {}}}\n", meta, hidden),
        )?;
        c.buf.clear();
    }
    Ok(())
}