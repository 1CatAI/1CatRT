// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// 1Cat-vLLM 2.0.0 — Parallel pread, page-cache hints, and GPU in-arena QPN2 / AWQ_QPN repacking.

use std::collections::HashMap;
use std::fs::File;
use std::os::unix::fs::FileExt;
use std::path::{Path, PathBuf};

use anyhow::{Context, Result, bail};
use onecat_ops::linear as ops_linear;
use onecat_ops::mem as ops_mem;
use onecat_ops::moe as ops_moe;
use onecat_ops::{
    DeviceBuffer, DeviceMutPtr, DevicePtr, OnecatDtype, OnecatError, OnecatQuantLayout,
    OnecatStatus, Session, stream_sync,
};
use tracing::{debug, warn};

use crate::format::{FNV1A_64_BASIS, OnecwManifest, OnecwTensorMeta, fnv1a_64_update};
use crate::loader::LoadedTensor;

#[inline]
pub(crate) fn is_unsupported(err: &anyhow::Error) -> bool {
    matches!(
        err.downcast_ref::<OnecatError>(),
        Some(OnecatError::Abi {
            status: OnecatStatus::ONECAT_ERR_UNSUPPORTED,
            ..
        })
    )
}

/// Reader threads per rank: `asked`, or more where the CPUs allow it. Copying out of the page
/// cache at 1.5 GB/s per thread, two threads fill half of what a V100's PCIe link takes.
pub(crate) fn reader_threads(asked: usize, world: usize) -> usize {
    let cpus = std::thread::available_parallelism().map_or(1, usize::from);
    (cpus / (2 * world.max(1))).min(8).max(asked).clamp(1, 32)
}

/// Multi-threaded pread of `[file_offset .. file_offset + total_len)` into `host_ptr`.
pub(crate) fn pread_parallel(
    file: &File,
    host_ptr: *mut u8,
    file_offset: u64,
    total_len: usize,
    n_threads: usize,
) -> Result<()> {
    // Only spin up sub-threads if chunk is >= 512 KiB and n_threads > 1.
    let min_slice = 256 * 1024;
    let effective_threads = n_threads.min((total_len / min_slice).max(1));
    if effective_threads <= 1 {
        let dst = unsafe { std::slice::from_raw_parts_mut(host_ptr, total_len) };
        file.read_exact_at(dst, file_offset)
            .with_context(|| format!("pread failed at offset {file_offset} len {total_len}"))?;
        return Ok(());
    }

    let base_addr = host_ptr as usize;
    let stride = total_len.div_ceil(effective_threads);

    std::thread::scope(|scope| {
        let mut handles = Vec::with_capacity(effective_threads);
        for tid in 0..effective_threads {
            let start = tid * stride;
            if start >= total_len {
                break;
            }
            let len = (total_len - start).min(stride);
            let f_off = file_offset + start as u64;
            let ptr_addr = base_addr + start;
            handles.push(scope.spawn(move || -> Result<()> {
                let slice = unsafe { std::slice::from_raw_parts_mut(ptr_addr as *mut u8, len) };
                file.read_exact_at(slice, f_off)
                    .with_context(|| format!("pread failed at offset {f_off} len {len}"))?;
                Ok(())
            }));
        }
        for h in handles {
            match h.join() {
                Ok(res) => res?,
                Err(_) => bail!("pread worker thread panicked"),
            }
        }
        Ok(())
    })
}

/// A tensor whose recorded FNV-1a hash is checked while the payload is read.
struct HashedTensor {
    name: String,
    /// Byte range `[start, end)` of the tensor in the file's payload.
    start: u64,
    end: u64,
    /// Payload position of the first byte that is not hashed yet.
    next: u64,
    expected: u64,
    state: u64,
}

/// Checks the per-tensor hashes a pack recorded (`fnv64 != 0`) on the bytes the loader reads
/// anyway, with no second pass over the file. Tensors without a recorded hash are not checked.
/// Every hashed tensor has to arrive completely: `finish` fails the load otherwise.
pub(crate) struct PayloadChecks {
    /// The rank file, named in every refusal.
    path: PathBuf,
    /// In payload order, which is the order the loader reads in.
    hashed: Vec<HashedTensor>,
    /// First tensor that is not complete yet.
    first_open: usize,
}

impl PayloadChecks {
    /// Collects the hashed tensors of the rank file `path` from the manifest the loader uses:
    /// `skips` are the payload ranges it does not read, already closed in the manifest's offsets.
    /// A hashed tensor that does not lie inside the `data_bytes` of payload is refused.
    pub(crate) fn new(
        manifest: &OnecwManifest,
        skips: &[(u64, u64)],
        data_bytes: u64,
        path: &Path,
    ) -> Result<Self> {
        let base = manifest.file_data_offset_in_arena;
        let mut hashed = Vec::new();
        for t in &manifest.tensors {
            if t.fnv64 == 0 || t.nbytes == 0 || t.offset < base {
                continue;
            }
            let mut start = t.offset - base;
            for &(skip_start, skip_end) in skips {
                if start >= skip_start {
                    start += skip_end - skip_start;
                }
            }
            let end = start + t.nbytes;
            if end > data_bytes {
                bail!(
                    "hashed tensor '{}' ends at byte {end} of the {data_bytes}-byte payload of {}",
                    t.name,
                    path.display()
                );
            }
            hashed.push(HashedTensor {
                name: t.name.clone(),
                start,
                end,
                next: start,
                expected: t.fnv64,
                state: FNV1A_64_BASIS,
            });
        }
        hashed.sort_by_key(|h| h.start);
        Ok(Self {
            path: path.to_path_buf(),
            hashed,
            first_open: 0,
        })
    }

    /// Hashes the parts of `bytes`, the payload from byte `file_rel` on, that belong to hashed
    /// tensors, and fails naming the tensor that `bytes` completes with a hash other than the
    /// recorded one. The payload has to arrive in order: a hashed tensor whose next byte lies
    /// before `file_rel` was passed over, and that fails too.
    pub(crate) fn feed(&mut self, file_rel: u64, bytes: &[u8]) -> Result<()> {
        let read_end = file_rel + bytes.len() as u64;
        while let Some(h) = self.hashed.get_mut(self.first_open) {
            if h.next < file_rel {
                bail!(
                    "tensor '{}' was not read completely: bytes {}..{file_rel} of the payload \
                     did not reach its FNV-1a check",
                    h.name,
                    h.next
                );
            }
            let hi = h.end.min(read_end);
            if h.next >= hi {
                break;
            }
            let piece = &bytes[(h.next - file_rel) as usize..(hi - file_rel) as usize];
            h.state = fnv1a_64_update(h.state, piece);
            h.next = hi;
            if hi < h.end {
                break;
            }
            if h.state != h.expected {
                bail!(
                    "tensor '{}' FNV-1a mismatch: expected {:#018x}, got {:#018x}",
                    h.name,
                    h.expected,
                    h.state
                );
            }
            self.first_open += 1;
        }
        Ok(())
    }

    /// Fails when the payload ended before every hashed tensor was complete; the loader calls it
    /// after its last read.
    pub(crate) fn finish(&self) -> Result<()> {
        if let Some(h) = self.hashed.get(self.first_open) {
            bail!(
                "tensor '{}' of {} was not read completely: its FNV-1a check stopped at byte {} \
                 of {}..{}",
                h.name,
                self.path.display(),
                h.next,
                h.start,
                h.end
            );
        }
        Ok(())
    }

    /// `pread_parallel` of the `len` payload bytes from `file_rel` on (at `file_offset` in the
    /// file) into `host_ptr`, hashed as they arrive.
    pub(crate) fn pread(
        &mut self,
        file: &File,
        host_ptr: *mut u8,
        file_offset: u64,
        file_rel: usize,
        len: usize,
        n_threads: usize,
    ) -> Result<()> {
        pread_parallel(file, host_ptr, file_offset, len, n_threads)?;
        // SAFETY: `pread_parallel` has just filled the `len` bytes at `host_ptr`, and nothing
        // writes to them while the slice is alive.
        let bytes = unsafe { std::slice::from_raw_parts(host_ptr, len) };
        self.feed(file_rel as u64, bytes)
            .with_context(|| format!("checking {}", self.path.display()))
    }
}

pub(crate) fn should_evict_page_cache() -> bool {
    #[cfg(target_os = "linux")]
    {
        if let Ok(text) = std::fs::read_to_string("/proc/meminfo") {
            for line in text.lines() {
                if let Some(rest) = line.strip_prefix("MemTotal:")
                    && let Some(kb_str) = rest.split_whitespace().next()
                    && let Ok(kb) = kb_str.parse::<u64>()
                {
                    // Only evict page cache on hosts with < 32 GiB RAM.
                    return kb < 32 * 1024 * 1024;
                }
            }
        }
        false
    }
    #[cfg(not(target_os = "linux"))]
    {
        false
    }
}

pub(crate) fn advise_sequential(file: &File, offset: u64, len: u64) {
    #[cfg(target_os = "linux")]
    {
        use std::os::unix::io::AsRawFd;
        unsafe {
            let _ = libc::posix_fadvise(
                file.as_raw_fd(),
                offset as libc::off_t,
                len as libc::off_t,
                libc::POSIX_FADV_SEQUENTIAL,
            );
        }
    }
    #[cfg(not(target_os = "linux"))]
    {
        let _ = (file, offset, len);
    }
}

pub(crate) fn advise_dontneed(file: &File, offset: u64, len: u64) {
    #[cfg(target_os = "linux")]
    {
        use std::os::unix::io::AsRawFd;
        unsafe {
            let _ = libc::posix_fadvise(
                file.as_raw_fd(),
                offset as libc::off_t,
                len as libc::off_t,
                libc::POSIX_FADV_DONTNEED,
            );
        }
    }
    #[cfg(not(target_os = "linux"))]
    {
        let _ = (file, offset, len);
    }
}

/// Repacks every eligible `ONECAT_LAYOUT_NVFP4_RAW` `(weight_packed, weight_scale)` pair
/// with `n % 32 == 0 && k % 16 == 0` into `ONECAT_LAYOUT_NVFP4_QPN2` in-place inside
/// the VRAM Weight Arena using a single temporary staging buffer.
pub(crate) fn repack_nvfp4_in_arena(
    sess: &Session,
    arena: &DeviceBuffer,
    ordered_metas: &[OnecwTensorMeta],
    tensors: &mut HashMap<String, LoadedTensor>,
    strict_plan: bool,
) -> Result<usize> {
    struct RepackItem {
        codes_name: String,
        scales_name: String,
        codes_offset: usize,
        codes_nbytes: usize,
        scales_offset: usize,
        scales_nbytes: usize,
        n: i32,
        k: i32,
    }

    let mut items = Vec::new();
    let mut max_codes = 0usize;
    let mut max_scales = 0usize;

    for tm in ordered_metas {
        if !tm.name.ends_with(".weight_packed") {
            continue;
        }
        let Some(lt) = tensors.get(&tm.name) else {
            continue;
        };
        if lt.layout != OnecatQuantLayout::ONECAT_LAYOUT_NVFP4_RAW || lt.shape.len() != 2 {
            continue;
        }
        let n = lt.shape[0] as i32;
        let k = (lt.shape[1] * 2) as i32;
        if n <= 0 || k <= 0 || n % 32 != 0 || k % 16 != 0 {
            debug!(
                name = %tm.name,
                n,
                k,
                "keeping NVFP4_RAW for non-32-aligned projection"
            );
            continue;
        }
        let scales_name = tm.name.replace(".weight_packed", ".weight_scale");
        let Some(sc) = tensors.get(&scales_name) else {
            continue;
        };
        let codes_nbytes = lt.nbytes as usize;
        let scales_nbytes = sc.nbytes as usize;
        max_codes = max_codes.max(codes_nbytes);
        max_scales = max_scales.max(scales_nbytes);
        items.push(RepackItem {
            codes_name: tm.name.clone(),
            scales_name,
            codes_offset: lt.offset as usize,
            codes_nbytes,
            scales_offset: sc.offset as usize,
            scales_nbytes,
            n,
            k,
        });
    }

    if items.is_empty() {
        return Ok(0);
    }

    let stage_codes = sess.alloc_buffer(max_codes)?;
    let stage_scales = sess.alloc_buffer(max_scales)?;
    let stream = sess.compute_stream();

    let mut repacked = 0usize;
    for item in &items {
        let raw_codes = DeviceMutPtr::from_buf_offset(arena, item.codes_offset);
        let raw_scales = DeviceMutPtr::from_buf_offset(arena, item.scales_offset);
        match ops_linear::repack_nvfp4_to_qpn2(
            sess,
            raw_codes.as_const(),
            raw_scales.as_const(),
            DeviceMutPtr::from_buf(&stage_codes),
            DeviceMutPtr::from_buf(&stage_scales),
            (item.n, item.k),
            stream,
        ) {
            Ok(()) => {
                ops_mem::memcpy_d2d_async(
                    raw_codes,
                    DevicePtr::from_buf(&stage_codes),
                    item.codes_nbytes,
                    stream,
                )?;
                ops_mem::memcpy_d2d_async(
                    raw_scales,
                    DevicePtr::from_buf(&stage_scales),
                    item.scales_nbytes,
                    stream,
                )?;
                if let Some(t) = tensors.get_mut(&item.codes_name) {
                    t.layout = OnecatQuantLayout::ONECAT_LAYOUT_NVFP4_QPN2;
                }
                if let Some(t) = tensors.get_mut(&item.scales_name) {
                    t.layout = OnecatQuantLayout::ONECAT_LAYOUT_NVFP4_QPN2;
                }
                repacked += 1;
            }
            Err(e) if !strict_plan && is_unsupported(&e) => {
                warn!(
                    name = %item.codes_name,
                    "onecat_repack_nvfp4_to_qpn2 returned UNSUPPORTED; keeping NVFP4_RAW"
                );
                break;
            }
            Err(e) => return Err(e),
        }
    }

    stream_sync(stream)?;
    Ok(repacked)
}

pub(crate) use crate::loader_wna16::{infer_wna16_group_sizes, repack_wna16_in_arena};

/// Repacks eligible 2D `ONECAT_LAYOUT_FP8_BLOCK32` (32x32 or 128x128 blockwise) weights into
/// `ONECAT_LAYOUT_FP8_QPN8` in-place inside the VRAM Weight Arena under the strict universal
/// SM70/SM75/SM86 alignment contract (`n % 32 == 0`, `k % 128 == 0`, `bn % 32 == 0`,
/// `bk % 16 == 0`). Skips non-linear / row-sliced special projections (`engram`, `visual`,
/// `wo_a`, `lm_head`, `embed_tokens`, MoE routers).
pub(crate) fn repack_fp8_in_arena(
    sess: &Session,
    arena: &DeviceBuffer,
    ordered_metas: &[OnecwTensorMeta],
    tensors: &mut HashMap<String, LoadedTensor>,
    strict_plan: bool,
) -> Result<usize> {
    struct Fp8RepackItem {
        name: String,
        offset: usize,
        nbytes: usize,
        n: i32,
        k: i32,
    }
    let mut items = Vec::new();
    let mut max_bytes = 0usize;
    for tm in ordered_metas {
        let Some(prefix) = tm.name.strip_suffix(".weight") else {
            continue;
        };
        if tm.name.contains("engram")
            || tm.name.contains("visual")
            || tm.name.contains(".wo_a.")
            || tm.name.contains("lm_head")
            || tm.name.contains("embed_tokens")
            || tm.name.ends_with(".mlp.gate.weight")
            || tm.name.ends_with(".moe.gate.weight")
            || tm.name.ends_with(".router.weight")
        {
            continue;
        }
        let Some(lt) = tensors.get(&tm.name) else {
            continue;
        };
        if lt.dtype != OnecatDtype::ONECAT_DTYPE_FP8_E4M3
            || lt.layout != OnecatQuantLayout::ONECAT_LAYOUT_FP8_BLOCK32
            || lt.shape.len() != 2
        {
            continue;
        }
        let (n, k) = (lt.shape[0] as i32, lt.shape[1] as i32);
        if n <= 0 || k <= 0 || n % 32 != 0 || k % 128 != 0 || lt.nbytes != (n as u64) * (k as u64) {
            continue;
        }
        let Some(sc) = tensors.get(&format!("{prefix}.weight_scale_inv")) else {
            continue;
        };
        if sc.shape.len() != 2 || sc.shape[0] <= 0 || sc.shape[1] <= 0 {
            continue;
        }
        let bn = n / sc.shape[0] as i32;
        let bk = k / sc.shape[1] as i32;
        if bn < 32 || bn % 32 != 0 || !matches!(bk, 16 | 32 | 64 | 128) {
            continue;
        }
        max_bytes = max_bytes.max(lt.nbytes as usize);
        items.push(Fp8RepackItem {
            name: tm.name.clone(),
            offset: lt.offset as usize,
            nbytes: lt.nbytes as usize,
            n,
            k,
        });
    }
    if items.is_empty() {
        return Ok(0);
    }
    let stage = sess.alloc_buffer(max_bytes)?;
    let stream = sess.compute_stream();
    let mut repacked = 0usize;
    for item in &items {
        let raw_w = DeviceMutPtr::from_buf_offset(arena, item.offset);
        match ops_moe::moe_fp8_qpn8_prepack(
            raw_w.as_const(),
            DeviceMutPtr::from_buf(&stage),
            1,
            item.n,
            item.k,
            stream,
        ) {
            Ok(()) => {
                ops_mem::memcpy_d2d_async(raw_w, DevicePtr::from_buf(&stage), item.nbytes, stream)?;
                if let Some(t) = tensors.get_mut(&item.name) {
                    t.layout = OnecatQuantLayout::ONECAT_LAYOUT_FP8_QPN8;
                }
                repacked += 1;
            }
            Err(e) if !strict_plan && is_unsupported(&e) => {
                warn!(name = %item.name, "fp8_qpn8_prepack UNSUPPORTED; keeping FP8_BLOCK128");
                break;
            }
            Err(e) => return Err(e),
        }
    }
    stream_sync(stream)?;
    Ok(repacked)
}

pub(crate) fn repack_arena_weights(
    sess: &Session,
    arena: &DeviceBuffer,
    ordered_metas: &[OnecwTensorMeta],
    tensors: &mut HashMap<String, LoadedTensor>,
    strict_plan: bool,
) -> Result<usize> {
    let mut n = repack_nvfp4_in_arena(sess, arena, ordered_metas, tensors, strict_plan)?;
    n += repack_wna16_in_arena(sess, arena, ordered_metas, tensors, strict_plan)?;
    n += repack_fp8_in_arena(sess, arena, ordered_metas, tensors, strict_plan)?;
    Ok(n)
}

#[cfg(test)]
#[path = "loader_checksum_tests.rs"]
mod checksum_tests;
