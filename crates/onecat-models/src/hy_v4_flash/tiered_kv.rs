// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// 1CatRT — Hy4 / Hy4.1-Flash Active Sparse Host KV (Single-Tensor MLA Tiered KV).
// Zero unsafe. Zero production `.unwrap()/.expect()`.
//
// Keeps 100% of compressed-indexer keys GPU-resident for all virtual blocks (768 MiB at 1M),
// allocates the full remaining GPU VRAM as an L1 hot sparse-MLA KV pool, and backs overflow
// pages in pinned UVA Host RAM using `onecat_tiered_kv_*` single-tensor mode (`hot_v == NULL`).
// Requests within GPU L1 run on the zero-overhead Fast Path with 0 extra kernels.

use std::ffi::c_void;
use std::ptr;

use anyhow::{Context, Result, bail};
use onecat_ops::attention as ops_attn;
use onecat_ops::host::{reset_thread_numa_policy, set_thread_numa_interleave};
use onecat_ops::mem as ops_mem;
use onecat_ops::{
    DeviceBuffer, DeviceMutPtr, DevicePtr, Event, OnecatStream, OnecatTieredKvLayerDesc,
    OnecatTieredKvPackDesc, OnecatTieredKvResolveDesc, OnecatTieredKvWriteDesc, PinnedBuf,
    Session, Stream,
};
use onecat_plan::HostKvPlan;
use tracing::info;

use crate::StepInput;

use super::types::SparseKvStorage;

const MAX_IDX_VRAM_FRACTION: f64 = 0.60;
const TIER_SCRATCH_BYTES: usize = 24 << 20;
const MIN_HOT_BLOCKS: usize = 64;
const MIN_ASYNC_WRITE_BEHIND_HOT_SLOTS: usize = 512;

/// Causal flag bit telling `onecat_tiered_kv_resolve_read` that `topk_pages` points directly to
/// Hy4's `[num_tokens, group_topk * 4]` token-index buffer (group `i` -> `tok[i * 4] / block_size`).
pub(super) const HY4_TOPK_TOKEN_STRIDE4_FLAG: i32 = 4;

struct NumaInterleaveGuard(bool);

impl NumaInterleaveGuard {
    fn enter() -> Self {
        Self(set_thread_numa_interleave())
    }
}

impl Drop for NumaInterleaveGuard {
    fn drop(&mut self) {
        if self.0 {
            reset_thread_numa_policy();
        }
    }
}

/// Computes `(total_virtual_blocks, l1_hot_blocks)` for Hy4 Active Sparse Host KV from live
/// post-load `avail_kv_bytes` and `host_kv.active_host_bytes_per_rank`.
/// Returns `None` when Host RAM does not expand beyond `native_usable_blocks`.
#[allow(clippy::too_many_arguments)]
pub(super) fn compute_hy4_tiered_kv_geometry(
    host_kv: &HostKvPlan,
    avail_kv_bytes: usize,
    native_usable_blocks: usize,
    num_sparse_layers: usize,
    block_size: usize,
    data_bytes_per_page: usize,
    scale_bytes_per_page: usize,
    idx_bytes_per_block: usize,
) -> Option<(usize, usize)> {
    if !host_kv.active_sparse_enabled()
        || num_sparse_layers == 0
        || block_size == 0
        || host_kv.active_host_bytes_per_rank == 0
    {
        return None;
    }
    let compact_page_bytes = data_bytes_per_page.checked_add(scale_bytes_per_page)?;
    let host_bytes_per_vblock = num_sparse_layers.checked_mul(compact_page_bytes)?;
    if host_bytes_per_vblock == 0 {
        return None;
    }
    let host_virt_blocks = (host_kv.active_host_bytes_per_rank as usize) / host_bytes_per_vblock;

    // Per-virtual-block GPU VRAM: compressed-indexer keys + page directory (`pb_to_slot` +
    // `seen_epoch`) + global monotonic `generations[B]`.
    let fixed_gpu_per_vblock = idx_bytes_per_block
        .saturating_add(num_sparse_layers * 8)
        .saturating_add(8)
        .max(1);
    let max_fixed_vram = ((avail_kv_bytes as f64) * MAX_IDX_VRAM_FRACTION) as usize;
    let max_indexable = ((i32::MAX as usize) / block_size).checked_sub(2)?;
    let gpu_bounded_virt = (max_fixed_vram / fixed_gpu_per_vblock).min(max_indexable);

    let total_virt = host_virt_blocks.min(gpu_bounded_virt);
    if total_virt <= native_usable_blocks {
        return None;
    }
    let fixed_vram_used = (total_virt + 1).saturating_mul(fixed_gpu_per_vblock);
    let hot_vram_net = avail_kv_bytes
        .saturating_sub(fixed_vram_used)
        .saturating_sub(TIER_SCRATCH_BYTES);
    let hot_bytes_per_slot = num_sparse_layers.saturating_mul(compact_page_bytes + 20);
    if hot_bytes_per_slot == 0 {
        return None;
    }
    let l1_hot = (hot_vram_net / hot_bytes_per_slot)
        .min(total_virt)
        .saturating_sub(1);
    if l1_hot < MIN_HOT_BLOCKS.min(native_usable_blocks) || total_virt <= l1_hot {
        return None;
    }
    Some((total_virt, l1_hot))
}

/// Computes query sub-chunk size so `sub_q * topk_groups <= avail_read` during tiered prefill,
/// guaranteeing zero hot-slot overflow (`kCntOverflow == 0`). Returns `None` for single-shot.
pub(super) fn prefill_sub_queries(
    avail_read: usize,
    topk_groups: usize,
    num_tokens: usize,
    (all_pages, longest_pages): (usize, usize),
) -> Option<usize> {
    let raw_sub = (avail_read / topk_groups.max(1)).max(1);
    if num_tokens <= raw_sub || all_pages <= avail_read {
        return None;
    }
    if longest_pages <= avail_read {
        return Some(num_tokens);
    }
    Some(if raw_sub >= 64 {
        ((raw_sub / 16) * 16).min(256)
    } else if raw_sub >= 8 {
        (raw_sub / 4) * 4
    } else {
        raw_sub
    })
}

struct Hy4TieredLayerDir {
    hot_tags: DeviceBuffer,
    hot_owners: DeviceBuffer,
    hot_pin_epoch: DeviceBuffer,
    hot_write_epoch: DeviceBuffer,
    pb_to_slot: DeviceBuffer,
    seen_epoch: DeviceBuffer,
    miss_list: DeviceBuffer,
    state_hdr: DeviceBuffer,
    counters: DeviceBuffer,
}

pub(super) struct Hy4TieredKv {
    num_layers: usize,
    total_virtual_blocks: usize,
    l1_hot_blocks: usize,
    prefill_block_limit: usize,
    virtual_dummy_block: i32,
    phys_hot_dummy: i32,
    miss_capacity: usize,
    block_size: i32,
    data_bytes_per_page: usize,
    scale_bytes_per_page: usize,
    max_step_tokens: usize,
    max_batch: usize,
    max_blocks_per_seq: usize,
    host_layers: Vec<PinnedBuf<u8>>,
    dir_layers: Vec<Hy4TieredLayerDir>,
    h_generations: Vec<u64>,
    d_generations: DeviceBuffer,
    d_lane_boundary: DeviceBuffer,
    d_seed_ids: DeviceBuffer,
    d_layer_k_ptrs: DeviceBuffer,
    d_layer_ks_ptrs: Option<DeviceBuffer>,
    d_phys_write_slots: DeviceBuffer,
    d_resolved_block_table: DeviceBuffer,
    d_sub_q_start_table: DeviceBuffer,
    d_sub_zero_t2s: DeviceBuffer,
    h_query_start_loc: Vec<i32>,
    seq_pages: (usize, usize),
    write_behind_stream: Stream,
    ev_kv_written: Vec<Event>,
    ev_flush_done: Event,
    overflow_active: bool,
    host_seeded: bool,
}

impl Hy4TieredKv {
    #[allow(clippy::too_many_arguments)]
    pub(super) fn alloc(
        sess: &Session,
        sparse_kv: &SparseKvStorage,
        total_virtual_blocks: usize,
        l1_hot_blocks: usize,
        block_size: usize,
        data_bytes_per_page: usize,
        scale_bytes_per_page: usize,
        max_step_tokens: usize,
        max_batch: usize,
        max_blocks_per_seq: usize,
        rank: usize,
        stream: OnecatStream,
    ) -> Result<Self> {
        let num_layers = sparse_kv.num_layers();
        if num_layers == 0 || total_virtual_blocks <= l1_hot_blocks {
            bail!(
                "Hy4TieredKv::alloc invalid geometry: layers={num_layers} total={total_virtual_blocks} hot={l1_hot_blocks}"
            );
        }
        if !data_bytes_per_page.is_multiple_of(16) || !scale_bytes_per_page.is_multiple_of(16) {
            bail!(
                "Hy4TieredKv::alloc unaligned page sizes data={data_bytes_per_page} scale={scale_bytes_per_page}"
            );
        }
        let hot_capacity = l1_hot_blocks;
        let compact_page_bytes = data_bytes_per_page + scale_bytes_per_page;
        let miss_capacity = hot_capacity
            .max(max_batch * 256)
            .max(max_step_tokens)
            .clamp(256, total_virtual_blocks);

        let mut host_layers = Vec::with_capacity(num_layers);
        let layer_host_bytes = total_virtual_blocks
            .checked_mul(compact_page_bytes)
            .context("Hy4TieredKv host layer byte overflow")?;
        {
            let _numa = NumaInterleaveGuard::enter();
            let total_gib = (num_layers * layer_host_bytes) as f64 / (1024.0 * 1024.0 * 1024.0);
            for li in 0..num_layers {
                let pages = PinnedBuf::prefaulted(sess.device_id(), layer_host_bytes);
                host_layers.push(pages.with_context(|| {
                    format!(
                        "failed to pin {total_gib:.2} GiB Host RAM for Hy4 Active Sparse Host KV \
                         (rank={rank}, layer={li}/{num_layers}); check available host RAM and \
                         `ulimit -l`, or pass a smaller `--hicache-gb`"
                    )
                })?);
            }
        }

        let h_generations = vec![1u64; total_virtual_blocks];
        let d_generations = sess.alloc_buffer(total_virtual_blocks * 8)?;
        d_generations.copy_from_host_slice(&h_generations, stream)?;

        let d_lane_boundary = sess.alloc_buffer(4)?;
        d_lane_boundary.copy_from_host_slice(&[hot_capacity as i32], stream)?;

        let seed_ids: Vec<i32> = (0..hot_capacity as i32).collect();
        let d_seed_ids = sess.alloc_buffer(hot_capacity * 4)?;
        d_seed_ids.copy_from_host_slice(&seed_ids, stream)?;

        let k_addrs: Vec<u64> = (0..num_layers)
            .map(|li| sparse_kv.layer_data_mut_ptr(li) as u64)
            .collect();
        let d_layer_k_ptrs = sess.alloc_buffer(num_layers * 8)?;
        d_layer_k_ptrs.copy_from_host_slice(&k_addrs, stream)?;

        let d_layer_ks_ptrs = if scale_bytes_per_page > 0 {
            let ks_addrs: Vec<u64> = (0..num_layers)
                .map(|li| sparse_kv.layer_scale_mut_ptr(li) as u64)
                .collect();
            let buf = sess.alloc_buffer(num_layers * 8)?;
            buf.copy_from_host_slice(&ks_addrs, stream)?;
            Some(buf)
        } else {
            None
        };

        let mut dir_layers = Vec::with_capacity(num_layers);
        let mut ev_kv_written = Vec::with_capacity(num_layers);
        for _ in 0..num_layers {
            dir_layers.push(Hy4TieredLayerDir {
                hot_tags: sess.alloc_zeroed(hot_capacity * 8, stream)?,
                hot_owners: sess.alloc_zeroed(hot_capacity * 4, stream)?,
                hot_pin_epoch: sess.alloc_zeroed(hot_capacity * 4, stream)?,
                hot_write_epoch: sess.alloc_zeroed(hot_capacity * 4, stream)?,
                pb_to_slot: sess.alloc_zeroed(total_virtual_blocks * 4, stream)?,
                seen_epoch: sess.alloc_zeroed(total_virtual_blocks * 4, stream)?,
                miss_list: sess.alloc_zeroed(miss_capacity * 4, stream)?,
                state_hdr: sess.alloc_zeroed(8 * 4, stream)?,
                counters: sess.alloc_zeroed(8 * 8, stream)?,
            });
            ev_kv_written.push(Event::new(sess, false)?);
        }

        let max_t = max_step_tokens.max(1);
        let max_b = max_batch.max(1);
        let max_p = max_blocks_per_seq.max(1);
        let mut h_sub_q = Vec::with_capacity((max_t + 1) * 2);
        for k in 0..=max_t {
            h_sub_q.push(0i32);
            h_sub_q.push(k as i32);
        }
        let d_sub_q_start_table = sess.alloc_buffer(h_sub_q.len() * 4)?;
        d_sub_q_start_table.copy_from_host_slice(&h_sub_q, stream)?;

        let this = Self {
            num_layers,
            total_virtual_blocks,
            l1_hot_blocks,
            prefill_block_limit: l1_hot_blocks,
            virtual_dummy_block: total_virtual_blocks as i32,
            phys_hot_dummy: hot_capacity as i32,
            miss_capacity,
            block_size: block_size as i32,
            data_bytes_per_page,
            scale_bytes_per_page,
            max_step_tokens: max_t,
            max_batch: max_b,
            max_blocks_per_seq: max_p,
            host_layers,
            dir_layers,
            h_generations,
            d_generations,
            d_lane_boundary,
            d_seed_ids,
            d_layer_k_ptrs,
            d_layer_ks_ptrs,
            d_phys_write_slots: sess.alloc_zeroed(num_layers * max_t * 4, stream)?,
            d_resolved_block_table: sess.alloc_zeroed(max_b * max_p * 4, stream)?,
            d_sub_q_start_table,
            d_sub_zero_t2s: sess.alloc_zeroed(max_t * 4, stream)?,
            h_query_start_loc: Vec::with_capacity(max_b + 1),
            seq_pages: (0, 0),
            write_behind_stream: Stream::new(sess, false)?,
            ev_kv_written,
            ev_flush_done: Event::new(sess, false)?,
            overflow_active: false,
            host_seeded: false,
        };

        for li in 0..num_layers {
            let desc = this.layer_desc(sparse_kv, li);
            ops_attn::tiered_kv_init_directory(&desc, hot_capacity as i32, stream)?;
        }
        if rank == 0 {
            let host_gb = (num_layers * layer_host_bytes) as f64 / (1024.0 * 1024.0 * 1024.0);
            info!(
                sparse_layers = num_layers,
                l1_hot_blocks,
                l1_hot_tokens = l1_hot_blocks * block_size,
                total_virtual_blocks,
                total_virtual_tokens = total_virtual_blocks * block_size,
                host_slab_gb = format_args!("{host_gb:.2}"),
                "initialized Hy4 Active Sparse Host KV (Fast Path <= L1 hot, UVA overflow > L1)"
            );
        }
        Ok(this)
    }

    #[inline]
    pub(super) fn l1_hot_blocks(&self) -> usize {
        self.l1_hot_blocks
    }

    #[inline]
    pub(super) fn limit_prefill(&mut self, blocks: usize) {
        self.prefill_block_limit = blocks;
    }

    #[inline]
    pub(super) fn is_overflow_active(&self) -> bool {
        self.overflow_active
    }

    #[inline]
    pub(super) fn supports_async_write_behind(&self) -> bool {
        self.l1_hot_blocks >= MIN_ASYNC_WRITE_BEHIND_HOT_SLOTS
    }

    #[inline]
    pub(super) fn avail_read_slots(&self, write_pages: usize) -> usize {
        self.l1_hot_blocks
            .min(self.prefill_block_limit)
            .saturating_sub(write_pages)
    }

    #[inline]
    pub(super) fn seq_pages(&self) -> (usize, usize) {
        self.seq_pages
    }

    #[inline]
    pub(super) fn query_start_loc(&self) -> &[i32] {
        &self.h_query_start_loc
    }

    #[inline]
    pub(super) fn sub_q_start_ptr(&self, cur_q: usize) -> DevicePtr {
        let clamped = cur_q.min(self.max_step_tokens);
        DevicePtr::from_buf_offset(&self.d_sub_q_start_table, clamped * 8)
    }

    #[inline]
    pub(super) fn sub_zero_t2s_ptr(&self) -> DevicePtr {
        DevicePtr::from_buf(&self.d_sub_zero_t2s)
    }

    pub(super) fn stage_sequences(&mut self, step: &StepInput) {
        self.h_query_start_loc.clear();
        self.h_query_start_loc
            .extend_from_slice(&step.query_start_loc);
        if !self.overflow_active {
            self.seq_pages = (0, 0);
            return;
        }
        let bs = self.block_size.max(1) as usize;
        let nseq = (step.num_seqs.max(0) as usize).min(step.seq_lens.len());
        let mut all = 0usize;
        let mut longest = 0usize;
        for &len in &step.seq_lens[..nseq] {
            let pages = (len.max(0) as usize).div_ceil(bs);
            all = all.saturating_add(pages);
            longest = longest.max(pages);
        }
        self.seq_pages = (all, longest);
    }

    pub(super) fn stage_dfly_verify(&mut self, num_seqs: usize, k1: usize, base_kv_lens: &[i32]) {
        self.h_query_start_loc.clear();
        for s in 0..=num_seqs {
            self.h_query_start_loc.push((s * k1) as i32);
        }
        if !self.overflow_active {
            self.seq_pages = (0, 0);
            return;
        }
        let bs = self.block_size.max(1) as usize;
        let mut all = 0usize;
        let mut longest = 0usize;
        for &base in base_kv_lens.iter().take(num_seqs) {
            let pages = (base.max(0) as usize + k1).div_ceil(bs);
            all = all.saturating_add(pages);
            longest = longest.max(pages);
        }
        self.seq_pages = (all, longest);
    }

    pub(super) fn layer_desc(
        &self,
        sparse_kv: &SparseKvStorage,
        layer_idx: usize,
    ) -> OnecatTieredKvLayerDesc {
        let dir = &self.dir_layers[layer_idx];
        OnecatTieredKvLayerDesc {
            hot_k: sparse_kv.layer_data_mut_ptr(layer_idx),
            hot_v: ptr::null_mut(),
            hot_ks: sparse_kv.layer_scale_mut_ptr(layer_idx),
            hot_vs: ptr::null_mut(),
            host_pages_base: self.host_layers[layer_idx].as_device_mut_ptr().as_mut_ptr(),
            generations: self.d_generations.as_ptr().cast::<u64>(),
            hot_tags: dir.hot_tags.as_mut_ptr().cast::<u64>(),
            hot_owners: dir.hot_owners.as_mut_ptr().cast::<i32>(),
            hot_pin_epoch: dir.hot_pin_epoch.as_mut_ptr().cast::<u32>(),
            hot_write_epoch: dir.hot_write_epoch.as_mut_ptr().cast::<u32>(),
            pb_to_slot: dir.pb_to_slot.as_mut_ptr().cast::<i32>(),
            seen_epoch: dir.seen_epoch.as_mut_ptr().cast::<u32>(),
            miss_list: dir.miss_list.as_mut_ptr().cast::<i32>(),
            state_hdr: dir.state_hdr.as_mut_ptr().cast::<u32>(),
            counters: dir.counters.as_mut_ptr().cast::<u64>(),
            lane_boundary: self.d_lane_boundary.as_ptr().cast::<i32>(),
            lane_id: 0,
            hot_capacity: self.l1_hot_blocks as i32,
            host_pages: self.total_virtual_blocks as i32,
            miss_capacity: self.miss_capacity as i32,
            block_size: self.block_size,
            data_bytes_per_page: self.data_bytes_per_page as i32,
            scale_bytes_per_page: self.scale_bytes_per_page as i32,
            dcp_size: 1,
            dcp_rank: 0,
            virtual_host_dummy: self.virtual_dummy_block,
            phys_hot_dummy: self.phys_hot_dummy,
        }
    }

    pub(super) fn sync_state(
        &mut self,
        sparse_kv: &SparseKvStorage,
        dirty_generations: &[(i32, u64)],
        overflow_active: bool,
        stream: OnecatStream,
    ) -> Result<()> {
        if !dirty_generations.is_empty() {
            let mut min_vb = usize::MAX;
            let mut max_vb = 0usize;
            let mut applied = 0usize;
            for &(vb_i32, block_gen) in dirty_generations {
                if vb_i32 >= 0 {
                    let vb = vb_i32 as usize;
                    if vb < self.total_virtual_blocks {
                        self.h_generations[vb] = block_gen.max(1);
                        min_vb = min_vb.min(vb);
                        max_vb = max_vb.max(vb);
                        applied += 1;
                    }
                }
            }
            if applied > 0 {
                if applied <= 8 {
                    for &(vb_i32, _) in dirty_generations {
                        if vb_i32 >= 0 && (vb_i32 as usize) < self.total_virtual_blocks {
                            let vb = vb_i32 as usize;
                            ops_mem::memcpy_h2d_slice_async(
                                DeviceMutPtr::from_buf_offset(&self.d_generations, vb * 8),
                                &self.h_generations[vb..=vb],
                                stream,
                            )?;
                        }
                    }
                } else if max_vb - min_vb < 4096 {
                    ops_mem::memcpy_h2d_slice_async(
                        DeviceMutPtr::from_buf_offset(&self.d_generations, min_vb * 8),
                        &self.h_generations[min_vb..=max_vb],
                        stream,
                    )?;
                } else {
                    ops_mem::memcpy_h2d_slice_async(
                        DeviceMutPtr::from_buf(&self.d_generations),
                        &self.h_generations,
                        stream,
                    )?;
                }
            }
        }
        let prev = self.overflow_active;
        if overflow_active && !self.host_seeded {
            self.seed_l1_pages_to_host(sparse_kv, stream)?;
            self.host_seeded = true;
        } else if !overflow_active && prev {
            for li in 0..self.num_layers {
                let desc = self.layer_desc(sparse_kv, li);
                ops_attn::tiered_kv_init_directory(&desc, self.l1_hot_blocks as i32, stream)?;
            }
            self.host_seeded = false;
        }
        self.overflow_active = overflow_active;
        Ok(())
    }

    fn seed_l1_pages_to_host(
        &self,
        sparse_kv: &SparseKvStorage,
        stream: OnecatStream,
    ) -> Result<()> {
        let count = self.l1_hot_blocks;
        for li in 0..self.num_layers {
            let off = li * 8;
            ops_attn::tiered_kv_pack_blocks(
                &OnecatTieredKvPackDesc {
                    layer_k_ptrs: DevicePtr::from_buf_offset(&self.d_layer_k_ptrs, off).as_ptr()
                        as *const *mut c_void,
                    layer_v_ptrs: ptr::null(),
                    layer_ks_ptrs: self.d_layer_ks_ptrs.as_ref().map_or(ptr::null(), |b| {
                        DevicePtr::from_buf_offset(b, off).as_ptr() as *const *mut c_void
                    }),
                    layer_vs_ptrs: ptr::null(),
                    phys_block_ids: self.d_seed_ids.as_ptr().cast::<i32>(),
                    packed_staging: self.host_layers[li].as_device_mut_ptr().as_mut_ptr(),
                    num_blocks: count as i32,
                    num_layers: 1,
                    data_bytes_per_block: self.data_bytes_per_page as i32,
                    scale_bytes_per_block: self.scale_bytes_per_page as i32,
                    pack_to_staging: 1,
                },
                stream,
            )?;
            let desc = self.layer_desc(sparse_kv, li);
            ops_attn::tiered_kv_init_directory(&desc, count as i32, stream)?;
        }
        ops_mem::stream_sync(stream)?;
        info!(
            seeded_hot_pages = count,
            sparse_layers = self.num_layers,
            "seeded Hy4 GPU L1 hot MLA KV pages to Host RAM on active overflow transition"
        );
        Ok(())
    }

    pub(super) fn prepare_layer_writes(
        &self,
        sparse_kv: &SparseKvStorage,
        layer_idx: usize,
        virtual_slots: DevicePtr,
        num_tokens: i32,
        stream: OnecatStream,
    ) -> Result<DevicePtr> {
        let desc = self.layer_desc(sparse_kv, layer_idx);
        let pslots = DeviceMutPtr::from_buf_offset(
            &self.d_phys_write_slots,
            layer_idx * self.max_step_tokens * 4,
        );
        ops_attn::tiered_kv_prepare_writes(
            &desc,
            &OnecatTieredKvWriteDesc {
                virtual_slots: virtual_slots.as_typed_ptr::<i32>(),
                phys_write_slots: pslots.as_typed_mut_ptr::<i32>(),
                num_tokens,
            },
            stream,
        )?;
        Ok(pslots.as_const())
    }

    pub(super) fn flush_layer_writes(
        &self,
        sparse_kv: &SparseKvStorage,
        layer_idx: usize,
        virtual_slots: DevicePtr,
        num_tokens: i32,
        compute_stream: OnecatStream,
    ) -> Result<bool> {
        let desc = self.layer_desc(sparse_kv, layer_idx);
        let pslots = DeviceMutPtr::from_buf_offset(
            &self.d_phys_write_slots,
            layer_idx * self.max_step_tokens * 4,
        );
        let write_desc = OnecatTieredKvWriteDesc {
            virtual_slots: virtual_slots.as_typed_ptr::<i32>(),
            phys_write_slots: pslots.as_typed_mut_ptr::<i32>(),
            num_tokens,
        };
        if self.supports_async_write_behind() {
            let wb = self.write_behind_stream.raw();
            let ev = &self.ev_kv_written[layer_idx];
            ops_mem::event_record(ev, compute_stream)?;
            ops_mem::stream_wait_event(wb, ev)?;
            ops_attn::tiered_kv_flush_writes(&desc, &write_desc, wb)?;
            ops_mem::event_record(&self.ev_flush_done, wb)?;
            Ok(true)
        } else {
            ops_attn::tiered_kv_flush_writes(&desc, &write_desc, compute_stream)?;
            Ok(false)
        }
    }

    #[inline]
    pub(super) fn join_write_behind(&self, compute_stream: OnecatStream) -> Result<()> {
        if self.overflow_active && self.supports_async_write_behind() {
            ops_mem::stream_wait_event(compute_stream, &self.ev_flush_done)?;
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn resolve_layer_read(
        &self,
        sparse_kv: &SparseKvStorage,
        layer_idx: usize,
        src_block_table: DevicePtr,
        topk_indices: DevicePtr,
        seq_lens: DevicePtr,
        query_start_loc: DevicePtr,
        query_positions: DevicePtr,
        num_seqs: i32,
        num_tokens: i32,
        max_blocks_per_seq: i32,
        topk_groups: i32,
        pin_active_writes: bool,
        stream: OnecatStream,
    ) -> Result<DevicePtr> {
        if (num_seqs as usize) > self.max_batch
            || (max_blocks_per_seq as usize) > self.max_blocks_per_seq
        {
            bail!(
                "Hy4TieredKv::resolve_layer_read dims ({num_seqs}, {max_blocks_per_seq}) exceed cap ({}, {})",
                self.max_batch,
                self.max_blocks_per_seq
            );
        }
        let desc = self.layer_desc(sparse_kv, layer_idx);
        let flags = 1
            | if pin_active_writes { 0 } else { 2 }
            | if topk_groups > 0 && !topk_indices.is_null() {
                HY4_TOPK_TOKEN_STRIDE4_FLAG
            } else {
                0
            };
        ops_attn::tiered_kv_resolve_read(
            &desc,
            &OnecatTieredKvResolveDesc {
                src_block_table: src_block_table.as_typed_ptr::<i32>(),
                dst_block_table: self.d_resolved_block_table.as_mut_ptr().cast::<i32>(),
                topk_pages: topk_indices.as_typed_ptr::<i32>(),
                seq_lens: seq_lens.as_typed_ptr::<i32>(),
                query_start_loc: query_start_loc.as_typed_ptr::<i32>(),
                query_positions: query_positions.as_typed_ptr::<i32>(),
                num_seqs,
                num_tokens,
                max_blocks_per_seq,
                topk_num_pages: topk_groups,
                is_causal: flags,
            },
            stream,
        )?;
        Ok(DevicePtr::from_buf(&self.d_resolved_block_table))
    }
}

impl Drop for Hy4TieredKv {
    fn drop(&mut self) {
        let _ = self.write_behind_stream.sync();
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use onecat_plan::HostKvTierMode;

    #[test]
    fn hy4_tiered_geometry_reaches_1m_on_w4a16_and_nvfp4_tp4() {
        let host_kv = HostKvPlan {
            mode: HostKvTierMode::UnifiedActiveSparse,
            total_host_ram_bytes: 36 * (1024u64 << 20),
            active_host_bytes_per_rank: 9 * (1024u64 << 20),
            prefix_hicache_bytes_per_rank: 0,
            total_virtual_blocks: 76_677,
            l1_hot_virtual_blocks: 16_000,
            total_capacity_tokens: 76_677 * 16,
            l1_hot_capacity_tokens: 16_000 * 16,
            kv_replica_group_size: 4,
        };
        // W4A16 TP4 (~2.9 GiB live KV VRAM)
        let (virt_w4, hot_w4) = compute_hy4_tiered_kv_geometry(
            &host_kv,
            2900 << 20,
            22_000,
            12,
            16,
            16 * 656,
            0,
            12 * 4 * 128 * 2,
        )
        .expect("W4A16 TP4 must enable tiered KV");
        assert!(virt_w4 * 16 >= 1_048_576, "virt tokens {}", virt_w4 * 16);
        assert!(hot_w4 * 16 >= 200_000, "hot tokens {}", hot_w4 * 16);

        // NVFP4 TP4 (~6.0 GiB live KV VRAM)
        let (virt_fp4, hot_fp4) = compute_hy4_tiered_kv_geometry(
            &host_kv,
            6000 << 20,
            45_000,
            12,
            16,
            16 * 656,
            0,
            12 * 4 * 128 * 2,
        )
        .expect("NVFP4 TP4 must enable tiered KV");
        assert!(virt_fp4 * 16 >= 1_048_576, "virt tokens {}", virt_fp4 * 16);
        assert!(hot_fp4 * 16 >= 600_000, "hot tokens {}", hot_fp4 * 16);
    }
}
