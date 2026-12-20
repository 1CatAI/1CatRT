# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import fcntl
import time
from collections import deque
from collections.abc import Collection, Sequence
from dataclasses import dataclass, field

import numpy as np
import torch

from vllm import _custom_ops as ops
from vllm.logger import init_logger
from vllm.utils.math_utils import cdiv
from vllm.utils.platform_utils import is_pin_memory_available
from vllm.v1.kv_offload.base import (
    BlockIDsLoadStoreSpec,
    CanonicalKVCacheRef,
    CanonicalKVCaches,
    CanonicalKVCacheTensor,
    GPULoadStoreSpec,
)
from vllm.v1.kv_offload.cpu.shared_offload_region import SharedOffloadRegion
from vllm.v1.kv_offload.worker.worker import (
    OffloadingHandler,
    TransferChunkResult,
    TransferResult,
    TransferSpec,
)

logger = init_logger(__name__)

# Target number of chunks when a CPU->GPU load job's copy plan has a single
# canonical ref (e.g. the cross-layer uniform KV layout) and `layerwise_prefetch`
# is enabled. Per-layer copy plans use one chunk per layer instead.
DEFAULT_PREFETCH_CHUNKS = 4


@dataclass
class Transfer:
    job_id: int
    stream: torch.cuda.Stream
    start_event: torch.Event
    end_event: torch.Event
    num_bytes: int
    # Per-chunk completion events recorded on `stream` in submission order
    # (only populated when `layerwise_prefetch` chunking is active).
    chunk_events: list[torch.Event] = field(default_factory=list)
    # Canonical (group_idx, ref_idx) keys covered by each chunk.
    chunk_ref_keys: list[frozenset[tuple[int, int]]] = field(default_factory=list)
    # Per-chunk descriptor: (group_idx, ref_idx, block_start, block_end,
    # group_ref_count) for scheduler-side per-chunk release.
    chunk_infos: list[tuple[int, int, int, int, int]] = field(default_factory=list)
    # Chunk indices already reported through get_finished_chunks().
    reported_chunks: set[int] = field(default_factory=set)


def compute_sub_block_ptrs(
    block_ids: np.ndarray,
    block_size_factor: int,
    output: np.ndarray,
    tensor: torch.Tensor,
    skip_count: int = 0,
):
    """
    Compute byte pointers for sub-blocks of the given block IDs.

    Each block in block_ids contains block_size_factor sub-blocks.
    The pointer for sub-block j of block b is:
        base_ptr + b * row_stride + j * sub_block_size

    where sub_block_size = tensor.shape[1] // block_size_factor (gpu page size).

    This handles tensors where row_stride != block_size_factor * sub_block_size
    (e.g. non-contiguous CPU tensors).

    Args:
        block_ids: array of block IDs at the tensor's native granularity.
        block_size_factor: number of sub-blocks per block.
        output: pre-allocated int64 array to write pointers into.
        tensor: the source or destination tensor.
        skip_count: sub-blocks to skip in the first block.
    """
    assert skip_count < block_size_factor

    num_sub_blocks = len(output)
    base_ptr = tensor.data_ptr()
    row_stride = tensor.stride(0)

    if block_size_factor == 1:
        # Fast path: 1:1 mapping, no sub-block expansion needed.
        output[:] = base_ptr + block_ids[:num_sub_blocks] * row_stride
        return

    # Vectorized expansion for block_size_factor > 1.
    assert tensor.shape[1] % block_size_factor == 0
    sub_block_size = tensor.shape[1] // block_size_factor
    sub_offsets = np.arange(block_size_factor, dtype=np.int64) * sub_block_size
    # (num_blocks, 1) + (1, block_size_factor) -> (num_blocks, block_size_factor)
    all_ptrs = (
        base_ptr + block_ids.astype(np.int64)[:, np.newaxis] * row_stride
    ) + sub_offsets[np.newaxis, :]
    # Flatten and apply skip_count / truncation
    flat = all_ptrs.ravel()
    output[:] = flat[skip_count : skip_count + num_sub_blocks]


def pin_mmap_region(region: SharedOffloadRegion) -> None:
    """Register the entire mmap as CUDA pinned memory via cudaHostRegister."""
    rank = region.rank

    base_ptr = region._base.data_ptr()
    # Long-term pinning can migrate pages. Concurrent registrations of the
    # same shared region can hold pins that prevent another worker's migration
    # and make pin_user_pages return ENOMEM despite sufficient free RAM.
    # Each worker opens this file independently, so flock serializes registration
    # across processes without keeping a lock during KV transfers.
    assert region.fd is not None
    fcntl.flock(region.fd, fcntl.LOCK_EX)
    try:
        result = torch.cuda.cudart().cudaHostRegister(
            base_ptr, region.total_size_bytes, 0
        )
    finally:
        fcntl.flock(region.fd, fcntl.LOCK_UN)
    if result.value != 0:
        # The batch transfer path requires registered host memory. Continuing
        # also leaves the CUDA error pending for an unrelated later kernel.
        raise RuntimeError(
            f"cudaHostRegister failed for rank={rank}, "
            f"region={region.mmap_path}, bytes={region.total_size_bytes} "
            f"(code={result.value}); KV batch transfers require pinned memory"
        )
    else:
        logger.debug(
            "cudaHostRegister rank=%d %.2f GB",
            rank,
            region.total_size_bytes / 1e9,
        )
        region.is_pinned = True


@dataclass
class CopyPlan:
    """Flat copy-op plan for one transfer job.

    Ops are ordered by (group, canonical data ref, block); `op_ref_ids` maps
    each op to a flat canonical ref id whose `(group_idx, ref_idx)` key is in
    `ref_keys`. `op_group_ids` and `op_block_offsets` map each op back to its
    KV group and block offset inside that group so completed chunks can be
    attributed to scheduler-side load keys.
    """

    src_ptrs: np.ndarray
    dst_ptrs: np.ndarray
    sizes: np.ndarray
    num_bytes: int
    op_ref_ids: np.ndarray
    ref_keys: list[tuple[int, int]]
    op_group_ids: np.ndarray = field(
        default_factory=lambda: np.empty(0, dtype=np.int32)
    )
    op_block_offsets: np.ndarray = field(
        default_factory=lambda: np.empty(0, dtype=np.int32)
    )
    group_ref_counts: list[int] = field(default_factory=list)


@dataclass(frozen=True)
class PrefetchChunk:
    """Contiguous slice of a CopyPlan submitted as one async batch."""

    start: int
    end: int
    ref_keys: frozenset[tuple[int, int]]
    group_idx: int = -1
    ref_idx: int = -1
    block_start: int = 0
    block_end: int = 0
    group_ref_count: int = 0


def build_copy_plan(
    *,
    src_blocks: np.ndarray,
    dst_blocks: np.ndarray,
    group_sizes: Sequence[int],
    block_indices: Sequence[int],
    src_block_size_factor: int,
    dst_block_size_factor: int,
    src_tensors: Sequence[torch.Tensor],
    dst_tensors: Sequence[torch.Tensor],
    kv_cache_groups_data_refs: Sequence[Sequence[CanonicalKVCacheRef]],
) -> CopyPlan:
    """Compute pointer/size arrays and per-op canonical ref ids for a job."""
    num_src_blocks = len(src_blocks)
    num_dst_blocks = len(dst_blocks)
    assert len(group_sizes) == len(kv_cache_groups_data_refs)
    assert len(block_indices) == len(kv_cache_groups_data_refs)

    ref_offsets: list[int] = []
    ref_keys: list[tuple[int, int]] = []
    for group_idx, group_data_refs in enumerate(kv_cache_groups_data_refs):
        ref_offsets.append(len(ref_keys))
        ref_keys.extend((group_idx, r) for r in range(len(group_data_refs)))

    num_copy_ops = 0
    for group_size, group_data_refs in zip(group_sizes, kv_cache_groups_data_refs):
        num_copy_ops += group_size * len(group_data_refs)

    all_src = np.empty(num_copy_ops, dtype=np.int64)
    all_dst = np.empty(num_copy_ops, dtype=np.int64)
    all_sizes = np.empty(num_copy_ops, dtype=np.int64)
    all_ref_ids = np.empty(num_copy_ops, dtype=np.int32)
    all_group_ids = np.empty(num_copy_ops, dtype=np.int32)
    all_block_offsets = np.empty(num_copy_ops, dtype=np.int32)
    group_ref_counts = [
        len(group_data_refs) for group_data_refs in kv_cache_groups_data_refs
    ]

    src_offset = 0
    dst_offset = 0
    op_idx = 0
    # count total number of bytes copied
    num_transfer_bytes = 0
    for group_idx, (
        group_size,
        block_idx,
        group_data_refs,
    ) in enumerate(zip(group_sizes, block_indices, kv_cache_groups_data_refs)):
        if group_size == 0:
            continue

        src_logical_blocks_to_skip = block_idx % src_block_size_factor
        dst_logical_blocks_to_skip = block_idx % dst_block_size_factor
        src_logical_blocks_count = group_size + src_logical_blocks_to_skip
        dst_logical_blocks_count = group_size + dst_logical_blocks_to_skip

        dst_blocks_count = cdiv(dst_logical_blocks_count, dst_block_size_factor)
        dst_end_offset = dst_offset + dst_blocks_count
        assert dst_end_offset <= num_dst_blocks

        src_blocks_count = cdiv(src_logical_blocks_count, src_block_size_factor)
        src_end_offset = src_offset + src_blocks_count
        assert src_end_offset <= num_src_blocks

        group_src = src_blocks[src_offset:src_end_offset]
        group_dst = dst_blocks[dst_offset:dst_end_offset]

        for ref_idx, data_ref in enumerate(group_data_refs):
            t_idx = data_ref.tensor_idx
            end_idx = op_idx + group_size

            compute_sub_block_ptrs(
                group_src,
                src_block_size_factor,
                all_src[op_idx:end_idx],
                src_tensors[t_idx],
                skip_count=src_logical_blocks_to_skip,
            )
            compute_sub_block_ptrs(
                group_dst,
                dst_block_size_factor,
                all_dst[op_idx:end_idx],
                dst_tensors[t_idx],
                skip_count=dst_logical_blocks_to_skip,
            )

            all_sizes[op_idx:end_idx] = data_ref.page_size_bytes
            all_ref_ids[op_idx:end_idx] = ref_offsets[group_idx] + ref_idx
            all_group_ids[op_idx:end_idx] = group_idx
            all_block_offsets[op_idx:end_idx] = np.arange(group_size, dtype=np.int32)
            num_transfer_bytes += group_size * data_ref.page_size_bytes
            op_idx = end_idx

        src_offset = src_end_offset
        dst_offset = dst_end_offset

    assert src_offset == num_src_blocks
    assert dst_offset == num_dst_blocks
    assert op_idx == num_copy_ops

    return CopyPlan(
        src_ptrs=all_src,
        dst_ptrs=all_dst,
        sizes=all_sizes,
        num_bytes=num_transfer_bytes,
        op_ref_ids=all_ref_ids,
        ref_keys=ref_keys,
        op_group_ids=all_group_ids,
        op_block_offsets=all_block_offsets,
        group_ref_counts=group_ref_counts,
    )


def _chunk_for_range(
    plan: CopyPlan, start: int, end: int, ref_key: tuple[int, int]
) -> PrefetchChunk:
    group_idx, ref_idx = ref_key
    if len(plan.op_block_offsets) == len(plan.sizes):
        block_start = int(plan.op_block_offsets[start])
        block_end = int(plan.op_block_offsets[end - 1]) + 1
    else:
        block_start = 0
        block_end = end - start
    group_ref_count = (
        plan.group_ref_counts[group_idx]
        if 0 <= group_idx < len(plan.group_ref_counts)
        else 1
    )
    return PrefetchChunk(
        start=start,
        end=end,
        ref_keys=frozenset({ref_key}),
        group_idx=group_idx,
        ref_idx=ref_idx,
        block_start=block_start,
        block_end=block_end,
        group_ref_count=group_ref_count,
    )


def build_prefetch_chunks(
    plan: CopyPlan,
    max_chunks: int = DEFAULT_PREFETCH_CHUNKS,
) -> list[PrefetchChunk]:
    """Split a copy plan into per-layer chunks (or block-range chunks).

    Ops for a canonical data ref (one layer, or a packed group of layers) are
    contiguous in the plan, so each ref becomes one chunk. When the plan has
    only a single ref (e.g. the cross-layer uniform KV layout) and more than
    one op, the plan is split into up to `max_chunks` contiguous block-range
    chunks that all carry that ref key.
    """
    n = len(plan.sizes)
    if n == 0:
        return []

    chunks: list[PrefetchChunk] = []
    start = 0
    for i in range(1, n + 1):
        if i == n or plan.op_ref_ids[i] != plan.op_ref_ids[start]:
            ref_key = plan.ref_keys[int(plan.op_ref_ids[start])]
            chunks.append(_chunk_for_range(plan, start, i, ref_key))
            start = i

    if len(chunks) == 1 and n > 1:
        ref_key = plan.ref_keys[int(plan.op_ref_ids[0])]
        num_chunks = min(max(1, max_chunks), n)
        bounds = np.linspace(0, n, num_chunks + 1, dtype=np.int64)
        return [
            _chunk_for_range(plan, int(bounds[i]), int(bounds[i + 1]), ref_key)
            for i in range(num_chunks)
            if bounds[i] < bounds[i + 1]
        ]
    return chunks


class SingleDirectionOffloadingHandler(OffloadingHandler):
    """
    SingleDirectionOffloadingHandler handles transfers for a single direction,
    either CPU->GPU or GPU->CPU.
    Transfers are guaranteed to be executed in order of their submission.
    Each transfer uses a unique CUDA stream, and its stream will start
    executing only after the streams of previous transfers have finished.
    """

    def __init__(
        self,
        gpu_tensors: list[torch.Tensor],
        cpu_tensors: list[torch.Tensor],
        block_size_factor: int,
        kv_cache_groups_data_refs: list[list[CanonicalKVCacheRef]],
        gpu_to_cpu: bool,
        mmap_region: SharedOffloadRegion | None = None,
        group_mmap_regions: dict[int, SharedOffloadRegion] | None = None,
        layerwise_prefetch: bool = False,
    ):
        """
        Initialize a SingleDirectionOffloadingHandler.

        Args:
            gpu_tensors: list of GPU KV cache tensors.
                Each of shape (num_gpu_blocks, gpu_page_size_bytes) with dtype int8.
            cpu_tensors: list of CPU KV cache tensors.
                Each of shape (num_cpu_blocks, cpu_page_size_bytes) with dtype int8.
                Order should match gpu_tensors.
            kv_cache_groups_data_refs: list of CanonicalKVCacheRef per group.
            gpu_to_cpu: if True, transfer from GPU to CPU; otherwise CPU to GPU.
            layerwise_prefetch: if True, split CPU->GPU load-back copy ops into
                per-layer (or block-range) chunks with per-chunk CUDA events.
        """
        assert len(gpu_tensors) == len(cpu_tensors)
        assert len(gpu_tensors) > 0

        # assert input tensors are as expected
        for gpu_tensor, cpu_tensor in zip(gpu_tensors, cpu_tensors):
            assert gpu_tensor.dtype == torch.int8
            assert gpu_tensor.ndim == 2
            assert gpu_tensor.is_cuda
            assert cpu_tensor.dtype == torch.int8
            assert cpu_tensor.ndim == 2
            assert cpu_tensor.device.type == "cpu"
            _, gpu_page_size = gpu_tensor.shape
            _, cpu_page_size = cpu_tensor.shape
            assert cpu_page_size == gpu_page_size * block_size_factor

        self.src_tensors: list[torch.Tensor] = (
            gpu_tensors if gpu_to_cpu else cpu_tensors
        )
        self.dst_tensors: list[torch.Tensor] = (
            cpu_tensors if gpu_to_cpu else gpu_tensors
        )
        self.gpu_to_cpu: bool = gpu_to_cpu
        self.kv_cache_groups_data_refs = kv_cache_groups_data_refs

        # GPU blocks may be smaller
        # cpu_page_size = gpu_page_size * block_size_factor.
        self.src_block_size_factor = 1 if self.gpu_to_cpu else block_size_factor
        self.dst_block_size_factor = block_size_factor if self.gpu_to_cpu else 1

        self.transfer_type = ("GPU", "CPU") if self.gpu_to_cpu else ("CPU", "GPU")
        # CP23 milestone 2: chunked CPU->GPU load-back (per-layer/per-chunk
        # events). Stores (GPU->CPU) always stay a single batch.
        self.layerwise_prefetch: bool = bool(layerwise_prefetch) and not gpu_to_cpu
        # mmap_region to clean up on shutdown (gpu_to_cpu handler owns it)
        self._mmap_region = mmap_region
        self._group_mmap_regions = dict(group_mmap_regions or {})
        # job_id -> event
        self._transfer_events: dict[int, torch.Event] = {}
        # queue of transfers (job_id, stream, event)
        self._transfers: deque[Transfer] = deque()
        # list of CUDA streams available for re-use
        self._stream_pool: list[torch.cuda.Stream] = []
        # list of CUDA events available for re-use
        self._event_pool: list[torch.Event] = []
        # completed chunk descriptors not yet drained by get_finished_chunks()
        self._pending_chunk_results: list[TransferChunkResult] = []

    def transfer_async(self, job_id: int, transfer_spec: TransferSpec) -> bool:
        src_spec, dst_spec = transfer_spec
        assert isinstance(src_spec, BlockIDsLoadStoreSpec)
        assert isinstance(dst_spec, BlockIDsLoadStoreSpec)

        src_blocks = src_spec.block_ids
        dst_blocks = dst_spec.block_ids
        assert src_blocks.ndim == 1
        assert dst_blocks.ndim == 1

        # There are 2 types of transfers:
        # 1. GPU -> CPU
        # 2. CPU -> GPU
        #
        # transfers are also to CPU blocks, EXCEPT MAYBE for the first and last block.
        # i.e. the first and last CPU blocks in src_blocks can match against
        # a smaller (byte-wise) set of GPU blocks in dst_blocks.
        # In such cases, we may need to skip some gpu-sized sub-blocks,
        # and start reading/writing from the middle of the first CPU block.
        # If we have multiple KV cache groups (when using HMA with hybrid models),
        # we may have a partial first/last CPU block per each group.
        # The group_sizes parameter encodes the size of each group of blocks
        # in the GPU dst_blocks.
        # If group_sizes is None, we assume all blocks belong to a single group.
        # The logical_offset parameter maps each group of blocks to its logical
        # offset inside the request, counting in GPU blocks.
        # This allows us to find the correct starting position
        # in the matching first CPU block.

        # extract group_sizes from the GPU spec
        gpu_spec = src_spec if self.gpu_to_cpu else dst_spec
        assert isinstance(gpu_spec, GPULoadStoreSpec)
        group_sizes = gpu_spec.group_sizes
        assert len(group_sizes) == len(self.kv_cache_groups_data_refs)

        # extract block indices from the GPU spec
        block_indices = gpu_spec.block_indices
        assert len(block_indices) == len(self.kv_cache_groups_data_refs)

        plan = build_copy_plan(
            src_blocks=src_blocks,
            dst_blocks=dst_blocks,
            group_sizes=group_sizes,
            block_indices=block_indices,
            src_block_size_factor=self.src_block_size_factor,
            dst_block_size_factor=self.dst_block_size_factor,
            src_tensors=self.src_tensors,
            dst_tensors=self.dst_tensors,
            kv_cache_groups_data_refs=self.kv_cache_groups_data_refs,
        )
        num_copy_ops = len(plan.sizes)
        num_transfer_bytes = plan.num_bytes
        batch_src = torch.from_numpy(plan.src_ptrs)
        batch_dst = torch.from_numpy(plan.dst_ptrs)
        batch_sizes = torch.from_numpy(plan.sizes)

        stream = self._stream_pool.pop() if self._stream_pool else torch.cuda.Stream()
        start_event = (
            self._event_pool.pop()
            if self._event_pool
            else torch.Event(enable_timing=True)
        )
        end_event = (
            self._event_pool.pop()
            if self._event_pool
            else torch.Event(enable_timing=True)
        )

        # D2H must wait for computation to finish writing the source. H2D
        # must also wait: the compute stream may still be zeroing freshly
        # allocated destination blocks. Otherwise that zeroing can overwrite
        # restored cache data after the transfer completes.
        stream.wait_stream(torch.cuda.current_stream())
        if self._transfers:
            last_transfer: Transfer = self._transfers[-1]
            last_event = last_transfer.end_event
            # assure job will start only after the previous one completes
            stream.wait_event(last_event)
        # CPU->GPU reads from host pinned memory, which is never written
        # by a concurrent GPU stream, so CU_MEMCPY_SRC_ACCESS_ORDER_ANY is
        # safe and lets the driver pipeline source reads. GPU->CPU reads
        # from the live GPU KV cache, which the compute stream keeps
        # writing; we must keep STREAM ordering so source reads are gated
        # by the transfer stream's wait_stream(compute) barrier.
        is_src_access_order_any = not self.gpu_to_cpu
        chunk_events: list[torch.Event] = []
        chunk_ref_keys: list[frozenset[tuple[int, int]]] = []
        chunk_infos: list[tuple[int, int, int, int, int]] = []
        prefetch_chunks = build_prefetch_chunks(plan) if self.layerwise_prefetch else []
        with torch.cuda.stream(stream):
            start_event.record(stream)
            if num_copy_ops > 0:
                if prefetch_chunks:
                    # Chunked CPU->GPU load-back: each chunk is its own
                    # swap_blocks_batch (cuMemcpyBatchAsync / cudaMemcpyAsync)
                    # with a completion event so layers become ready in order.
                    for chunk in prefetch_chunks:
                        ops.swap_blocks_batch(
                            batch_src[chunk.start : chunk.end],
                            batch_dst[chunk.start : chunk.end],
                            batch_sizes[chunk.start : chunk.end],
                            is_src_access_order_any=is_src_access_order_any,
                        )
                        chunk_event = (
                            self._event_pool.pop()
                            if self._event_pool
                            else torch.Event(enable_timing=True)
                        )
                        chunk_event.record(stream)
                        chunk_events.append(chunk_event)
                        chunk_ref_keys.append(chunk.ref_keys)
                        chunk_infos.append(
                            (
                                chunk.group_idx,
                                chunk.ref_idx,
                                chunk.block_start,
                                chunk.block_end,
                                chunk.group_ref_count,
                            )
                        )
                else:
                    ops.swap_blocks_batch(
                        batch_src,
                        batch_dst,
                        batch_sizes,
                        is_src_access_order_any=is_src_access_order_any,
                    )
            end_event.record(stream)

        self._transfer_events[job_id] = end_event
        self._transfers.append(
            Transfer(
                job_id=job_id,
                stream=stream,
                start_event=start_event,
                end_event=end_event,
                num_bytes=num_transfer_bytes,
                chunk_events=chunk_events,
                chunk_ref_keys=chunk_ref_keys,
                chunk_infos=chunk_infos,
            )
        )

        # success
        return True

    def get_finished_chunks(self) -> list[TransferChunkResult]:
        """Return newly completed chunk descriptors.

        A chunk is reported once, when its CUDA event first reports complete.
        Chunks of transfers that finish in the same call as get_finished() are
        queued here before the transfer is popped so no completion is lost.
        """
        results = getattr(self, "_pending_chunk_results", [])
        self._pending_chunk_results = []
        for transfer in self._transfers:
            for chunk_idx, event in enumerate(transfer.chunk_events):
                if chunk_idx in transfer.reported_chunks:
                    continue
                if not event.query():
                    continue
                transfer.reported_chunks.add(chunk_idx)
                info = (
                    transfer.chunk_infos[chunk_idx]
                    if chunk_idx < len(transfer.chunk_infos)
                    else (-1, -1, 0, 0, 1)
                )
                group_idx, ref_idx, block_start, block_end, group_ref_count = info
                results.append(
                    TransferChunkResult(
                        job_id=transfer.job_id,
                        chunk_idx=chunk_idx,
                        group_idx=group_idx,
                        ref_idx=ref_idx,
                        block_start=block_start,
                        block_end=block_end,
                        group_ref_count=group_ref_count,
                    )
                )
        return results

    def get_finished(self) -> list[TransferResult]:
        results: list[TransferResult] = []
        while self._transfers and self._transfers[0].end_event.query():
            transfer = self._transfers.popleft()
            # The end event is recorded after all chunk events; report any
            # chunks that were not drained before the transfer is popped.
            for chunk_idx, event in enumerate(transfer.chunk_events):
                if chunk_idx in transfer.reported_chunks:
                    continue
                transfer.reported_chunks.add(chunk_idx)
                info = (
                    transfer.chunk_infos[chunk_idx]
                    if chunk_idx < len(transfer.chunk_infos)
                    else (-1, -1, 0, 0, 1)
                )
                group_idx, ref_idx, block_start, block_end, group_ref_count = info
                if not hasattr(self, "_pending_chunk_results"):
                    self._pending_chunk_results = []
                self._pending_chunk_results.append(
                    TransferChunkResult(
                        job_id=transfer.job_id,
                        chunk_idx=chunk_idx,
                        group_idx=group_idx,
                        ref_idx=ref_idx,
                        block_start=block_start,
                        block_end=block_end,
                        group_ref_count=group_ref_count,
                    )
                )
            transfer_time = (
                transfer.start_event.elapsed_time(transfer.end_event) * 1e-3
            )  # elapsed_time is in milliseconds
            result = TransferResult(
                job_id=transfer.job_id,
                success=True,
                transfer_size=transfer.num_bytes,
                transfer_time=transfer_time,
                transfer_type=self.transfer_type,
            )

            results.append(result)
            self._stream_pool.append(transfer.stream)
            self._event_pool.append(transfer.end_event)
            self._event_pool.append(transfer.start_event)
            self._event_pool.extend(transfer.chunk_events)
            del self._transfer_events[transfer.job_id]
        return results

    def wait(self, job_ids: set[int]):
        for job_id in job_ids:
            event = self._transfer_events.get(job_id)
            if event is not None:
                event.synchronize()

    def wait_for_layer(
        self,
        layer_refs: Collection[tuple[int, int]],
        stream: torch.cuda.Stream | None = None,
        job_ids: Collection[int] | None = None,
    ) -> int:
        """Wait for in-flight chunk events covering the given layer refs.

        Args:
            layer_refs: canonical ``(group_idx, ref_idx)`` keys of the layer.
            stream: if given, make this stream wait on each matching event
                (non-blocking host-side); otherwise synchronize host-side.
            job_ids: if given, only consider transfers with these job IDs.

        Returns:
            Number of chunk events waited on.
        """
        wanted = set(layer_refs)
        if not wanted:
            return 0
        allowed_jobs = None if job_ids is None else set(job_ids)
        waited = 0
        for transfer in self._transfers:
            if allowed_jobs is not None and transfer.job_id not in allowed_jobs:
                continue
            for refs, event in zip(transfer.chunk_ref_keys, transfer.chunk_events):
                if not (refs & wanted):
                    continue
                if stream is not None:
                    stream.wait_event(event)
                else:
                    event.synchronize()
                waited += 1
        return waited

    def layer_ready(
        self,
        layer_refs: Collection[tuple[int, int]],
        job_ids: Collection[int] | None = None,
    ) -> bool:
        """Return True when no in-flight chunk covering ``layer_refs`` is pending."""
        wanted = set(layer_refs)
        if not wanted:
            return True
        allowed_jobs = None if job_ids is None else set(job_ids)
        for transfer in self._transfers:
            if allowed_jobs is not None and transfer.job_id not in allowed_jobs:
                continue
            for refs, event in zip(transfer.chunk_ref_keys, transfer.chunk_events):
                if refs & wanted and not event.query():
                    return False
        return True

    def shutdown(self) -> None:
        while self._transfers:
            transfer = self._transfers.popleft()
            transfer.end_event.synchronize()
        self._transfer_events.clear()
        self._stream_pool.clear()
        self._event_pool.clear()
        self._pending_chunk_results.clear()
        self.src_tensors.clear()
        self.dst_tensors.clear()
        if self._mmap_region is not None:
            self._mmap_region.cleanup()
            self._mmap_region = None
        for region in self._group_mmap_regions.values():
            region.cleanup()
        self._group_mmap_regions.clear()


def partition_kv_caches(
    kv_caches: CanonicalKVCaches,
    group_page_sizes: dict[int, int],
    block_size_factor: int,
) -> CanonicalKVCaches:
    """Give each group private CPU backing while retaining its GPU views.

    Canonical GPU tensors can be shared across groups. Duplicate only their
    references here: CPU allocations must not alias across those group pools.
    """
    tensors: list[CanonicalKVCacheTensor] = []
    group_refs: list[list[CanonicalKVCacheRef]] = []
    for group_idx, refs in enumerate(kv_caches.group_data_refs):
        new_refs: list[CanonicalKVCacheRef] = []
        tensor_indices: dict[int, int] = {}
        allocated_page_size = 0
        if group_idx in group_page_sizes:
            for ref in refs:
                if ref.tensor_idx not in tensor_indices:
                    tensor_indices[ref.tensor_idx] = len(tensors)
                    tensor = kv_caches.tensors[ref.tensor_idx]
                    tensors.append(tensor)
                    allocated_page_size += tensor.page_size_bytes * block_size_factor
                new_refs.append(
                    CanonicalKVCacheRef(
                        tensor_idx=tensor_indices[ref.tensor_idx],
                        page_size_bytes=ref.page_size_bytes,
                    )
                )
            assert allocated_page_size <= group_page_sizes[group_idx], (
                f"CPU group {group_idx} exceeds its byte budget: "
                f"{allocated_page_size} > {group_page_sizes[group_idx]}"
            )
        # Scratch groups can have canonical GPU refs, but never receive an
        # offload key. Keep their group position with no CPU allocation.
        group_refs.append(new_refs)
    return CanonicalKVCaches(tensors=tensors, group_data_refs=group_refs)


class CpuGpuOffloadingHandlers:
    def __init__(
        self,
        kv_caches: CanonicalKVCaches,
        block_size_factor: int,
        num_cpu_blocks: int,
        mmap_region: SharedOffloadRegion | None = None,
        group_page_sizes: dict[int, int] | None = None,
        group_mmap_regions: dict[int, SharedOffloadRegion] | None = None,
        group_num_blocks: dict[int, int] | None = None,
        layerwise_prefetch: bool = False,
    ):
        gpu_tensors: list[torch.Tensor] = []
        cpu_tensors: list[torch.Tensor] = []
        cpu_tensor: torch.Tensor | None = None
        # Group pools may hold different slot counts (e.g. strided Mamba
        # checkpoints). Private tensors belong to exactly one group.
        tensor_num_blocks: dict[int, int] = {}
        try:
            if group_page_sizes is not None:
                assert mmap_region is None, (
                    "Grouped pools require per-group mmap regions"
                )
                kv_caches = partition_kv_caches(
                    kv_caches, group_page_sizes, block_size_factor
                )
                for group_idx, refs in enumerate(kv_caches.group_data_refs):
                    slots = (group_num_blocks or {}).get(group_idx, num_cpu_blocks)
                    for ref in refs:
                        tensor_num_blocks[ref.tensor_idx] = slots
            else:
                assert group_num_blocks is None
            tensor_regions: dict[int, SharedOffloadRegion] = {}
            if group_mmap_regions is not None:
                assert group_page_sizes is not None
                assert set(group_mmap_regions) == set(group_page_sizes)
                for group_idx, region in group_mmap_regions.items():
                    assert region.num_blocks == (group_num_blocks or {}).get(
                        group_idx, num_cpu_blocks
                    )
                    assert region.rank is not None
                    assert (
                        region._worker_area_end - region._worker_offset
                        == (group_page_sizes[group_idx])
                    )
                    for ref in kv_caches.group_data_refs[group_idx]:
                        tensor_regions[ref.tensor_idx] = region
            pin_memory = is_pin_memory_available()
            logger.info("Allocating %d CPU tensors...", len(kv_caches.tensors))
            self._mmap_region = mmap_region
            if mmap_region is not None and pin_memory:
                pin_mmap_region(mmap_region)

            if pin_memory and group_mmap_regions:
                for region in group_mmap_regions.values():
                    pin_mmap_region(region)

            for tensor_idx, kv_cache_tensor in enumerate(kv_caches.tensors):
                gpu_page_size_bytes = kv_cache_tensor.page_size_bytes
                gpu_tensor = kv_cache_tensor.tensor.view(torch.int8).view(
                    (-1, gpu_page_size_bytes)
                )
                cpu_page_size_bytes = gpu_page_size_bytes * block_size_factor

                tensor_region = tensor_regions.get(tensor_idx, mmap_region)
                if tensor_region is not None:
                    cpu_tensor = tensor_region.create_next_view(cpu_page_size_bytes)
                else:
                    t0 = time.monotonic()
                    tensor_slots = tensor_num_blocks.get(tensor_idx, num_cpu_blocks)
                    cpu_tensor = torch.zeros(
                        (tensor_slots, cpu_page_size_bytes),
                        dtype=torch.int8,
                        device="cpu",
                        pin_memory=pin_memory,
                    )
                    logger.debug(
                        "torch.zeros pinned tensor %d×%d (%.2f GB): %.3f s",
                        tensor_slots,
                        cpu_page_size_bytes,
                        tensor_slots * cpu_page_size_bytes / 1e9,
                        time.monotonic() - t0,
                    )

                gpu_tensors.append(gpu_tensor)
                cpu_tensors.append(cpu_tensor)

            self.gpu_to_cpu_handler = SingleDirectionOffloadingHandler(
                gpu_tensors=gpu_tensors,
                cpu_tensors=cpu_tensors,
                block_size_factor=block_size_factor,
                kv_cache_groups_data_refs=kv_caches.group_data_refs,
                gpu_to_cpu=True,
                mmap_region=mmap_region,
                group_mmap_regions=group_mmap_regions,
            )

            self.cpu_to_gpu_handler = SingleDirectionOffloadingHandler(
                gpu_tensors=gpu_tensors,
                cpu_tensors=cpu_tensors,
                block_size_factor=block_size_factor,
                kv_cache_groups_data_refs=kv_caches.group_data_refs,
                gpu_to_cpu=False,
                layerwise_prefetch=layerwise_prefetch,
            )
        except Exception:
            # No transfers can have been submitted before construction returns.
            # Drop tensor views before releasing shared mappings and registration.
            cpu_tensor = None
            cpu_tensors.clear()
            gpu_tensors.clear()
            if mmap_region is not None:
                mmap_region.cleanup()
            for region in (group_mmap_regions or {}).values():
                region.cleanup()
            raise
