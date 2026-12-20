# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""CP23 milestone 2 tests: chunked/layer-wise prefetch + per-tier presence."""

import contextlib
from collections import deque
from types import SimpleNamespace
from unittest.mock import MagicMock

import numpy as np
import pytest
import torch

from vllm.distributed.kv_transfer.kv_connector.v1.offloading.common import (
    OffloadingConnectorMetadata,
    TransferJob,
)
from vllm.distributed.kv_transfer.kv_connector.v1.offloading.scheduler import (
    GroupOffloadConfig,
    OffloadingConnectorScheduler,
    RequestOffloadState,
    SchedulerOffloadConfig,
)
from vllm.distributed.kv_transfer.kv_connector.v1.offloading.worker import (
    OffloadingConnectorWorker,
)
from vllm.v1.core.block_pool import BlockPool
from vllm.v1.core.kv_cache_utils import make_block_hash_with_group_id
from vllm.v1.kv_cache_interface import (
    FullAttentionSpec,
    KVCacheConfig,
    KVCacheGroupSpec,
    KVCacheTensor,
)
from vllm.v1.kv_offload.base import (
    TIER_BIT_CPU,
    TIER_BIT_GPU,
    CanonicalKVCacheRef,
    GPULoadStoreSpec,
    OffloadingSpec,
    ReqContext,
    RequestOffloadingContext,
    make_offload_key,
)
from vllm.v1.kv_offload.cpu import gpu_worker
from vllm.v1.kv_offload.cpu.common import CPULoadStoreSpec
from vllm.v1.kv_offload.cpu.gpu_worker import (
    build_copy_plan,
    build_prefetch_chunks,
)
from vllm.v1.kv_offload.cpu.manager import (
    CPUOffloadingManager,
    GroupedCPUOffloadingManager,
)
from vllm.v1.kv_offload.tiering.manager import TieringOffloadingManager
from vllm.v1.kv_offload.worker.worker import OffloadingWorker

pytestmark = pytest.mark.skip_global_cleanup

CTX = ReqContext(req_id="req")


def to_key(int_hash: int, group: int = 0):
    return make_offload_key(str(int_hash).encode(), group)


def to_keys(int_hashes: list[int], group: int = 0):
    return [to_key(i, group) for i in int_hashes]


# ---------------------------------------------------------------------------
# Per-tier presence
# ---------------------------------------------------------------------------


def test_tier_presence_bitmap_hits_and_prefix():
    manager = CPUOffloadingManager(num_blocks=4)
    a, b = to_keys([1, 2])

    assert manager.tier_presence(a) == 0
    assert manager.prefix_presence([a]) == 0
    # Empty prefix is present in every tier.
    assert manager.prefix_presence([]) == TIER_BIT_CPU | TIER_BIT_GPU

    output = manager.prepare_store([a], CTX)
    assert output is not None and output.keys_to_store == [a]
    # On GPU but allocated-not-ready in the CPU tier: only the GPU bit is set.
    assert manager.tier_presence(a) == TIER_BIT_GPU
    manager.complete_store([a], CTX)
    assert manager.tier_presence(a) == TIER_BIT_CPU | TIER_BIT_GPU

    manager.record_gpu_hits([a], hits=2)
    assert manager.tier_presence(a) == TIER_BIT_CPU | TIER_BIT_GPU
    assert manager.get_tier_hits(a) == (2, 0)
    assert manager.gpu_hits == 2
    assert manager.prefix_presence([a]) == TIER_BIT_CPU | TIER_BIT_GPU
    # Prefix chain requires every key in the chain.
    assert manager.prefix_presence([a, b]) == 0

    assert manager.lookup(a, CTX) is True
    assert manager.get_tier_hits(a) == (2, 1)
    assert manager.cpu_lookup_hits == 1
    assert manager.lookup(b, CTX) is False
    assert manager.cpu_lookup_misses == 1

    stats = manager.presence_stats()
    assert stats["tracked_keys"] == 1
    assert stats["cpu_present"] == 1
    assert stats["gpu_present"] == 1
    assert stats["both_tiers"] == 1
    assert stats["cpu_lookup_hits"] == 1
    assert stats["cpu_lookup_misses"] == 1
    assert stats["gpu_hits"] == 2


def test_tier_presence_tracks_cpu_eviction():
    manager = CPUOffloadingManager(num_blocks=1)
    a, b = to_keys([1, 2])
    first = manager.prepare_store([a], CTX)
    assert first is not None
    manager.complete_store([a], CTX)
    assert manager.tier_presence(a) == TIER_BIT_CPU | TIER_BIT_GPU
    manager.mark_gpu_absent([a])
    assert manager.tier_presence(a) == TIER_BIT_CPU

    second = manager.prepare_store([b], CTX)
    assert second is not None
    assert second.evicted_keys == [a]
    manager.complete_store([b], CTX)
    assert manager.tier_presence(a) == 0
    assert manager.tier_presence(b) == TIER_BIT_CPU | TIER_BIT_GPU


def test_gpu_presence_lookup_overrides_tracked_bit():
    manager = CPUOffloadingManager(num_blocks=4)
    a, b = to_keys([1, 2])
    manager.mark_gpu_present([b])
    present = {a}
    manager.set_gpu_presence_lookup(lambda key: key in present)

    assert manager.tier_presence(a) == TIER_BIT_GPU
    # Tracked bit for b is overridden by the live oracle.
    assert manager.tier_presence(b) == 0
    present.add(b)
    assert manager.tier_presence(b) == TIER_BIT_GPU

    manager.set_gpu_presence_lookup(None)
    assert manager.tier_presence(b) == TIER_BIT_GPU
    assert manager.tier_presence(a) == 0


def test_complete_load_and_prepare_store_mark_gpu_present():
    manager = CPUOffloadingManager(num_blocks=4)
    a, b = to_keys([1, 2])
    output = manager.prepare_store([a], CTX)
    assert output is not None
    manager.complete_store([a], CTX)
    assert manager.tier_presence(a) == TIER_BIT_CPU | TIER_BIT_GPU

    manager.prepare_load([a], CTX)
    manager.complete_load([a], CTX)
    assert manager.tier_presence(a) == TIER_BIT_CPU | TIER_BIT_GPU

    # prepare_store marks newly computed blocks GPU-present even before store.
    manager.prepare_store([b], CTX)
    assert manager.tier_presence(b) == TIER_BIT_GPU
    manager.mark_gpu_absent([b])
    assert manager.tier_presence(b) == 0


def test_presence_index_is_bounded_and_reset_clears_it():
    manager = CPUOffloadingManager(num_blocks=4, max_tracker_size=2)
    a, b, c = to_keys([1, 2, 3])
    manager.record_gpu_hits([a])
    manager.record_gpu_hits([b])
    manager.record_gpu_hits([c])
    assert len(manager._presence) == 2
    assert manager.get_tier_hits(a) == (0, 0)
    assert manager.get_tier_hits(c) == (1, 0)

    output = manager.prepare_store([a], CTX)
    assert output is not None
    manager.complete_store([a], CTX)
    manager.reset_cache()
    assert len(manager._presence) == 0
    assert manager.tier_presence(a) == 0
    assert manager.presence_stats()["gpu_hits"] == 0


def test_grouped_manager_presence_and_tiering_forwarding():
    managers = {
        0: CPUOffloadingManager(2),
        1: CPUOffloadingManager(2),
    }
    grouped = GroupedCPUOffloadingManager(managers)
    keys = [to_key(1, 0), to_key(2, 0), to_key(1, 1)]
    grouped.record_gpu_hits(keys[:2])
    grouped.mark_gpu_present(keys[2:])

    assert grouped.tier_presence(keys[0]) == TIER_BIT_GPU
    assert grouped.get_tier_hits(keys[0]) == (1, 0)
    assert grouped.prefix_presence(keys[:2]) == TIER_BIT_GPU
    assert grouped.prefix_presence(keys) == TIER_BIT_GPU
    assert grouped.presence_stats()["gpu_hits"] == 2

    grouped.set_gpu_presence_lookup(lambda key: key == keys[2])
    assert grouped.tier_presence(keys[0]) == 0
    assert grouped.tier_presence(keys[2]) == TIER_BIT_GPU

    primary = CPUOffloadingManager(2)
    tiering = TieringOffloadingManager(primary_tier=primary)
    tiering.record_gpu_hits([keys[0]])
    assert tiering.tier_presence(keys[0]) == TIER_BIT_GPU
    assert tiering.get_tier_hits(keys[0]) == (1, 0)
    assert tiering.presence_stats()["gpu_hits"] == 1
    tiering.mark_gpu_absent([keys[0]])
    assert tiering.tier_presence(keys[0]) == 0


# ---------------------------------------------------------------------------
# Copy plan / chunk splitting
# ---------------------------------------------------------------------------


def _cpu_tensor(num_blocks: int, page_size: int) -> torch.Tensor:
    return torch.zeros((num_blocks, page_size), dtype=torch.int8)


def test_build_copy_plan_and_chunks_per_layer():
    page_size = 64
    src = [_cpu_tensor(8, page_size), _cpu_tensor(8, page_size)]
    dst = [_cpu_tensor(8, page_size), _cpu_tensor(8, page_size)]
    refs = [
        [
            CanonicalKVCacheRef(tensor_idx=0, page_size_bytes=page_size),
            CanonicalKVCacheRef(tensor_idx=1, page_size_bytes=page_size),
        ]
    ]
    plan = build_copy_plan(
        src_blocks=np.array([1, 3], dtype=np.int64),
        dst_blocks=np.array([2, 5], dtype=np.int64),
        group_sizes=(2,),
        block_indices=(0,),
        src_block_size_factor=1,
        dst_block_size_factor=1,
        src_tensors=src,
        dst_tensors=dst,
        kv_cache_groups_data_refs=refs,
    )
    assert plan.ref_keys == [(0, 0), (0, 1)]
    assert plan.op_ref_ids.tolist() == [0, 0, 1, 1]
    assert plan.sizes.tolist() == [page_size] * 4
    assert plan.num_bytes == 4 * page_size
    expected_src = [
        src[0].data_ptr() + 1 * page_size,
        src[0].data_ptr() + 3 * page_size,
        src[1].data_ptr() + 1 * page_size,
        src[1].data_ptr() + 3 * page_size,
    ]
    assert plan.src_ptrs.tolist() == expected_src
    expected_dst = [
        dst[0].data_ptr() + 2 * page_size,
        dst[0].data_ptr() + 5 * page_size,
        dst[1].data_ptr() + 2 * page_size,
        dst[1].data_ptr() + 5 * page_size,
    ]
    assert plan.dst_ptrs.tolist() == expected_dst

    chunks = build_prefetch_chunks(plan)
    assert [(c.start, c.end) for c in chunks] == [(0, 2), (2, 4)]
    assert [c.ref_keys for c in chunks] == [
        frozenset({(0, 0)}),
        frozenset({(0, 1)}),
    ]


def test_build_prefetch_chunks_single_ref_splits_by_blocks():
    page_size = 32
    src = [_cpu_tensor(16, page_size)]
    dst = [_cpu_tensor(16, page_size)]
    refs = [[CanonicalKVCacheRef(tensor_idx=0, page_size_bytes=page_size)]]
    plan = build_copy_plan(
        src_blocks=np.arange(8, dtype=np.int64),
        dst_blocks=np.arange(8, dtype=np.int64) + 4,
        group_sizes=(8,),
        block_indices=(0,),
        src_block_size_factor=1,
        dst_block_size_factor=1,
        src_tensors=src,
        dst_tensors=dst,
        kv_cache_groups_data_refs=refs,
    )
    chunks = build_prefetch_chunks(plan, max_chunks=4)
    assert [(c.start, c.end) for c in chunks] == [(0, 2), (2, 4), (4, 6), (6, 8)]
    assert all(c.ref_keys == frozenset({(0, 0)}) for c in chunks)

    # Fewer ops than max_chunks: one op per chunk.
    small_plan = build_copy_plan(
        src_blocks=np.arange(3, dtype=np.int64),
        dst_blocks=np.arange(3, dtype=np.int64),
        group_sizes=(3,),
        block_indices=(0,),
        src_block_size_factor=1,
        dst_block_size_factor=1,
        src_tensors=src,
        dst_tensors=dst,
        kv_cache_groups_data_refs=refs,
    )
    small_chunks = build_prefetch_chunks(small_plan, max_chunks=4)
    assert [(c.start, c.end) for c in small_chunks] == [(0, 1), (1, 2), (2, 3)]


def test_build_prefetch_chunks_multi_group_and_empty():
    page_size = 16
    tensors = [_cpu_tensor(8, page_size) for _ in range(3)]
    refs = [
        [
            CanonicalKVCacheRef(tensor_idx=0, page_size_bytes=page_size),
            CanonicalKVCacheRef(tensor_idx=1, page_size_bytes=page_size),
        ],
        [CanonicalKVCacheRef(tensor_idx=2, page_size_bytes=page_size)],
    ]
    plan = build_copy_plan(
        src_blocks=np.array([0, 1, 2], dtype=np.int64),
        dst_blocks=np.array([0, 1, 2], dtype=np.int64),
        group_sizes=(2, 1),
        block_indices=(0, 0),
        src_block_size_factor=1,
        dst_block_size_factor=1,
        src_tensors=tensors,
        dst_tensors=tensors,
        kv_cache_groups_data_refs=refs,
    )
    assert plan.ref_keys == [(0, 0), (0, 1), (1, 0)]
    assert plan.op_ref_ids.tolist() == [0, 0, 1, 1, 2]
    chunks = build_prefetch_chunks(plan)
    assert [(c.start, c.end) for c in chunks] == [(0, 2), (2, 4), (4, 5)]
    assert [c.ref_keys for c in chunks] == [
        frozenset({(0, 0)}),
        frozenset({(0, 1)}),
        frozenset({(1, 0)}),
    ]

    empty_plan = build_copy_plan(
        src_blocks=np.array([], dtype=np.int64),
        dst_blocks=np.array([], dtype=np.int64),
        group_sizes=(0,),
        block_indices=(0,),
        src_block_size_factor=1,
        dst_block_size_factor=1,
        src_tensors=tensors[:1],
        dst_tensors=tensors[:1],
        kv_cache_groups_data_refs=[refs[0][:1]],
    )
    assert build_prefetch_chunks(empty_plan) == []


def test_build_copy_plan_unaligned_block_size_factor():
    page_size = 32
    factor = 2
    src = [_cpu_tensor(4, page_size * factor)]
    dst = [_cpu_tensor(8, page_size)]
    refs = [[CanonicalKVCacheRef(tensor_idx=0, page_size_bytes=page_size)]]
    plan = build_copy_plan(
        src_blocks=np.array([0, 1], dtype=np.int64),
        dst_blocks=np.array([2, 3, 4], dtype=np.int64),
        group_sizes=(3,),
        block_indices=(1,),
        src_block_size_factor=factor,
        dst_block_size_factor=1,
        src_tensors=src,
        dst_tensors=dst,
        kv_cache_groups_data_refs=refs,
    )
    sub = page_size
    # Skip sub-block 0 of CPU block 0: [b0+sub, b1, b1+sub].
    assert plan.src_ptrs.tolist() == [
        src[0].data_ptr() + sub,
        src[0].data_ptr() + page_size * factor,
        src[0].data_ptr() + page_size * factor + sub,
    ]
    assert plan.dst_ptrs.tolist() == [
        dst[0].data_ptr() + 2 * page_size,
        dst[0].data_ptr() + 3 * page_size,
        dst[0].data_ptr() + 4 * page_size,
    ]
    assert plan.sizes.tolist() == [page_size] * 3


# ---------------------------------------------------------------------------
# Handler chunked transfer (fake CUDA streams/events, CPU tensors)
# ---------------------------------------------------------------------------


class _FakeEvent:
    def __init__(self, enable_timing: bool = False):
        self.recorded_stream = None
        self.query_result = True
        self.synchronize_count = 0
        self.elapsed_ms = 1.0

    def record(self, stream=None):
        self.recorded_stream = stream

    def query(self):
        return self.query_result

    def synchronize(self):
        self.synchronize_count += 1

    def elapsed_time(self, other):
        return self.elapsed_ms


class _FakeStream:
    def __init__(self):
        self.waited_streams = []
        self.waited_events = []

    def wait_stream(self, other):
        self.waited_streams.append(other)

    def wait_event(self, event):
        self.waited_events.append(event)


def _patch_fake_cuda(monkeypatch):
    monkeypatch.setattr(gpu_worker.torch.cuda, "Stream", _FakeStream)
    monkeypatch.setattr(gpu_worker.torch, "Event", _FakeEvent)
    monkeypatch.setattr(gpu_worker.torch.cuda, "current_stream", lambda: _FakeStream())
    monkeypatch.setattr(
        gpu_worker.torch.cuda, "stream", lambda stream: contextlib.nullcontext()
    )


def _make_cpu_handler(layerwise_prefetch: bool, refs, page_size: int = 64):
    num_tensors = (
        max((ref.tensor_idx for group in refs for ref in group), default=-1) + 1
    )
    num_blocks = 16
    cpu_tensors = [_cpu_tensor(num_blocks, page_size) for _ in range(num_tensors)]
    gpu_tensors = [_cpu_tensor(num_blocks, page_size) for _ in range(num_tensors)]
    handler = object.__new__(gpu_worker.SingleDirectionOffloadingHandler)
    handler.src_tensors = cpu_tensors
    handler.dst_tensors = gpu_tensors
    handler.gpu_to_cpu = False
    handler.kv_cache_groups_data_refs = refs
    handler.src_block_size_factor = 1
    handler.dst_block_size_factor = 1
    handler.transfer_type = ("CPU", "GPU")
    handler.layerwise_prefetch = layerwise_prefetch
    handler._mmap_region = None
    handler._group_mmap_regions = {}
    handler._transfer_events = {}
    handler._transfers = deque()
    handler._stream_pool = []
    handler._event_pool = []
    return handler


def test_handler_chunked_load_back_per_layer_events(monkeypatch):
    _patch_fake_cuda(monkeypatch)
    calls = []

    def fake_swap(src_ptrs, dst_ptrs, sizes, is_src_access_order_any=False):
        calls.append(
            (
                src_ptrs.tolist(),
                dst_ptrs.tolist(),
                sizes.tolist(),
                is_src_access_order_any,
            )
        )

    monkeypatch.setattr(gpu_worker.ops, "swap_blocks_batch", fake_swap)

    page_size = 64
    refs = [
        [
            CanonicalKVCacheRef(tensor_idx=0, page_size_bytes=page_size),
            CanonicalKVCacheRef(tensor_idx=1, page_size_bytes=page_size),
        ]
    ]
    handler = _make_cpu_handler(True, refs, page_size)
    spec = (
        CPULoadStoreSpec([1, 3]),
        GPULoadStoreSpec([2, 5], group_sizes=(2,), block_indices=(0,)),
    )
    assert handler.transfer_async(7, spec)

    # One swap_blocks_batch per layer chunk.
    assert len(calls) == 2
    assert [len(c[0]) for c in calls] == [2, 2]
    assert all(c[2] == [page_size, page_size] for c in calls)
    assert all(c[3] is True for c in calls)
    assert calls[0][0] == [
        handler.src_tensors[0].data_ptr() + 1 * page_size,
        handler.src_tensors[0].data_ptr() + 3 * page_size,
    ]
    assert calls[1][0] == [
        handler.src_tensors[1].data_ptr() + 1 * page_size,
        handler.src_tensors[1].data_ptr() + 3 * page_size,
    ]

    (transfer,) = handler._transfers
    assert transfer.job_id == 7
    assert len(transfer.chunk_events) == 2
    assert transfer.chunk_ref_keys == [
        frozenset({(0, 0)}),
        frozenset({(0, 1)}),
    ]

    # layer_ready / wait_for_layer only consider matching chunks.
    layer0_event, layer1_event = transfer.chunk_events
    layer1_event.query_result = False
    assert handler.layer_ready([(0, 0)]) is True
    assert handler.layer_ready([(0, 1)]) is False
    assert handler.layer_ready([(0, 1)], job_ids={99}) is True

    compute_stream = _FakeStream()
    assert handler.wait_for_layer([(0, 1)], stream=compute_stream, job_ids={7}) == 1
    assert compute_stream.waited_events == [layer1_event]
    assert handler.wait_for_layer([(0, 0)], stream=compute_stream, job_ids={7}) == 1
    assert compute_stream.waited_events == [layer1_event, layer0_event]
    assert handler.wait_for_layer([(0, 1)], stream=compute_stream, job_ids={99}) == 0

    assert handler.wait_for_layer([(0, 1)]) == 1
    assert layer1_event.synchronize_count == 1

    # Completion returns all events to the pool and reports total bytes.
    finished = handler.get_finished()
    assert len(finished) == 1
    result = finished[0]
    assert result.job_id == 7
    assert result.transfer_size == 4 * page_size
    assert result.transfer_type == ("CPU", "GPU")
    assert len(handler._event_pool) == 4  # start + end + 2 chunk events
    assert not handler._transfers


def test_handler_chunked_load_back_single_ref_splits_blocks(monkeypatch):
    _patch_fake_cuda(monkeypatch)
    calls = []

    def fake_swap(src_ptrs, dst_ptrs, sizes, is_src_access_order_any=False):
        calls.append(len(src_ptrs))

    monkeypatch.setattr(gpu_worker.ops, "swap_blocks_batch", fake_swap)

    page_size = 64
    refs = [[CanonicalKVCacheRef(tensor_idx=0, page_size_bytes=page_size)]]
    handler = _make_cpu_handler(True, refs, page_size)
    assert handler.transfer_async(
        3,
        (
            CPULoadStoreSpec([0, 1, 2, 3, 4, 5, 6, 7]),
            GPULoadStoreSpec(
                [0, 1, 2, 3, 4, 5, 6, 7], group_sizes=(8,), block_indices=(0,)
            ),
        ),
    )
    assert calls == [2, 2, 2, 2]
    (transfer,) = handler._transfers
    assert len(transfer.chunk_events) == 4
    assert all(keys == frozenset({(0, 0)}) for keys in transfer.chunk_ref_keys)
    # All chunks cover the same canonical ref, so waiting for any layer waits
    # for every chunk (documented cross-layer uniform layout limitation).
    compute_stream = _FakeStream()
    assert handler.wait_for_layer([(0, 0)], stream=compute_stream, job_ids={3}) == 4
    assert len(compute_stream.waited_events) == 4


def test_handler_default_path_is_single_batch(monkeypatch):
    _patch_fake_cuda(monkeypatch)
    calls = []

    def fake_swap(src_ptrs, dst_ptrs, sizes, is_src_access_order_any=False):
        calls.append(len(src_ptrs))

    monkeypatch.setattr(gpu_worker.ops, "swap_blocks_batch", fake_swap)

    page_size = 64
    refs = [
        [
            CanonicalKVCacheRef(tensor_idx=0, page_size_bytes=page_size),
            CanonicalKVCacheRef(tensor_idx=1, page_size_bytes=page_size),
        ]
    ]
    handler = _make_cpu_handler(False, refs, page_size)
    assert handler.transfer_async(
        1,
        (
            CPULoadStoreSpec([0, 1]),
            GPULoadStoreSpec([0, 1], group_sizes=(2,), block_indices=(0,)),
        ),
    )
    assert calls == [4]
    (transfer,) = handler._transfers
    assert transfer.chunk_events == []
    assert handler.wait_for_layer([(0, 0)]) == 0
    assert handler.layer_ready([(0, 0)]) is True


# ---------------------------------------------------------------------------
# Worker layer ref map + scoped wait_for_layer_load
# ---------------------------------------------------------------------------


def _attention_kv_cache_config(layer_names, num_blocks=4):
    spec = FullAttentionSpec(
        block_size=16,
        num_kv_heads=1,
        head_size=8,
        dtype=torch.float32,
    )
    page = spec.page_size_bytes
    kv_cache_tensors = [
        KVCacheTensor(size=page * num_blocks, shared_by=[name]) for name in layer_names
    ]
    kv_cache_groups = [KVCacheGroupSpec(layer_names=layer_names, kv_cache_spec=spec)]
    return (
        KVCacheConfig(
            num_blocks=num_blocks,
            kv_cache_tensors=kv_cache_tensors,
            kv_cache_groups=kv_cache_groups,
        ),
        spec,
        page,
    )


def _make_worker(kv_cache_config, layerwise_prefetch: bool = False):
    spec = MagicMock(spec=OffloadingSpec)
    spec.kv_cache_config = kv_cache_config
    spec.vllm_config = MagicMock()
    spec.get_handlers.return_value = iter([])
    spec.layerwise_prefetch = layerwise_prefetch
    worker = OffloadingConnectorWorker(spec=spec)
    worker.worker = OffloadingWorker()
    return worker, spec


def test_worker_register_kv_caches_builds_layer_ref_map():
    layer_names = ["layer0", "layer1"]
    kv_cache_config, spec, _ = _attention_kv_cache_config(layer_names)
    kv_caches = {
        name: torch.zeros(
            (kv_cache_config.num_blocks, 2, 16, 1, 8), dtype=torch.float32
        )
        for name in layer_names
    }
    worker, _ = _make_worker(kv_cache_config)
    worker.register_kv_caches(kv_caches)
    assert worker._layer_ref_map == {
        "layer0": {(0, 0)},
        "layer1": {(0, 1)},
    }


def test_worker_register_cross_layers_maps_all_layers_to_single_ref():
    layer_names = ["layer0", "layer1"]
    kv_cache_config, spec, page = _attention_kv_cache_config(layer_names)

    class _FakeBackend:
        @staticmethod
        def get_kv_cache_shape(
            num_blocks, block_size, num_kv_heads, head_size, cache_dtype_str="auto"
        ):
            return (num_blocks, 2, block_size, num_kv_heads, head_size)

        @staticmethod
        def get_kv_cache_stride_order(include_num_layers_dimension=False):
            if include_num_layers_dimension:
                return (1, 0, 2, 3, 4, 5)
            return (0, 1, 2, 3, 4)

    cross_layers = torch.zeros(
        (kv_cache_config.num_blocks, page * len(layer_names)), dtype=torch.int8
    )
    worker, _ = _make_worker(kv_cache_config)
    worker.register_cross_layers_kv_cache(cross_layers, _FakeBackend)
    assert worker._layer_ref_map == {
        "layer0": {(0, 0)},
        "layer1": {(0, 0)},
    }


class _RecordingLayerHandler:
    def __init__(self):
        self.calls = []
        self.transfers = []

    def transfer_async(self, job_id, spec):
        self.transfers.append((job_id, spec))
        return True

    def wait_for_layer(self, layer_refs, stream=None, job_ids=None):
        self.calls.append(
            (
                set(layer_refs),
                stream,
                None if job_ids is None else set(job_ids),
            )
        )
        return 1


def test_worker_wait_for_layer_load_is_scoped_and_flag_gated():
    layer_names = ["layer0", "layer1"]
    kv_cache_config, _, _ = _attention_kv_cache_config(layer_names)
    worker, spec = _make_worker(kv_cache_config, layerwise_prefetch=True)
    handler = _RecordingLayerHandler()
    worker.worker.register_handler(CPULoadStoreSpec, GPULoadStoreSpec, handler)
    worker._layer_ref_map = {"layer0": {(0, 0)}}
    worker._load_jobs = {1: "req-a", 2: "req-b"}
    worker._scheduled_req_ids = {"req-a"}

    worker.wait_for_layer_load("layer0")
    assert len(handler.calls) == 1
    refs, stream, job_ids = handler.calls[0]
    assert refs == {(0, 0)} and job_ids == {1}
    assert stream is None or hasattr(stream, "wait_event")

    # Requests not scheduled this step are not waited on.
    worker._scheduled_req_ids = {"req-b"}
    worker.wait_for_layer_load("layer0")
    refs, _, job_ids = handler.calls[-1]
    assert refs == {(0, 0)} and job_ids == {2}

    # No scheduled requests (the normal async-admission case): no wait.
    count = len(handler.calls)
    worker._scheduled_req_ids = set()
    worker.wait_for_layer_load("layer0")
    assert len(handler.calls) == count

    # Unknown layer: no wait.
    worker._scheduled_req_ids = {"req-a"}
    worker.wait_for_layer_load("unknown-layer")
    assert len(handler.calls) == count

    # Feature flag off: no wait.
    spec.layerwise_prefetch = False
    worker.wait_for_layer_load("layer0")
    assert len(handler.calls) == count


def test_worker_start_kv_transfers_records_scheduled_req_ids():
    layer_names = ["layer0"]
    kv_cache_config, _, _ = _attention_kv_cache_config(layer_names)
    worker, spec = _make_worker(kv_cache_config, layerwise_prefetch=True)
    handler = _RecordingLayerHandler()
    worker.worker.register_handler(CPULoadStoreSpec, GPULoadStoreSpec, handler)
    metadata = OffloadingConnectorMetadata(
        load_jobs={
            5: TransferJob(
                req_id="req-x",
                transfer_spec=(
                    CPULoadStoreSpec([0]),
                    GPULoadStoreSpec([1], group_sizes=(1,), block_indices=(0,)),
                ),
            )
        },
        store_jobs={},
        scheduled_req_ids={"req-x", "req-y"},
    )
    worker.start_kv_transfers(metadata)
    assert worker._scheduled_req_ids == {"req-x", "req-y"}
    assert worker._load_jobs == {5: "req-x"}
    assert len(handler.transfers) == 1


# ---------------------------------------------------------------------------
# Scheduler: config plumbing, metadata scoping, GPU presence lookup
# ---------------------------------------------------------------------------


def _make_scheduler(manager, config: SchedulerOffloadConfig | None = None):
    if config is None:
        group_config = GroupOffloadConfig(
            group_idx=0,
            gpu_block_size=16,
            offloaded_block_size=16,
            hash_block_size_factor=1,
            sliding_window_size_in_blocks=None,
        )
        config = SchedulerOffloadConfig(
            kv_group_configs=(group_config,),
            block_size_factor=1,
            num_workers=1,
            offload_prompt_only=True,
            num_kv_cache_groups=1,
        )
    scheduler = object.__new__(OffloadingConnectorScheduler)
    scheduler.config = config
    scheduler._group_config_by_idx = {
        group.group_idx: group for group in config.kv_group_configs
    }
    scheduler.manager = manager
    scheduler._jobs = {}
    scheduler._job_counter = 0
    scheduler._stale_job_threshold = 0
    scheduler._block_id_to_pending_jobs = {}
    scheduler._req_status = {}
    scheduler._blocks_being_loaded = None
    scheduler._current_batch_load_jobs = {}
    scheduler._current_batch_jobs_to_flush = set()
    scheduler._gpu_block_pool = None
    scheduler._write_back_req_context = ReqContext(req_id="__write_back__")
    scheduler._write_back_warned = False
    return scheduler


def test_scheduler_config_from_spec_plumbs_layerwise_prefetch():
    attention_spec = FullAttentionSpec(
        block_size=16,
        num_kv_heads=1,
        head_size=8,
        dtype=torch.float32,
    )
    kv_cache_config = SimpleNamespace(
        kv_cache_groups=[
            SimpleNamespace(layer_names=["layer"], kv_cache_spec=attention_spec)
        ]
    )
    base_spec = SimpleNamespace(
        gpu_block_size=(16,),
        block_size_factor=1,
        hash_block_size=16,
        kv_cache_config=kv_cache_config,
        vllm_config=SimpleNamespace(
            parallel_config=SimpleNamespace(world_size=1),
            speculative_config=None,
            cache_config=SimpleNamespace(prefix_cache_retention_interval=None),
            scheduler_config=None,
        ),
        write_policy="write_through",
        write_back_window_blocks=None,
        offload_prompt_only=True,
        demote_superseded_states=True,
    )
    assert SchedulerOffloadConfig.from_spec(base_spec).layerwise_prefetch is False

    base_spec.layerwise_prefetch = True
    assert SchedulerOffloadConfig.from_spec(base_spec).layerwise_prefetch is True


def test_scheduler_build_connector_meta_carries_scheduled_req_ids():
    manager = CPUOffloadingManager(num_blocks=4)
    scheduler = _make_scheduler(manager)
    scheduler_output = SimpleNamespace(
        preempted_req_ids=(),
        scheduled_new_reqs=[],
        scheduled_cached_reqs=SimpleNamespace(
            req_ids=[], new_block_ids=[], resumed_req_ids=set()
        ),
        num_scheduled_tokens={"r1": 3, "r2": 2},
        boundary_state_offloads={},
    )
    meta = scheduler.build_connector_meta(scheduler_output)
    assert meta.scheduled_req_ids == {"r1", "r2"}
    assert meta.load_jobs == {}
    assert meta.store_jobs == {}


def test_scheduler_gpu_presence_lookup_uses_bound_block_pool():
    pool = BlockPool(num_gpu_blocks=8, enable_caching=True, hash_block_size=16)
    raw_hash = b"hash-a"
    pool.cached_block_hash_to_block.insert(
        make_block_hash_with_group_id(raw_hash, 0), pool.blocks[1]
    )
    manager = CPUOffloadingManager(num_blocks=4)
    scheduler = _make_scheduler(manager)
    scheduler.bind_gpu_block_pool(pool)
    key = make_offload_key(raw_hash, 0)

    assert manager.tier_presence(key) == TIER_BIT_GPU
    output = manager.prepare_store([key], CTX)
    assert output is not None
    manager.complete_store([key], CTX)
    assert manager.tier_presence(key) == TIER_BIT_CPU | TIER_BIT_GPU
    assert scheduler.tier_presence(key) == TIER_BIT_CPU | TIER_BIT_GPU
    assert scheduler.prefix_presence([key]) == TIER_BIT_CPU | TIER_BIT_GPU

    # Evicting the GPU block clears the GPU bit via the live lookup.
    pool.cached_block_hash_to_block.pop(
        make_block_hash_with_group_id(raw_hash, 0), pool.blocks[1].block_id
    )
    assert manager.tier_presence(key) == TIER_BIT_CPU
    stats = scheduler.presence_stats()
    assert stats["cpu_present"] == 1
    assert stats["gpu_present"] == 0


def test_scheduler_record_gpu_presence_counts_gpu_prefix_hits():
    manager = CPUOffloadingManager(num_blocks=4)
    group_config = GroupOffloadConfig(
        group_idx=0,
        gpu_block_size=16,
        offloaded_block_size=16,
        hash_block_size_factor=1,
        sliding_window_size_in_blocks=None,
    )
    config = SchedulerOffloadConfig(
        kv_group_configs=(group_config,),
        block_size_factor=1,
        num_workers=1,
        offload_prompt_only=True,
        num_kv_cache_groups=1,
    )
    scheduler = _make_scheduler(manager, config)
    req = SimpleNamespace(
        request_id="r",
        kv_transfer_params=None,
        block_hashes=[b"h0", b"h1", b"h2"],
    )
    req_status = RequestOffloadState(
        config=config,
        req=req,
        req_context=ReqContext(req_id="r"),
        offloading_context=RequestOffloadingContext(),
    )
    req_status.update_offload_keys()
    keys = req_status.group_states[0].offload_keys
    assert len(keys) == 3

    scheduler._record_gpu_presence(req_status, num_gpu_tokens=32)
    assert manager.get_tier_hits(keys[0]) == (1, 0)
    assert manager.get_tier_hits(keys[1]) == (1, 0)
    assert manager.get_tier_hits(keys[2]) == (0, 0)
    assert manager.tier_presence(keys[0]) & TIER_BIT_GPU
    assert manager.tier_presence(keys[2]) == 0
    assert manager.presence_stats()["gpu_hits"] == 2

    # No GPU tokens: no hits recorded.
    scheduler._record_gpu_presence(req_status, num_gpu_tokens=0)
    assert manager.presence_stats()["gpu_hits"] == 2
