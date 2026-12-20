# SPDX-License-Identifier: Apache-2.0
"""CP23 milestone 3 tests: per-chunk release + layer-wise load overlap."""

import contextlib
from collections import deque
from types import SimpleNamespace
from unittest.mock import MagicMock

import numpy as np
import pytest
import torch

from vllm.distributed.kv_transfer.kv_connector.v1.offloading.common import (
    OffloadingWorkerMetadata,
)
from vllm.distributed.kv_transfer.kv_connector.v1.offloading.scheduler import (
    GroupOffloadConfig,
    OffloadingConnectorScheduler,
    RequestOffloadState,
    SchedulerOffloadConfig,
    TransferJobStatus,
)
from vllm.distributed.kv_transfer.kv_connector.v1.offloading.worker import (
    OffloadingConnectorWorker,
)
from vllm.v1.kv_offload.base import (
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
from vllm.v1.kv_offload.cpu.manager import CPUOffloadingManager
from vllm.v1.kv_offload.worker.worker import (
    OffloadingWorker,
    TransferChunkResult,
)

pytestmark = pytest.mark.skip_global_cleanup

CTX = ReqContext(req_id="req")


def to_key(int_hash: int, group: int = 0):
    return make_offload_key(str(int_hash).encode(), group)


def to_keys(int_hashes: list[int], group: int = 0):
    return [to_key(i, group) for i in int_hashes]


def _cpu_tensor(num_blocks: int, page_size: int) -> torch.Tensor:
    return torch.zeros((num_blocks, page_size), dtype=torch.int8)


def test_prefetch_chunk_descriptors_per_layer():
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
        src_blocks=np.array([1, 3, 5], dtype=np.int64),
        dst_blocks=np.array([2, 5, 6], dtype=np.int64),
        group_sizes=(3,),
        block_indices=(0,),
        src_block_size_factor=1,
        dst_block_size_factor=1,
        src_tensors=src,
        dst_tensors=dst,
        kv_cache_groups_data_refs=refs,
    )
    chunks = build_prefetch_chunks(plan)
    assert len(chunks) == 2
    assert [(c.group_idx, c.ref_idx) for c in chunks] == [(0, 0), (0, 1)]
    assert [(c.block_start, c.block_end) for c in chunks] == [(0, 3), (0, 3)]
    assert [c.group_ref_count for c in chunks] == [2, 2]
    assert plan.op_group_ids.tolist() == [0] * 6
    assert plan.op_block_offsets.tolist() == [0, 1, 2, 0, 1, 2]


def test_prefetch_chunk_descriptors_single_ref_block_ranges():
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
    assert [(c.block_start, c.block_end) for c in chunks] == [
        (0, 2),
        (2, 4),
        (4, 6),
        (6, 8),
    ]
    assert all(c.group_ref_count == 1 for c in chunks)
    assert all(c.group_idx == 0 and c.ref_idx == 0 for c in chunks)


def test_prefetch_chunk_descriptors_multi_group():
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
    chunks = build_prefetch_chunks(plan)
    assert [
        (c.group_idx, c.ref_idx, c.block_start, c.block_end, c.group_ref_count)
        for c in chunks
    ] == [
        (0, 0, 0, 2, 2),
        (0, 1, 0, 2, 2),
        (1, 0, 0, 1, 1),
    ]


# ---------------------------------------------------------------------------
# Handler chunk progress reporting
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
    handler._pending_chunk_results = []
    return handler


def test_handler_get_finished_chunks_reports_once(monkeypatch):
    _patch_fake_cuda(monkeypatch)
    monkeypatch.setattr(gpu_worker.ops, "swap_blocks_batch", lambda *a, **k: None)
    page_size = 64
    refs = [
        [
            CanonicalKVCacheRef(tensor_idx=0, page_size_bytes=page_size),
            CanonicalKVCacheRef(tensor_idx=1, page_size_bytes=page_size),
        ]
    ]
    handler = _make_cpu_handler(True, refs, page_size)
    spec = (
        CPULoadStoreSpec([1, 3, 5]),
        GPULoadStoreSpec([2, 5, 6], group_sizes=(3,), block_indices=(0,)),
    )
    assert handler.transfer_async(7, spec)
    (transfer,) = handler._transfers
    first, second = transfer.chunk_events
    first.query_result = False
    second.query_result = False
    assert handler.get_finished_chunks() == []

    first.query_result = True
    (result,) = handler.get_finished_chunks()
    assert result == TransferChunkResult(
        job_id=7,
        chunk_idx=0,
        group_idx=0,
        ref_idx=0,
        block_start=0,
        block_end=3,
        group_ref_count=2,
    )
    # Already-reported chunk is not returned again.
    assert handler.get_finished_chunks() == []

    second.query_result = True
    (result2,) = handler.get_finished_chunks()
    assert result2.chunk_idx == 1
    assert result2.ref_idx == 1
    assert handler.get_finished_chunks() == []


def test_handler_get_finished_queues_unreported_chunks(monkeypatch):
    _patch_fake_cuda(monkeypatch)
    monkeypatch.setattr(gpu_worker.ops, "swap_blocks_batch", lambda *a, **k: None)
    page_size = 64
    refs = [[CanonicalKVCacheRef(tensor_idx=0, page_size_bytes=page_size)]]
    handler = _make_cpu_handler(True, refs, page_size)
    assert handler.transfer_async(
        3,
        (
            CPULoadStoreSpec([0, 1, 2, 3]),
            GPULoadStoreSpec([0, 1, 2, 3], group_sizes=(4,), block_indices=(0,)),
        ),
    )
    # Call get_finished without draining chunks first: all chunk completions
    # must be queued rather than lost when the transfer is popped.
    finished = handler.get_finished()
    assert len(finished) == 1 and finished[0].job_id == 3
    chunks = handler.get_finished_chunks()
    assert len(chunks) == 4
    assert [(c.block_start, c.block_end) for c in chunks] == [
        (0, 1),
        (1, 2),
        (2, 3),
        (3, 4),
    ]
    assert handler.get_finished_chunks() == []


# ---------------------------------------------------------------------------
# Worker metadata + worker chunk plumbing
# ---------------------------------------------------------------------------


def test_worker_metadata_aggregates_completed_chunks():
    descriptor = (0, 1, 0, 4, 2)
    meta1 = OffloadingWorkerMetadata()
    meta1.mark_chunk_completed(9, 0, descriptor)
    meta2 = OffloadingWorkerMetadata()
    meta2.mark_chunk_completed(9, 0, descriptor)
    meta2.mark_chunk_completed(9, 1, (0, 0, 0, 4, 2))
    result = meta1.aggregate(meta2)
    assert result.completed_chunks == {(9, 0): 2, (9, 1): 1}
    assert result.chunk_descriptors[(9, 0)] == descriptor
    assert result.chunk_descriptors[(9, 1)] == (0, 0, 0, 4, 2)


class _ChunkReportingHandler:
    def __init__(self):
        self.chunk_results = []
        self.finished = []

    def transfer_async(self, job_id, spec):
        return True

    def get_finished_chunks(self):
        results = self.chunk_results
        self.chunk_results = []
        return results

    def get_finished(self):
        results = self.finished
        self.finished = []
        return results


def test_worker_get_finished_records_completed_chunks():
    kv_cache_config = SimpleNamespace(num_blocks=4)
    spec = MagicMock(spec=OffloadingSpec)
    spec.kv_cache_config = kv_cache_config
    spec.vllm_config = MagicMock()
    spec.get_handlers.return_value = iter([])
    spec.layerwise_prefetch = True
    worker = OffloadingConnectorWorker(spec=spec)
    worker.worker = OffloadingWorker()
    handler = _ChunkReportingHandler()
    handler.chunk_results.append(
        TransferChunkResult(
            job_id=5,
            chunk_idx=0,
            group_idx=0,
            ref_idx=0,
            block_start=0,
            block_end=4,
            group_ref_count=2,
        )
    )
    worker.worker.register_handler(CPULoadStoreSpec, GPULoadStoreSpec, handler)
    worker._load_jobs = {5: "req-x"}
    worker.get_finished(set())
    meta = worker.build_connector_worker_meta()
    assert meta is not None
    assert meta.completed_chunks == {(5, 0): 1}
    assert meta.chunk_descriptors[(5, 0)] == (0, 0, 0, 4, 2)


def test_worker_layer_ref_map_per_layer_waits_only_that_layer():
    refs = {
        "layer0": {(0, 0)},
        "layer1": {(0, 1)},
    }
    calls = []

    class _Handler:
        def transfer_async(self, job_id, spec):
            return True

        def wait_for_layer(self, layer_refs, stream=None, job_ids=None):
            calls.append((set(layer_refs), None if job_ids is None else set(job_ids)))
            return 1

    kv_cache_config = SimpleNamespace(num_blocks=4)
    spec = MagicMock(spec=OffloadingSpec)
    spec.kv_cache_config = kv_cache_config
    spec.vllm_config = MagicMock()
    spec.get_handlers.return_value = iter([])
    spec.layerwise_prefetch = True
    worker = OffloadingConnectorWorker(spec=spec)
    worker.worker = OffloadingWorker()
    handler = _Handler()
    worker.worker.register_handler(CPULoadStoreSpec, GPULoadStoreSpec, handler)
    worker._layer_ref_map = refs
    worker._load_jobs = {1: "req-a"}
    worker._scheduled_req_ids = {"req-a"}
    worker.wait_for_layer_load("layer1")
    assert calls == [({(0, 1)}, {1})]


# ---------------------------------------------------------------------------
# Scheduler per-chunk release and caching
# ---------------------------------------------------------------------------


class _FakeReq:
    def __init__(self, req_id: str, num_blocks: int = 3):
        self.request_id = req_id
        self.kv_transfer_params = None
        self.block_hashes = [f"h{i}".encode() for i in range(num_blocks)]
        self.finished = False

    def is_finished(self) -> bool:
        return self.finished


class _RecordingKVCacheManager:
    def __init__(self):
        self.calls = []

    def cache_blocks(self, request, num_computed_tokens):
        self.calls.append((request.request_id, num_computed_tokens))


def _make_scheduler(
    manager,
    *,
    layerwise_prefetch: bool = True,
    num_workers: int = 1,
    block_size_factor: int = 1,
):
    group_config = GroupOffloadConfig(
        group_idx=0,
        gpu_block_size=16,
        offloaded_block_size=16,
        hash_block_size_factor=1,
        sliding_window_size_in_blocks=None,
    )
    config = SchedulerOffloadConfig(
        kv_group_configs=(group_config,),
        block_size_factor=block_size_factor,
        num_workers=num_workers,
        offload_prompt_only=True,
        num_kv_cache_groups=1,
        layerwise_prefetch=layerwise_prefetch,
    )
    scheduler = object.__new__(OffloadingConnectorScheduler)
    scheduler.config = config
    scheduler._group_config_by_idx = {
        group.group_idx: group for group in config.kv_group_configs
    }
    scheduler.manager = manager
    scheduler._jobs = {}
    scheduler._job_counter = 1
    scheduler._stale_job_threshold = 0
    scheduler._block_id_to_pending_jobs = {}
    scheduler._req_status = {}
    scheduler._blocks_being_loaded = set()
    scheduler._current_batch_load_jobs = {}
    scheduler._current_batch_jobs_to_flush = set()
    scheduler._gpu_block_pool = None
    scheduler._kv_cache_manager = _RecordingKVCacheManager()
    scheduler._chunk_worker_counts = {}
    scheduler._write_back_req_context = ReqContext(req_id="__write_back__")
    scheduler._write_back_warned = False
    return scheduler


def _setup_load_job(
    scheduler,
    *,
    num_blocks: int = 3,
    target_tokens: int = 48,
    num_workers: int = 1,
):
    manager = scheduler.manager
    keys = to_keys(list(range(1, num_blocks + 1)))
    for key in keys:
        out = manager.prepare_store([key], CTX)
        assert out is not None
        manager.complete_store([key], CTX)
    manager.prepare_load(keys, CTX)
    req = _FakeReq("r", num_blocks)
    config = scheduler.config
    req_status = RequestOffloadState(
        config=config,
        req=req,
        req_context=ReqContext(req_id="r"),
        offloading_context=RequestOffloadingContext(),
    )
    scheduler._req_status["r"] = req_status
    req_status.transfer_jobs.add(1)
    job_status = TransferJobStatus(
        req_id="r",
        pending_count=num_workers,
        keys=set(keys),
        is_store=False,
        load_group_keys={0: list(keys)},
        load_start_block_idx={0: 0},
        load_offloaded_block_size={0: 16},
        load_base_tokens=0,
        load_target_tokens=target_tokens,
        load_early_admitted=True,
    )
    scheduler._jobs[1] = job_status
    scheduler._blocks_being_loaded.update(keys)
    return keys, req, req_status, job_status


def _chunk_meta(
    descriptors: list[tuple[int, int, int, int, int]],
    *,
    job_id: int = 1,
    start_idx: int = 0,
    count: int = 1,
):
    meta = OffloadingWorkerMetadata()
    for offset, descriptor in enumerate(descriptors):
        chunk_idx = start_idx + offset
        for _ in range(count):
            meta.mark_chunk_completed(job_id, chunk_idx, descriptor)
    return meta


def _update(scheduler, meta):
    scheduler.update_connector_output(SimpleNamespace(kv_connector_worker_meta=meta))


def test_scheduler_per_layer_chunks_release_after_all_layers():
    manager = CPUOffloadingManager(num_blocks=8)
    scheduler = _make_scheduler(manager)
    keys, req, req_status, job_status = _setup_load_job(scheduler, num_blocks=3)
    kv_manager = scheduler._kv_cache_manager

    # Layer 0 chunk completes: blocks still need layer 1, so no key release.
    _update(scheduler, _chunk_meta([(0, 0, 0, 3, 2)]))
    assert all(manager._policy.get(k).ref_cnt == 1 for k in keys)
    assert set(keys) == scheduler._blocks_being_loaded
    assert kv_manager.calls == []
    assert job_status.released_keys == set()

    # Layer 1 chunk completes: all keys released and prefix cached once.
    _update(scheduler, _chunk_meta([(0, 1, 0, 3, 2)], start_idx=1))
    assert all(manager._policy.get(k).ref_cnt == 0 for k in keys)
    assert scheduler._blocks_being_loaded == set()
    assert job_status.released_keys == set(keys)
    assert kv_manager.calls == [("r", 48)]

    # Whole job completion must not double-release keys or re-cache.
    req.finished = True
    _update(scheduler, OffloadingWorkerMetadata(completed_jobs={1: 1}))
    assert kv_manager.calls == [("r", 48)]
    assert all(manager._policy.get(k).ref_cnt == 0 for k in keys)
    assert "r" not in scheduler._req_status


def test_scheduler_single_ref_block_chunks_release_and_cache_prefix():
    manager = CPUOffloadingManager(num_blocks=8)
    scheduler = _make_scheduler(manager)
    keys, _req, _req_status, job_status = _setup_load_job(
        scheduler, num_blocks=4, target_tokens=64
    )
    kv_manager = scheduler._kv_cache_manager

    _update(scheduler, _chunk_meta([(0, 0, 0, 2, 1)]))
    assert job_status.released_keys == set(keys[:2])
    assert manager._policy.get(keys[0]).ref_cnt == 0
    assert manager._policy.get(keys[2]).ref_cnt == 1
    assert kv_manager.calls == [("r", 32)]

    _update(scheduler, _chunk_meta([(0, 0, 2, 4, 1)], start_idx=1))
    assert job_status.released_keys == set(keys)
    assert kv_manager.calls == [("r", 32), ("r", 64)]


def test_scheduler_chunk_completion_waits_for_all_workers():
    manager = CPUOffloadingManager(num_blocks=8)
    scheduler = _make_scheduler(manager, num_workers=2)
    keys, _req, _req_status, job_status = _setup_load_job(
        scheduler, num_blocks=2, target_tokens=32, num_workers=2
    )
    _update(scheduler, _chunk_meta([(0, 0, 0, 2, 1)], count=1))
    assert job_status.released_keys == set()
    assert all(manager._policy.get(k).ref_cnt == 1 for k in keys)
    # Second worker completes the same chunk.
    _update(scheduler, _chunk_meta([(0, 0, 0, 2, 1)], count=1))
    assert job_status.released_keys == set(keys)
    assert all(manager._policy.get(k).ref_cnt == 0 for k in keys)


def test_scheduler_whole_job_completion_releases_without_chunk_metadata():
    manager = CPUOffloadingManager(num_blocks=8)
    scheduler = _make_scheduler(manager)
    keys, _req, _req_status, job_status = _setup_load_job(
        scheduler, num_blocks=3, target_tokens=48
    )
    _update(scheduler, OffloadingWorkerMetadata(completed_jobs={1: 1}))
    assert job_status.released_keys == set(keys)
    assert all(manager._policy.get(k).ref_cnt == 0 for k in keys)
    assert scheduler._kv_cache_manager.calls == [("r", 48)]


def test_scheduler_preemption_aborts_load_and_flushes_job():
    manager = CPUOffloadingManager(num_blocks=8)
    scheduler = _make_scheduler(manager)
    _keys, _req, _req_status, job_status = _setup_load_job(scheduler, num_blocks=2)
    scheduler_output = SimpleNamespace(
        preempted_req_ids={"r"},
        scheduled_new_reqs=[],
        scheduled_cached_reqs=SimpleNamespace(
            req_ids=[], new_block_ids=[], resumed_req_ids=set()
        ),
        num_scheduled_tokens={},
        boundary_state_offloads={},
    )
    meta = scheduler.build_connector_meta(scheduler_output)
    assert job_status.load_aborted is True
    assert meta.jobs_to_flush == {1}


def test_scheduler_request_finished_delays_free_for_inflight_load():
    manager = CPUOffloadingManager(num_blocks=8)
    scheduler = _make_scheduler(manager)
    _keys, req, _req_status, _job_status = _setup_load_job(scheduler, num_blocks=2)
    delay, params = scheduler.request_finished(req)
    assert delay is True
    assert params is None
