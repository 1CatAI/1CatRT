# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Tests for HiCache-style host write policies and hit counters."""

from types import SimpleNamespace

import pytest
import torch

from vllm.distributed.kv_transfer.kv_connector.v1.offloading.common import (
    OffloadingWorkerMetadata,
)
from vllm.distributed.kv_transfer.kv_connector.v1.offloading.scheduler import (
    GroupOffloadConfig,
    OffloadingConnectorScheduler,
    SchedulerOffloadConfig,
)
from vllm.v1.core.block_pool import BlockPool
from vllm.v1.core.kv_cache_utils import make_block_hash_with_group_id
from vllm.v1.kv_cache_interface import FullAttentionSpec
from vllm.v1.kv_offload.base import (
    GPULoadStoreSpec,
    OffloadingSpec,
    ReqContext,
    make_offload_key,
)
from vllm.v1.kv_offload.cpu.common import CPULoadStoreSpec
from vllm.v1.kv_offload.cpu.manager import (
    CPUOffloadingManager,
    GroupedCPUOffloadingManager,
)

pytestmark = pytest.mark.skip_global_cleanup

CTX = ReqContext(req_id="req")


def to_key(int_hash: int, group: int = 0):
    return make_offload_key(str(int_hash).encode(), group)


def to_keys(int_hashes: list[int], group: int = 0):
    return [to_key(i, group) for i in int_hashes]


def test_write_through_is_default_and_stores_eagerly():
    manager = CPUOffloadingManager(num_blocks=4)
    keys = to_keys([1, 2])
    output = manager.prepare_store(keys, CTX)
    assert output is not None
    assert output.keys_to_store == keys
    assert output.store_spec.block_ids.tolist() == [0, 1]
    manager.complete_store(keys, CTX)
    assert manager.lookup(keys[0], CTX) is True
    assert manager.lookup(keys[1], CTX) is True


def test_write_through_selective_gates_on_lookup_hit_count():
    manager = CPUOffloadingManager(
        num_blocks=4,
        write_policy="write_through_selective",
        hit_threshold=3,
    )
    key = to_key(1)
    assert manager.get_hit_count(key) == 0

    # First two lookups are misses and only increment the hit counter.
    assert manager.lookup(key, CTX) is False
    assert manager.get_hit_count(key) == 1
    output = manager.prepare_store([key], CTX)
    assert output is not None and output.keys_to_store == []

    assert manager.lookup(key, CTX) is False
    assert manager.get_hit_count(key) == 2
    output = manager.prepare_store([key], CTX)
    assert output is not None and output.keys_to_store == []

    # Third lookup reaches the threshold; the next prepare_store stores it.
    assert manager.lookup(key, CTX) is False
    assert manager.get_hit_count(key) == 3
    output = manager.prepare_store([key], CTX)
    assert output is not None
    assert output.keys_to_store == [key]
    manager.complete_store([key], CTX)
    assert manager.lookup(key, CTX) is True
    assert manager.get_hit_count(key) == 4


def test_write_through_selective_only_stores_hot_keys():
    manager = CPUOffloadingManager(
        num_blocks=4,
        write_policy="write_through_selective",
        hit_threshold=2,
    )
    hot, cold = to_keys([1, 2])
    manager.lookup(hot, CTX)
    manager.lookup(hot, CTX)
    manager.lookup(cold, CTX)
    output = manager.prepare_store([hot, cold], CTX)
    assert output is not None
    assert output.keys_to_store == [hot]
    manager.complete_store(output.keys_to_store, CTX)
    assert manager.lookup(hot, CTX) is True
    assert manager.lookup(cold, CTX) is False


def test_hit_counter_tracks_lookups_and_evicts_lru_tracker_entries():
    manager = CPUOffloadingManager(
        num_blocks=4,
        write_policy="write_through",
        max_tracker_size=3,
    )
    a, b, c, d = to_keys([1, 2, 3, 4])
    manager.lookup(a, CTX)
    manager.lookup(b, CTX)
    manager.lookup(c, CTX)
    manager.lookup(a, CTX)
    assert manager.get_hit_count(a) == 2
    assert manager.hit_counts[a] == 2
    assert manager.get_hit_count(d) == 0

    # Tracker is LRU-bounded: d pushes out b, the oldest entry.
    manager.lookup(d, CTX)
    assert manager.get_hit_count(b) == 0
    assert manager.get_hit_count(a) == 2
    assert manager.get_hit_count(c) == 1
    assert manager.get_hit_count(d) == 1


def test_legacy_store_threshold_still_filters_write_through():
    manager = CPUOffloadingManager(num_blocks=4, store_threshold=2)
    key = to_key(1)
    manager.lookup(key, CTX)
    output = manager.prepare_store([key], CTX)
    assert output is not None and output.keys_to_store == []
    manager.lookup(key, CTX)
    output = manager.prepare_store([key], CTX)
    assert output is not None and output.keys_to_store == [key]


def test_write_back_defers_eager_store_until_eviction():
    manager = CPUOffloadingManager(num_blocks=4, write_policy="write_back")
    a, b, c = to_keys([1, 2, 3])

    output = manager.prepare_store([a, b], CTX)
    assert output is not None
    assert output.keys_to_store == []
    assert output.store_spec.block_ids.tolist() == []
    assert manager.lookup(a, CTX) is False

    # Eviction path stores only keys previously observed as computed.
    output = manager.prepare_write_back([a, c], CTX)
    assert output is not None
    assert output.keys_to_store == [a]
    manager.complete_store(output.keys_to_store, CTX)
    assert manager.lookup(a, CTX) is True

    # Demotion path stores pending keys when prepare_write_back(None) is used.
    manager.demote([b], CTX)
    output = manager.prepare_write_back(None, CTX)
    assert output is not None
    assert output.keys_to_store == [b]
    manager.complete_store(output.keys_to_store, CTX)
    assert manager.lookup(b, CTX) is True

    # Stored keys are no longer pending and are not stored twice.
    output = manager.prepare_write_back([a, b, c], CTX)
    assert output is not None and output.keys_to_store == []


def test_write_back_demote_ignores_non_pending_keys():
    manager = CPUOffloadingManager(num_blocks=4, write_policy="write_back")
    key = to_key(7)
    manager.demote([key], CTX)
    output = manager.prepare_write_back(None, CTX)
    assert output is not None
    assert output.keys_to_store == []


def test_write_back_failed_store_leaves_key_pending_for_retry():
    manager = CPUOffloadingManager(num_blocks=1, write_policy="write_back")
    a, b = to_keys([1, 2])
    manager.prepare_store([a, b], CTX)

    output = manager.prepare_write_back([a], CTX)
    assert output is not None and output.keys_to_store == [a]
    manager.complete_store(output.keys_to_store, CTX, success=False)
    assert manager.lookup(a, CTX) is False

    # The failed key was consumed from pending; b is still pending and can be
    # stored once a slot is available (a's failed allocation freed the slot).
    output = manager.prepare_write_back([b], CTX)
    assert output is not None and output.keys_to_store == [b]
    manager.complete_store(output.keys_to_store, CTX)
    assert manager.lookup(b, CTX) is True


def test_write_back_respects_capacity_and_retries_when_full():
    manager = CPUOffloadingManager(num_blocks=1, write_policy="write_back")
    a, b = to_keys([1, 2])
    manager.prepare_store([a, b], CTX)

    first = manager.prepare_write_back([a], CTX)
    assert first is not None and first.keys_to_store == [a]
    manager.complete_store([a], CTX)

    # Pin the resident block so b cannot evict it yet.
    manager.prepare_load([a], CTX)
    assert manager.prepare_write_back([b], CTX) is None
    manager.complete_load([a], CTX)

    # b stayed pending; once a is evictable, the retry succeeds.
    second = manager.prepare_write_back([b], CTX)
    assert second is not None and second.keys_to_store == [b]
    assert second.evicted_keys == [a]
    manager.complete_store([b], CTX)
    assert manager.lookup(b, CTX) is True


def test_grouped_manager_write_back_and_hit_counts():
    managers = {
        0: CPUOffloadingManager(2, write_policy="write_back"),
        1: CPUOffloadingManager(2, write_policy="write_back"),
    }
    manager = GroupedCPUOffloadingManager(managers)
    keys = [to_key(1, 0), to_key(2, 0), to_key(1, 1)]

    output = manager.prepare_store(keys, CTX)
    assert output is not None and output.keys_to_store == []

    manager.lookup(keys[0], CTX)
    assert manager.get_hit_count(keys[0]) == 1
    assert manager.get_hit_count(keys[2]) == 0

    output = manager.prepare_write_back(keys, CTX)
    assert output is not None
    assert output.keys_to_store == keys
    manager.complete_store(keys, CTX)
    assert manager.lookup(keys[0], CTX) is True
    assert manager.lookup(keys[2], CTX) is True


def test_manager_validates_policy_and_threshold():
    with pytest.raises(ValueError, match="Unknown write policy"):
        CPUOffloadingManager(num_blocks=2, write_policy="write_never")
    with pytest.raises(ValueError, match="hit_threshold"):
        CPUOffloadingManager(num_blocks=2, hit_threshold=0)


def _make_spec(extra_config, kv_cache_config=None):
    if kv_cache_config is None:
        kv_cache_config = SimpleNamespace(kv_cache_groups=[])
    config = SimpleNamespace(
        kv_transfer_config=SimpleNamespace(kv_connector_extra_config=extra_config),
        parallel_config=SimpleNamespace(
            decode_context_parallel_size=1,
            prefill_context_parallel_size=1,
        ),
        cache_config=SimpleNamespace(block_size=16),
    )
    spec = SimpleNamespace()
    OffloadingSpec.__init__(spec, config, kv_cache_config)
    return spec


def test_spec_config_plumbing_and_defaults():
    spec = _make_spec({})
    assert spec.write_policy == "write_through"
    assert spec.hit_threshold == 2
    assert spec.layerwise_prefetch is False
    assert spec.write_back_window_blocks is None

    spec = _make_spec({"write_policy": "write_through_selective"})
    assert spec.hit_threshold == 2

    # Legacy store_threshold seeds the selective threshold when hit_threshold
    # is not given explicitly.
    spec = _make_spec({"write_policy": "write_through_selective", "store_threshold": 5})
    assert spec.hit_threshold == 5

    spec = _make_spec(
        {
            "write_policy": "write_back",
            "hit_threshold": 4,
            "write_back_window_blocks": "8",
        }
    )
    assert spec.write_policy == "write_back"
    assert spec.hit_threshold == 4
    assert spec.write_back_window_blocks == 8


def test_spec_config_validation():
    with pytest.raises(ValueError, match="Unknown write_policy"):
        _make_spec({"write_policy": "invalid"})
    with pytest.raises(ValueError, match="hit_threshold"):
        _make_spec({"hit_threshold": 0})
    assert _make_spec({"layerwise_prefetch": True}).layerwise_prefetch is True
    assert _make_spec({"layerwise_prefetch": "on"}).layerwise_prefetch is True
    with pytest.raises(ValueError, match="write_back_window_blocks"):
        _make_spec({"write_back_window_blocks": 0})
    with pytest.raises(ValueError, match="layerwise_prefetch"):
        _make_spec({"layerwise_prefetch": "maybe"})
    assert _make_spec({"layerwise_prefetch": "false"}).layerwise_prefetch is False


def test_spec_rejects_write_back_with_offloaded_block_size_factor():
    spec = FullAttentionSpec(
        block_size=16,
        num_kv_heads=1,
        head_size=1,
        dtype=torch.float32,
    )
    kv_cache_config = SimpleNamespace(
        kv_cache_groups=[SimpleNamespace(layer_names=["layer"], kv_cache_spec=spec)]
    )
    with pytest.raises(ValueError, match="write_back requires"):
        _make_spec(
            {"write_policy": "write_back", "block_size": 32},
            kv_cache_config=kv_cache_config,
        )
    # Same block-size factor is accepted for write_through.
    ok = _make_spec(
        {"write_policy": "write_through", "block_size": 32},
        kv_cache_config=kv_cache_config,
    )
    assert ok.block_size_factor == 2


def _make_write_back_scheduler(manager, pool, window=8, num_workers=1):
    group_config = GroupOffloadConfig(
        group_idx=0,
        gpu_block_size=16,
        offloaded_block_size=16,
        hash_block_size_factor=1,
        sliding_window_size_in_blocks=None,
    )
    scheduler = object.__new__(OffloadingConnectorScheduler)
    scheduler.config = SchedulerOffloadConfig(
        kv_group_configs=(group_config,),
        block_size_factor=1,
        num_workers=num_workers,
        offload_prompt_only=True,
        num_kv_cache_groups=1,
        write_policy="write_back",
        write_back_window_blocks=window,
    )
    scheduler._group_config_by_idx = {0: group_config}
    scheduler.manager = manager
    scheduler._jobs = {}
    scheduler._job_counter = 0
    scheduler._stale_job_threshold = 0
    scheduler._block_id_to_pending_jobs = {}
    scheduler._req_status = {}
    scheduler._blocks_being_loaded = None
    scheduler._gpu_block_pool = pool
    scheduler._write_back_req_context = ReqContext(req_id="__write_back__")
    scheduler._write_back_warned = False
    return scheduler


def _hash_block(block_id: int, hash_bytes: bytes):
    return make_offload_key(hash_bytes, 0)


def test_scheduler_write_back_stores_eviction_window_blocks():
    pool = BlockPool(num_gpu_blocks=8, enable_caching=True, hash_block_size=16)
    # Blocks 1..3 are the first cached blocks at the head of the free queue.
    for i in (1, 2, 3):
        pool.blocks[i].block_hash = make_block_hash_with_group_id(f"h{i}".encode(), 0)
    keys = [_hash_block(i, f"h{i}".encode()) for i in (1, 2, 3)]
    manager = CPUOffloadingManager(num_blocks=8, write_policy="write_back")
    manager.prepare_store(keys, CTX)
    scheduler = _make_write_back_scheduler(manager, pool, window=8)

    jobs = scheduler._build_write_back_store_jobs()
    assert len(jobs) == 1
    job_id, job = next(iter(jobs.items()))
    src_spec, dst_spec = job.transfer_spec
    assert isinstance(src_spec, GPULoadStoreSpec)
    assert isinstance(dst_spec, CPULoadStoreSpec)
    assert list(src_spec.group_sizes) == [3]
    assert sorted(int(b) for b in src_spec.block_ids) == [1, 2, 3]
    assert len(dst_spec.block_ids) == 3
    assert job.req_id == "__write_back__"
    assert scheduler._block_id_to_pending_jobs == {
        1: {job_id},
        2: {job_id},
        3: {job_id},
    }

    # Completing the job (including across workers) calls complete_store even
    # though no request state exists for the synthetic write-back req_id.
    scheduler.update_connector_output(
        SimpleNamespace(
            kv_connector_worker_meta=OffloadingWorkerMetadata(
                completed_jobs={job_id: 1}
            )
        )
    )
    assert scheduler._jobs == {}
    assert scheduler._block_id_to_pending_jobs == {}
    assert manager.lookup(keys[0], CTX) is True
    assert manager.lookup(keys[1], CTX) is True
    assert manager.lookup(keys[2], CTX) is True

    # Nothing remains pending, so a second scan creates no jobs.
    assert scheduler._build_write_back_store_jobs() == {}


def test_scheduler_write_back_window_limits_scan():
    pool = BlockPool(num_gpu_blocks=8, enable_caching=True, hash_block_size=16)
    for i in range(1, 8):
        pool.blocks[i].block_hash = make_block_hash_with_group_id(f"h{i}".encode(), 0)
    keys = [_hash_block(i, f"h{i}".encode()) for i in range(1, 8)]
    manager = CPUOffloadingManager(num_blocks=8, write_policy="write_back")
    manager.prepare_store(keys, CTX)
    scheduler = _make_write_back_scheduler(manager, pool, window=2)

    jobs = scheduler._build_write_back_store_jobs()
    assert len(jobs) == 1
    _, job = next(iter(jobs.items()))
    src_spec, _ = job.transfer_spec
    assert isinstance(src_spec, GPULoadStoreSpec)
    assert sorted(int(b) for b in src_spec.block_ids) == [1, 2]
    assert manager.get_hit_count(keys[0]) == 0


def test_scheduler_write_back_requires_bound_pool_and_policy():
    pool = BlockPool(num_gpu_blocks=4, enable_caching=True, hash_block_size=16)
    manager = CPUOffloadingManager(num_blocks=4, write_policy="write_back")
    scheduler = _make_write_back_scheduler(manager, pool)
    scheduler._gpu_block_pool = None
    assert scheduler._build_write_back_store_jobs() == {}

    scheduler._gpu_block_pool = pool
    scheduler.config = scheduler.config._replace(write_policy="write_through")
    assert scheduler._build_write_back_store_jobs() == {}
