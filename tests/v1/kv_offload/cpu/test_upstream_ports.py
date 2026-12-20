# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Tests for low-risk upstream vLLM ports (CP23 upstream delta)."""

import errno
import os
import tempfile
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
import torch

from vllm.distributed.kv_transfer.kv_connector.v1.simple_cpu_offload_connector import (
    SimpleCPUOffloadConnector,
)
from vllm.v1.kv_offload.base import OffloadingSpec
from vllm.v1.kv_offload.cpu.shared_offload_region import (
    _MADV_DONTDUMP,
    _MADV_DONTFORK,
    SharedOffloadRegion,
    _apply_mmap_advice,
    _fallback_populate_write,
    _get_populate_write_fn,
    _madvise_populate_write,
    _wait_for_file_size,
)
from vllm.v1.kv_offload.cpu.spec import CPUOffloadingSpec
from vllm.v1.kv_offload.tiering.spec import TieringOffloadingSpec
from vllm.v1.simple_kv_offload import worker as simple_worker

pytestmark = pytest.mark.skip_global_cleanup


def _make_spec(extra_config):
    config = SimpleNamespace(
        kv_transfer_config=SimpleNamespace(kv_connector_extra_config=extra_config),
        parallel_config=SimpleNamespace(
            decode_context_parallel_size=1,
            prefill_context_parallel_size=1,
        ),
        cache_config=SimpleNamespace(block_size=16),
    )
    spec = SimpleNamespace()
    OffloadingSpec.__init__(spec, config, SimpleNamespace(kv_cache_groups=[]))
    return spec


def test_unknown_extra_config_keys_are_rejected():
    with pytest.raises(ValueError, match="unexpected kv_connector_extra_config"):
        _make_spec({"write_policy": "write_back", "write_polcy": "typo"})


def test_extra_config_keys_cover_spec_options():
    assert "write_policy" in OffloadingSpec.extra_config_keys
    assert "hit_threshold" in OffloadingSpec.extra_config_keys
    assert "cpu_bytes_to_use" in CPUOffloadingSpec.extra_config_keys
    assert "eviction_policy" in CPUOffloadingSpec.extra_config_keys
    assert "secondary_tiers" in TieringOffloadingSpec.extra_config_keys
    assert "cpu_bytes_to_use" in TieringOffloadingSpec.extra_config_keys

    class CustomSpec(OffloadingSpec):
        extra_config_keys = OffloadingSpec.extra_config_keys | {"custom_key"}

    assert "custom_key" in CustomSpec.get_extra_config_keys({})
    assert "custom_key" not in OffloadingSpec.get_extra_config_keys({})


class _FakeMmap:
    def __init__(self, error=None):
        self.calls = []
        self.error = error

    def madvise(self, *args):
        self.calls.append(args)
        if self.error is not None:
            raise self.error


def test_get_populate_write_fn_falls_back_on_einval():
    fake = _FakeMmap(error=OSError(errno.EINVAL, "Invalid argument"))
    assert _get_populate_write_fn(fake) is _fallback_populate_write


def test_get_populate_write_fn_uses_madvise_when_supported():
    fake = _FakeMmap()
    assert _get_populate_write_fn(fake) is _madvise_populate_write


def test_madvise_populate_write_explains_efault():
    fake = _FakeMmap(error=OSError(errno.EFAULT, "Bad address"))
    with pytest.raises(OSError, match="Pre-faulting the mapping failed with EFAULT"):
        _madvise_populate_write(fake, 0, 4096)


def test_apply_mmap_advice_sets_dontdump_and_dontfork():
    fake = _FakeMmap()
    _apply_mmap_advice(fake, 4096)
    assert fake.calls == [
        (_MADV_DONTDUMP, 0, 4096),
        (_MADV_DONTFORK, 0, 4096),
    ]


def test_fallback_populate_write_preserves_existing_bytes():
    region_id = f"cp23-fallback-{os.getpid()}"
    region = SharedOffloadRegion(
        instance_id=region_id,
        total_size_bytes=4 * 4096,
        num_blocks=4,
        rank=0,
        num_workers=1,
        cpu_page_size=4096,
    )
    try:
        view = region.create_next_view(4096)
        view[:, :] = 7
        del view
        _fallback_populate_write(region.mmap_obj, 0, region.total_size_bytes)
        assert torch.all(region._base[: 4 * 4096] == 7)
    finally:
        region.cleanup()


def test_wait_for_file_size_detects_creator_failure():
    fd, path = tempfile.mkstemp()
    os.unlink(path)
    try:
        with pytest.raises(RuntimeError, match="creator failed"):
            _wait_for_file_size(fd, 4096, timeout=0.05)
    finally:
        os.close(fd)


class _FakeBackend:
    def __init__(self):
        self.shutdown_calls = 0

    def shutdown(self):
        self.shutdown_calls += 1


def _make_simple_worker(monkeypatch):
    unpinned = []
    monkeypatch.setattr(
        simple_worker, "unpin_tensor", lambda tensor: unpinned.append(tensor)
    )
    worker = object.__new__(simple_worker.SimpleCPUOffloadWorker)
    worker._backend = _FakeBackend()
    worker._load_events = []
    worker._store_events = []
    worker._load_hwm = -1
    worker._store_hwm = -1
    tensor = torch.zeros(4, dtype=torch.int8)
    worker._pinned_host_ranges = [tensor]
    worker.cpu_kv_caches = {"layer": tensor}
    return worker, unpinned, tensor


def test_simple_worker_shutdown_stops_backend_and_unpins(monkeypatch):
    worker, unpinned, tensor = _make_simple_worker(monkeypatch)
    worker.shutdown()
    assert worker._backend.shutdown_calls == 1
    assert unpinned == [tensor]
    assert worker._pinned_host_ranges == []
    assert worker.cpu_kv_caches is None


def test_simple_connector_shutdown_forwards_to_worker():
    connector = object.__new__(SimpleCPUOffloadConnector)
    connector.worker_handler = MagicMock()
    connector.shutdown()
    connector.worker_handler.shutdown.assert_called_once()
    connector.worker_handler = None
    connector.shutdown()  # must not raise when disabled
