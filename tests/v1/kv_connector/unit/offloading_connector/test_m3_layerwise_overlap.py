# SPDX-License-Identifier: Apache-2.0
"""CP23 milestone 3 scheduler/connector tests: layer-wise early admission."""

import pytest

from tests.v1.kv_connector.unit.offloading_connector.utils import (
    generate_store_output,
)
from tests.v1.kv_connector.unit.utils import EOS_TOKEN_ID
from vllm.distributed.kv_transfer.kv_connector.v1.offloading_connector import (
    OffloadingConnector,
)
from vllm.v1.request import RequestStatus


@pytest.mark.parametrize("async_scheduling", [True, False])
def test_layerwise_prefetch_early_admits_request(request_runner, async_scheduling):
    block_size = 4
    runner = request_runner(
        block_size=block_size,
        num_gpu_blocks=100,
        async_scheduling=async_scheduling,
        extra_config_overrides={"layerwise_prefetch": True},
    )
    assert runner.scheduler_connector.supports_layerwise_load_overlap() is True
    assert runner.scheduler_connector.prefer_cross_layer_blocks is False
    assert runner.worker_connector.prefer_cross_layer_blocks is False
    assert OffloadingConnector.requires_piecewise_for_cudagraph(
        {"layerwise_prefetch": True}
    )
    assert not OffloadingConnector.requires_piecewise_for_cudagraph({})

    # Store one prompt block in the host tier, then clear GPU prefix cache.
    runner.new_request(token_ids=[0] * block_size)
    runner.manager.prepare_store.side_effect = lambda keys, req_context: (
        generate_store_output(keys)
    )
    runner.run(
        decoded_tokens=[EOS_TOKEN_ID],
        expected_stored=(0,),
        expected_flushed=(0,) if not async_scheduling else (),
    )
    runner.scheduler.reset_prefix_cache()

    # Same prompt hits the host tier. Without completing the transfer, the
    # request must already be admitted and running (full prompt hit recomputes
    # the last token, so 1 token is scheduled).
    runner.new_request(token_ids=[0] * block_size)
    runner.connector_scheduler._maximal_prefix_lookup = lambda key, req_context: 1
    runner.manager.prepare_store.side_effect = lambda keys, req_context: (
        generate_store_output([])
    )
    runner.run(decoded_tokens=[], complete_transfers=False)
    assert len(runner.scheduler.running) == 1
    request = runner.scheduler.running[0]
    assert request.status == RequestStatus.RUNNING
    assert request.num_computed_tokens >= block_size - 1
    assert runner.offloading_spec.handler.waiting_jobs
    load_job_id = next(iter(runner.offloading_spec.handler.waiting_jobs))
    assert load_job_id in runner.connector_scheduler._jobs
    job_status = runner.connector_scheduler._jobs[load_job_id]
    assert job_status.load_early_admitted is True
    assert job_status.load_group_keys is not None
    # Prefix blocks must not be published while the load is in flight.
    manager0 = runner.scheduler.kv_cache_manager.coordinator.single_type_managers[0]
    assert manager0.num_cached_block.get(request.request_id, 0) == 0

    # Complete the load job and step once: prefix blocks are now published.
    runner.manager.lookup.return_value = True
    runner.run(decoded_tokens=[0], complete_transfers=True, expected_loaded=(0,))
    assert manager0.num_cached_block[request.request_id] == 1


@pytest.mark.parametrize("async_scheduling", [True, False])
def test_layerwise_prefetch_partial_hit_overlaps_prefill(
    request_runner, async_scheduling
):
    block_size = 4
    runner = request_runner(
        block_size=block_size,
        num_gpu_blocks=100,
        async_scheduling=async_scheduling,
        extra_config_overrides={"layerwise_prefetch": True},
    )
    # Store one block of a two-block prompt.
    runner.new_request(token_ids=[0] * block_size)
    runner.manager.prepare_store.side_effect = lambda keys, req_context: (
        generate_store_output(keys)
    )
    runner.run(
        decoded_tokens=[EOS_TOKEN_ID],
        expected_stored=(0,),
        expected_flushed=(0,) if not async_scheduling else (),
    )
    runner.scheduler.reset_prefix_cache()

    runner.new_request(token_ids=[0] * block_size + [1] * block_size)
    runner.connector_scheduler._maximal_prefix_lookup = lambda key, req_context: 1
    runner.manager.prepare_store.side_effect = lambda keys, req_context: (
        generate_store_output([])
    )
    runner.run(decoded_tokens=[], complete_transfers=False)
    assert len(runner.scheduler.running) == 1
    request = runner.scheduler.running[0]
    assert request.status == RequestStatus.RUNNING
    # The 4 uncached tokens were scheduled in the same step as the load.
    assert request.num_computed_tokens >= 2 * block_size - 1
    assert runner.offloading_spec.handler.waiting_jobs


@pytest.mark.parametrize("async_scheduling", [True, False])
def test_default_layerwise_prefetch_false_still_parks_async_load(
    request_runner, async_scheduling
):
    block_size = 4
    runner = request_runner(
        block_size=block_size,
        num_gpu_blocks=100,
        async_scheduling=async_scheduling,
    )
    assert runner.scheduler_connector.supports_layerwise_load_overlap() is False
    assert runner.scheduler_connector.prefer_cross_layer_blocks is True
    assert runner.worker_connector.prefer_cross_layer_blocks is True

    runner.new_request(token_ids=[0] * block_size)
    runner.manager.prepare_store.side_effect = lambda keys, req_context: (
        generate_store_output(keys)
    )
    runner.run(
        decoded_tokens=[EOS_TOKEN_ID],
        expected_stored=(0,),
        expected_flushed=(0,) if not async_scheduling else (),
    )
    runner.scheduler.reset_prefix_cache()

    runner.new_request(token_ids=[0] * block_size)
    runner.connector_scheduler._maximal_prefix_lookup = lambda key, req_context: 1
    runner.manager.prepare_store.side_effect = lambda keys, req_context: (
        generate_store_output([])
    )
    runner.run(decoded_tokens=[], complete_transfers=False)
    assert not runner.scheduler.running
    request = runner.scheduler.requests["1"]
    assert request.status == RequestStatus.WAITING_FOR_REMOTE_KVS
    assert runner.offloading_spec.handler.waiting_jobs
