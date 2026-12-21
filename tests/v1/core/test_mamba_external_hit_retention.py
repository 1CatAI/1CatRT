# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""A prefix restored from an external tier must stay reusable on the GPU.

With EAGLE/MTP, a GPU prefix hit on an align-mode Mamba group stops one page
before the last matched page (MambaManager.find_longest_cache_hit), and sparse
retention keeps the state there (the replay boundary). A request whose prefix
comes from the external tier receives the Mamba state at its load boundary.
These tests drive KVCacheManager the way the scheduler does for an async
external load and check what a sibling request (same document, different
question) then finds on the GPU.
"""

import pytest
import torch

from vllm import SamplingParams
from vllm.utils.hashing import sha256
from vllm.v1.core.kv_cache_manager import KVCacheManager
from vllm.v1.core.kv_cache_utils import get_request_block_hasher, init_none_hash
from vllm.v1.kv_cache_interface import (
    FullAttentionSpec,
    KVCacheConfig,
    KVCacheGroupSpec,
    MambaSpec,
)
from vllm.v1.request import Request

pytestmark = [pytest.mark.cpu_test, pytest.mark.skip_global_cleanup]

BLOCK = 32
HASH_BLOCK = 8


def _cache_manager(
    eagle: bool, num_blocks: int = 1000, num_speculative_blocks: int = 0
) -> KVCacheManager:
    full = FullAttentionSpec(
        block_size=BLOCK, num_kv_heads=1, head_size=1, dtype=torch.float16
    )
    mamba = MambaSpec(
        block_size=BLOCK,
        shapes=((1,),),
        dtypes=(torch.float16,),
        mamba_cache_mode="align",
        num_speculative_blocks=num_speculative_blocks,
    )
    config = KVCacheConfig(
        num_blocks,
        [],
        [KVCacheGroupSpec(["full"], full), KVCacheGroupSpec(["mamba"], mamba)],
    )
    return KVCacheManager(
        config, 100000, HASH_BLOCK, use_eagle=eagle, prefix_cache_retention_interval=0
    )


# Once: every call draws a new random root hash.
init_none_hash(sha256)


def _request(name: str, token_ids: list[int]) -> Request:
    params = SamplingParams(max_tokens=16)
    req = Request(
        request_id=name,
        prompt_token_ids=token_ids,
        sampling_params=params,
        pooling_params=None,
        block_hasher=get_request_block_hasher(HASH_BLOCK, sha256),
    )
    return req


def _run_prefill(cm: KVCacheManager, req: Request, external: int) -> int:
    """Schedule `req` like Scheduler.schedule: local hit, then an async external
    load of `external` tokens (cached when the load finishes), then the rest in
    BLOCK-aligned chunks. Returns the local (GPU) hit length."""
    cm.new_step_starts()
    blocks, local = cm.get_computed_blocks(req)
    if external:
        assert external > local
        ext = external - local
        assert cm.allocate_slots(
            req,
            0,
            num_new_computed_tokens=local,
            new_computed_blocks=blocks,
            num_external_computed_tokens=ext,
            delay_cache_blocks=True,
        )
        req.num_computed_tokens = local + ext
        # Scheduler._update_waiting_for_remote_kv after the load completes.
        cm.new_step_starts()
        cm.cache_blocks(req, req.num_computed_tokens)
    else:
        assert local == 0
        req.num_computed_tokens = 0
    while req.num_computed_tokens < req.num_tokens:
        start = req.num_computed_tokens
        end = min((start // BLOCK + 1) * BLOCK, req.num_tokens)
        cm.new_step_starts()
        assert cm.allocate_slots(req, end - start)
        req.num_computed_tokens = end
    cm.free(req)
    return local


# A 325-token document followed by two different questions: the requests share
# 10 full blocks (320 tokens); the last full block of each prompt is block 10.
DOC = list(range(1000, 1325))
Q1 = DOC + [7001, 7002, 7003]
Q2 = DOC + [8001, 8002]


@pytest.mark.parametrize("eagle", [False, True])
def test_sibling_hits_gpu_after_computed_prefix(eagle):
    """Reference: the first request computes the document itself."""
    cm = _cache_manager(eagle)
    assert _run_prefill(cm, _request("a", Q1), external=0) == 0
    _, hit = cm.get_computed_blocks(_request("b", Q2))
    assert hit == (288 if eagle else 320)


@pytest.mark.parametrize("eagle", [False, True])
def test_restored_state_on_replay_boundary_serves_siblings(eagle):
    """The first request restores the prefix up to the page the GPU retains
    for it (where the offloading connector ends the external hit): 288 with
    EAGLE/MTP, 320 without. A sibling then hits on the GPU as if the first
    request had computed the document itself."""
    cm = _cache_manager(eagle)
    external = 288 if eagle else 320
    assert _run_prefill(cm, _request("a", Q1), external=external) == 0
    _, hit = cm.get_computed_blocks(_request("b", Q2))
    assert hit == (288 if eagle else 320)


def test_restored_state_on_last_page_is_not_reusable_with_eagle():
    """With EAGLE/MTP, a state restored on the last matched page (320) is not
    a GPU hit for a sibling: the GPU search stops one page earlier and nothing
    is retained there. The sibling misses entirely and would reload the whole
    prefix from the external tier. This is why the connector ends EAGLE
    external hits one page early."""
    cm = _cache_manager(eagle=True)
    assert _run_prefill(cm, _request("a", Q1), external=320) == 0
    _, hit = cm.get_computed_blocks(_request("b", Q2))
    assert hit == 0


def _allocated_blocks_per_group(cm: KVCacheManager, request_id: str) -> dict[int, int]:
    return {
        m.kv_cache_group_id: sum(
            1 for b in m.req_to_blocks.get(request_id, []) if not b.is_null
        )
        for m in cm.coordinator.single_type_managers
    }


@pytest.mark.parametrize("spec", [0, 2])
def test_align_mamba_external_hit_demand_matches_allocation(spec):
    """An early-admitted external hit allocates a real Mamba state block for
    the external boundary in allocate_new_computed_blocks plus the
    running-state (and speculative) blocks in allocate_new_blocks. The
    admission demand must count both or allocate_slots over-commits the pool."""
    cm = _cache_manager(eagle=False, num_blocks=64, num_speculative_blocks=spec)
    # 65 tokens = 3 blocks of 32; the first 32 come from the external tier.
    req = _request("a", list(range(1000, 1065)))
    cm.new_step_starts()
    blocks, local = cm.get_computed_blocks(req)
    assert local == 0
    demand, demand_by_group = cm.coordinator.get_group_blocks_to_allocate(
        request_id=req.request_id,
        num_tokens=65,
        new_computed_blocks=blocks.blocks,
        num_encoder_tokens=0,
        total_computed_tokens=32,
        num_tokens_main_model=65,
    )
    assert (
        cm.allocate_slots(
            req,
            33,
            new_computed_blocks=blocks,
            num_external_computed_tokens=32,
            delay_cache_blocks=True,
        )
        is not None
    )
    allocated = _allocated_blocks_per_group(cm, req.request_id)
    assert demand_by_group == allocated
    assert demand == sum(allocated.values())


def test_align_mamba_full_external_hit_early_admit_demand_matches_allocation():
    """A fully matched prompt is early-admitted with the last token recomputed
    (num_external = prompt - 1). The external block covers the final required
    block, so the demand must not add a second running-state block."""
    cm = _cache_manager(eagle=False, num_blocks=64)
    req = _request("a", list(range(1000, 1065)))
    cm.new_step_starts()
    blocks, local = cm.get_computed_blocks(req)
    assert local == 0
    demand, demand_by_group = cm.coordinator.get_group_blocks_to_allocate(
        request_id=req.request_id,
        num_tokens=65,
        new_computed_blocks=blocks.blocks,
        num_encoder_tokens=0,
        total_computed_tokens=64,
        num_tokens_main_model=65,
    )
    assert (
        cm.allocate_slots(
            req,
            1,
            new_computed_blocks=blocks,
            num_external_computed_tokens=64,
            delay_cache_blocks=True,
        )
        is not None
    )
    allocated = _allocated_blocks_per_group(cm, req.request_id)
    assert demand_by_group == allocated
    assert demand == sum(allocated.values())


def test_early_admitted_external_hit_returns_none_instead_of_overcommitting():
    """With just enough free blocks for the under-estimated demand, allocation
    raised `ValueError: Cannot get 1 free blocks from the pool` and killed the
    EngineCore (CP23 M4 e2e, 24-block pool). The scheduler must get None and
    keep the request waiting instead."""
    cm = _cache_manager(eagle=False, num_blocks=5)  # block 0 is null -> 4 free
    req = _request("a", list(range(1000, 1065)))
    cm.new_step_starts()
    blocks, local = cm.get_computed_blocks(req)
    assert local == 0
    assert cm.block_pool.get_num_free_blocks() == 4
    assert (
        cm.allocate_slots(
            req,
            33,
            new_computed_blocks=blocks,
            num_external_computed_tokens=32,
            delay_cache_blocks=True,
        )
        is None
    )
    assert cm.block_pool.get_num_free_blocks() == 4
    assert not any(
        m.req_to_blocks.get(req.request_id) for m in cm.coordinator.single_type_managers
    )
