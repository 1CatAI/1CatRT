# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
from collections import OrderedDict
from collections.abc import Callable, Collection, Iterable, Mapping
from dataclasses import dataclass
from typing import Literal

from vllm.v1.kv_offload.base import (
    DEFAULT_HIT_THRESHOLD,
    TIER_BIT_CPU,
    TIER_BIT_GPU,
    VALID_WRITE_POLICIES,
    WRITE_POLICY_WRITE_BACK,
    WRITE_POLICY_WRITE_THROUGH_SELECTIVE,
    LoadStoreSpec,
    OffloadingEvent,
    OffloadingManager,
    OffloadKey,
    OffloadPolicy,
    PrepareStoreOutput,
    ReqContext,
    RequestOffloadingContext,
    get_offload_group_idx,
)
from vllm.v1.kv_offload.cpu.common import CPULoadStoreSpec
from vllm.v1.kv_offload.cpu.policies.arc import ARCCachePolicy
from vllm.v1.kv_offload.cpu.policies.base import BlockStatus, CachePolicy
from vllm.v1.kv_offload.cpu.policies.lru import LRUCachePolicy

_CACHE_POLICIES: dict[str, type[CachePolicy]] = {
    "lru": LRUCachePolicy,
    "arc": ARCCachePolicy,
}


@dataclass
class TierPresenceEntry:
    """Per-key tier presence bitmap and per-tier hit counters."""

    tiers: int = 0
    gpu_hits: int = 0
    cpu_hits: int = 0


class TierPresenceIndex:
    """Minimal HiRadixTree-style per-key tier presence index.

    Tracks a per-key tier bitmask (``TIER_BIT_GPU`` / ``TIER_BIT_CPU``) and
    per-tier hit counts in an LRU-bounded ``OrderedDict``. The manager keeps
    CPU presence authoritative from the cache policy and may override GPU
    presence with a live GPU block-pool lookup.
    """

    def __init__(self, max_entries: int = 64_000):
        self.max_entries: int = max(1, int(max_entries))
        self._entries: OrderedDict[OffloadKey, TierPresenceEntry] = OrderedDict()

    def _get_or_create(self, key: OffloadKey) -> TierPresenceEntry:
        entry = self._entries.get(key)
        if entry is None:
            if len(self._entries) >= self.max_entries:
                self._entries.popitem(last=False)
            entry = TierPresenceEntry()
            self._entries[key] = entry
        else:
            self._entries.move_to_end(key)
        return entry

    def peek(self, key: OffloadKey) -> TierPresenceEntry | None:
        return self._entries.get(key)

    def set_tier(self, key: OffloadKey, bit: int, present: bool = True) -> None:
        entry = self._get_or_create(key)
        if present:
            entry.tiers |= bit
        else:
            entry.tiers &= ~bit

    def record_hit(self, key: OffloadKey, bit: int, hits: int = 1) -> None:
        entry = self._get_or_create(key)
        entry.tiers |= bit
        if bit == TIER_BIT_GPU:
            entry.gpu_hits += hits
        elif bit == TIER_BIT_CPU:
            entry.cpu_hits += hits

    def keys(self):
        return self._entries.keys()

    def __iter__(self):
        return iter(self._entries)

    def clear(self) -> None:
        self._entries.clear()

    def __len__(self) -> int:
        return len(self._entries)


class CPUOffloadingManager(OffloadingManager):
    """
    An OffloadingManager with a pluggable CachePolicy (LRU or ARC).

    The manager owns all shared logic: ref-counting, event emission,
    block pool management, and the prepare_store/complete_store skeletons.
    Policy-specific block organization and eviction decisions are delegated
    to the CachePolicy implementation.
    """

    def __init__(
        self,
        num_blocks: int,
        cache_policy: Literal["lru", "arc"] = "lru",
        enable_events: bool = False,
        store_threshold: int = 1,
        max_tracker_size: int = 64_000,
        write_policy: str = "write_through",
        hit_threshold: int = DEFAULT_HIT_THRESHOLD,
    ):
        self.medium: str = CPULoadStoreSpec.medium()
        self._num_blocks: int = num_blocks
        self._num_allocated_blocks: int = 0
        self._free_list: list[int] = []
        self.events: list[OffloadingEvent] | None = [] if enable_events else None
        policy_cls = _CACHE_POLICIES.get(cache_policy)
        if policy_cls is None:
            raise ValueError(
                f"Unknown cache policy: {cache_policy!r}. "
                f"Supported: {list(_CACHE_POLICIES)}"
            )
        if write_policy not in VALID_WRITE_POLICIES:
            raise ValueError(
                f"Unknown write policy: {write_policy!r}. "
                f"Supported: {list(VALID_WRITE_POLICIES)}"
            )
        if hit_threshold < 1:
            raise ValueError(f"hit_threshold must be >= 1, got {hit_threshold}")
        self._policy: CachePolicy = policy_cls(cache_capacity=num_blocks)
        self.store_threshold: int = store_threshold
        self.max_tracker_size: int = max_tracker_size
        self.write_policy: str = write_policy
        self.hit_threshold: int = hit_threshold

        # Per-key lookup hit counters, bounded to max_tracker_size entries in
        # LRU order. Tracked for every write policy so counters are observable
        # and usable by write_through_selective.
        self.counts: OrderedDict[OffloadKey, int] = OrderedDict()

        # Minimal per-tier presence index (CP23 milestone 2): per-key
        # GPU/CPU bitmask + per-tier hit counters. CPU presence is derived
        # live from the policy; GPU presence can be overridden by a bound
        # lookup (scheduler binds the GPU block pool).
        self._presence = TierPresenceIndex(max_tracker_size)
        self._gpu_presence_lookup: Callable[[OffloadKey], bool] | None = None
        self.cpu_lookup_hits: int = 0
        self.cpu_lookup_misses: int = 0
        self.gpu_hits: int = 0

        # write_back: keys that were computed on GPU (observed by
        # prepare_store) but are not yet stored in the host tier.
        self._pending_write_back: OrderedDict[OffloadKey, None] = OrderedDict()
        # write_back: pending keys explicitly demoted / evicted from GPU.
        self._write_back_ready: OrderedDict[OffloadKey, None] = OrderedDict()

        # Effective selective-store threshold. ``store_threshold >= 2`` keeps
        # the historical opt-in filter when write_policy is write_through.
        if write_policy == WRITE_POLICY_WRITE_BACK:
            self._effective_threshold: int | None = None
        elif write_policy == WRITE_POLICY_WRITE_THROUGH_SELECTIVE:
            self._effective_threshold = hit_threshold
        elif store_threshold >= 2:
            self._effective_threshold = store_threshold
        else:
            self._effective_threshold = None

    # --- block pool ---

    def _get_num_free_blocks(self) -> int:
        return len(self._free_list) + self._num_blocks - self._num_allocated_blocks

    def _allocate_blocks(self, keys: list[OffloadKey]) -> list[BlockStatus]:
        num_fresh = min(len(keys), self._num_blocks - self._num_allocated_blocks)
        num_reused = len(keys) - num_fresh
        assert len(self._free_list) >= num_reused

        # allocate fresh blocks
        blocks: list[BlockStatus] = []
        for _ in range(num_fresh):
            blocks.append(BlockStatus(self._num_allocated_blocks))
            self._num_allocated_blocks += 1

        # allocate reused blocks
        for _ in range(num_reused):
            blocks.append(BlockStatus(self._free_list.pop()))
        return blocks

    def _free_block(self, block: BlockStatus) -> None:
        self._free_list.append(block.block_id)

    def _get_load_store_spec(
        self,
        keys: Iterable[OffloadKey],
        blocks: Iterable[BlockStatus],
    ) -> CPULoadStoreSpec:
        return CPULoadStoreSpec([block.block_id for block in blocks])

    # --- hit counters ---

    def _record_hit(self, key: OffloadKey) -> None:
        counts = self.counts
        if key in counts:
            counts.move_to_end(key)
            counts[key] += 1
        else:
            if len(counts) >= self.max_tracker_size:
                counts.popitem(last=False)
            counts[key] = 1

    def get_hit_count(self, key: OffloadKey) -> int:
        """Return the number of lookup() calls recorded for ``key``."""
        return self.counts.get(key, 0)

    @property
    def hit_counts(self) -> Mapping[OffloadKey, int]:
        """Read-only view of per-key lookup hit counters."""
        return self.counts

    # --- per-tier presence ---

    def tier_presence(self, key: OffloadKey) -> int:
        """Return the tier bitmask (GPU/CPU) currently holding ``key``."""
        entry = self._presence.peek(key)
        tiers = entry.tiers if entry is not None else 0
        block = self._policy.get(key)
        if block is not None and block.is_ready:
            tiers |= TIER_BIT_CPU
        else:
            tiers &= ~TIER_BIT_CPU
        if self._gpu_presence_lookup is not None:
            if self._gpu_presence_lookup(key):
                tiers |= TIER_BIT_GPU
            else:
                tiers &= ~TIER_BIT_GPU
        return tiers

    def get_tier_hits(self, key: OffloadKey) -> tuple[int, int]:
        """Return per-tier hit counts ``(gpu_hits, cpu_hits)`` for ``key``."""
        entry = self._presence.peek(key)
        if entry is None:
            return (0, 0)
        return (entry.gpu_hits, entry.cpu_hits)

    def record_gpu_hits(self, keys: Collection[OffloadKey], hits: int = 1) -> None:
        """Record GPU-tier hits for keys served by the GPU prefix cache."""
        if hits <= 0:
            return
        keys = list(keys)
        for key in keys:
            self._presence.record_hit(key, TIER_BIT_GPU, hits)
        self.gpu_hits += hits * len(keys)

    def mark_gpu_present(self, keys: Collection[OffloadKey]) -> None:
        for key in keys:
            self._presence.set_tier(key, TIER_BIT_GPU, True)

    def mark_gpu_absent(self, keys: Collection[OffloadKey]) -> None:
        for key in keys:
            self._presence.set_tier(key, TIER_BIT_GPU, False)

    def set_gpu_presence_lookup(
        self, lookup: Callable[[OffloadKey], bool] | None
    ) -> None:
        self._gpu_presence_lookup = lookup

    def presence_stats(self) -> dict[str, int]:
        cpu_present = 0
        gpu_present = 0
        both = 0
        for key in self._presence:
            bits = self.tier_presence(key)
            if bits & TIER_BIT_CPU:
                cpu_present += 1
            if bits & TIER_BIT_GPU:
                gpu_present += 1
            if bits == (TIER_BIT_CPU | TIER_BIT_GPU):
                both += 1
        return {
            "tracked_keys": len(self._presence),
            "cpu_present": cpu_present,
            "gpu_present": gpu_present,
            "both_tiers": both,
            "cpu_only": cpu_present - both,
            "gpu_only": gpu_present - both,
            "cpu_lookup_hits": self.cpu_lookup_hits,
            "cpu_lookup_misses": self.cpu_lookup_misses,
            "gpu_hits": self.gpu_hits,
        }

    # --- OffloadingManager interface ---

    def on_new_request(self, req_context: ReqContext) -> RequestOffloadingContext:
        return RequestOffloadingContext()

    def lookup(self, key: OffloadKey, req_context: ReqContext) -> bool | None:
        self._record_hit(key)
        block = self._policy.get(key)
        if block is None:
            self.cpu_lookup_misses += 1
            return False
        if not block.is_ready:
            self.cpu_lookup_misses += 1
            return None  # write in-flight; caller should retry
        self.cpu_lookup_hits += 1
        self._presence.record_hit(key, TIER_BIT_CPU)
        return True

    def prepare_load(
        self,
        keys: Collection[OffloadKey],
        req_context: ReqContext,
    ) -> LoadStoreSpec:
        blocks = []
        for key in keys:
            block = self._policy.get(key)
            assert block is not None, f"Block {key!r} not found in cache"
            assert block.is_ready, f"Block {key!r} is not ready for reading"
            block.ref_cnt += 1
            blocks.append(block)
            self._presence.set_tier(key, TIER_BIT_CPU, True)
        return self._get_load_store_spec(keys, blocks)

    def touch(self, keys: Collection[OffloadKey], req_context: ReqContext) -> None:
        self._policy.touch(keys)

    def demote(self, keys: Collection[OffloadKey], req_context: ReqContext) -> None:
        self._policy.demote(keys)
        if self.write_policy == WRITE_POLICY_WRITE_BACK:
            for key in keys:
                if key in self._pending_write_back:
                    self._write_back_ready[key] = None

    def complete_load(
        self, keys: Collection[OffloadKey], req_context: ReqContext
    ) -> None:
        for key in keys:
            block = self._policy.get(key)
            assert block is not None, f"Block {key!r} not found"
            assert block.ref_cnt > 0, f"Block {key!r} ref_cnt is already 0"
            block.ref_cnt -= 1
            # Loaded blocks now live in the GPU tier.
            self._presence.set_tier(key, TIER_BIT_GPU, True)

    def _allocate_store(
        self,
        keys_to_store: list[OffloadKey],
        protected: set[OffloadKey],
    ) -> PrepareStoreOutput | None:
        if not keys_to_store:
            return PrepareStoreOutput(
                keys_to_store=[],
                store_spec=self._get_load_store_spec([], []),
                evicted_keys=[],
            )

        num_blocks_to_evict = len(keys_to_store) - self._get_num_free_blocks()

        to_evict: list[OffloadKey] = []
        if num_blocks_to_evict > 0:
            # Blocks from the original input are excluded from eviction candidates:
            # a block that was already stored must remain in the cache after this call.
            evicted = self._policy.evict(num_blocks_to_evict, protected)
            if evicted is None:
                return None
            for key, block in evicted:
                self._free_block(block)
                self._presence.set_tier(key, TIER_BIT_CPU, False)
                to_evict.append(key)

        if to_evict and self.events is not None:
            self.events.append(
                OffloadingEvent(
                    keys=to_evict,
                    medium=self.medium,
                    removed=True,
                )
            )

        blocks = self._allocate_blocks(keys_to_store)
        assert len(blocks) == len(keys_to_store), (
            "Block pool did not allocate the expected number of blocks"
        )

        for key, block in zip(keys_to_store, blocks):
            self._policy.insert(key, block)

        # build store specs for allocated blocks
        store_spec = self._get_load_store_spec(keys_to_store, blocks)

        return PrepareStoreOutput(
            keys_to_store=keys_to_store,
            store_spec=store_spec,
            evicted_keys=to_evict,
        )

    def _record_write_back_pending(self, keys: Collection[OffloadKey]) -> None:
        for key in keys:
            if self._policy.get(key) is not None:
                continue
            if key in self._pending_write_back:
                self._pending_write_back.move_to_end(key)
                continue
            if len(self._pending_write_back) >= self.max_tracker_size:
                oldest, _ = self._pending_write_back.popitem(last=False)
                self._write_back_ready.pop(oldest, None)
            self._pending_write_back[key] = None

    def prepare_store(
        self,
        keys: Collection[OffloadKey],
        req_context: ReqContext,
    ) -> PrepareStoreOutput | None:
        keys = list(keys)
        # Keys passed to prepare_store are computed blocks currently on GPU.
        for key in keys:
            self._presence.set_tier(key, TIER_BIT_GPU, True)
        if self.write_policy == WRITE_POLICY_WRITE_BACK:
            # write_back defers storage until GPU eviction/demotion; remember
            # which newly computed keys exist so eviction can store them.
            self._record_write_back_pending(keys)
            return PrepareStoreOutput(
                keys_to_store=[],
                store_spec=self._get_load_store_spec([], []),
                evicted_keys=[],
            )

        candidate_keys = list(keys)
        if self._effective_threshold is not None:
            candidate_keys = [
                k
                for k in candidate_keys
                if self.counts.get(k, 0) >= self._effective_threshold
            ]
        # filter out blocks that are already stored
        keys_to_store = [k for k in candidate_keys if self._policy.get(k) is None]
        return self._allocate_store(keys_to_store, protected=set(candidate_keys))

    def prepare_write_back(
        self,
        keys: Collection[OffloadKey] | None,
        req_context: ReqContext,
    ) -> PrepareStoreOutput | None:
        if self.write_policy != WRITE_POLICY_WRITE_BACK:
            return self.prepare_store(keys, req_context) if keys is not None else None

        if keys is None:
            # Store every pending key that was explicitly demoted.
            candidate_keys = list(self._write_back_ready)
        else:
            # Eviction scan path: only keys previously observed as newly
            # computed (pending) or marked ready by demote() are eligible.
            candidate_keys = [
                k
                for k in keys
                if k in self._pending_write_back or k in self._write_back_ready
            ]
        keys_to_store = [k for k in candidate_keys if self._policy.get(k) is None]
        output = self._allocate_store(keys_to_store, protected=set(candidate_keys))
        if output is not None:
            for key in output.keys_to_store:
                self._pending_write_back.pop(key, None)
                self._write_back_ready.pop(key, None)
        return output

    def complete_store(
        self,
        keys: Collection[OffloadKey],
        req_context: ReqContext,
        success: bool = True,
    ) -> None:
        stored_keys: list[OffloadKey] = []

        if success:
            for key in keys:
                block = self._policy.get(key)
                if block is not None and not block.is_ready:
                    block.ref_cnt = 0
                    stored_keys.append(key)
                    self._presence.set_tier(key, TIER_BIT_CPU, True)
        else:
            for key in keys:
                block = self._policy.get(key)
                if block is not None and not block.is_ready:
                    self._policy.remove(key)
                    self._free_block(block)
                    self._presence.set_tier(key, TIER_BIT_CPU, False)

        if stored_keys and self.events is not None:
            self.events.append(
                OffloadingEvent(
                    keys=stored_keys,
                    medium=self.medium,
                    removed=False,
                )
            )

    def reset_cache(self) -> None:
        # Clear ALL blocks unconditionally. The scheduler's _stale_job_threshold
        # guarantees that complete_load / complete_store are never called for
        # pre-reset jobs, so no lazy cleanup is needed. The scheduler also
        # flushes in-flight load job IDs to the workers before any new stores
        # can begin, preventing a cross-direction data race on reused offload block IDs.
        self._policy.clear()

        self._free_list.clear()
        self._num_allocated_blocks = 0
        self.counts.clear()
        self._pending_write_back.clear()
        self._write_back_ready.clear()
        self._presence.clear()
        self.cpu_lookup_hits = 0
        self.cpu_lookup_misses = 0
        self.gpu_hits = 0

    def take_events(self) -> Iterable[OffloadingEvent]:
        if self.events is not None:
            yield from self.events
            self.events.clear()


class GroupedCPUOffloadingManager(OffloadingManager):
    """Independent group pools whose block IDs address disjoint CPU tensors.

    A key only stores one KV group. Giving each group its own pool avoids
    charging small groups for the largest shared GPU tensor layout. IDs may
    repeat across groups; the GPU transfer spec carries the original group ID.
    """

    def __init__(self, managers: Mapping[int, OffloadingManager]):
        self.managers = managers

    def on_new_request(self, req_context: ReqContext) -> RequestOffloadingContext:
        contexts = [m.on_new_request(req_context) for m in self.managers.values()]
        return RequestOffloadingContext(
            policy=(
                OffloadPolicy.REQUEST_LEVEL
                if any(c.policy == OffloadPolicy.REQUEST_LEVEL for c in contexts)
                else OffloadPolicy.BLOCK_LEVEL
            )
        )

    def on_request_finished(self, req_context: ReqContext) -> None:
        for manager in self.managers.values():
            manager.on_request_finished(req_context)

    def shutdown(self) -> None:
        for manager in self.managers.values():
            manager.shutdown()

    def _partition(self, keys: Collection[OffloadKey]) -> dict[int, list[OffloadKey]]:
        groups: dict[int, list[OffloadKey]] = {}
        for key in keys:
            group_idx = get_offload_group_idx(key)
            assert group_idx in self.managers
            groups.setdefault(group_idx, []).append(key)
        return groups

    def lookup(self, key: OffloadKey, req_context: ReqContext) -> bool | None:
        return self.managers[get_offload_group_idx(key)].lookup(key, req_context)

    def get_hit_count(self, key: OffloadKey) -> int:
        manager = self.managers[get_offload_group_idx(key)]
        get_hit_count = getattr(manager, "get_hit_count", None)
        return int(get_hit_count(key)) if get_hit_count is not None else 0

    # --- per-tier presence ---

    def tier_presence(self, key: OffloadKey) -> int:
        manager = self.managers[get_offload_group_idx(key)]
        getter = getattr(manager, "tier_presence", None)
        return int(getter(key)) if getter is not None else 0

    def get_tier_hits(self, key: OffloadKey) -> tuple[int, int]:
        manager = self.managers[get_offload_group_idx(key)]
        getter = getattr(manager, "get_tier_hits", None)
        return getter(key) if getter is not None else (0, 0)

    def record_gpu_hits(self, keys: Collection[OffloadKey], hits: int = 1) -> None:
        for group_idx, group_keys in self._partition(keys).items():
            self.managers[group_idx].record_gpu_hits(group_keys, hits)

    def mark_gpu_present(self, keys: Collection[OffloadKey]) -> None:
        for group_idx, group_keys in self._partition(keys).items():
            self.managers[group_idx].mark_gpu_present(group_keys)

    def mark_gpu_absent(self, keys: Collection[OffloadKey]) -> None:
        for group_idx, group_keys in self._partition(keys).items():
            self.managers[group_idx].mark_gpu_absent(group_keys)

    def set_gpu_presence_lookup(
        self, lookup: Callable[[OffloadKey], bool] | None
    ) -> None:
        for manager in self.managers.values():
            manager.set_gpu_presence_lookup(lookup)

    def presence_stats(self) -> dict[str, int]:
        totals: dict[str, int] = {}
        for manager in self.managers.values():
            for name, value in manager.presence_stats().items():
                totals[name] = totals.get(name, 0) + int(value)
        return totals

    def touch(self, keys: Collection[OffloadKey], req_context: ReqContext) -> None:
        for group_idx, group_keys in self._partition(keys).items():
            self.managers[group_idx].touch(group_keys, req_context)

    def demote(self, keys: Collection[OffloadKey], req_context: ReqContext) -> None:
        for group_idx, group_keys in self._partition(keys).items():
            self.managers[group_idx].demote(group_keys, req_context)

    def prepare_load(
        self, keys: Collection[OffloadKey], req_context: ReqContext
    ) -> CPULoadStoreSpec:
        block_ids: dict[OffloadKey, int] = {}
        for group_idx, group_keys in self._partition(keys).items():
            spec = self.managers[group_idx].prepare_load(group_keys, req_context)
            assert isinstance(spec, CPULoadStoreSpec)
            block_ids.update(zip(group_keys, map(int, spec.block_ids)))
        return CPULoadStoreSpec([block_ids[key] for key in keys])

    def complete_load(self, keys: Collection[OffloadKey], req_context: ReqContext):
        for group_idx, group_keys in self._partition(keys).items():
            self.managers[group_idx].complete_load(group_keys, req_context)

    def prepare_store(
        self, keys: Collection[OffloadKey], req_context: ReqContext
    ) -> PrepareStoreOutput | None:
        block_ids: dict[OffloadKey, int] = {}
        evicted_keys: list[OffloadKey] = []
        for group_idx, group_keys in self._partition(keys).items():
            output = self.managers[group_idx].prepare_store(group_keys, req_context)
            if output is None:
                # The scheduler advances every group's store cursor on success.
                # Release only this call's new reservations so all groups retry.
                # Already performed evictions are not undone; pre-existing
                # in-flight stores must not be cancelled.
                self.complete_store(list(block_ids), req_context, success=False)
                return None
            assert isinstance(output.store_spec, CPULoadStoreSpec)
            block_ids.update(
                zip(output.keys_to_store, map(int, output.store_spec.block_ids))
            )
            evicted_keys.extend(output.evicted_keys)
        stored = [key for key in keys if key in block_ids]
        return PrepareStoreOutput(
            keys_to_store=stored,
            store_spec=CPULoadStoreSpec([block_ids[key] for key in stored]),
            evicted_keys=evicted_keys,
        )

    def prepare_write_back(
        self,
        keys: Collection[OffloadKey] | None,
        req_context: ReqContext,
    ) -> PrepareStoreOutput | None:
        block_ids: dict[OffloadKey, int] = {}
        evicted_keys: list[OffloadKey] = []
        if keys is None:
            partitions: list[tuple[int, Collection[OffloadKey] | None]] = [
                (group_idx, None) for group_idx in self.managers
            ]
        else:
            partitions = list(self._partition(keys).items())
        for group_idx, group_keys in partitions:
            output = self.managers[group_idx].prepare_write_back(
                group_keys, req_context
            )
            if output is None:
                self.complete_store(list(block_ids), req_context, success=False)
                return None
            assert isinstance(output.store_spec, CPULoadStoreSpec)
            block_ids.update(
                zip(output.keys_to_store, map(int, output.store_spec.block_ids))
            )
            evicted_keys.extend(output.evicted_keys)
        if keys is None:
            stored = list(block_ids)
        else:
            stored = [key for key in keys if key in block_ids]
        return PrepareStoreOutput(
            keys_to_store=stored,
            store_spec=CPULoadStoreSpec([block_ids[key] for key in stored]),
            evicted_keys=evicted_keys,
        )

    def complete_store(
        self,
        keys: Collection[OffloadKey],
        req_context: ReqContext,
        success: bool = True,
    ) -> None:
        for group_idx, group_keys in self._partition(keys).items():
            self.managers[group_idx].complete_store(group_keys, req_context, success)

    def take_events(self) -> Iterable[OffloadingEvent]:
        for manager in self.managers.values():
            yield from manager.take_events()

    def reset_cache(self) -> None:
        for manager in self.managers.values():
            manager.reset_cache()
