# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""
Core abstractions for KV cache offloading in vLLM v1.
"""

from abc import ABC, abstractmethod
from collections.abc import Callable, Collection, Iterable, Iterator, Sequence
from dataclasses import dataclass
from enum import Enum
from typing import TYPE_CHECKING, Any, ClassVar, NewType

import numpy as np
import torch

from vllm.logger import init_logger
from vllm.v1.core.kv_cache_utils import resolve_kv_cache_block_sizes

if TYPE_CHECKING:
    from vllm.config import VllmConfig
    from vllm.v1.kv_cache_interface import KVCacheConfig
    from vllm.v1.kv_offload.worker.worker import OffloadingHandler

# `OffloadKey` identifies an offloaded block. It combines a block hash with
# its KV cache group index, encoded as raw bytes to avoid tuple GC overhead.
# Use the helper functions below to construct / decompose keys.
OffloadKey = NewType("OffloadKey", bytes)

logger = init_logger(__name__)

# Host-cache write policies, inspired by SGLang HiCache.
# - write_through: store newly computed blocks as soon as they are prepared
#   (the historical 1Cat/vLLM behaviour).
# - write_through_selective: store a block only after its lookup hit counter
#   reaches ``hit_threshold``.
# - write_back: defer eager stores and write blocks only when they are
#   evicted from GPU memory (or explicitly demoted).
WRITE_POLICY_WRITE_THROUGH = "write_through"
WRITE_POLICY_WRITE_THROUGH_SELECTIVE = "write_through_selective"
WRITE_POLICY_WRITE_BACK = "write_back"
VALID_WRITE_POLICIES = (
    WRITE_POLICY_WRITE_THROUGH,
    WRITE_POLICY_WRITE_THROUGH_SELECTIVE,
    WRITE_POLICY_WRITE_BACK,
)
DEFAULT_HIT_THRESHOLD = 2

# Per-tier KV presence bits used by the HiRadixTree-style per-key tier
# bitmap (`OffloadingManager.tier_presence` / `prefix_presence`).
TIER_BIT_GPU = 1
TIER_BIT_CPU = 2


def _parse_config_bool(value: Any, key: str) -> bool:
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        lowered = value.strip().lower()
        if lowered in ("1", "true", "yes", "on"):
            return True
        if lowered in ("0", "false", "no", "off"):
            return False
    if isinstance(value, int) and value in (0, 1):
        return bool(value)
    raise ValueError(f"{key} must be a boolean, got {value!r}")


def make_offload_key(block_hash: bytes, group_idx: int) -> OffloadKey:
    """Pack a block hash and group index into an `OffloadKey`."""
    return OffloadKey(block_hash + group_idx.to_bytes(4, "big", signed=False))


def get_offload_block_hash(key: OffloadKey) -> bytes:
    """Extract the block hash from an `OffloadKey`."""
    return key[:-4]


def get_offload_group_idx(key: OffloadKey) -> int:
    """Extract the group index from an `OffloadKey`."""
    return int.from_bytes(key[-4:], "big", signed=False)


@dataclass
class ReqContext:
    req_id: str
    kv_transfer_params: dict[str, Any] | None = None


class OffloadPolicy(Enum):
    # Offload only newly-computed blocks as they arrive; prefix-hit
    # blocks (already offloaded by a prior request) are skipped.
    BLOCK_LEVEL = "block_level"
    # Offload all blocks for the request, including prefix hits.
    # Used by tiers that need the complete KV context for a request.
    REQUEST_LEVEL = "request_level"


@dataclass
class RequestOffloadingContext:
    policy: OffloadPolicy = OffloadPolicy.BLOCK_LEVEL


class LoadStoreSpec(ABC):
    """
    Abstract metadata that encapsulates information allowing a worker
    to load, and optionally also to store, blocks of KV data.
    """

    @staticmethod
    @abstractmethod
    def medium() -> str:
        """
        Returns a string representation of the medium type
        this store/load targets.
        """
        pass


@dataclass
class PrepareStoreOutput:
    keys_to_store: list[OffloadKey]
    store_spec: LoadStoreSpec
    evicted_keys: list[OffloadKey]


@dataclass
class OffloadingEvent:
    keys: list[OffloadKey]
    medium: str
    # True if blocks are removed, False if stored
    removed: bool


"""
OffloadingManager class for managing KV data offloading in vLLM v1

This class runs in the scheduler, tracks which blocks are offloaded
and their address.

The class provides the following primitives:
    lookup() - check whether a single block is offloaded and ready.
    prepare_load() - prepare given blocks to be read.
        The given blocks will be protected from eviction.
        This function returns a LoadSpec which encapsulates
        information required for performing the load.
    touch() - marks the give blocks as recently used. Can be used
        to track block's LRU. This function is separated from the
        prepare_load function to allow setting block recency even
        for blocks which do not need reading from the cache, such as
        blocks that are cached by the GPU prefix cache.
    complete_load() - mark blocks which were previously prepared to be
        loaded as done loading. This is to re-allow their eviction.
    prepare_store() - prepare the given blocks to be written.
        Returns a StoreSpec encapsulating offloading information,
        as well as a list of blocks that were evicted as a result.
    complete_store() - marks a previous store as completed.
        Following this call, the given blocks will become loadable.
"""


class OffloadingManager(ABC):
    @abstractmethod
    def lookup(self, key: OffloadKey, req_context: ReqContext) -> bool | None:
        """
        Checks whether a single block is offloaded and ready to be read.

        Args:
            key: the key identifying the block to lookup.
            req_context: per-request context (e.g. kv_transfer_params).

        Returns:
            True if the block is offloaded and ready, False if not,
            or None if the lookup should be retried later.
            Returning None will delay the request handling by the vLLM
            scheduler.
        """
        pass

    @abstractmethod
    def prepare_load(
        self,
        keys: Collection[OffloadKey],
        req_context: ReqContext,
    ) -> LoadStoreSpec:
        """
        Prepare the given blocks to be read.
        The given blocks will be protected from eviction until
        complete_load is called.
        It assumes all given blocks are offloaded.

        Args:
            keys: the keys identifying the blocks.
            req_context: per-request context (e.g. kv_transfer_params).

        Returns:
            A LoadStoreSpec that can be used by a worker to locate and load
            the actual offloaded KV data.
        """
        pass

    def touch(self, keys: Collection[OffloadKey], req_context: ReqContext):
        """
        Mark the given blocks as recently used.
        This could in practice mean moving them to the end of an LRU list.

        Args:
            keys: the keys identifying the blocks.
            req_context: per-request context (e.g. kv_transfer_params).
        """
        return

    # --- per-tier presence (minimal HiRadixTree-style index) ---
    # Tiers are represented as a bitmask of TIER_BIT_GPU / TIER_BIT_CPU.

    def tier_presence(self, key: OffloadKey) -> int:
        """Return the tier bitmask (GPU/CPU) currently holding ``key``."""
        return 0

    def prefix_presence(self, keys: Collection[OffloadKey]) -> int:
        """Return the tier bitmask holding every key of a prefix chain.

        An empty prefix is present in every tier.
        """
        mask = TIER_BIT_GPU | TIER_BIT_CPU
        for key in keys:
            mask &= self.tier_presence(key)
            if mask == 0:
                break
        return mask

    def get_tier_hits(self, key: OffloadKey) -> tuple[int, int]:
        """Return per-tier hit counts ``(gpu_hits, cpu_hits)`` for ``key``."""
        return (0, 0)

    def record_gpu_hits(self, keys: Collection[OffloadKey], hits: int = 1) -> None:
        """Record GPU-tier hits (keys served by the GPU prefix cache)."""
        return

    def mark_gpu_present(self, keys: Collection[OffloadKey]) -> None:
        """Mark keys as present in the GPU tier."""
        return

    def mark_gpu_absent(self, keys: Collection[OffloadKey]) -> None:
        """Mark keys as absent from the GPU tier."""
        return

    def set_gpu_presence_lookup(
        self, lookup: Callable[[OffloadKey], bool] | None
    ) -> None:
        """Bind a live GPU-presence oracle (e.g. the GPU block pool)."""
        return

    def presence_stats(self) -> dict[str, int]:
        """Return presence / hit counters for metrics."""
        return {}

    def demote(self, keys: Collection[OffloadKey], req_context: ReqContext):
        """
        Mark the given blocks as the first eviction candidates, e.g. recurrent
        checkpoints that a newer boundary of the same request has superseded.
        Missing keys are ignored.

        Args:
            keys: the keys identifying the blocks.
            req_context: per-request context (e.g. kv_transfer_params).
        """
        return

    def complete_load(self, keys: Collection[OffloadKey], req_context: ReqContext):
        """
        Marks previous blocks that were prepared to load as done loading.

        Args:
            keys: the keys identifying the blocks.
            req_context: per-request context (e.g. kv_transfer_params).
        """
        return

    @abstractmethod
    def prepare_store(
        self,
        keys: Collection[OffloadKey],
        req_context: ReqContext,
    ) -> PrepareStoreOutput | None:
        """
        Prepare the given blocks to be offloaded.
        The given blocks will be protected from eviction until
        complete_store is called.

        Args:
            keys: the keys identifying the blocks.
            req_context: per-request context (e.g. kv_transfer_params).

        Returns:
            A PrepareStoreOutput indicating which blocks need storing,
            where to store them (LoadStoreSpec), and list of blocks that
            were evicted as a result.
            None is returned if the blocks cannot be stored.
        """
        pass

    def complete_store(
        self,
        keys: Collection[OffloadKey],
        req_context: ReqContext,
        success: bool = True,
    ):
        """
        Marks blocks which were previously prepared to be stored, as stored.
        Following this call, the blocks become loadable.
        If success is False, blocks that were not marked as stored will be
        removed.

        Args:
            keys: the keys identifying the blocks.
            req_context: per-request context (e.g. kv_transfer_params).
            success: whether the blocks were stored successfully.
        """
        return

    def prepare_write_back(
        self,
        keys: Collection[OffloadKey] | None,
        req_context: ReqContext,
    ) -> PrepareStoreOutput | None:
        """
        Prepare blocks that are being evicted from GPU memory for storage.

        Managers with a write-back policy defer eager ``prepare_store`` calls
        and implement this method to allocate host slots for evicted blocks.
        ``keys=None`` asks the manager to take blocks marked ready by
        ``demote()``.

        The default implementation preserves the historical behaviour where
        every store is write-through and simply delegates to
        ``prepare_store()``.

        Args:
            keys: keys of evicted blocks, or None to use demoted keys.
            req_context: per-request context (e.g. kv_transfer_params).

        Returns:
            A PrepareStoreOutput, or None if the blocks cannot be stored.
        """
        if keys is None:
            return None
        return self.prepare_store(keys, req_context)

    @abstractmethod
    def on_new_request(self, req_context: ReqContext) -> RequestOffloadingContext:
        """
        Called when a new request is first seen by the scheduler.

        Returns a RequestOffloadingContext indicating how this request's
        blocks should be offloaded.

        Args:
            req_context: per-request context.
        """
        pass

    def on_request_finished(self, req_context: ReqContext) -> None:
        """
        Called when a request has finished.

        Args:
            req_context: per-request context.
        """
        return

    def take_events(self) -> Iterable[OffloadingEvent]:
        """
        Take the offloading events from the manager.

        Yields:
            New OffloadingEvents collected since the last call.
        """
        return ()

    def reset_cache(self) -> None:
        """Evict all tracked blocks and reset internal state."""
        return

    def shutdown(self) -> None:
        """Shutdown the manager and release any resources."""
        return


class BlockIDsLoadStoreSpec(LoadStoreSpec, ABC):
    """
    Spec for loading/storing KV blocks from given block numbers.
    """

    def __init__(self, block_ids: list[int]):
        self.block_ids = np.array(block_ids, dtype=np.int64)

    def __repr__(self) -> str:
        return repr(self.block_ids)


class GPULoadStoreSpec(BlockIDsLoadStoreSpec):
    """
    Spec for loading/storing a KV block to GPU memory.

    If there are multiple KV groups, the blocks are expected to be
    ordered by the group index.
    In that case, group_sizes[i] determines the number of blocks
    per the i-th KV group, and thus sum(group_sizes) == len(block_ids).
    group_sizes=None indicates a single KV group.

    If block_indices is given, each group (determined by group_sizes) of block IDs
    will correspond to logically contiguous blocks, e.g. blocks 5-10 of a some request.
    block_indices[i] will represent the block index of the first block in group #i.
    Thus, len(block_indices) == len(group_sizes) = number of KV cache groups.
    This information is required in order to support off/loading from offloaded blocks
    which are larger than GPU blocks.
    In such cases, the first GPU block per each group may be unaligned to the offloaded
    block size, and so knowing block_indices[i] allows the worker to correctly
    skip part of the first matching offloaded block.
    """

    def __init__(
        self,
        block_ids: list[int],
        group_sizes: Sequence[int],
        block_indices: Sequence[int],
    ):
        super().__init__(block_ids)
        assert sum(group_sizes) == len(block_ids)
        assert len(block_indices) == len(group_sizes)
        self.group_sizes: Sequence[int] = group_sizes
        self.block_indices: Sequence[int] = block_indices

    @staticmethod
    def medium() -> str:
        return "GPU"


@dataclass
class CanonicalKVCacheTensor:
    """
    A canonicalized KV cache tensor whose first dimension is num_blocks.

    For attention backends where the raw tensor has num_blocks at a
    non-leading physical dimension (e.g. FlashAttention's
    (2, num_blocks, ...) layout), the tensor is split so that each
    resulting CanonicalKVCacheTensor starts with (num_blocks, ...).
    """

    # The KV cache tensor with shape (num_blocks, ...)
    tensor: torch.Tensor
    # The (possibly padded) page size per block in bytes
    page_size_bytes: int


@dataclass
class CanonicalKVCacheRef:
    """
    Per-layer (or group of layers) reference to a specific (by index)
    CanonicalKVCacheTensor and records the un-padded page size used by that layer.
    """

    # Index into the list of CanonicalKVCacheTensor objects
    tensor_idx: int
    # The un-padded page size per block in bytes
    page_size_bytes: int


@dataclass
class CanonicalKVCaches:
    """
    Canonicalized block-level representation of the KV caches.

    Composed of:
        - Unique list of KV cache data tensors,
          each with shape (num_blocks, page_size_in_bytes) and int8 dtype.
        - Per-group data references of the tensors.
          i.e. how each KV cache group maps to the tensors.
    """

    # Ordered list of unique block tensors, each with shape
    # (num_blocks, ...).
    tensors: list[CanonicalKVCacheTensor]
    # Per-KV-cache-group list of data references that map each layer
    # in the group to the appropriate entry in the tensors list.
    group_data_refs: list[list[CanonicalKVCacheRef]]


class OffloadingSpec(ABC):
    """Spec for an offloading connector"""

    # Keys accepted in kv_connector_extra_config by this spec. Subclasses
    # extend this set with their own options; out-of-tree specs can extend
    # it as well. Mirrors upstream vLLM's unknown-key rejection so typos in
    # write-policy / HiCache options fail fast instead of being ignored.
    extra_config_keys: ClassVar[frozenset[str]] = frozenset(
        {
            "block_size",
            "demote_superseded_states",
            "hit_threshold",
            "layerwise_prefetch",
            "offload_prompt_only",
            "spec_module_path",
            "spec_name",
            "store_threshold",
            "write_back_window_blocks",
            "write_policy",
        }
    )

    @classmethod
    def get_extra_config_keys(cls, extra_config: dict[str, Any]) -> frozenset[str]:
        """Return the extra_config keys accepted by this spec."""
        return cls.extra_config_keys

    def __init__(self, vllm_config: "VllmConfig", kv_cache_config: "KVCacheConfig"):
        logger.warning(
            "Initializing OffloadingSpec. This API is experimental and "
            "subject to change in the future as we iterate the design."
        )
        self.vllm_config = vllm_config
        self.kv_cache_config = kv_cache_config

        kv_transfer_config = vllm_config.kv_transfer_config
        assert kv_transfer_config is not None
        self.extra_config = kv_transfer_config.kv_connector_extra_config

        # When True, only prompt (prefill) blocks are offloaded; decode-phase
        # blocks (KV generated after the prompt) are skipped. Useful when prior
        # turns' generated tokens are dropped before the next turn (e.g.
        # reasoning models that strip thinking).
        self.offload_prompt_only: bool = bool(
            self.extra_config.get("offload_prompt_only", True)
        )
        # Hybrid recurrent groups store a new boundary state every turn; when a
        # request finishes, demote the states its newest boundary supersedes so
        # they are evicted before other conversations' reusable prefixes.
        self.demote_superseded_states: bool = bool(
            self.extra_config.get("demote_superseded_states", True)
        )

        # Host-cache write policy (SGLang HiCache style).
        self.write_policy: str = str(
            self.extra_config.get("write_policy", WRITE_POLICY_WRITE_THROUGH)
        )
        if self.write_policy not in VALID_WRITE_POLICIES:
            raise ValueError(
                f"Unknown write_policy {self.write_policy!r}. "
                f"Supported: {list(VALID_WRITE_POLICIES)}"
            )

        raw_hit_threshold = self.extra_config.get("hit_threshold")
        if (
            raw_hit_threshold is None
            and self.write_policy == WRITE_POLICY_WRITE_THROUGH_SELECTIVE
        ):
            # Backwards compatibility: ``store_threshold >= 2`` already acted
            # as a selective write policy keyed on lookup counts.
            legacy_threshold = int(self.extra_config.get("store_threshold", 0))
            raw_hit_threshold = (
                max(DEFAULT_HIT_THRESHOLD, legacy_threshold)
                if legacy_threshold >= 2
                else DEFAULT_HIT_THRESHOLD
            )
        if raw_hit_threshold is None:
            raw_hit_threshold = DEFAULT_HIT_THRESHOLD
        try:
            self.hit_threshold = int(raw_hit_threshold)
        except (TypeError, ValueError) as exc:
            raise ValueError(
                f"hit_threshold must be an integer, got {raw_hit_threshold!r}"
            ) from exc
        if self.hit_threshold < 1:
            raise ValueError(f"hit_threshold must be >= 1, got {self.hit_threshold}")

        # CP23 milestone 2: split CPU->GPU load-back into per-layer/per-chunk
        # async transfers with per-chunk CUDA events (see
        # SingleDirectionOffloadingHandler and
        # OffloadingConnectorWorker.wait_for_layer_load). The scheduler still
        # admits async loads on whole-job completion, so this currently gives
        # chunked submission + per-layer readiness rather than same-request
        # compute overlap; see the CP23 design doc.
        self.layerwise_prefetch: bool = _parse_config_bool(
            self.extra_config.get("layerwise_prefetch", False),
            "layerwise_prefetch",
        )

        raw_write_back_window = self.extra_config.get("write_back_window_blocks")
        self.write_back_window_blocks: int | None = None
        if raw_write_back_window is not None:
            try:
                self.write_back_window_blocks = int(raw_write_back_window)
            except (TypeError, ValueError) as exc:
                raise ValueError(
                    "write_back_window_blocks must be an integer, got "
                    f"{raw_write_back_window!r}"
                ) from exc
            if self.write_back_window_blocks < 1:
                raise ValueError(
                    "write_back_window_blocks must be >= 1, got "
                    f"{self.write_back_window_blocks}"
                )

        parallel_config = vllm_config.parallel_config
        # gpu block size per group
        self.gpu_block_size: tuple[int, ...] = tuple(
            kv_cache_group.kv_cache_spec.global_block_size(
                parallel_config.decode_context_parallel_size,
                parallel_config.prefill_context_parallel_size,
            )
            for kv_cache_group in kv_cache_config.kv_cache_groups
        )

        # hash_block_size must match what the scheduler uses for
        # Request.block_hashes (resolved via resolve_kv_cache_block_sizes).
        _, self.hash_block_size = resolve_kv_cache_block_sizes(
            kv_cache_config, vllm_config
        )

        # Keep the full worker layout, but scratch rings have no offload keys
        # and must not constrain offload/hash geometry.
        cacheable_block_sizes = {
            block_size
            for block_size, group in zip(
                self.gpu_block_size, kv_cache_config.kv_cache_groups
            )
            if group.kv_cache_spec.prefix_cacheable
        }
        for block_size in cacheable_block_sizes:
            assert block_size % self.hash_block_size == 0, (
                f"gpu_block_size={block_size} not divisible by "
                f"hash_block_size={self.hash_block_size}. "
                f"Hybrid models (e.g. Mamba+Attention) need "
                f"--enable-prefix-caching to align block sizes."
            )

        # offloaded_block_size / gpu_block_size
        self.block_size_factor: int = 1

        offloaded_block_size = self.extra_config.get("block_size")
        if offloaded_block_size is not None:
            offloaded_block_size_int = int(offloaded_block_size)
            gpu_block_sizes = cacheable_block_sizes.copy()
            assert len(gpu_block_sizes) == 1, (
                "If 'block_size' is specified in kv_connector_extra_config, "
                "there must be at least one prefix-cacheable KV cache group, "
                "and all prefix-cacheable groups must have the same block size."
            )
            gpu_block_size = gpu_block_sizes.pop()

            assert offloaded_block_size_int % gpu_block_size == 0
            self.block_size_factor = offloaded_block_size_int // gpu_block_size

        if self.write_policy == WRITE_POLICY_WRITE_BACK and self.block_size_factor != 1:
            raise ValueError(
                "write_back requires offloaded block_size to equal the GPU "
                "block size (block_size_factor == 1); eviction keys are "
                "mapped from individual GPU block hashes."
            )

        get_keys = getattr(type(self), "get_extra_config_keys", None)
        allowed_keys = (
            get_keys(self.extra_config)
            if callable(get_keys)
            else OffloadingSpec.extra_config_keys
        )
        unexpected_keys = set(self.extra_config) - allowed_keys
        if unexpected_keys:
            raise ValueError(
                f"{type(self).__name__}: unexpected kv_connector_extra_config "
                f"keys: {', '.join(sorted(unexpected_keys))}"
            )

    @abstractmethod
    def get_manager(self) -> OffloadingManager:
        """
        Get an OffloadingManager that will be used
        by the scheduler-side offloading connector to track
        offloaded blocks and manage evictions.
        """
        pass

    @abstractmethod
    def get_handlers(
        self, kv_caches: CanonicalKVCaches
    ) -> Iterator[tuple[type[LoadStoreSpec], type[LoadStoreSpec], "OffloadingHandler"]]:
        """
        Get offloading handlers along with their respective src and dst types.

        Args:
            kv_caches: Canonicalized KV caches.

        Yields:
            Tuples of (src_type, dst_type, offloading_handler).
        """
        pass
