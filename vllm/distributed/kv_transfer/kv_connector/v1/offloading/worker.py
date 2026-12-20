# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import os
import time
from collections import defaultdict
from dataclasses import replace

import torch

from vllm.distributed.kv_transfer.kv_connector.v1.metrics import (
    KVConnectorStats,
)
from vllm.distributed.kv_transfer.kv_connector.v1.offloading.common import (
    OffloadingConnectorMetadata,
    OffloadingWorkerMetadata,
    ReqId,
)
from vllm.distributed.kv_transfer.kv_connector.v1.offloading.metrics import (
    OffloadingConnectorStats,
)
from vllm.logger import init_logger
from vllm.v1.attention.backend import AttentionBackend
from vllm.v1.kv_cache_interface import (
    AttentionSpec,
    MambaSpec,
    UniformTypeKVCacheSpecs,
)
from vllm.v1.kv_offload.base import (
    CanonicalKVCacheRef,
    CanonicalKVCaches,
    CanonicalKVCacheTensor,
    OffloadingSpec,
)
from vllm.v1.kv_offload.worker.worker import (
    OffloadingWorker,
    TransferSpec,
)

logger = init_logger(__name__)

# Opt-in diagnostic trace for layer-wise load overlap (off by default).
_TRACE_LAYERWISE = os.environ.get("VLLM_CP23_LAYERWISE_TRACE") == "1"


class OffloadingConnectorWorker:
    """Implementation of Worker side methods"""

    def __init__(self, spec: OffloadingSpec):
        self.spec = spec
        self.worker = OffloadingWorker()

        self.kv_connector_stats = OffloadingConnectorStats()
        # job_id -> req_id for in-flight loads.
        self._load_jobs: dict[int, ReqId] = {}
        # layer_name -> canonical (group_idx, ref_idx) keys covering the layer.
        # Populated by register_kv_caches / register_cross_layers_kv_cache.
        self._layer_ref_map: dict[str, set[tuple[int, int]]] = {}
        # Requests scheduled for compute in the current step (from metadata).
        self._scheduled_req_ids: set[str] = set()
        self._unsubmitted_store_jobs: list[tuple[int, TransferSpec]] = []
        self._connector_worker_meta = OffloadingWorkerMetadata()

    def _register_handlers(self, kv_caches: CanonicalKVCaches):
        for src_cls, dst_cls, handler in self.spec.get_handlers(kv_caches):
            self.worker.register_handler(src_cls, dst_cls, handler)

    def register_kv_caches(
        self, kv_caches: dict[str, torch.Tensor | list[torch.Tensor]]
    ):
        num_blocks = self.spec.kv_cache_config.num_blocks
        # Packed attention layers split each physical block of one tensor,
        # interleaved kernel block by kernel block, so they transfer as one
        # whole physical page registered once, by the first member.
        packed: dict[str, tuple[int, int]] = {}
        for kv_cache_tensor in self.spec.kv_cache_config.kv_cache_tensors:
            members = getattr(kv_cache_tensor, "packed_members", None) or []
            for index, layer_name in enumerate(members):
                packed[layer_name] = (index, len(members))

        # layer_name -> (num_blocks, page_size_bytes) tensor
        tensors_per_block: dict[str, tuple[torch.Tensor, ...]] = {}
        # layer_name -> size of (un-padded) page in bytes
        unpadded_page_size_bytes: dict[str, int] = {}
        # layer_name -> size of page in bytes
        page_size_bytes: dict[str, int] = {}
        for kv_cache_group in self.spec.kv_cache_config.kv_cache_groups:
            group_layer_names = kv_cache_group.layer_names
            group_kv_cache_spec = kv_cache_group.kv_cache_spec
            if isinstance(group_kv_cache_spec, UniformTypeKVCacheSpecs):
                per_layer_specs = group_kv_cache_spec.kv_cache_specs
            else:
                per_layer_specs = {}
            for layer_name in group_layer_names:
                layer_kv_cache_spec = per_layer_specs.get(
                    layer_name, group_kv_cache_spec
                )
                if isinstance(layer_kv_cache_spec, AttentionSpec):
                    layer_kv_cache = kv_caches[layer_name]
                    assert isinstance(layer_kv_cache, torch.Tensor)
                    member_index, member_count = packed.get(layer_name, (0, 1))
                    # Only the first packed member's view starts the storage.
                    assert (layer_kv_cache.storage_offset() == 0) == (member_index == 0)

                    storage = layer_kv_cache.untyped_storage()
                    page = layer_kv_cache_spec.page_size_bytes * member_count
                    tensors_per_block[layer_name] = (
                        torch.tensor(
                            [],
                            dtype=torch.int8,
                            device=layer_kv_cache.device,
                        )
                        .set_(storage)
                        .view(num_blocks, page),
                    )
                    page_size_bytes[layer_name] = page
                    unpadded_page_size_bytes[layer_name] = (
                        page
                        if member_count > 1
                        else layer_kv_cache_spec.real_page_size_bytes
                    )

                elif isinstance(layer_kv_cache_spec, MambaSpec):
                    state_tensors = kv_caches[layer_name]
                    assert isinstance(state_tensors, list)

                    # re-construct the raw (num_blocks, page_size) tensor
                    # from the first state tensor
                    assert len(state_tensors) > 0
                    first_state_tensor = state_tensors[0]
                    assert first_state_tensor.storage_offset() == 0
                    tensor = (
                        torch.tensor(
                            [],
                            dtype=torch.int8,
                            device=first_state_tensor.device,
                        )
                        .set_(first_state_tensor.untyped_storage())
                        .view((num_blocks, layer_kv_cache_spec.page_size_bytes))
                    )
                    tensors_per_block[layer_name] = (tensor,)

                    page_size_bytes[layer_name] = layer_kv_cache_spec.page_size_bytes
                    unpadded_page_size_bytes[layer_name] = replace(
                        layer_kv_cache_spec, page_size_padded=None
                    ).page_size_bytes

                else:
                    raise NotImplementedError

        block_tensors: list[CanonicalKVCacheTensor] = []
        block_data_refs: dict[str, list[CanonicalKVCacheRef]] = defaultdict(list)
        # Packed non-first members share the first member's physical page.
        packed_alias: dict[str, str] = {}
        for kv_cache_tensor in self.spec.kv_cache_config.kv_cache_tensors:
            # Filter to layers that were actually processed above.
            # _get_kv_cache_config_deepseek_v4 emits KVCacheTensor entries for
            # every (tuple_idx, page_size) slot; slots where no group has a
            # layer at that index produce an empty shared_by (reserved memory
            # with no corresponding model layer).
            tensor_layer_names = [
                n for n in kv_cache_tensor.shared_by if n in tensors_per_block
            ]
            if not tensor_layer_names:
                continue

            # verify all layers in the group reference the exact same tensors
            assert len({len(tensors_per_block[n]) for n in tensor_layer_names}) == 1
            assert (
                len({tensors_per_block[n][0].data_ptr() for n in tensor_layer_names})
                == 1
            )
            assert (
                len({tensors_per_block[n][0].stride() for n in tensor_layer_names}) == 1
            )

            # pick the first layer to represent the group
            first_layer_name = tensor_layer_names[0]
            for layer_name in tensor_layer_names:
                if packed.get(layer_name, (0, 1))[0] > 0:
                    packed_alias[layer_name] = first_layer_name
            for tensor in tensors_per_block[first_layer_name]:
                block_tensors.append(
                    CanonicalKVCacheTensor(
                        tensor=tensor,
                        page_size_bytes=page_size_bytes[first_layer_name],
                    )
                )

                curr_tensor_idx = len(block_tensors) - 1
                for layer_name in tensor_layer_names:
                    if packed.get(layer_name, (0, 1))[0] > 0:
                        # The first member's reference covers the whole page.
                        continue
                    block_data_refs[layer_name].append(
                        CanonicalKVCacheRef(
                            tensor_idx=curr_tensor_idx,
                            page_size_bytes=(unpadded_page_size_bytes[layer_name]),
                        )
                    )

        group_data_refs: list[list[CanonicalKVCacheRef]] = []
        for kv_cache_group in self.spec.kv_cache_config.kv_cache_groups:
            group_refs: list[CanonicalKVCacheRef] = []
            for layer_name in kv_cache_group.layer_names:
                group_refs += block_data_refs[layer_name]
            group_data_refs.append(group_refs)

        # Map each layer name to the canonical (group_idx, ref_idx) keys that
        # hold its KV data, for per-layer load-back waits (layerwise_prefetch).
        layer_ref_map: dict[str, set[tuple[int, int]]] = defaultdict(set)
        for group_idx, kv_cache_group in enumerate(
            self.spec.kv_cache_config.kv_cache_groups
        ):
            ref_idx = 0
            for layer_name in kv_cache_group.layer_names:
                refs = block_data_refs.get(layer_name)
                if not refs and layer_name in packed_alias:
                    # Packed members share the first member's physical page.
                    refs = block_data_refs.get(packed_alias[layer_name], [])
                for _ in refs or ():
                    layer_ref_map[layer_name].add((group_idx, ref_idx))
                    ref_idx += 1
        self._layer_ref_map = dict(layer_ref_map)

        canonical_kv_caches = CanonicalKVCaches(
            tensors=block_tensors,
            group_data_refs=group_data_refs,
        )

        self._register_handlers(canonical_kv_caches)

    def register_cross_layers_kv_cache(
        self, kv_cache: torch.Tensor, attn_backend: type[AttentionBackend]
    ):
        # verify that num_blocks is at physical position 0 in the cross-layers
        # tensor layout.
        test_shape = attn_backend.get_kv_cache_shape(
            num_blocks=1234, block_size=16, num_kv_heads=1, head_size=256
        )
        num_blocks_logical_dim = test_shape.index(1234) + 1
        physical_to_logical = attn_backend.get_kv_cache_stride_order(
            include_num_layers_dimension=True
        )
        num_blocks_physical_dim = physical_to_logical.index(num_blocks_logical_dim)
        assert num_blocks_physical_dim == 0

        kv_cache_groups = self.spec.kv_cache_config.kv_cache_groups
        assert len(kv_cache_groups) == 1
        kv_cache_spec = kv_cache_groups[0].kv_cache_spec
        num_layers = len(kv_cache_groups[0].layer_names)
        page_size_bytes = kv_cache_spec.page_size_bytes * num_layers

        assert kv_cache.storage_offset() == 0
        storage = kv_cache.untyped_storage()
        assert len(storage) % page_size_bytes == 0
        num_blocks = len(storage) // page_size_bytes
        tensor = (
            torch.tensor(
                [],
                dtype=torch.int8,
                device=kv_cache.device,
            )
            .set_(storage)
            .view(num_blocks, page_size_bytes)
        )
        kv_cache_tensor = CanonicalKVCacheTensor(
            tensor=tensor, page_size_bytes=page_size_bytes
        )
        # in cross layers layout, there's currently only a single group
        kv_cache_data_ref = CanonicalKVCacheRef(
            tensor_idx=0, page_size_bytes=page_size_bytes
        )
        canonical_kv_caches = CanonicalKVCaches(
            tensors=[kv_cache_tensor], group_data_refs=[[kv_cache_data_ref]]
        )
        # Cross-layer uniform layout: every layer shares the single canonical
        # ref (0, 0); per-layer chunking is not possible (HND interleaves
        # layers within each block), so waits cover the whole ref.
        self._layer_ref_map = {
            layer_name: {(0, 0)} for layer_name in kv_cache_groups[0].layer_names
        }

        self._register_handlers(canonical_kv_caches)

    def handle_preemptions(self, kv_connector_metadata: OffloadingConnectorMetadata):
        for job_id, transfer_spec in self._unsubmitted_store_jobs:
            success = self.worker.transfer_async(job_id, transfer_spec)
            assert success
        self._unsubmitted_store_jobs.clear()

        if kv_connector_metadata.jobs_to_flush:
            self.worker.wait(kv_connector_metadata.jobs_to_flush)

    def start_kv_transfers(self, metadata: OffloadingConnectorMetadata):
        self._scheduled_req_ids = set(getattr(metadata, "scheduled_req_ids", ()) or ())
        for job_id, transfer_spec in self._unsubmitted_store_jobs:
            success = self.worker.transfer_async(job_id, transfer_spec)
            assert success
        self._unsubmitted_store_jobs.clear()

        for job_id, entry in metadata.load_jobs.items():
            self._load_jobs[job_id] = entry.req_id
            success = self.worker.transfer_async(job_id, entry.transfer_spec)
            assert success
            if _TRACE_LAYERWISE:
                logger.info(
                    "CP23_M3_TRACE load_submit job=%s req=%s t=%.6f",
                    job_id,
                    entry.req_id,
                    time.monotonic(),
                )

    def wait_for_layer_load(self, layer_name: str) -> None:
        """Wait for in-flight load-back chunks covering ``layer_name``.

        Only active when `layerwise_prefetch` is enabled and only waits on
        load jobs whose request is scheduled for compute in the current step.
        Under CP23 M3 early admission, the request's own prefill/decode runs
        while its layer-chunked load is still in flight, so each attention
        layer waits on only its own chunk event(s) on the compute stream.
        """
        if not getattr(self.spec, "layerwise_prefetch", False):
            return
        layer_refs = self._layer_ref_map.get(layer_name)
        if not layer_refs or not self._scheduled_req_ids:
            return
        active_job_ids = {
            job_id
            for job_id, req_id in self._load_jobs.items()
            if req_id in self._scheduled_req_ids
        }
        if not active_job_ids:
            return
        handler = self.worker.transfer_type_to_handler.get(("CPU", "GPU"))
        wait_for_layer = getattr(handler, "wait_for_layer", None)
        if wait_for_layer is None:
            return
        stream = torch.cuda.current_stream() if torch.cuda.is_available() else None
        layer_ready = getattr(handler, "layer_ready", None)
        ready = (
            layer_ready(layer_refs, job_ids=active_job_ids)
            if layer_ready is not None
            else None
        )
        waited = wait_for_layer(layer_refs, stream=stream, job_ids=active_job_ids)
        if _TRACE_LAYERWISE and waited:
            logger.info(
                "CP23_M3_TRACE layer_wait layer=%s jobs=%s ready=%s waited=%d t=%.6f",
                layer_name,
                sorted(active_job_ids),
                ready,
                waited,
                time.monotonic(),
            )

    def prepare_store_kv(self, metadata: OffloadingConnectorMetadata):
        for job_id, entry in metadata.store_jobs.items():
            # NOTE(orozery): defer the store to the beginning of the next
            # engine step, so that offloading starts AFTER transfers related
            # to token sampling, thereby avoiding delays to token generation.
            self._unsubmitted_store_jobs.append((job_id, entry.transfer_spec))

    def _drain_completed_chunks(self) -> None:
        for chunk in self.worker.get_finished_chunks():
            self._connector_worker_meta.mark_chunk_completed(
                chunk.job_id,
                chunk.chunk_idx,
                (
                    chunk.group_idx,
                    chunk.ref_idx,
                    chunk.block_start,
                    chunk.block_end,
                    chunk.group_ref_count,
                ),
            )

    def get_finished(self, finished_req_ids: set[str]) -> tuple[set[str], set[str]]:
        """
        Returns:
            tuple of (finished_sending, finished_recving). Stores never
            emit finished_sending — the scheduler tracks store completion
            via kv_connector_worker_meta.completed_jobs and fences any
            block reuse via jobs_to_flush. Loads still emit
            finished_recving so the base scheduler can resume requests
            blocked on remote KV (and free aborted-during-load reqs).
        """
        # Drain chunk progress before whole-job completion pops transfers, and
        # again afterwards in case a finished transfer queued its last chunks.
        self._drain_completed_chunks()
        finished_recving: set[str] = set()
        for transfer_result in self.worker.get_finished():
            # we currently do not support job failures
            job_id = transfer_result.job_id
            assert transfer_result.success
            if (
                transfer_result.transfer_time
                and transfer_result.transfer_size is not None
                and transfer_result.transfer_type is not None
            ):
                self.kv_connector_stats.record_transfer(
                    num_bytes=transfer_result.transfer_size,
                    time=transfer_result.transfer_time,
                    transfer_type=transfer_result.transfer_type,
                )

            self._connector_worker_meta.mark_completed(job_id)
            req_id = self._load_jobs.pop(job_id, None)
            if req_id is not None:
                finished_recving.add(req_id)
                if _TRACE_LAYERWISE:
                    logger.info(
                        "CP23_M3_TRACE load_finished job=%s req=%s t=%.6f",
                        job_id,
                        req_id,
                        time.monotonic(),
                    )
        self._drain_completed_chunks()

        return set(), finished_recving

    def build_connector_worker_meta(self) -> OffloadingWorkerMetadata | None:
        """Return completed transfer job/chunk IDs since the last call."""
        if (
            not self._connector_worker_meta.completed_jobs
            and not self._connector_worker_meta.completed_chunks
        ):
            return None
        meta = self._connector_worker_meta
        self._connector_worker_meta = OffloadingWorkerMetadata()
        return meta

    def get_kv_connector_stats(self) -> KVConnectorStats | None:
        """
        Get the KV transfer stats for the connector.
        """

        if self.kv_connector_stats.is_empty():
            return None
        # Clear stats for next iteration
        kv_connector_stats = self.kv_connector_stats
        self.kv_connector_stats = OffloadingConnectorStats()
        return kv_connector_stats

    def shutdown(self) -> None:
        self._unsubmitted_store_jobs.clear()
        self._load_jobs.clear()
        self._layer_ref_map.clear()
        self._scheduled_req_ids.clear()
        self._connector_worker_meta = OffloadingWorkerMetadata()
        self.worker.shutdown()
