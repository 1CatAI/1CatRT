# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
from dataclasses import dataclass, field

from vllm.distributed.kv_transfer.kv_connector.v1.base import (
    KVConnectorMetadata,
    KVConnectorWorkerMetadata,
)
from vllm.v1.kv_offload.worker.worker import TransferSpec

ReqId = str


@dataclass
class TransferJob:
    """A transfer job bundling request context with transfer spec.

    Used for both loads and stores, keyed by scheduler-assigned job ID.
    The worker reports the job ID back when the transfer finishes,
    and the scheduler processes the completion.
    """

    req_id: ReqId
    transfer_spec: TransferSpec


@dataclass
class OffloadingConnectorMetadata(KVConnectorMetadata):
    # Keyed by scheduler-assigned job IDs.
    load_jobs: dict[int, TransferJob]
    store_jobs: dict[int, TransferJob]
    jobs_to_flush: set[int] | None = None
    # Requests scheduled to run compute in this step. The worker uses this to
    # scope per-layer load waits (`wait_for_layer_load`) to loads whose request
    # is actually being computed; requests with an async load in flight stay in
    # WAITING_FOR_REMOTE_KVS and are not scheduled until the job completes.
    scheduled_req_ids: set[str] = field(default_factory=set)


@dataclass
class OffloadingWorkerMetadata(KVConnectorWorkerMetadata):
    """Worker -> Scheduler metadata for completed transfer jobs.

    Each worker reports {job_id: 1} for newly completed transfer jobs
    (load or store). aggregate() sums counts across workers within a step.
    The scheduler accumulates across steps and processes
    a transfer completion only when count reaches num_workers.
    """

    completed_jobs: dict[int, int] = field(default_factory=dict)
    # Chunked load-back progress (CP23 milestone 3): per (job_id, chunk_idx)
    # number of workers that reported this chunk complete, plus the chunk's
    # descriptor (group_idx, ref_idx, block_start, block_end, group_ref_count).
    completed_chunks: dict[tuple[int, int], int] = field(default_factory=dict)
    chunk_descriptors: dict[tuple[int, int], tuple[int, int, int, int, int]] = field(
        default_factory=dict
    )

    def mark_completed(self, job_id: int) -> None:
        """Record a transfer job completion from this worker."""
        self.completed_jobs[job_id] = 1

    def mark_chunk_completed(
        self,
        job_id: int,
        chunk_idx: int,
        descriptor: tuple[int, int, int, int, int],
    ) -> None:
        """Record one completed load-back chunk from this worker."""
        key = (job_id, chunk_idx)
        self.completed_chunks[key] = self.completed_chunks.get(key, 0) + 1
        self.chunk_descriptors[key] = descriptor

    def aggregate(
        self, other: "KVConnectorWorkerMetadata"
    ) -> "KVConnectorWorkerMetadata":
        assert isinstance(other, OffloadingWorkerMetadata)
        merged = dict(self.completed_jobs)
        for job_id, v in other.completed_jobs.items():
            merged[job_id] = merged.get(job_id, 0) + v

        merged_chunks = dict(self.completed_chunks)
        for key, v in other.completed_chunks.items():
            merged_chunks[key] = merged_chunks.get(key, 0) + v
        merged_descriptors = dict(self.chunk_descriptors)
        merged_descriptors.update(other.chunk_descriptors)

        return OffloadingWorkerMetadata(
            completed_jobs=merged,
            completed_chunks=merged_chunks,
            chunk_descriptors=merged_descriptors,
        )
