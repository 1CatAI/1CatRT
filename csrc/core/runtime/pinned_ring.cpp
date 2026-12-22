// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// 1Cat-vLLM 2.0.0 — L0 Multi-Buffered Pinned Host Ring for Streaming H2D.
#include "runtime/internal.hpp"

#include <sys/mman.h>
#include <unistd.h>

#include <memory>
#include <mutex>
#include <new>
#include <unordered_map>
#include <vector>

struct OnecatPinnedRingImpl {
  struct Slot {
    void* host_ptr = nullptr;
    cudaEvent_t done_event = nullptr;
    bool in_flight = false;
  };

  int32_t device_id = -1;
  uint32_t num_slots = 0;
  size_t slot_bytes = 0;
  uint32_t next_slot = 0;
  std::mutex mu;
  std::vector<Slot> slots;

  ~OnecatPinnedRingImpl() {
    if (device_id < 0) {
      return;
    }
    onecat::detail::ScopedDevice sd(device_id);
    for (auto& s : slots) {
      if (s.in_flight && s.done_event != nullptr) {
        (void)cudaEventSynchronize(s.done_event);
        s.in_flight = false;
      }
      if (s.done_event != nullptr) {
        (void)cudaEventDestroy(s.done_event);
        s.done_event = nullptr;
      }
      if (s.host_ptr != nullptr) {
        (void)cudaFreeHost(s.host_ptr);
        s.host_ptr = nullptr;
      }
    }
  }
};

extern "C" {

OnecatStatus onecat_pinned_ring_create(OnecatSession sess, uint32_t num_slots,
                                       size_t slot_bytes,
                                       OnecatPinnedRing* out_ring) {
  if (!sess || !out_ring || num_slots == 0 || slot_bytes == 0) {
    onecat::detail::set_last_error(
        "onecat_pinned_ring_create: invalid arg (sess=%p, num_slots=%u, "
        "slot_bytes=%zu)",
        static_cast<void*>(sess), num_slots, slot_bytes);
    return ONECAT_ERR_INVALID_ARG;
  }
  *out_ring = nullptr;

  const int dev_id = onecat::detail::unwrap_device(sess);
  onecat::detail::ScopedDevice sd(dev_id);
  ONECAT_CUDA_CHECK(sd.err);

  std::unique_ptr<OnecatPinnedRingImpl> impl(new (std::nothrow)
                                                 OnecatPinnedRingImpl());
  if (!impl) {
    onecat::detail::set_last_error("onecat_pinned_ring_create: host OOM");
    return ONECAT_ERR_OOM;
  }
  impl->device_id = dev_id;
  impl->num_slots = num_slots;
  impl->slot_bytes = slot_bytes;
  impl->slots.resize(num_slots);

  for (uint32_t i = 0; i < num_slots; ++i) {
    ONECAT_CUDA_CHECK(cudaHostAlloc(&impl->slots[i].host_ptr, slot_bytes,
                                    cudaHostAllocDefault));
    ONECAT_CUDA_CHECK(cudaEventCreateWithFlags(&impl->slots[i].done_event,
                                               cudaEventDisableTiming));
    impl->slots[i].in_flight = false;
  }

  *out_ring = impl.release();
  return ONECAT_OK;
}

void onecat_pinned_ring_destroy(OnecatPinnedRing ring) { delete ring; }

OnecatStatus onecat_pinned_ring_acquire(OnecatPinnedRing ring,
                                        uint32_t* out_slot_idx,
                                        void** out_host_ptr) {
  if (!ring || !out_slot_idx || !out_host_ptr) {
    onecat::detail::set_last_error(
        "onecat_pinned_ring_acquire: ring, out_slot_idx, or out_host_ptr is "
        "NULL");
    return ONECAT_ERR_INVALID_ARG;
  }

  std::lock_guard<std::mutex> lock(ring->mu);
  onecat::detail::ScopedDevice sd(ring->device_id);
  ONECAT_CUDA_CHECK(sd.err);
  const uint32_t idx = ring->next_slot;
  ring->next_slot = (ring->next_slot + 1u) % ring->num_slots;

  auto& slot = ring->slots[idx];
  if (slot.in_flight) {
    ONECAT_CUDA_CHECK(cudaEventSynchronize(slot.done_event));
    slot.in_flight = false;
  }

  *out_slot_idx = idx;
  *out_host_ptr = slot.host_ptr;
  return ONECAT_OK;
}

OnecatStatus onecat_pinned_ring_submit_h2d(OnecatPinnedRing ring,
                                           uint32_t slot_idx, void* dst_dev,
                                           size_t nbytes, OnecatStream stream) {
  if (!ring || slot_idx >= ring->num_slots) {
    onecat::detail::set_last_error(
        "onecat_pinned_ring_submit_h2d: invalid ring or slot_idx %u", slot_idx);
    return ONECAT_ERR_INVALID_ARG;
  }
  if (nbytes > ring->slot_bytes) {
    onecat::detail::set_last_error(
        "onecat_pinned_ring_submit_h2d: nbytes %zu exceeds slot_bytes %zu",
        nbytes, ring->slot_bytes);
    return ONECAT_ERR_INVALID_ARG;
  }
  if (nbytes == 0) {
    return ONECAT_OK;
  }
  if (!dst_dev) {
    onecat::detail::set_last_error(
        "onecat_pinned_ring_submit_h2d: dst_dev is NULL");
    return ONECAT_ERR_INVALID_ARG;
  }

  std::lock_guard<std::mutex> lock(ring->mu);
  onecat::detail::ScopedDevice sd(ring->device_id);
  ONECAT_CUDA_CHECK(sd.err);
  auto& slot = ring->slots[slot_idx];
  cudaStream_t cu_stream = onecat::detail::unwrap_stream(stream);
  ONECAT_CUDA_CHECK(cudaMemcpyAsync(dst_dev, slot.host_ptr, nbytes,
                                    cudaMemcpyHostToDevice, cu_stream));
  ONECAT_CUDA_CHECK(cudaEventRecord(slot.done_event, cu_stream));
  slot.in_flight = true;
  return ONECAT_OK;
}

OnecatStatus onecat_pinned_ring_sync_all(OnecatPinnedRing ring) {
  if (!ring) {
    onecat::detail::set_last_error("onecat_pinned_ring_sync_all: ring is NULL");
    return ONECAT_ERR_INVALID_ARG;
  }

  std::lock_guard<std::mutex> lock(ring->mu);
  onecat::detail::ScopedDevice sd(ring->device_id);
  ONECAT_CUDA_CHECK(sd.err);
  for (auto& slot : ring->slots) {
    if (slot.in_flight) {
      ONECAT_CUDA_CHECK(cudaEventSynchronize(slot.done_event));
      slot.in_flight = false;
    }
  }
  return ONECAT_OK;
}

}  // extern "C"

// ============================================================================
// Big pinned blocks taken while GPUs work
// ============================================================================
// cudaHostAlloc faults, clears and pins the pages under the driver's lock, and kernels on every GPU
// wait: 172 MiB held them for 100 ms on one V100 and for 364 ms when four ranks did it at once.
// Pages that are touched first only have to be registered: about 6 ms.

namespace {
std::mutex g_prefaulted_mu;
std::unordered_map<void*, size_t>& prefaulted_blocks() {
  static auto* blocks = new std::unordered_map<void*, size_t>();
  return *blocks;
}
}  // namespace

namespace onecat::detail {
cudaError_t release_prefaulted(void* ptr, bool* ours) {
  size_t mapped = 0;
  {
    std::lock_guard<std::mutex> lock(g_prefaulted_mu);
    auto it = prefaulted_blocks().find(ptr);
    *ours = it != prefaulted_blocks().end();
    if (!*ours) {
      return cudaSuccess;
    }
    mapped = it->second;
    prefaulted_blocks().erase(it);
  }
  const cudaError_t err = cudaHostUnregister(ptr);
  (void)munmap(ptr, mapped);
  return err;
}
}  // namespace onecat::detail

extern "C" OnecatStatus onecat_pinned_alloc_prefault(int32_t device_id,
                                                     void** out_ptr,
                                                     size_t bytes) {
  if (out_ptr == nullptr) {
    onecat::detail::set_last_error("onecat_pinned_alloc_prefault: null out_ptr");
    return ONECAT_ERR_INVALID_ARG;
  }
  *out_ptr = nullptr;
  if (bytes == 0) {
    return ONECAT_OK;
  }
  const size_t page = static_cast<size_t>(sysconf(_SC_PAGESIZE));
  if (bytes > SIZE_MAX - page) {
    onecat::detail::set_last_error("onecat_pinned_alloc_prefault: size overflow");
    return ONECAT_ERR_INVALID_ARG;
  }
  const size_t mapped = (bytes + page - 1) / page * page;
  void* p = mmap(nullptr, mapped, PROT_READ | PROT_WRITE,
                 MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
  if (p == MAP_FAILED) {
    onecat::detail::set_last_error("onecat_pinned_alloc_prefault: mmap failed");
    return ONECAT_ERR_OOM;
  }
  // One write a page is enough: the kernel hands them out zeroed, under the thread's NUMA policy.
  for (size_t at = 0; at < mapped; at += page) {
    static_cast<volatile char*>(p)[at] = 0;
  }
  cudaError_t err;
  {
    onecat::detail::ScopedDevice sd(device_id);
    err = sd.err != cudaSuccess
              ? sd.err
              : cudaHostRegister(p, mapped,
                                 cudaHostRegisterPortable | cudaHostRegisterMapped);
  }
  if (err != cudaSuccess) {
    (void)munmap(p, mapped);
    return onecat::detail::check_cuda(err, "onecat_pinned_alloc_prefault");
  }
  std::lock_guard<std::mutex> lock(g_prefaulted_mu);
  prefaulted_blocks()[p] = mapped;
  *out_ptr = p;
  return ONECAT_OK;
}
