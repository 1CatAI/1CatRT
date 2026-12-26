// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// 1Cat-vLLM 2.0.0 — Safe OS / POSIX wrappers (single-source FFI boundary in onecat-sys).

use std::fs::File;
use std::net::TcpStream;
use std::os::unix::io::AsRawFd;
use std::ptr;

/// RAII read-only memory mapping (`mmap(PROT_READ, MAP_SHARED)` + `munmap` on Drop).
pub struct MmapRo {
    ptr: *const u8,
    len: usize,
}

unsafe impl Send for MmapRo {}
unsafe impl Sync for MmapRo {}

impl MmapRo {
    /// Maps the first `len` bytes of `file` read-only.
    pub fn map_file(file: &File, len: usize) -> std::io::Result<Self> {
        if len == 0 {
            return Ok(Self {
                ptr: ptr::NonNull::<u8>::dangling().as_ptr(),
                len: 0,
            });
        }
        let raw = unsafe {
            libc::mmap(
                ptr::null_mut(),
                len,
                libc::PROT_READ,
                libc::MAP_SHARED,
                file.as_raw_fd(),
                0,
            )
        };
        if raw == libc::MAP_FAILED {
            return Err(std::io::Error::last_os_error());
        }
        Ok(Self {
            ptr: raw as *const u8,
            len,
        })
    }

    #[inline]
    pub fn as_slice(&self) -> &[u8] {
        if self.len == 0 {
            &[]
        } else {
            unsafe { std::slice::from_raw_parts(self.ptr, self.len) }
        }
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.len
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }
}

impl Drop for MmapRo {
    fn drop(&mut self) {
        if self.len > 0 && !self.ptr.is_null() {
            unsafe {
                let _ = libc::munmap(self.ptr as *mut libc::c_void, self.len);
            }
        }
    }
}

/// Advises the OS page cache to asynchronously read ahead `[offset..offset+len]` of `file`.
#[inline]
pub fn fadvise_willneed(file: &File, offset: i64, len: i64) {
    #[cfg(target_os = "linux")]
    unsafe {
        let _ = libc::posix_fadvise(file.as_raw_fd(), offset, len, libc::POSIX_FADV_WILLNEED);
    }
    #[cfg(not(target_os = "linux"))]
    {
        let _ = (file, offset, len);
    }
}

/// Advises the OS page cache that `[offset..offset+len]` of `file` will not be needed soon
/// (`len == 0` means through EOF), allowing immediate eviction without LRU thrashing.
#[inline]
pub fn fadvise_dontneed(file: &File, offset: i64, len: i64) {
    #[cfg(target_os = "linux")]
    unsafe {
        let _ = libc::posix_fadvise(file.as_raw_fd(), offset, len, libc::POSIX_FADV_DONTNEED);
    }
    #[cfg(not(target_os = "linux"))]
    {
        let _ = (file, offset, len);
    }
}

/// Issues a non-faulting L1 cache prefetch hint for `slice.as_ptr().add(offset)` when in-bounds.
#[inline]
pub fn prefetch_read_t0(slice: &[u8], offset: usize) {
    #[cfg(target_arch = "x86_64")]
    if offset < slice.len() {
        unsafe {
            core::arch::x86_64::_mm_prefetch(
                slice.as_ptr().add(offset) as *const i8,
                core::arch::x86_64::_MM_HINT_T0,
            );
        }
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        let _ = (slice, offset);
    }
}

/// Sets the calling thread's Linux NUMA allocation policy to `MPOL_INTERLEAVE` across all online
/// NUMA nodes (parsed from `/sys/devices/system/node/online`), preventing large RAM slabs such as
/// 94 GiB Engram tables from exhausting NUMA Node 0 and triggering `kswapd0` reclaim thrashing.
#[inline]
pub fn set_thread_numa_interleave() -> bool {
    #[cfg(target_os = "linux")]
    {
        let Ok(raw) = std::fs::read_to_string("/sys/devices/system/node/online") else {
            return false;
        };
        let mut mask = 0u64;
        for part in raw.trim().split(',') {
            let p = part.trim();
            if let Some((a, b)) = p.split_once('-') {
                if let (Ok(lo), Ok(hi)) = (a.parse::<u32>(), b.parse::<u32>()) {
                    for n in lo..=hi.min(63) {
                        mask |= 1u64 << n;
                    }
                }
            } else if let Ok(n) = p.parse::<u32>()
                && n < 64
            {
                mask |= 1u64 << n;
            }
        }
        if mask.count_ones() < 2 {
            return false;
        }
        const MPOL_INTERLEAVE: libc::c_int = 3;
        let rc = unsafe {
            libc::syscall(
                libc::SYS_set_mempolicy,
                MPOL_INTERLEAVE,
                &mask as *const u64,
                64usize,
            )
        };
        rc == 0
    }
    #[cfg(not(target_os = "linux"))]
    {
        false
    }
}

/// Restores the calling thread's Linux NUMA allocation policy to `MPOL_DEFAULT`.
#[inline]
pub fn reset_thread_numa_policy() {
    #[cfg(target_os = "linux")]
    unsafe {
        const MPOL_DEFAULT: libc::c_int = 0;
        let _ = libc::syscall(
            libc::SYS_set_mempolicy,
            MPOL_DEFAULT,
            ptr::null::<u64>(),
            0usize,
        );
    }
}

/// RAII Linux PM QoS handle holding `/dev/cpu_dma_latency` open with target `0 us` (C0).
///
/// Eliminates deep C-state wakeup jitter (~100-150 us per hop) on multi-node PP decode control
/// planes without mutating persistent host configuration. Fails closed silently (holds `None`)
/// when `/dev/cpu_dma_latency` is unavailable or on non-Linux hosts; dropping closes the fd and
/// immediately restores the host's default C-state policy.
pub struct CpuDmaLatencyGuard(Option<File>);

impl CpuDmaLatencyGuard {
    /// Best-effort acquisition of a `0 us` CPU DMA latency constraint on Linux.
    #[inline]
    pub fn acquire_zero_latency() -> Self {
        #[cfg(target_os = "linux")]
        {
            use std::io::Write;
            let file = std::fs::OpenOptions::new()
                .write(true)
                .open("/dev/cpu_dma_latency")
                .ok()
                .and_then(|mut f| f.write_all(&0i32.to_ne_bytes()).ok().map(|()| f));
            Self(file)
        }
        #[cfg(not(target_os = "linux"))]
        {
            Self(None)
        }
    }

    /// Returns `true` if the PM QoS handle is actively held open.
    #[inline]
    pub fn is_active(&self) -> bool {
        self.0.is_some()
    }
}

/// Best-effort `SO_BUSY_POLL` hint (microseconds) on a Linux TCP socket to bypass NIC RX IRQ
/// coalescing during blocking `read()` waits. Returns `false` when unsupported or unprivileged.
#[inline]
pub fn set_tcp_busy_poll(stream: &TcpStream, usecs: i32) -> bool {
    if usecs <= 0 {
        return false;
    }
    #[cfg(target_os = "linux")]
    {
        const SO_BUSY_POLL: libc::c_int = 46;
        let val: libc::c_int = usecs;
        let rc = unsafe {
            libc::setsockopt(
                stream.as_raw_fd(),
                libc::SOL_SOCKET,
                SO_BUSY_POLL,
                (&val as *const libc::c_int).cast::<libc::c_void>(),
                std::mem::size_of::<libc::c_int>() as libc::socklen_t,
            )
        };
        rc == 0
    }
    #[cfg(not(target_os = "linux"))]
    {
        let _ = stream;
        false
    }
}

/// Pinned, CUDA UVA host-mapped allocation (`cudaHostAllocPortable | cudaHostAllocMapped`).
/// Lives in `onecat-sys` so upper crates can map shared weights in host RAM with zero `unsafe`.
pub struct HostMappedRegion {
    host_ptr: *mut u8,
    dev_ptr: *mut libc::c_void,
    len: usize,
}

unsafe impl Send for HostMappedRegion {}
unsafe impl Sync for HostMappedRegion {}

impl HostMappedRegion {
    /// Allocates `bytes` of portable mapped pinned host memory via `libcudart.so.12`.
    pub fn alloc(bytes: usize) -> std::io::Result<Self> {
        type CudaHostAllocFn =
            unsafe extern "C" fn(*mut *mut libc::c_void, usize, libc::c_uint) -> libc::c_int;
        type CudaHostGetDevPtrFn = unsafe extern "C" fn(
            *mut *mut libc::c_void,
            *mut libc::c_void,
            libc::c_uint,
        ) -> libc::c_int;
        const CUDA_HOST_ALLOC_PORTABLE_MAPPED: libc::c_uint = 0x03;

        if bytes == 0 {
            return Err(std::io::Error::new(
                std::io::ErrorKind::InvalidInput,
                "HostMappedRegion::alloc called with 0 bytes",
            ));
        }
        let mut host_ptr: *mut libc::c_void = ptr::null_mut();
        let mut dev_ptr: *mut libc::c_void = ptr::null_mut();
        unsafe {
            let handle = libc::dlopen(
                c"libcudart.so.12".as_ptr(),
                libc::RTLD_LAZY | libc::RTLD_GLOBAL,
            );
            let scope = if handle.is_null() {
                libc::RTLD_DEFAULT
            } else {
                handle
            };
            let p_alloc = libc::dlsym(scope, c"cudaHostAlloc".as_ptr());
            let p_gdp = libc::dlsym(scope, c"cudaHostGetDevicePointer".as_ptr());
            if p_alloc.is_null() || p_gdp.is_null() {
                return Err(std::io::Error::new(
                    std::io::ErrorKind::NotFound,
                    "cudaHostAlloc/cudaHostGetDevicePointer symbols not found",
                ));
            }
            let cuda_host_alloc: CudaHostAllocFn = std::mem::transmute(p_alloc);
            let cuda_host_get_dev_ptr: CudaHostGetDevPtrFn = std::mem::transmute(p_gdp);
            let rc = cuda_host_alloc(&mut host_ptr, bytes, CUDA_HOST_ALLOC_PORTABLE_MAPPED);
            if rc != 0 || host_ptr.is_null() {
                return Err(std::io::Error::other(format!(
                    "cudaHostAlloc failed rc={rc} bytes={bytes}"
                )));
            }
            let rc2 = cuda_host_get_dev_ptr(&mut dev_ptr, host_ptr, 0);
            if rc2 != 0 || dev_ptr.is_null() {
                return Err(std::io::Error::other(format!(
                    "cudaHostGetDevicePointer failed rc={rc2}"
                )));
            }
        }
        Ok(Self {
            host_ptr: host_ptr.cast::<u8>(),
            dev_ptr,
            len: bytes,
        })
    }

    /// Returns a mutable host slice for `[offset..offset + len]`.
    pub fn as_mut_slice_at(&mut self, offset: usize, len: usize) -> std::io::Result<&mut [u8]> {
        let end = offset.checked_add(len).ok_or_else(|| {
            std::io::Error::new(std::io::ErrorKind::InvalidInput, "slice range overflow")
        })?;
        if end > self.len {
            return Err(std::io::Error::new(
                std::io::ErrorKind::InvalidInput,
                "slice range out of bounds",
            ));
        }
        Ok(unsafe { std::slice::from_raw_parts_mut(self.host_ptr.add(offset), len) })
    }

    /// Returns the CUDA device pointer corresponding to byte `offset` in this mapping.
    pub fn device_ptr_at(&self, offset: usize) -> std::io::Result<*const libc::c_void> {
        if offset > self.len {
            return Err(std::io::Error::new(
                std::io::ErrorKind::InvalidInput,
                "device pointer offset out of bounds",
            ));
        }
        Ok(unsafe {
            (self.dev_ptr.cast::<u8>())
                .add(offset)
                .cast::<libc::c_void>()
        })
    }
}
