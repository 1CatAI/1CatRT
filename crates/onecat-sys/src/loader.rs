// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// 1CatRT V2 — Runtime dlopen Backend Plugin Loader (`lib1cat_<arch>.so`).
//
// Single-source FFI plugin loader confined strictly to `onecat-sys`:
//   - Auto-detects the host GPU compute capability via `libcuda.so.1`
//     (respecting `CUDA_VISIBLE_DEVICES`), or honors `ONECAT_BACKEND_LIB` /
//     `ONECAT_BACKEND_LIB_DIR` / `ONECAT_SM{70,75,80,86}_LIB_DIR`.
//   - Resolves each C ABI symbol once into a per-symbol `OnceLock`.
//   - Any optional Tier-2 symbol absent from the loaded backend library
//     records a clear thread-local error and returns `ONECAT_ERR_UNSUPPORTED`
//     with zero fake stubs in backend `.so` builds.

use std::cell::RefCell;
use std::ffi::{CStr, CString, OsString, c_char, c_int, c_void};
use std::path::{Path, PathBuf};
use std::sync::OnceLock;

use crate::ffi::OnecatStatus;

thread_local! {
    static MISSING_SYM_ERROR: RefCell<Option<CString>> = const { RefCell::new(None) };
}

struct BackendHandle {
    handle: *mut c_void,
    lib_label: String,
    detected_lib: Option<&'static str>,
}

// SAFETY: dlopen handles are immutable process-global library references.
unsafe impl Send for BackendHandle {}
unsafe impl Sync for BackendHandle {}

static BACKEND: OnceLock<std::result::Result<BackendHandle, String>> = OnceLock::new();

#[cfg(any(target_os = "linux", test))]
fn cuda_sm_lib(
    devices: &[i32],
    probe: impl Fn(i32) -> Option<(i32, i32)>,
) -> std::result::Result<Option<&'static str>, String> {
    let explicit = !devices.is_empty();
    let (&first, rest) = devices.split_first().unwrap_or((&0, &[]));
    let Some(sm) = probe(first) else {
        return if explicit {
            Err(format!(
                "failed to query CUDA compute capability for selected device {first}"
            ))
        } else {
            Ok(None)
        };
    };
    for &ordinal in rest {
        let Some(other_sm) = probe(ordinal) else {
            return Err(format!(
                "failed to query CUDA compute capability for selected device {ordinal}"
            ));
        };
        if other_sm != sm {
            return Err(format!(
                "selected devices {devices:?} span mixed CUDA compute capabilities (device {first} is SM{}{}, device {ordinal} is SM{}{}); pass a single-SM stage slice with --devices",
                sm.0, sm.1, other_sm.0, other_sm.1
            ));
        }
    }
    let lib = match sm {
        (7, 0) => Some("lib1cat_sm70.so"),
        (7, 5) => Some("lib1cat_sm75.so"),
        (8, 6) => Some("lib1cat_sm86.so"),
        (8, 0) => Some("lib1cat_sm80.so"),
        (8, 9) => Some("lib1cat_sm89.so"),
        (9, 0) => Some("lib1cat_sm90.so"),
        _ => None,
    };
    match lib {
        Some(name) => Ok(Some(name)),
        None if explicit => Err(format!(
            "selected devices {devices:?} use unsupported CUDA compute capability SM{}{}",
            sm.0, sm.1
        )),
        None => Ok(None),
    }
}

fn detect_cuda_sm_lib(devices: &[i32]) -> std::result::Result<Option<&'static str>, String> {
    #[cfg(target_os = "linux")]
    unsafe {
        type CuInitFn = unsafe extern "C" fn(u32) -> c_int;
        type CuDeviceGetFn = unsafe extern "C" fn(*mut c_int, c_int) -> c_int;
        type CuDeviceGetAttrFn = unsafe extern "C" fn(*mut c_int, c_int, c_int) -> c_int;

        let h = libc::dlopen(c"libcuda.so.1".as_ptr(), libc::RTLD_LAZY | libc::RTLD_LOCAL);
        if h.is_null() {
            return Ok(None);
        }
        let cu_init: Option<CuInitFn> = {
            let p = libc::dlsym(h, c"cuInit".as_ptr());
            if p.is_null() {
                None
            } else {
                Some(std::mem::transmute::<*mut c_void, CuInitFn>(p))
            }
        };
        let cu_dev_get: Option<CuDeviceGetFn> = {
            let p = libc::dlsym(h, c"cuDeviceGet".as_ptr());
            if p.is_null() {
                None
            } else {
                Some(std::mem::transmute::<*mut c_void, CuDeviceGetFn>(p))
            }
        };
        let cu_attr: Option<CuDeviceGetAttrFn> = {
            let p = libc::dlsym(h, c"cuDeviceGetAttribute".as_ptr());
            if p.is_null() {
                None
            } else {
                Some(std::mem::transmute::<*mut c_void, CuDeviceGetAttrFn>(p))
            }
        };

        let result = if let (Some(init), Some(dev_get), Some(get_attr)) =
            (cu_init, cu_dev_get, cu_attr)
            && init(0) == 0
        {
            cuda_sm_lib(devices, |ordinal| {
                let mut dev: c_int = 0;
                let mut major: c_int = 0;
                let mut minor: c_int = 0;
                // CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR = 75, MINOR = 76
                (dev_get(&mut dev, ordinal) == 0
                    && get_attr(&mut major, 75, dev) == 0
                    && get_attr(&mut minor, 76, dev) == 0)
                    .then_some((major, minor))
            })
        } else {
            Ok(None)
        };
        let _ = libc::dlclose(h);
        result
    }
    #[cfg(not(target_os = "linux"))]
    {
        let _ = devices;
        Ok(None)
    }
}

fn push_unique(list: &mut Vec<PathBuf>, p: PathBuf) {
    if !list.iter().any(|x| x == &p) {
        list.push(p);
    }
}

fn detect_accel_lib() -> Option<&'static str> {
    #[cfg(target_os = "linux")]
    {
        if Path::new("/dev/accel/accel0").exists() || Path::new("/dev/hl0").exists() {
            return Some("lib1cat_gaudi2.so");
        }
    }
    None
}

fn candidate_library_paths(
    detected: Option<&'static str>,
    var_os: impl Fn(&'static str) -> Option<OsString>,
) -> Vec<PathBuf> {
    let mut out = Vec::new();

    if let Some(explicit) = var_os("ONECAT_BACKEND_LIB").filter(|v| !v.is_empty()) {
        push_unique(&mut out, PathBuf::from(explicit));
    }

    let mut lib_names: Vec<&'static str> = Vec::new();
    if let Some(lib) = detected {
        lib_names.push(lib);
    } else {
        if var_os("ONECAT_GAUDI2_LIB_DIR").is_some() {
            lib_names.push("lib1cat_gaudi2.so");
        }
        if var_os("ONECAT_SM75_LIB_DIR").is_some() {
            lib_names.push("lib1cat_sm75.so");
            lib_names.push("lib1cat_sm80.so");
            lib_names.push("lib1cat_sm86.so");
            lib_names.push("lib1cat_sm70.so");
        } else if var_os("ONECAT_SM80_LIB_DIR").is_some() {
            lib_names.push("lib1cat_sm80.so");
            lib_names.push("lib1cat_sm75.so");
            lib_names.push("lib1cat_sm86.so");
            lib_names.push("lib1cat_sm70.so");
        } else if var_os("ONECAT_SM86_LIB_DIR").is_some() {
            lib_names.push("lib1cat_sm86.so");
            lib_names.push("lib1cat_sm80.so");
            lib_names.push("lib1cat_sm75.so");
            lib_names.push("lib1cat_sm70.so");
        } else {
            lib_names.push("lib1cat_sm70.so");
            lib_names.push("lib1cat_sm75.so");
            lib_names.push("lib1cat_sm80.so");
            lib_names.push("lib1cat_sm86.so");
        }
    }

    let mut dirs: Vec<PathBuf> = Vec::new();
    if let Some(d) = var_os("ONECAT_BACKEND_LIB_DIR").filter(|v| !v.is_empty()) {
        push_unique(&mut dirs, PathBuf::from(d));
    }
    if (detected == Some("lib1cat_gaudi2.so") || detected.is_none())
        && let Some(d) = var_os("ONECAT_GAUDI2_LIB_DIR").filter(|v| !v.is_empty())
    {
        push_unique(&mut dirs, PathBuf::from(d));
    }
    if (detected == Some("lib1cat_sm75.so") || detected.is_none())
        && let Some(d) = var_os("ONECAT_SM75_LIB_DIR").filter(|v| !v.is_empty())
    {
        push_unique(&mut dirs, PathBuf::from(d));
    }
    if (detected == Some("lib1cat_sm80.so") || detected.is_none())
        && let Some(d) = var_os("ONECAT_SM80_LIB_DIR").filter(|v| !v.is_empty())
    {
        push_unique(&mut dirs, PathBuf::from(d));
    }
    if (detected == Some("lib1cat_sm86.so") || detected.is_none())
        && let Some(d) = var_os("ONECAT_SM86_LIB_DIR").filter(|v| !v.is_empty())
    {
        push_unique(&mut dirs, PathBuf::from(d));
    }
    if (detected == Some("lib1cat_sm70.so") || detected.is_none())
        && let Some(d) = var_os("ONECAT_SM70_LIB_DIR").filter(|v| !v.is_empty())
    {
        push_unique(&mut dirs, PathBuf::from(d));
    }
    if let Ok(exe) = std::env::current_exe()
        && let Some(parent) = exe.parent()
    {
        push_unique(&mut dirs, parent.to_path_buf());
        push_unique(&mut dirs, parent.join("../lib"));
    }
    let is_release_build = option_env!("ONECAT_RELEASE_BUILD")
        .is_some_and(|v| matches!(v.trim(), "1" | "true" | "TRUE" | "yes" | "YES"));
    if !is_release_build && let Some(manifest) = option_env!("CARGO_MANIFEST_DIR") {
        let root = Path::new(manifest).join("../..");
        for rel in [
            "build/sm75",
            "build/sm80",
            "build/sm86",
            "build/cpp",
            "build/csrc/sm75",
            "build/csrc/sm80",
            "build/csrc/sm86",
            "build/csrc/sm70",
            "build",
        ] {
            push_unique(&mut dirs, root.join(rel));
        }
    }

    for lib in &lib_names {
        for dir in &dirs {
            let cand = dir.join(lib);
            if cand.is_file() {
                push_unique(&mut out, cand);
            }
        }
    }
    // Dynamic linker fallback (LD_LIBRARY_PATH / RPATH / ld.so.cache).
    for lib in &lib_names {
        push_unique(&mut out, PathBuf::from(lib));
    }
    out
}

fn load_backend(devices: &[i32]) -> std::result::Result<BackendHandle, String> {
    let explicit_override = std::env::var_os("ONECAT_BACKEND_LIB").is_some_and(|v| !v.is_empty());
    let detected = if explicit_override {
        detect_cuda_sm_lib(devices)
            .ok()
            .flatten()
            .or_else(detect_accel_lib)
    } else {
        detect_cuda_sm_lib(devices)?.or_else(detect_accel_lib)
    };
    let candidates = candidate_library_paths(detected, std::env::var_os);
    let mut errors = Vec::new();

    for cand in candidates {
        let s = cand.to_string_lossy().into_owned();
        let Ok(cpath) = CString::new(s.as_str()) else {
            continue;
        };
        let flags = libc::RTLD_NOW | libc::RTLD_LOCAL;
        let handle = unsafe { libc::dlopen(cpath.as_ptr(), flags) };
        if !handle.is_null() {
            // Verify mandatory Tier-1 identity symbols exist before accepting the plugin.
            let abi_sym = unsafe { libc::dlsym(handle, c"onecat_abi_version".as_ptr()) };
            let info_sym = unsafe { libc::dlsym(handle, c"onecat_query_backend_info".as_ptr()) };
            if !abi_sym.is_null() && !info_sym.is_null() {
                return Ok(BackendHandle {
                    handle,
                    lib_label: s,
                    detected_lib: detected,
                });
            }
            unsafe {
                let _ = libc::dlclose(handle);
            }
            errors.push(format!(
                "{s}: missing mandatory symbols onecat_abi_version/onecat_query_backend_info"
            ));
        } else {
            let err = unsafe {
                let p = libc::dlerror();
                if p.is_null() {
                    "dlopen failed".to_string()
                } else {
                    CStr::from_ptr(p).to_string_lossy().into_owned()
                }
            };
            errors.push(format!("{s}: {err}"));
        }
    }

    Err(format!(
        "failed to load 1CatRT native backend plugin (set ONECAT_BACKEND_LIB_DIR or ONECAT_SM75_LIB_DIR / ONECAT_SM80_LIB_DIR / ONECAT_SM86_LIB_DIR / ONECAT_SM70_LIB_DIR): {}",
        errors.join("; ")
    ))
}

#[cfg(any(target_os = "linux", test))]
fn verify_loaded_backend_lib(
    loaded_detected: Option<&'static str>,
    loaded_label: &str,
    requested_lib: Option<&'static str>,
    devices: &[i32],
    explicit_override: bool,
) -> std::result::Result<(), String> {
    if explicit_override || devices.is_empty() {
        return Ok(());
    }
    let Some(expected) = requested_lib else {
        return Ok(());
    };
    if loaded_detected == Some(expected)
        || Path::new(loaded_label)
            .file_name()
            .is_some_and(|n| n == expected)
    {
        return Ok(());
    }
    Err(format!(
        "backend plugin '{loaded_label}' is already loaded in this process, which does not match '{expected}' required for devices {devices:?}"
    ))
}

fn backend(devices: &[i32]) -> std::result::Result<&'static BackendHandle, &'static str> {
    BACKEND
        .get_or_init(|| load_backend(devices))
        .as_ref()
        .map_err(String::as_str)
}

pub(crate) fn init_backend(devices: &[i32]) -> std::result::Result<(), String> {
    if let Some(existing) = BACKEND.get() {
        let handle = existing.as_ref().map_err(Clone::clone)?;
        if !devices.is_empty() {
            let explicit_override =
                std::env::var_os("ONECAT_BACKEND_LIB").is_some_and(|v| !v.is_empty());
            let requested = detect_cuda_sm_lib(devices)?;
            verify_loaded_backend_lib(
                handle.detected_lib,
                &handle.lib_label,
                requested,
                devices,
                explicit_override,
            )?;
        }
        return Ok(());
    }
    backend(devices).map(|_| ()).map_err(str::to_string)
}

#[inline]
pub unsafe fn resolve_symbol<T: Copy>(name: &CStr) -> Option<T> {
    let b = backend(&[]).ok()?;
    let ptr = unsafe { libc::dlsym(b.handle, name.as_ptr()) };
    if ptr.is_null() {
        None
    } else {
        Some(unsafe { std::mem::transmute_copy::<*mut c_void, T>(&ptr) })
    }
}

pub fn record_missing_error(sym: &str) {
    let msg = match backend(&[]) {
        Ok(b) => format!(
            "symbol '{sym}' is not provided by loaded backend '{}'",
            b.lib_label
        ),
        Err(e) => format!("cannot call '{sym}': {e}"),
    };
    let cmsg = CString::new(msg).unwrap_or_else(|_| c"missing backend symbol".to_owned());
    MISSING_SYM_ERROR.with(|slot| {
        *slot.borrow_mut() = Some(cmsg);
    });
}

#[inline]
pub fn clear_missing_error() {
    MISSING_SYM_ERROR.with(|slot| {
        *slot.borrow_mut() = None;
    });
}

pub fn take_missing_error_ptr() -> Option<*const c_char> {
    MISSING_SYM_ERROR.with(|slot| slot.borrow().as_ref().map(|c| c.as_ptr()))
}

#[inline]
pub fn missing_status(sym: &str) -> OnecatStatus {
    record_missing_error(sym);
    OnecatStatus::ONECAT_ERR_UNSUPPORTED
}

pub trait FfiFallback {
    fn on_missing(sym: &str) -> Self;
}

impl FfiFallback for crate::ffi::OnecatStream {
    #[inline]
    fn on_missing(_sym: &str) -> Self {
        crate::ffi::OnecatStream(::std::ptr::null_mut())
    }
}

impl FfiFallback for OnecatStatus {
    #[inline]
    fn on_missing(sym: &str) -> Self {
        missing_status(sym)
    }
}

impl FfiFallback for crate::ffi::OnecatCommTransport {
    #[inline]
    fn on_missing(_sym: &str) -> Self {
        Self::ONECAT_COMM_TRANSPORT_SINGLE_GPU
    }
}

impl FfiFallback for () {
    #[inline]
    fn on_missing(_sym: &str) -> Self {}
}

impl FfiFallback for bool {
    #[inline]
    fn on_missing(_sym: &str) -> Self {
        false
    }
}

impl FfiFallback for i32 {
    #[inline]
    fn on_missing(_sym: &str) -> Self {
        -1
    }
}

impl FfiFallback for u32 {
    #[inline]
    fn on_missing(_sym: &str) -> Self {
        0
    }
}

impl FfiFallback for usize {
    #[inline]
    fn on_missing(_sym: &str) -> Self {
        0
    }
}

impl<T> FfiFallback for *const T {
    #[inline]
    fn on_missing(_sym: &str) -> Self {
        ::std::ptr::null()
    }
}

impl<T> FfiFallback for *mut T {
    #[inline]
    fn on_missing(_sym: &str) -> Self {
        ::std::ptr::null_mut()
    }
}

#[macro_export]
macro_rules! onecat_ffi_dispatch {
    (
        $(
            pub fn $name:ident ( $( $arg:ident : $ty:ty ),* $(,)? ) $( -> $ret:ty )? ;
        )*
    ) => {
        $(
            $crate::onecat_ffi_dispatch_item!(pub fn $name ( $( $arg : $ty ),* ) $( -> $ret )? );
        )*
    };
}

#[macro_export]
macro_rules! onecat_ffi_dispatch_item {
    (pub fn $name:ident ( $( $arg:ident : $ty:ty ),* ) -> $ret:ty) => {
        #[allow(clippy::too_many_arguments, clippy::missing_safety_doc)]
        #[inline]
        pub unsafe fn $name( $( $arg : $ty ),* ) -> $ret {
            static SYM: ::std::sync::OnceLock<
                Option<unsafe extern "C" fn( $( $ty ),* ) -> $ret>,
            > = ::std::sync::OnceLock::new();
            let f = *SYM.get_or_init(|| unsafe {
                $crate::loader::resolve_symbol(
                    ::std::ffi::CStr::from_bytes_with_nul_unchecked(
                        concat!(stringify!($name), "\0").as_bytes(),
                    ),
                )
            });
            match f {
                Some(func) => {
                    $crate::loader::clear_missing_error();
                    unsafe { func( $( $arg ),* ) }
                }
                None => <$ret as $crate::loader::FfiFallback>::on_missing(stringify!($name)),
            }
        }
    };
    (pub fn $name:ident ( $( $arg:ident : $ty:ty ),* )) => {
        $crate::onecat_ffi_dispatch_item!(pub fn $name ( $( $arg : $ty ),* ) -> ());
    };
}

#[cfg(test)]
mod tests {
    use std::sync::atomic::{AtomicU64, Ordering};
    use std::time::{SystemTime, UNIX_EPOCH};

    use super::{PathBuf, candidate_library_paths, cuda_sm_lib, verify_loaded_backend_lib};

    struct TempDirGuard(PathBuf);

    impl TempDirGuard {
        fn new(prefix: &str) -> Self {
            static SEQ: AtomicU64 = AtomicU64::new(0);
            let nanos = SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .map(|d| d.as_nanos())
                .unwrap_or(0);
            let seq = SEQ.fetch_add(1, Ordering::Relaxed);
            let path =
                std::env::temp_dir().join(format!("{prefix}-{}-{nanos}-{seq}", std::process::id()));
            std::fs::create_dir(&path).unwrap();
            Self(path)
        }
    }

    impl Drop for TempDirGuard {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }

    #[test]
    fn selected_sm_filters_backend_directories() {
        let root = TempDirGuard::new("onecat-backends");
        let sm70 = root.0.join("sm70");
        let sm80 = root.0.join("sm80");
        std::fs::create_dir(&sm70).unwrap();
        std::fs::create_dir(&sm80).unwrap();
        std::fs::File::create(sm70.join("lib1cat_sm70.so")).unwrap();
        std::fs::File::create(sm80.join("lib1cat_sm80.so")).unwrap();
        std::fs::File::create(sm80.join("lib1cat_sm70.so")).unwrap();
        let env = |key: &str| match key {
            "ONECAT_BACKEND_LIB" => Some("override.so".into()),
            "ONECAT_SM70_LIB_DIR" => Some(sm70.clone().into_os_string()),
            "ONECAT_SM80_LIB_DIR" => Some(sm80.clone().into_os_string()),
            _ => None,
        };
        let detected = cuda_sm_lib(&[1, 2], probe).unwrap();
        let paths = candidate_library_paths(detected, env);
        let fallback = candidate_library_paths(None, env);

        assert_eq!(detected, Some("lib1cat_sm70.so"));
        assert_eq!(paths[0], PathBuf::from("override.so"));
        assert_eq!(paths[1], sm70.join("lib1cat_sm70.so"));
        assert!(!paths.contains(&sm80.join("lib1cat_sm70.so")));
        assert!(!paths.contains(&PathBuf::from("lib1cat_sm80.so")));
        assert_eq!(fallback[1], sm80.join("lib1cat_sm80.so"));
        assert!(fallback.contains(&PathBuf::from("lib1cat_sm80.so")));
    }

    fn probe(ordinal: i32) -> Option<(i32, i32)> {
        match ordinal {
            0 => Some((8, 0)),
            1 | 2 => Some((7, 0)),
            3 => Some((7, 5)),
            _ => None,
        }
    }

    #[test]
    fn cuda_backend_uses_selected_devices() {
        assert_eq!(cuda_sm_lib(&[1, 2], probe), Ok(Some("lib1cat_sm70.so")));
        assert_eq!(cuda_sm_lib(&[2, 1], probe), Ok(Some("lib1cat_sm70.so")));
        assert_eq!(cuda_sm_lib(&[2], probe), Ok(Some("lib1cat_sm70.so")));
        assert_eq!(cuda_sm_lib(&[3], probe), Ok(Some("lib1cat_sm75.so")));
        assert_eq!(cuda_sm_lib(&[], probe), Ok(Some("lib1cat_sm80.so")));
    }

    #[test]
    fn cuda_backend_fails_closed_without_common_supported_sm() {
        assert!(cuda_sm_lib(&[1, 2, 0], probe).is_err());
        assert!(cuda_sm_lib(&[1, 3], probe).is_err());
        assert!(cuda_sm_lib(&[4, 1], probe).is_err());
        assert!(cuda_sm_lib(&[1, 4], probe).is_err());
        assert!(cuda_sm_lib(&[1], |_| Some((7, 2))).is_err());
        assert_eq!(cuda_sm_lib(&[], |_| None), Ok(None));
    }

    #[test]
    fn reinit_with_mismatched_devices_fails_closed() {
        assert!(
            verify_loaded_backend_lib(
                Some("lib1cat_sm80.so"),
                "/opt/lib/lib1cat_sm80.so",
                Some("lib1cat_sm70.so"),
                &[1, 2],
                false,
            )
            .is_err()
        );
        assert!(
            verify_loaded_backend_lib(
                Some("lib1cat_sm70.so"),
                "/opt/lib/lib1cat_sm70.so",
                Some("lib1cat_sm70.so"),
                &[1, 2],
                false,
            )
            .is_ok()
        );
        assert!(
            verify_loaded_backend_lib(
                Some("lib1cat_sm80.so"),
                "/opt/lib/lib1cat_sm80.so",
                Some("lib1cat_sm70.so"),
                &[1, 2],
                true,
            )
            .is_ok()
        );
    }
}
