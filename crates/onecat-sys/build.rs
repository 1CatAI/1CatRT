// SPDX-License-Identifier: LicenseRef-MITNC-1.0
use std::env;
use std::path::PathBuf;

fn main() {
    let (dir_var, library) = if cfg!(feature = "sm86-marlin") {
        ("ONECAT_SM86_LIB_DIR", "1cat_sm86_marlin")
    } else if cfg!(feature = "experimental-sm86") {
        ("ONECAT_SM86_LIB_DIR", "1cat_sm86")
    } else {
        ("ONECAT_SM70_LIB_DIR", "1cat_sm70")
    };
    println!("cargo:rerun-if-env-changed={dir_var}");

    let manifest_dir =
        PathBuf::from(env::var("CARGO_MANIFEST_DIR").expect("CARGO_MANIFEST_DIR must be set"));

    let header_dir = manifest_dir.join("../../csrc/sm70/include/onecat");
    if header_dir.exists() {
        println!("cargo:rerun-if-changed={}", header_dir.display());
    }

    let lib_dir = if let Ok(custom) = env::var(dir_var) {
        PathBuf::from(custom)
    } else if cfg!(feature = "experimental-sm86") {
        manifest_dir.join("../../build/sm86")
    } else {
        let candidates = [
            manifest_dir.join("../../build/cpp"),
            manifest_dir.join("../../build/csrc/sm70"),
            manifest_dir.join("../../build/sm70"),
            manifest_dir.join("../../build"),
        ];
        candidates
            .into_iter()
            .find(|p| p.join("lib1cat_sm70.so").exists() || p.exists())
            .unwrap_or_else(|| manifest_dir.join("../../build/csrc/sm70"))
    };

    let canonical_dir = lib_dir.canonicalize().unwrap_or(lib_dir);
    let lib_dir_str = canonical_dir.to_string_lossy();

    println!("cargo:rustc-link-search=native={lib_dir_str}");
    println!("cargo:rustc-link-lib=dylib={library}");

    let target_os = env::var("CARGO_CFG_TARGET_OS").unwrap_or_default();
    if target_os == "linux" {
        println!("cargo:rustc-link-arg=-Wl,-rpath,{lib_dir_str}");
        println!("cargo:rustc-link-arg=-Wl,-rpath,$ORIGIN");
        println!("cargo:rustc-link-arg=-Wl,-rpath,$ORIGIN/../lib");
    } else if target_os == "macos" {
        println!("cargo:rustc-link-arg=-Wl,-rpath,{lib_dir_str}");
    }
}
