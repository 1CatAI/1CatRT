// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors

use std::process::Command;

fn git(args: &[&str]) -> Option<String> {
    let output = Command::new("git").args(args).output().ok()?;
    if !output.status.success() {
        return None;
    }
    Some(String::from_utf8(output.stdout).ok()?.trim_end().to_owned())
}

fn source_commit() -> Option<String> {
    // A source archive unpacked under another repository must not inherit its HEAD.
    if git(&["rev-parse", "--show-prefix"])? != "crates/onecat-serve/" {
        return None;
    }
    git(&["ls-files", "--error-unmatch", "src/lib.rs"])?;
    let watch = |name: &str| {
        if let Some(path) = git(&["rev-parse", "--git-path", name]) {
            println!("cargo:rerun-if-changed={path}");
        }
    };
    watch("HEAD");
    if let Some(reference) = git(&["symbolic-ref", "-q", "HEAD"]) {
        watch(&reference);
        if git(&["rev-parse", "--git-path", "packed-refs"])
            .is_some_and(|p| std::path::Path::new(&p).exists())
        {
            watch("packed-refs");
        }
    }
    let sha = git(&["rev-parse", "--verify", "HEAD^{commit}"])?;
    (sha.len() == 40 && sha.bytes().all(|b| b.is_ascii_hexdigit()))
        .then(|| sha.to_ascii_lowercase())
}

fn main() {
    println!("cargo:rerun-if-changed=build.rs");
    println!(
        "cargo:rustc-env=ONECAT_SOURCE_COMMIT={}",
        source_commit().unwrap_or_default()
    );
}
