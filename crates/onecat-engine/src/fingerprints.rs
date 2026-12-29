// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors

//! Process-wide file digests, initialized after the engine has loaded the GPU plugin.

#[derive(Default)]
pub struct Fingerprints {
    pub binary: Option<String>,
    pub backend: Option<String>,
}

impl crate::OnecatEngine {
    pub fn fingerprints(&self) -> &'static Fingerprints {
        static FILES: std::sync::OnceLock<Fingerprints> = std::sync::OnceLock::new();
        FILES.get_or_init(|| {
            #[cfg(target_os = "linux")]
            return Fingerprints {
                binary: std::fs::File::open("/proc/self/exe").ok().and_then(sha256),
                backend: onecat_ops::runtime::loaded_backend_file().and_then(sha256),
            };
            #[cfg(not(target_os = "linux"))]
            Fingerprints::default()
        })
    }
}

#[cfg(target_os = "linux")]
fn sha256(mut file: std::fs::File) -> Option<String> {
    use ring::digest::{Context, SHA256};
    use std::io::Read;
    let before = file.metadata().ok()?;
    let mut hash = Context::new(&SHA256);
    let mut buf = [0u8; 65536];
    loop {
        let n = file.read(&mut buf).ok()?;
        if n == 0 {
            break;
        }
        hash.update(buf.get(..n)?);
    }
    let after = file.metadata().ok()?;
    if before.len() != after.len() || before.modified().ok()? != after.modified().ok()? {
        return None;
    }
    Some(
        hash.finish()
            .as_ref()
            .iter()
            .map(|b| format!("{b:02x}"))
            .collect(),
    )
}

#[cfg(all(test, target_os = "linux"))]
#[test]
fn executable_matches_independent_checksum_and_read_errors_are_omitted() -> anyhow::Result<()> {
    let expected = std::process::Command::new("sha256sum")
        .arg(std::env::current_exe()?)
        .output()?;
    assert!(expected.status.success());
    let hash = sha256(std::fs::File::open("/proc/self/exe")?);
    assert_eq!(
        hash.as_deref(),
        std::str::from_utf8(&expected.stdout)?
            .split_whitespace()
            .next()
    );
    assert!(sha256(std::fs::File::open(".")?).is_none());
    Ok(())
}
