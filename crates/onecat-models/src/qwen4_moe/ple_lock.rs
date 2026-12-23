// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// 1Cat-vLLM 2.0.0 — One mapping of the PLE table for all ranks, locked in RAM once it is warm.

use std::fs;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex, PoisonError, Weak};
use std::thread;
use std::time::{Duration, Instant};

use onecat_ops::host::available_bound_ram_bytes;
use onecat_ops::mem::MmapReadOnly;
use tracing::info;

use super::ple_prefetch::ple_prefetch_active;

const POLL: Duration = Duration::from_millis(200);

/// Tables that are mapped now, by their canonical path.
static TABLES: Mutex<Vec<(PathBuf, Weak<MmapReadOnly>)>> = Mutex::new(Vec::new());

/// Maps the table, or returns the mapping another rank has: its pages are mapped, and locked, once.
pub(super) fn open_shared_table(path: &Path) -> anyhow::Result<Arc<MmapReadOnly>> {
    let key = fs::canonicalize(path).unwrap_or_else(|_| path.to_path_buf());
    let mut tables = TABLES.lock().unwrap_or_else(PoisonError::into_inner);
    tables.retain(|(_, table)| table.strong_count() > 0);
    let known = tables.iter().find(|(k, _)| *k == key);
    if let Some(table) = known.and_then(|(_, table)| table.upgrade()) {
        return Ok(table);
    }
    let table = Arc::new(MmapReadOnly::open_random(path)?);
    tables.push((key, Arc::downgrade(&table)));
    Ok(table)
}

/// Locks the table in RAM once its warm-up is over, on a thread of its own.
///
/// Page cache is the first thing the kernel takes back when a socket's memory runs short, for the
/// model's own weights, a pinned KV pool or another engine, and the warm-up does not run again. A
/// row that is gone then costs a disk read in the middle of a step, and every token looks up 16.
pub(super) fn lock_table_when_warm(path: &Path, table: &Arc<MmapReadOnly>) {
    let (path, table) = (path.to_path_buf(), Arc::downgrade(table));
    let _ = thread::Builder::new()
        .name("onecat-ple-lock".to_string())
        .spawn(move || {
            while ple_prefetch_active() {
                if table.strong_count() == 0 {
                    return;
                }
                thread::sleep(POLL);
            }
            if let Some(table) = table.upgrade() {
                lock_table(&path, &table);
            }
        });
}

fn lock_table(path: &Path, table: &MmapReadOnly) {
    let len = table.len() as u64;
    // The table's own pages count as available; a quarter of its size stays for the rest.
    let room = available_bound_ram_bytes().is_none_or(|avail| avail >= len + len / 4);
    if !room {
        info!(table = %path.display(), "the PLE table stays unlocked: not enough free host RAM");
        return;
    }
    let t0 = Instant::now();
    match fs::File::open(path).and_then(|file| table.lock_in_ram(&file)) {
        Ok(()) => info!(
            table = %path.display(),
            gb = format_args!("{:.2}", len as f64 / 1e9),
            elapsed_s = format_args!("{:.2}", t0.elapsed().as_secs_f64()),
            "locked the PLE table in RAM"
        ),
        Err(err) => info!(
            table = %path.display(),
            %err,
            "the PLE table stays unlocked, so the kernel may drop parts of it: raise the memlock limit (docker run --ulimit memlock=-1)"
        ),
    }
}

#[cfg(test)]
#[cfg(target_os = "linux")]
mod tests {
    use super::*;

    #[test]
    fn a_warm_table_is_mapped_once_and_locked() {
        let name = format!("onecat_ple_lock_{}.bin", std::process::id());
        let path = std::env::temp_dir().join(name);
        fs::write(&path, vec![0x42u8; 256 * 1024]).unwrap();
        let table = open_shared_table(&path).unwrap();
        assert!(Arc::ptr_eq(&table, &open_shared_table(&path).unwrap()));
        assert_eq!(table.locked_bytes(), 0);

        lock_table_when_warm(&path, &table);
        let deadline = Instant::now() + Duration::from_secs(20);
        while table.locked_bytes() != 256 * 1024 && Instant::now() < deadline {
            thread::sleep(Duration::from_millis(20));
        }
        assert_eq!(table.locked_bytes(), 256 * 1024);

        // A mapping nobody uses any more is not handed out again.
        while Arc::strong_count(&table) > 1 && Instant::now() < deadline {
            thread::sleep(Duration::from_millis(20));
        }
        drop(table);
        assert_eq!(open_shared_table(&path).unwrap().locked_bytes(), 0);
        let _ = fs::remove_file(&path);
    }
}
