// SPDX-License-Identifier: LicenseRef-MITNC-1.0
//! Read-only structural compatibility checks for a future staged weight refresh.
//!
//! This is intentionally NOT permission to replace active weights. The caller must
//! separately validate tokenizer/config/sidecar identity, payload integrity, immutable
//! staging identity, rank agreement, cache generation, and rollback before publishing.
use crate::OnecwFile;
use anyhow::{Result, ensure};
use std::{
    collections::BTreeMap,
    fs::{self, Metadata},
    os::unix::fs::{FileExt, MetadataExt},
    path::{Path, PathBuf},
};

use crate::{OnecwHeader, OnecwManifest, OnecwTensorMeta, WeightArena};

fn by_name(manifest: &OnecwManifest) -> Result<BTreeMap<&str, &OnecwTensorMeta>> {
    let mut by_name = BTreeMap::new();
    for tensor in &manifest.tensors {
        ensure!(
            !tensor.name.is_empty() && tensor.nbytes > 0,
            "invalid tensor entry"
        );
        ensure!(
            tensor
                .offset
                .checked_add(tensor.nbytes)
                .is_some_and(|end| end <= manifest.arena_bytes),
            "tensor extent exceeds arena: {}",
            tensor.name
        );
        ensure!(
            tensor.global_scale.is_finite(),
            "non-finite tensor scale: {}",
            tensor.name
        );
        ensure!(
            by_name.insert(tensor.name.as_str(), tensor).is_none(),
            "duplicate tensor name: {}",
            tensor.name
        );
    }
    ensure!(!by_name.is_empty(), "empty tensor manifest");
    Ok(by_name)
}

fn compare_rank_layout(
    old_header: &OnecwHeader,
    old: &OnecwManifest,
    new_header: &OnecwHeader,
    new: &OnecwManifest,
) -> Result<()> {
    ensure!(
        (
            old_header.version,
            old_header.rank,
            old_header.world_size,
            old_header.tp_size,
            old_header.pp_size,
            old_header.flags,
            old_header.reserved,
            old_header.data_bytes
        ) == (
            new_header.version,
            new_header.rank,
            new_header.world_size,
            new_header.tp_size,
            new_header.pp_size,
            new_header.flags,
            new_header.reserved,
            new_header.data_bytes
        ),
        "incompatible rank header, topology, payload extent or flags"
    );
    for (h, m) in [(old_header, old), (new_header, new)] {
        ensure!(
            (h.rank, h.world_size, h.tp_size, h.pp_size, h.data_bytes)
                == (m.rank, m.world_size, m.tp_size, m.pp_size, m.data_bytes),
            "header/manifest rank or payload extent mismatch"
        );
    }
    ensure!(
        old.format == new.format
            && old.model_arch == new.model_arch
            && old.arena_bytes == new.arena_bytes
            && old.replicated_bytes == new.replicated_bytes
            && old.file_data_offset_in_arena == new.file_data_offset_in_arena,
        "incompatible model architecture or arena layout"
    );
    let a = by_name(old)?;
    let b = by_name(new)?;
    ensure!(a.len() == b.len(), "tensor inventory differs");
    for (name, before) in a {
        let after = b
            .get(name)
            .ok_or_else(|| anyhow::anyhow!("missing tensor: {name}"))?;
        ensure!(
            before.offset == after.offset
                && before.nbytes == after.nbytes
                && before.dtype == after.dtype
                && before.layout == after.layout
                && before.shape == after.shape
                && before.replicated == after.replicated
                && before.global_scale.to_bits() == after.global_scale.to_bits(),
            "incompatible tensor metadata: {name}"
        );
    }
    // Payload hashes are deliberately NOT compared: new weights are expected to differ.
    // This check alone never attests their integrity or continued immutable identity.
    Ok(())
}

/// Validates compatible topology and tensor/arena layouts for all local TP shards.
/// This is a read-only structural preflight; neither pack is written or GPU-loaded.
pub fn validate_refresh_layout(active: &Path, candidate: &Path, tp: usize) -> Result<()> {
    ensure!(tp > 0, "invalid tensor parallel size");
    WeightArena::validate_pack(active, tp, 1, 0)?;
    WeightArena::validate_pack(candidate, tp, 1, 0)?;
    for rank in 0..tp {
        let old = OnecwFile::open(&WeightArena::rank_file_path(active, rank))?;
        let new = OnecwFile::open(&WeightArena::rank_file_path(candidate, rank))?;
        compare_rank_layout(old.header(), old.manifest(), new.header(), new.manifest())?;
        // PLE table addressing is data in the rank pack, not just a tensor shape.
        // Reuse the actual same immutable table and mapping metadata, so the
        // canonical-path PLE mmap/prefetch cache cannot point at a different source.
        for t in &old.manifest().tensors {
            let is_ple_control = [
                ".ple.meta_i64",
                ".ple.table_path_utf8",
                ".ple.layer_multipliers",
                ".ple.ngram_heads_offsets",
                ".ple.ngram_heads_vocab_sizes",
                ".ple.weight_scale",
            ]
            .iter()
            .any(|suffix| t.name.ends_with(suffix));
            if is_ple_control {
                ensure!(t.nbytes <= 65536, "invalid PLE control metadata size");
                let before = old.read_tensor_bytes(&t.name)?;
                let after = new.read_tensor_bytes(&t.name)?;
                ensure!(before == after, "PLE control metadata differs: {}", t.name);
                if t.name.ends_with(".ple.table_path_utf8")
                    && let Some(bytes) = before
                {
                    let table = std::str::from_utf8(&bytes)?;
                    let a = crate::resolve_local_ple_sidecar_path(active, table)?.canonicalize()?;
                    let b =
                        crate::resolve_local_ple_sidecar_path(candidate, table)?.canonicalize()?;
                    ensure!(
                        a == b && a.is_file(),
                        "PLE table must resolve to the same canonical regular file"
                    );
                }
            }
        }
    }
    Ok(())
}

// This intentionally requires administrator-managed, immutable flat pack directories.
// Stamps detect accidental replacement or modification, not a hostile filesystem.
#[derive(Debug, Clone, PartialEq, Eq)]
struct FileStamp {
    device: u64,
    inode: u64,
    bytes: u64,
    mtime: (i64, i64),
    ctime: (i64, i64),
}

impl FileStamp {
    fn from_meta(m: &Metadata) -> Self {
        Self {
            device: m.dev(),
            inode: m.ino(),
            bytes: m.len(),
            mtime: (m.mtime(), m.mtime_nsec()),
            ctime: (m.ctime(), m.ctime_nsec()),
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct EntryStamp {
    file: FileStamp,
    // Only non-rank aliases may be symlinks. Pin both the link itself and its resolved target.
    link: Option<(FileStamp, PathBuf)>,
}

fn inventory(dir: &Path) -> Result<BTreeMap<PathBuf, EntryStamp>> {
    ensure!(
        fs::symlink_metadata(dir)?.is_dir(),
        "pack must be a real directory"
    );
    let mut result = BTreeMap::new();
    for entry in fs::read_dir(dir)? {
        let entry = entry?;
        let path = entry.path();
        let local = fs::symlink_metadata(&path)?;
        let (target, link) = if local.is_symlink() {
            let resolved = fs::canonicalize(&path)?;
            let target = fs::metadata(&resolved)?;
            (target, Some((FileStamp::from_meta(&local), resolved)))
        } else {
            (local, None)
        };
        ensure!(target.is_file(), "refresh requires flat regular-file packs");
        result.insert(
            PathBuf::from(entry.file_name()),
            EntryStamp {
                file: FileStamp::from_meta(&target),
                link,
            },
        );
    }
    Ok(result)
}

/// A bounded preflight receipt; no GPU state or active generation has changed.
/// Stage only explicitly configured trusted pack paths. All non-rank files must
/// be identical shared regular-file targets (hard links or trusted sidecar symlinks), so tokenizer/config/sidecars cannot
/// silently change. External model sources must remain unchanged by the caller.
#[derive(Debug)]
pub struct PreparedRefresh {
    active: PathBuf,
    candidate: PathBuf,
    old_files: BTreeMap<PathBuf, EntryStamp>,
    new_files: BTreeMap<PathBuf, EntryStamp>,
    /// Bytes of candidate rank files streamed during full-file SHA-256 verification.
    pub verified_file_bytes: u64,
    tp: usize,
}

impl PreparedRefresh {
    pub fn active(&self) -> &Path {
        &self.active
    }
    pub fn tp(&self) -> usize {
        self.tp
    }

    pub fn candidate(&self) -> &Path {
        &self.candidate
    }

    /// Recheck immediately before draining/activating. This does not replace
    /// the trusted immutable-storage requirement or the loader's own checks.
    pub fn recheck_active(&self) -> Result<()> {
        ensure!(
            inventory(&self.active)? == self.old_files,
            "active pack changed after preparation"
        );
        Ok(())
    }

    pub fn recheck(&self) -> Result<()> {
        self.recheck_active()?;
        ensure!(
            inventory(&self.candidate)? == self.new_files,
            "candidate pack changed after preparation"
        );
        Ok(())
    }
}

/// Validate and sequentially read candidate rank files while the old engine
/// can still serve. The administrator supplies one trusted SHA-256 digest per
/// finished immutable rank file, since the standard Qwen packer omits many FNV
/// tensor checksums. The byte budget bounds the full-file verification pass;
/// no cache residency guarantee is made.
pub fn prepare_refresh_sha256(
    active: &Path,
    candidate: &Path,
    tp: usize,
    budget: u64,
    expected: &[[u8; 32]],
) -> Result<PreparedRefresh> {
    ensure!(
        tp > 0 && expected.len() == tp,
        "exactly one trusted SHA-256 digest is required per rank"
    );
    let active = active.canonicalize()?;
    let candidate = candidate.canonicalize()?;
    ensure!(active != candidate, "candidate is the active pack");
    let old_files = inventory(&active)?;
    let new_files = inventory(&candidate)?;
    ensure!(
        old_files.keys().eq(new_files.keys()),
        "pack file inventory differs"
    );
    let rank_names: Vec<_> = (0..tp)
        .map(|r| PathBuf::from(format!("rank{r}.1cw")))
        .collect();
    for (name, old) in &old_files {
        if rank_names.contains(name) {
            ensure!(
                old.link.is_none() && new_files[name].link.is_none(),
                "rank shards cannot be symlinks"
            );
        } else {
            ensure!(
                new_files.get(name).is_some_and(|new| new.file == old.file),
                "non-rank file must be the same immutable inode: {}",
                name.display()
            );
        }
    }
    validate_refresh_layout(&active, &candidate, tp)?;

    let mut total = 0u64;
    for name in &rank_names {
        total = total
            .checked_add(
                new_files
                    .get(name)
                    .ok_or_else(|| anyhow::anyhow!("missing candidate rank file"))?
                    .file
                    .bytes,
            )
            .ok_or_else(|| anyhow::anyhow!("candidate size overflow"))?;
    }
    ensure!(total <= budget, "candidate exceeds preparation I/O budget");

    let mut buf = vec![0u8; 1024 * 1024];
    for (rank, name) in rank_names.iter().enumerate() {
        let file = fs::File::open(candidate.join(name))?;
        let stamp = &new_files[name].file;
        ensure!(
            FileStamp::from_meta(&file.metadata()?) == *stamp,
            "candidate file changed"
        );
        let mut digest = ring::digest::Context::new(&ring::digest::SHA256);
        let mut offset = 0;
        while offset < stamp.bytes {
            let len = (stamp.bytes - offset).min(buf.len() as u64) as usize;
            file.read_exact_at(&mut buf[..len], offset)?;
            digest.update(&buf[..len]);
            offset += len as u64;
        }
        ensure!(
            digest.finish().as_ref() == expected[rank],
            "candidate rank {rank} SHA-256 mismatch"
        );
        ensure!(
            FileStamp::from_meta(&file.metadata()?) == *stamp,
            "candidate changed while reading"
        );
    }

    let prepared = PreparedRefresh {
        active,
        candidate,
        old_files,
        new_files,
        verified_file_bytes: total,
        tp,
    };
    prepared.recheck()?;
    Ok(prepared)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{ONECW_HEADER_BYTES, ONECW_MAGIC, ONECW_VERSION};
    fn fixture() -> (OnecwHeader, OnecwManifest) {
        let h = OnecwHeader {
            magic: ONECW_MAGIC,
            version: ONECW_VERSION,
            header_bytes: ONECW_HEADER_BYTES,
            manifest_offset: 80,
            manifest_bytes: 1,
            data_offset: 4096,
            data_bytes: 256,
            manifest_fnv64: 1,
            rank: 0,
            world_size: 1,
            tp_size: 1,
            pp_size: 1,
            flags: 0,
            reserved: 0,
        };
        let m = OnecwManifest {
            format: "1cw".into(),
            model_arch: "test".into(),
            rank: 0,
            world_size: 1,
            tp_size: 1,
            pp_size: 1,
            arena_bytes: 256,
            replicated_bytes: 0,
            file_data_offset_in_arena: 0,
            data_bytes: 256,
            tensors: vec![OnecwTensorMeta {
                name: "weight".into(),
                offset: 0,
                nbytes: 256,
                dtype: "fp16".into(),
                layout: "row_major".into(),
                shape: vec![16, 8],
                replicated: false,
                fnv64: 1,
                global_scale: 1.0,
            }],
        };
        (h, m)
    }
    #[test]
    fn changed_payload_and_manifest_hash_are_not_layout_mismatches() {
        let (h0, m0) = fixture();
        let (mut h1, mut m1) = fixture();
        h1.manifest_fnv64 = 99;
        m1.tensors[0].fnv64 = 42;
        assert!(compare_rank_layout(&h0, &m0, &h1, &m1).is_ok());
    }
    #[test]
    fn mismatched_quant_layout_shape_scale_topology_and_arena_fail_closed() {
        let (h, m) = fixture();
        for change in 0..7 {
            let (mut x, mut y) = fixture();
            match change {
                0 => y.tensors[0].shape = vec![8, 16],
                1 => y.tensors[0].dtype = "bf16".into(),
                2 => y.tensors[0].layout = "fp8_qpn8".into(),
                3 => y.tensors[0].global_scale = 2.0,
                4 => x.flags = 1,
                5 => y.arena_bytes += 256,
                _ => y.rank = 1,
            }
            assert!(
                compare_rank_layout(&h, &m, &x, &y).is_err(),
                "change {change}"
            );
        }
    }
    #[test]
    fn duplicate_names_invalid_extents_and_nonfinite_scale_rejected() {
        let (h, m) = fixture();
        for change in 0..3 {
            let (_, mut y) = fixture();
            match change {
                0 => y.tensors.push(y.tensors[0].clone()),
                1 => y.tensors[0].offset = u64::MAX,
                _ => y.tensors[0].global_scale = f32::NAN,
            }
            assert!(compare_rank_layout(&h, &m, &h, &y).is_err());
        }
    }
    struct TempDir(PathBuf);
    impl TempDir {
        fn new() -> Self {
            use std::sync::atomic::{AtomicU64, Ordering};
            static NEXT: AtomicU64 = AtomicU64::new(0);
            let path = std::env::temp_dir().join(format!(
                "onecat_refresh_{}_{}",
                std::process::id(),
                NEXT.fetch_add(1, Ordering::Relaxed)
            ));
            fs::create_dir(&path).unwrap();
            Self(path)
        }
    }
    impl Drop for TempDir {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.0);
        }
    }

    fn make_pack(dir: &Path, value: u8, checksums: bool) {
        fs::create_dir(dir).unwrap();
        for rank in 0..2 {
            let path = WeightArena::rank_file_path(dir, rank);
            let mut w =
                crate::OnecwWriter::create(&path, rank as u32, 2, 2, 1, "Qwen4Moe", true, false)
                    .unwrap();
            let replicated = [value; 256];
            w.add_tensor(
                "norm",
                if rank == 0 { Some(&replicated) } else { None },
                "fp16",
                "row_major",
                vec![128],
                256,
                true,
                1.0,
                rank == 0 && checksums,
            )
            .unwrap();
            w.finish_replicated_phase().unwrap();
            w.add_tensor(
                "weight",
                Some(&[value + 1; 256]),
                "fp16",
                "row_major",
                vec![128],
                256,
                false,
                1.0,
                checksums,
            )
            .unwrap();
            w.finish().unwrap();
        }
    }

    #[test]
    fn prepares_two_rank_candidate_and_rejects_changed_sidecars_or_rank() {
        let tmp = TempDir::new();
        let a = tmp.0.join("a");
        let b = tmp.0.join("b");
        make_pack(&a, 1, true);
        make_pack(&b, 2, true);
        fs::write(a.join("tokenizer.json"), b"immutable tokenizer").unwrap();
        fs::hard_link(a.join("tokenizer.json"), b.join("tokenizer.json")).unwrap();
        let digests = test_file_digests(&b);
        let receipt = prepare_refresh_sha256(&a, &b, 2, u64::MAX, &digests).unwrap();
        assert!(receipt.verified_file_bytes > 0);
        assert_eq!(receipt.candidate(), b);
        receipt.recheck().unwrap();
        assert!(
            prepare_refresh_sha256(&a, &b, 2, receipt.verified_file_bytes - 1, &digests).is_err()
        );
        fs::write(b.join("tokenizer.json"), b"changed tokenizer").unwrap();
        assert!(receipt.recheck().is_err());

        // A separate copy is not accepted, even when it happens to have equal bytes.
        fs::remove_file(b.join("tokenizer.json")).unwrap();
        fs::copy(a.join("tokenizer.json"), b.join("tokenizer.json")).unwrap();
        assert!(prepare_refresh_sha256(&a, &b, 2, u64::MAX, &digests).is_err());
    }

    #[test]
    fn refuses_corrupt_payload_before_activation() {
        let tmp = TempDir::new();
        let a = tmp.0.join("a");
        let b = tmp.0.join("b");
        make_pack(&a, 1, true);
        make_pack(&b, 2, true);
        let digests = test_file_digests(&b);
        let receipt = prepare_refresh_sha256(&a, &b, 2, u64::MAX, &digests).unwrap();
        let path = WeightArena::rank_file_path(&b, 0);
        let (_, h, _) = OnecwFile::read_metadata(&path).unwrap();
        let file = fs::OpenOptions::new().write(true).open(path).unwrap();
        file.write_all_at(&[123], h.data_offset).unwrap();
        assert!(receipt.recheck().is_err());
        assert!(prepare_refresh_sha256(&a, &b, 2, u64::MAX, &digests).is_err());
    }
    fn test_file_digests(dir: &Path) -> [[u8; 32]; 2] {
        std::array::from_fn(|r| {
            let bytes = fs::read(WeightArena::rank_file_path(dir, r)).unwrap();
            ring::digest::digest(&ring::digest::SHA256, &bytes)
                .as_ref()
                .try_into()
                .unwrap()
        })
    }

    #[test]
    fn sha256_supports_unhashed_qwen_pack_and_shared_ple_symlink() {
        let tmp = TempDir::new();
        let a = tmp.0.join("a");
        let b = tmp.0.join("b");
        make_pack(&a, 1, false);
        make_pack(&b, 2, false);
        let table = tmp.0.join("optane-ple.bin");
        fs::write(&table, b"shared table").unwrap();
        std::os::unix::fs::symlink(&table, a.join("ple_ngram_fp8.bin")).unwrap();
        std::os::unix::fs::symlink(&table, b.join("ple_ngram_fp8.bin")).unwrap();
        let digests = test_file_digests(&b);
        let receipt = prepare_refresh_sha256(&a, &b, 2, u64::MAX, &digests).unwrap();
        assert!(receipt.verified_file_bytes > 0);
        receipt.recheck().unwrap();
        assert!(
            prepare_refresh_sha256(&a, &b, 2, receipt.verified_file_bytes - 1, &digests).is_err()
        );
        let mut wrong = digests;
        wrong[1][0] ^= 1;
        assert!(prepare_refresh_sha256(&a, &b, 2, u64::MAX, &wrong).is_err());
        // A changed symlink is rejected even if its target has identical content.
        let other = tmp.0.join("other.bin");
        fs::copy(&table, &other).unwrap();
        fs::remove_file(b.join("ple_ngram_fp8.bin")).unwrap();
        std::os::unix::fs::symlink(&other, b.join("ple_ngram_fp8.bin")).unwrap();
        assert!(receipt.recheck().is_err());
        assert!(prepare_refresh_sha256(&a, &b, 2, u64::MAX, &digests).is_err());
    }
    #[test]
    fn ple_embedded_table_reference_and_row_metadata_must_match() {
        let tmp = TempDir::new();
        let a = tmp.0.join("a");
        let b = tmp.0.join("b");
        let table = tmp.0.join("shared");
        fs::write(&table, b"table").unwrap();
        let write_pack = |dir: &Path, table_name: &[u8], row: i64| {
            fs::create_dir(dir).unwrap();
            for name in ["ple.bin", "alt.bin"] {
                std::os::unix::fs::symlink(&table, dir.join(name)).unwrap();
            }
            let path = WeightArena::rank_file_path(dir, 0);
            let mut w =
                crate::OnecwWriter::create(&path, 0, 1, 1, 1, "Qwen4Moe", true, false).unwrap();
            w.add_tensor(
                "layers.0.ple.table_path_utf8",
                Some(table_name),
                "uint8",
                "row_major",
                vec![7],
                7,
                true,
                1.0,
                false,
            )
            .unwrap();
            w.add_tensor(
                "layers.0.ple.meta_i64",
                Some(&row.to_le_bytes()),
                "int64",
                "row_major",
                vec![1],
                8,
                true,
                1.0,
                false,
            )
            .unwrap();
            w.finish_replicated_phase().unwrap();
            w.finish().unwrap();
        };
        write_pack(&a, b"ple.bin", 1);
        write_pack(&b, b"alt.bin", 1);
        assert!(validate_refresh_layout(&a, &b, 1).is_err());
        let c = tmp.0.join("c");
        write_pack(&c, b"ple.bin", 2);
        assert!(validate_refresh_layout(&a, &c, 1).is_err());
        let d = tmp.0.join("d");
        write_pack(&d, b"ple.bin", 1);
        validate_refresh_layout(&a, &d, 1).unwrap();
    }
}
