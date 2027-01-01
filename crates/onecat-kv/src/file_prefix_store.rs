// SPDX-License-Identifier: LicenseRef-MITNC-1.0
//! Private, restartable storage for complete tensor-parallel cache records.
//!
//! One record contains every rank of one KV block or of its boundary state.
//! The caller supplies a fingerprint of the exact pack, layout, adapter and
//! token-prefix identity. Slot numbers and process-local device handles are
//! deliberately not part of the format. A missing or damaged rank is a miss.
use std::collections::{BTreeMap, BTreeSet};
use std::fs::{self, DirBuilder, File, OpenOptions};
use std::io::{self, BufReader, BufWriter, Read, Write};
use std::os::unix::fs::{DirBuilderExt, MetadataExt, OpenOptionsExt, PermissionsExt};
use std::path::{Path, PathBuf};
use std::time::SystemTime;

const MAGIC: &[u8; 8] = b"1CATL3\x01\0";
const HEADER: usize = 8 + 32 + 32 + 1 + 2;
const MAX_RANKS: usize = 256;
const LOCK: &str = "writer.lock";
const STAGING: &str = "record.partial";

/// An explicit operator choice; a virtual disk's model or rotational bit is not proof.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub enum IoProfile {
    #[default]
    Ssd,
    Optane,
}
impl IoProfile {
    pub(crate) fn buffer_bytes(self) -> usize {
        if self == Self::Optane {
            8 << 10
        } else {
            128 << 10
        }
    }
    pub(crate) fn batch_records(self) -> usize {
        if self == Self::Optane { 1 } else { 16 }
    }
}
pub(crate) struct BatchRecord<'a> {
    pub key: [u8; 32],
    pub kind: Payload,
    pub ranks: Vec<&'a [u8]>,
}
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum Payload {
    Kv,
    Boundary,
}
impl Payload {
    fn byte(self) -> u8 {
        if self == Self::Kv { 0 } else { 1 }
    }
}

#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
struct Key([u8; 32], [u8; 32], Payload);
impl Key {
    fn name(self) -> String {
        use std::fmt::Write;
        let mut name = String::with_capacity(135);
        name.push_str("blk-");
        for b in self.0.iter().chain(&self.1) {
            let _ = write!(name, "{b:02x}");
        }
        name.push(if self.2 == Payload::Kv { 'k' } else { 's' });
        name
    }
    fn parse(name: &str) -> Option<Self> {
        let name = name.strip_prefix("blk-")?;
        if name.len() != 129 || !name.is_ascii() {
            return None;
        }
        let kind = match name.as_bytes()[128] {
            b'k' => Payload::Kv,
            b's' => Payload::Boundary,
            _ => return None,
        };
        let mut bytes = [0; 64];
        for (i, dst) in bytes.iter_mut().enumerate() {
            *dst = u8::from_str_radix(&name[2 * i..2 * i + 2], 16).ok()?;
        }
        let key = Self(
            bytes[..32].try_into().ok()?,
            bytes[32..].try_into().ok()?,
            kind,
        );
        (key.name().as_bytes()[4..] == *name.as_bytes()).then_some(key)
    }
}

#[derive(Default, Debug, Clone, Copy)]
pub struct IoCounts {
    /// Completed rename + sync, never planning events.
    pub writes: u64,
    pub bytes_written: u64,
    pub commit_batches: u64,
    pub max_batch_records: u64,
    /// Whole records verified and returned, not prefix admissions or GPU restores.
    pub reads: u64,
    pub bytes_read: u64,
    pub misses: u64,
    pub rejected: u64,
}

struct Entry {
    bytes: u64,
    used: u64,
}

/// One exclusive writer per directory; budget includes all formats/namespaces
/// owned by this store and the staging record. Unrelated files are never removed.
pub struct FilePrefixStore {
    dir: PathBuf,
    _lock: File,
    capacity: u64,
    used_bytes: u64,
    tick: u64,
    namespace: [u8; 32],
    kv_sizes: Vec<usize>,
    state_sizes: Vec<usize>,
    entries: BTreeMap<Key, Entry>,
    oldest: BTreeSet<(u64, Key)>,
    stats: IoCounts,
    pub(crate) profile: IoProfile,
    faulted: bool,
}

fn invalid(s: &'static str) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, s)
}
fn record_bytes(sizes: &[usize]) -> Option<u64> {
    sizes.iter().try_fold(HEADER as u64, |total, &n| {
        total.checked_add(12)?.checked_add(n.try_into().ok()?)
    })
}

// CRC32C for accidental media damage. This is not authentication: the directory
// is private to one trusted service account.
const CRC: [u32; 256] = {
    let mut table = [0; 256];
    let mut i = 0;
    while i < 256 {
        let mut r = i as u32;
        let mut j = 0;
        while j < 8 {
            r = (r >> 1) ^ (0x82f63b78 & (0u32.wrapping_sub(r & 1)));
            j += 1;
        }
        table[i] = r;
        i += 1;
    }
    table
};
fn crc(bytes: &[u8]) -> u32 {
    !bytes
        .iter()
        .fold(!0u32, |x, &b| (x >> 8) ^ CRC[((x as u8) ^ b) as usize])
}
fn private_file(path: &Path) -> io::Result<()> {
    let m = fs::symlink_metadata(path)?;
    if !m.file_type().is_file() || m.permissions().mode() & 0o077 != 0 || m.nlink() != 1 {
        return Err(invalid("expected a private, non-linked regular cache file"));
    }
    Ok(())
}

impl FilePrefixStore {
    /// `parent` is an operator-provisioned mount. Refuse a missing parent so a
    /// nonexistent path is not created. An existing empty mountpoint is still a directory;
    /// require the intended filesystem with the service manager.
    pub fn open(
        parent: &Path,
        capacity: u64,
        namespace: [u8; 32],
        kv_sizes: Vec<usize>,
        state_sizes: Vec<usize>,
    ) -> io::Result<Self> {
        if capacity == 0
            || kv_sizes.is_empty()
            || kv_sizes.len() > MAX_RANKS
            || kv_sizes.len() != state_sizes.len()
            || kv_sizes.contains(&0)
        {
            return Err(invalid("invalid prefix cache capacity or rank layout"));
        }
        let parent_meta = fs::symlink_metadata(parent)?;
        // Linux runtime: verify the cache hierarchy belongs to this service (or a
        // root-provisioned volume); mode bits alone do not establish ownership.
        let effective_uid = fs::metadata("/proc/self")?.uid();
        if !parent_meta.is_dir()
            || parent_meta.mode() & 0o022 != 0
            || (parent_meta.uid() != 0 && parent_meta.uid() != effective_uid)
        {
            return Err(invalid(
                "cache parent must be a trusted non-writable-by-others directory",
            ));
        }
        let dir = parent.join("onecat-prefix-v1");
        match DirBuilder::new().mode(0o700).create(&dir) {
            Ok(()) => {}
            Err(e) if e.kind() == io::ErrorKind::AlreadyExists => {}
            Err(e) => return Err(e),
        }
        let meta = fs::symlink_metadata(&dir)?;
        if !meta.is_dir() || meta.uid() != effective_uid || meta.permissions().mode() & 0o077 != 0 {
            return Err(invalid("cache directory is not private"));
        }
        let lp = dir.join(LOCK);
        let lock = match OpenOptions::new()
            .read(true)
            .write(true)
            .create_new(true)
            .mode(0o600)
            .open(&lp)
        {
            Ok(f) => f,
            Err(e) if e.kind() == io::ErrorKind::AlreadyExists => {
                private_file(&lp)?;
                OpenOptions::new().read(true).write(true).open(&lp)?
            }
            Err(e) => return Err(e),
        };
        lock.try_lock().map_err(io::Error::from)?;
        let stage = dir.join(STAGING);
        if fs::symlink_metadata(&stage).is_ok() {
            private_file(&stage)?;
            fs::remove_file(stage)?;
        }
        let mut entries = Vec::new();
        let mut used_bytes = 0u64;
        for ent in fs::read_dir(&dir)? {
            let ent = ent?;
            let Some(key) = ent.file_name().to_str().and_then(Key::parse) else {
                continue;
            };
            private_file(&ent.path())?;
            let meta = ent.metadata()?;
            used_bytes = used_bytes
                .checked_add(meta.len())
                .ok_or_else(|| invalid("cache size overflow"))?;
            entries.push((
                meta.modified().unwrap_or(SystemTime::UNIX_EPOCH),
                key,
                meta.len(),
            ));
        }
        entries.sort_unstable_by_key(|x| (x.0, x.1));
        let tick = entries.len() as u64;
        let entries: BTreeMap<Key, Entry> = entries
            .into_iter()
            .enumerate()
            .map(|(i, (_, key, bytes))| {
                (
                    key,
                    Entry {
                        bytes,
                        used: i as u64,
                    },
                )
            })
            .collect();
        let mut store = Self {
            dir,
            _lock: lock,
            capacity,
            used_bytes,
            tick,
            namespace,
            kv_sizes,
            state_sizes,
            oldest: entries.iter().map(|(&k, e)| (e.used, k)).collect(),
            entries,
            stats: IoCounts::default(),
            profile: IoProfile::default(),
            faulted: false,
        };
        store.make_room(0)?;
        Ok(store)
    }
    pub fn contains(&self, prefix: [u8; 32], p: Payload) -> bool {
        !self.faulted && self.entries.contains_key(&Key(self.namespace, prefix, p))
    }
    pub fn counts(&self) -> IoCounts {
        self.stats
    }
    pub fn used_bytes(&self) -> u64 {
        self.used_bytes
    }
    fn sizes(&self, p: Payload) -> &[usize] {
        if p == Payload::Kv {
            &self.kv_sizes
        } else {
            &self.state_sizes
        }
    }
    fn touch(&mut self, key: Key) {
        self.tick = self.tick.saturating_add(1);
        if let Some(e) = self.entries.get_mut(&key) {
            self.oldest.remove(&(e.used, key));
            e.used = self.tick;
            self.oldest.insert((e.used, key));
        }
    }
    fn forget(&mut self, key: Key) -> io::Result<()> {
        match fs::remove_file(self.dir.join(key.name())) {
            Ok(()) => {}
            Err(e) if e.kind() == io::ErrorKind::NotFound => {}
            Err(e) => return Err(e),
        }
        if let Some(e) = self.entries.remove(&key) {
            self.oldest.remove(&(e.used, key));
            self.used_bytes -= e.bytes;
        }
        Ok(())
    }
    fn make_room(&mut self, bytes: u64) -> io::Result<()> {
        if bytes > self.capacity {
            return Err(invalid("record exceeds cache quota"));
        }
        while self.used_bytes > self.capacity - bytes {
            let k = self
                .oldest
                .first()
                .map(|(_, k)| *k)
                .ok_or_else(|| invalid("invalid cache accounting"))?;
            self.forget(k)?;
        }
        Ok(())
    }
    pub fn put(&mut self, prefix: [u8; 32], p: Payload, ranks: &[&[u8]]) -> io::Result<bool> {
        let rec = BatchRecord {
            key: prefix,
            kind: p,
            ranks: ranks.to_vec(),
        };
        self.put_batch(&[rec]).map(|n| n != 0)
    }
    /// Only the writer holds this store. Each data file is durable before rename.
    /// Group only the directory barrier, and never advertise non-durable writes.
    pub(crate) fn put_batch(&mut self, batch: &[BatchRecord<'_>]) -> io::Result<usize> {
        if self.faulted {
            return Err(io::Error::other(
                "cache directory barrier failed; close and reopen",
            ));
        }
        let mut published = Vec::with_capacity(batch.len());
        let mut first_error = None;
        for item in batch {
            match self.write_one(item.key, item.kind, &item.ranks) {
                Ok(Some(record)) => published.push(record),
                Ok(None) => {}
                Err(e) => {
                    first_error = Some(e);
                    break;
                }
            }
        }
        if !published.is_empty() {
            if let Err(e) = File::open(&self.dir).and_then(|d| d.sync_all()) {
                self.faulted = true;
                for &(key, _) in &published {
                    // Remove visibility even if unlink also fails. Any orphan found after
                    // restart still requires a complete checksum verification to count.
                    if let Some(ent) = self.entries.remove(&key) {
                        self.oldest.remove(&(ent.used, key));
                        self.used_bytes -= ent.bytes;
                    }
                    let _ = fs::remove_file(self.dir.join(key.name()));
                }
                return Err(e);
            }
            self.stats.commit_batches += 1;
            self.stats.max_batch_records = self.stats.max_batch_records.max(published.len() as u64);
            self.stats.writes += published.len() as u64;
            self.stats.bytes_written += published.iter().map(|(_, n)| n).sum::<u64>();
        }
        first_error.map_or(Ok(published.len()), Err)
    }
    fn write_one(
        &mut self,
        prefix: [u8; 32],
        p: Payload,
        ranks: &[&[u8]],
    ) -> io::Result<Option<(Key, u64)>> {
        let sizes = self.sizes(p);
        if sizes.len() != ranks.len()
            || sizes.iter().zip(ranks).any(|(&n, r)| n != r.len())
            || ranks.iter().all(|r| r.is_empty())
        {
            return Err(invalid("incomplete rank set"));
        }
        let bytes = record_bytes(sizes).ok_or_else(|| invalid("cache record length overflow"))?;
        let key = Key(self.namespace, prefix, p);
        if self.entries.contains_key(&key) {
            self.touch(key);
            return Ok(None);
        }
        self.make_room(bytes)?;
        let stage = self.dir.join(STAGING);
        let file = OpenOptions::new()
            .write(true)
            .create_new(true)
            .mode(0o600)
            .open(&stage)?;
        let mut f = BufWriter::with_capacity(self.profile.buffer_bytes(), file);
        let write = (|| {
            f.write_all(MAGIC)?;
            f.write_all(&key.0)?;
            f.write_all(&key.1)?;
            f.write_all(&[p.byte()])?;
            f.write_all(&(ranks.len() as u16).to_le_bytes())?;
            for r in ranks {
                f.write_all(&(r.len() as u64).to_le_bytes())?;
                f.write_all(&crc(r).to_le_bytes())?;
                f.write_all(r)?;
            }
            f.flush()?;
            f.get_ref().sync_all()?;
            fs::rename(&stage, self.dir.join(key.name()))?;
            Ok::<_, io::Error>(())
        })();
        if let Err(e) = write {
            let _ = fs::remove_file(stage);
            return Err(e);
        }
        self.entries.insert(
            key,
            Entry {
                bytes,
                used: self.tick,
            },
        );
        self.touch(key);
        self.used_bytes += bytes;
        Ok(Some((key, bytes)))
    }
    /// `None` means cold prefill. No caller can observe a partial restore.
    pub fn get(&mut self, prefix: [u8; 32], p: Payload) -> io::Result<Option<Vec<Vec<u8>>>> {
        let key = Key(self.namespace, prefix, p);
        if self.faulted || !self.entries.contains_key(&key) {
            self.stats.misses += 1;
            return Ok(None);
        }
        let sizes = self.sizes(p);
        let path = self.dir.join(key.name());
        let expected =
            record_bytes(sizes).ok_or_else(|| invalid("cache record length overflow"))?;
        let decoded = (|| {
            private_file(&path)?;
            let file = File::open(&path)?;
            if file.metadata()?.len() != expected || expected > self.capacity {
                return Err(invalid("invalid record length"));
            }
            let mut f =
                BufReader::with_capacity(self.profile.buffer_bytes().min(expected as usize), file);
            let mut head = [0; HEADER];
            f.read_exact(&mut head)?;
            if &head[..8] != MAGIC
                || head[8..40] != key.0
                || head[40..72] != key.1
                || head[72] != p.byte()
                || u16::from_le_bytes([head[73], head[74]]) as usize != sizes.len()
            {
                return Err(invalid("incompatible prefix record"));
            }
            let mut loaded = Vec::with_capacity(sizes.len());
            for &n in sizes {
                let mut l = [0; 8];
                let mut c = [0; 4];
                f.read_exact(&mut l)?;
                f.read_exact(&mut c)?;
                if u64::from_le_bytes(l) != n as u64 {
                    return Err(invalid("rank layout mismatch"));
                }
                let mut b = Vec::new();
                b.try_reserve_exact(n).map_err(io::Error::other)?;
                b.resize(n, 0);
                f.read_exact(&mut b)?;
                if crc(&b) != u32::from_le_bytes(c) {
                    return Err(invalid("corrupt rank bytes"));
                }
                loaded.push(b);
            }
            Ok(loaded)
        })();
        match decoded {
            Ok(r) => {
                self.touch(key);
                self.stats.reads += 1;
                self.stats.bytes_read += expected;
                Ok(Some(r))
            }
            Err(e)
                if matches!(
                    e.kind(),
                    io::ErrorKind::UnexpectedEof
                        | io::ErrorKind::InvalidData
                        | io::ErrorKind::NotFound
                ) =>
            {
                self.stats.rejected += 1;
                self.stats.misses += 1;
                self.forget(key)?;
                Ok(None)
            }
            Err(e) => Err(e),
        }
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicU64, Ordering};
    static NEXT: AtomicU64 = AtomicU64::new(0);
    struct Temp(PathBuf);
    impl Temp {
        fn new() -> Self {
            let p = std::env::temp_dir().join(format!(
                "onecat-l3-test-{}-{}",
                std::process::id(),
                NEXT.fetch_add(1, Ordering::Relaxed)
            ));
            DirBuilder::new().mode(0o700).create(&p).unwrap();
            Self(p)
        }
    }
    impl Drop for Temp {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.0);
        }
    }
    const NS: [u8; 32] = [5; 32];
    const K: [u8; 32] = [9; 32];
    fn store(t: &Temp, cap: u64) -> FilePrefixStore {
        FilePrefixStore::open(&t.0, cap, NS, vec![3, 4], vec![2, 2]).unwrap()
    }
    #[test]
    fn two_rank_kv_and_boundary_survive_restart() {
        let t = Temp::new();
        {
            let mut s = store(&t, 1000);
            assert!(s.put(K, Payload::Kv, &[b"abc", b"DEFG"]).unwrap());
            assert!(s.put(K, Payload::Boundary, &[b"ab", b"CD"]).unwrap());
            assert_eq!(s.counts().writes, 2);
            assert!(s.used_bytes() <= 1000);
        }
        let mut s = store(&t, 1000);
        assert_eq!(
            s.get(K, Payload::Kv).unwrap().unwrap(),
            [b"abc".to_vec(), b"DEFG".to_vec()]
        );
        assert_eq!(
            s.get(K, Payload::Boundary).unwrap().unwrap(),
            [b"ab", b"CD"]
        );
        assert_eq!(s.counts().reads, 2);
    }
    #[test]
    fn incomplete_input_never_published() {
        let t = Temp::new();
        let mut s = store(&t, 1000);
        assert!(s.put(K, Payload::Kv, &[b"abc"]).is_err());
        assert!(s.put(K, Payload::Kv, &[b"abc", b"wrong length"]).is_err());
        assert!(s.get(K, Payload::Kv).unwrap().is_none());
        assert_eq!(s.used_bytes(), 0);
    }
    #[test]
    fn damaged_second_rank_is_cold_not_a_partial_hit() {
        use std::io::{Seek, SeekFrom};
        let t = Temp::new();
        let mut s = store(&t, 1000);
        for how in 0..3 {
            s.put(K, Payload::Kv, &[b"abc", b"DEFG"]).unwrap();
            let p = s.dir.join(Key(NS, K, Payload::Kv).name());
            let mut f = OpenOptions::new().write(true).open(&p).unwrap();
            match how {
                0 => {
                    f.seek(SeekFrom::End(-1)).unwrap();
                    f.write_all(b"X").unwrap();
                }
                1 => f.set_len(HEADER as u64 + 1).unwrap(),
                _ => fs::remove_file(p).unwrap(),
            }
            assert!(s.get(K, Payload::Kv).unwrap().is_none());
        }
        assert_eq!(s.counts().reads, 0);
        assert_eq!(s.counts().rejected, 3);
        assert_eq!(s.used_bytes(), 0);
    }
    #[test]
    fn capacity_and_lru_apply_to_real_files() {
        let t = Temp::new();
        let size = record_bytes(&[3, 4]).unwrap();
        let mut s = store(&t, size * 2);
        for n in [1, 2] {
            s.put([n; 32], Payload::Kv, &[b"abc", b"DEFG"]).unwrap();
        }
        s.get([1; 32], Payload::Kv).unwrap();
        s.put([3; 32], Payload::Kv, &[b"abc", b"DEFG"]).unwrap();
        assert!(s.get([2; 32], Payload::Kv).unwrap().is_none());
        assert_eq!(s.used_bytes(), size * 2);
        drop(s);
        let s = store(&t, size);
        assert_eq!(s.used_bytes(), size);
        let n = fs::read_dir(s.dir)
            .unwrap()
            .filter_map(Result::ok)
            .filter(|e| e.file_name().as_encoded_bytes().starts_with(b"blk-"))
            .count();
        assert_eq!(n, 1);
    }
    #[test]
    fn foreign_layout_namespace_and_torn_stage_rejected() {
        let t = Temp::new();
        let mut s = store(&t, 1000);
        s.put(K, Payload::Kv, &[b"abc", b"DEFG"]).unwrap();
        let stage = s.dir.join(STAGING);
        OpenOptions::new()
            .write(true)
            .create_new(true)
            .mode(0o600)
            .open(&stage)
            .unwrap();
        assert!(FilePrefixStore::open(&t.0, 1000, NS, vec![3, 4], vec![2, 2]).is_err());
        drop(s);
        let mut s = FilePrefixStore::open(&t.0, 1000, [6; 32], vec![3, 4], vec![2, 2]).unwrap();
        assert!(!stage.exists());
        assert!(s.get(K, Payload::Kv).unwrap().is_none());
        drop(s);
        let mut s = FilePrefixStore::open(&t.0, 1000, NS, vec![4, 3], vec![2, 2]).unwrap();
        assert!(s.get(K, Payload::Kv).unwrap().is_none());
    }
    #[test]
    fn private_files_and_unrelated_files_untouched() {
        use std::os::unix::fs::symlink;
        let t = Temp::new();
        let mut s = store(&t, 1000);
        let unrelated = s.dir.join("other-data");
        fs::write(&unrelated, b"keep").unwrap();
        s.put(K, Payload::Kv, &[b"abc", b"DEFG"]).unwrap();
        let p = s.dir.join(Key(NS, K, Payload::Kv).name());
        assert_eq!(
            fs::metadata(&p).unwrap().permissions().mode() & 0o777,
            0o600
        );
        fs::remove_file(&p).unwrap();
        symlink(&unrelated, &p).unwrap();
        assert!(s.get(K, Payload::Kv).unwrap().is_none());
        assert_eq!(fs::read(&unrelated).unwrap(), b"keep");
    }
    #[test]
    fn media_policies_have_identical_bytes_and_checked_reads_with_distinct_barriers() {
        let inputs: Vec<_> = (0..6)
            .map(|i| BatchRecord {
                key: [i; 32],
                kind: Payload::Kv,
                ranks: vec![b"abc", b"DEFG"],
            })
            .collect();
        let mut files = Vec::new();
        for (profile, other, batches) in [
            (IoProfile::Optane, IoProfile::Ssd, 6),
            (IoProfile::Ssd, IoProfile::Optane, 1),
        ] {
            let t = Temp::new();
            let mut s = store(&t, 4096);
            s.profile = profile;
            for batch in inputs.chunks(profile.batch_records()) {
                s.put_batch(batch).unwrap();
            }
            assert_eq!(
                (
                    s.counts().writes,
                    s.counts().commit_batches,
                    s.counts().max_batch_records
                ),
                (6, batches, 6 / batches)
            );
            let path = s.dir.join(Key(NS, [2; 32], Payload::Kv).name());
            files.push(fs::read(&path).unwrap());
            drop(s);
            let mut s = store(&t, 4096);
            s.profile = other;
            assert_eq!(
                s.get([2; 32], Payload::Kv).unwrap(),
                Some(vec![b"abc".to_vec(), b"DEFG".to_vec()])
            );
            let mut bad = fs::read(&path).unwrap();
            *bad.last_mut().unwrap() ^= 1;
            fs::write(path, bad).unwrap();
            assert!(s.get([2; 32], Payload::Kv).unwrap().is_none());
            assert_eq!(s.counts().rejected, 1);
        }
        assert_eq!(files[0], files[1]);
    }
    #[test]
    fn invalid_later_record_does_not_falsify_preceding_group_commit() {
        let t = Temp::new();
        let mut s = store(&t, 4096);
        let batch = [
            BatchRecord {
                key: [1; 32],
                kind: Payload::Kv,
                ranks: vec![b"abc", b"DEFG"],
            },
            BatchRecord {
                key: [2; 32],
                kind: Payload::Kv,
                ranks: vec![b"x", b"bad"],
            },
        ];
        assert!(s.put_batch(&batch).is_err());
        assert_eq!((s.counts().writes, s.counts().commit_batches), (1, 1));
        drop(s);
        let mut s = store(&t, 4096);
        assert!(s.get([1; 32], Payload::Kv).unwrap().is_some());
        assert!(s.get([2; 32], Payload::Kv).unwrap().is_none());
    }
    #[test]
    fn checksum_standard_vector() {
        assert_eq!(crc(b"123456789"), 0xe3069283);
    }
}
