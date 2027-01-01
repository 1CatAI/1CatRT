// SPDX-License-Identifier: LicenseRef-MITNC-1.0
//! Bounded write-through of L1-to-L2 evictions and verified rank-cohort restore.
//! Disk access is optional; an incomplete write or an overloaded store is a miss.
use crate::file_prefix_store::{BatchRecord, FilePrefixStore, IoCounts, IoProfile, Payload};
use ring::digest::{Context, SHA256};
use std::collections::{HashMap, VecDeque};
use std::io;
use std::path::Path;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex, MutexGuard, TryLockError};
use std::thread;
use std::time::{Duration, Instant};

// The first fragment reserves the entire rank cohort. Keep state capacity independent.
const KV_WRITE_BYTES: usize = 512 << 20;
const STATE_WRITE_BYTES: usize = 256 << 20;
const KV_WRITE_RECORDS: usize = 8192;
const STATE_WRITE_RECORDS: usize = 64;
const ORPHAN_TIMEOUT: Duration = Duration::from_secs(30);
const READ_BYTES: usize = 1 << 30;
const NAMES: usize = 1 << 20;
fn lock<T>(m: &Mutex<T>) -> MutexGuard<'_, T> {
    m.lock().unwrap_or_else(|e| e.into_inner())
}

#[derive(Debug)]
struct Lease {
    counter: Arc<AtomicUsize>,
    n: usize,
}
impl Lease {
    fn get(c: &Arc<AtomicUsize>, n: usize, limit: usize) -> Option<Self> {
        c.fetch_update(Ordering::Relaxed, Ordering::Relaxed, |v| {
            v.checked_add(n).filter(|&x| x <= limit)
        })
        .ok()?;
        Some(Self {
            counter: c.clone(),
            n,
        })
    }
}
impl Drop for Lease {
    fn drop(&mut self) {
        self.counter.fetch_sub(self.n, Ordering::Relaxed);
    }
}

/// Bytes are not formatted in logs; ownership crosses the asynchronous worker dispatch.
pub struct VerifiedBlock {
    pub kv: Vec<Vec<u8>>,
    pub boundary: Option<Vec<Vec<u8>>>,
    _hold: Arc<Lease>,
}
impl std::fmt::Debug for VerifiedBlock {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("VerifiedBlock")
            .field("ranks", &self.kv.len())
            .finish_non_exhaustive()
    }
}
impl PartialEq for VerifiedBlock {
    fn eq(&self, o: &Self) -> bool {
        std::ptr::eq(self, o)
    }
}
impl Eq for VerifiedBlock {}
type Digest = [u8; 32];
/// Rank workers share the same dispatch generation; isolate separate observations
/// of a logical prefix. Only the invariant logical key goes onto disk.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum CaptureCohort {
    KvEviction(u64),
    StateDemotion(u64),
}
type RecordId = (Digest, Payload, CaptureCohort);
type Names = HashMap<u64, Option<(Digest, usize)>>;
struct Pending {
    created: Instant,
    parts: Vec<Option<Vec<u8>>>,
    bytes: Lease,
    _slot: Lease,
}
type Ready = (RecordId, Pending);
#[derive(Default)]
struct Queue {
    pending: HashMap<RecordId, Pending>,
    ready: VecDeque<Ready>,
    closed: bool,
    next_sweep: Option<Instant>,
}
#[derive(Clone, Copy)]
struct QueueLimits {
    bytes: [usize; 2],
    records: [usize; 2],
}
impl Default for QueueLimits {
    fn default() -> Self {
        Self {
            bytes: [KV_WRITE_BYTES, STATE_WRITE_BYTES],
            records: [KV_WRITE_RECORDS, STATE_WRITE_RECORDS],
        }
    }
}
#[derive(Default)]
struct Writer {
    queue: Mutex<Queue>,
    changed: Condvar,
    bytes: [Arc<AtomicUsize>; 2],
    slots: [Arc<AtomicUsize>; 2],
    dropped: AtomicUsize,
    orphans: AtomicUsize,
}
fn kind_index(kind: Payload) -> usize {
    usize::from(kind == Payload::Boundary)
}
impl Writer {
    fn capture(&self, id: RecordId, rank: usize, bytes: &[u8], ranks: usize, limits: QueueLimits) {
        let mut q = lock(&self.queue);
        if q.closed {
            return;
        }
        let k = kind_index(id.1);
        // Admitted records already hold BOTH ranks' bytes, even at full capacity.
        let p = match q.pending.entry(id) {
            std::collections::hash_map::Entry::Occupied(e) => e.into_mut(),
            std::collections::hash_map::Entry::Vacant(e) => {
                let Some(hold) = Lease::get(&self.bytes[k], bytes.len() * ranks, limits.bytes[k])
                else {
                    self.dropped.fetch_add(1, Ordering::Relaxed);
                    return;
                };
                let Some(slot) = Lease::get(&self.slots[k], 1, limits.records[k]) else {
                    self.dropped.fetch_add(1, Ordering::Relaxed);
                    return;
                };
                e.insert(Pending {
                    created: Instant::now(),
                    parts: (0..ranks).map(|_| None).collect(),
                    bytes: hold,
                    _slot: slot,
                })
            }
        };
        // CPU copies only. No filesystem operation or wait for capacity under this lock.
        if p.parts[rank].is_none() {
            p.parts[rank] = Some(bytes.to_vec());
        }
        if p.parts.iter().all(Option::is_some)
            && let Some(complete) = q.pending.remove(&id)
        {
            q.ready.push_back((id, complete));
            self.changed.notify_one();
        }
    }
    fn take_batch(&self, profile: IoProfile) -> Option<Vec<Ready>> {
        let mut q = lock(&self.queue);
        let mut batch = Vec::<Ready>::new();
        let mut bytes = 0usize;
        let mut deadline = None::<Instant>;
        loop {
            let now = Instant::now();
            if q.next_sweep.is_none_or(|t| now >= t) {
                q.next_sweep = Some(now + Duration::from_secs(1));
                q.pending.retain(|_, p| {
                    let alive = now.duration_since(p.created) < ORPHAN_TIMEOUT;
                    if !alive {
                        self.orphans.fetch_add(1, Ordering::Relaxed);
                        self.dropped
                            .fetch_add(p.parts.iter().flatten().count(), Ordering::Relaxed);
                    }
                    alive
                });
            }
            while batch.len() < profile.batch_records() && bytes < 2 << 20 {
                let Some(item) = q.ready.pop_front() else {
                    break;
                };
                bytes += item.1.bytes.n;
                batch.push(item);
                deadline.get_or_insert_with(|| Instant::now() + Duration::from_millis(2));
            }
            if batch.len() >= profile.batch_records()
                || bytes >= 2 << 20
                || (!batch.is_empty()
                    && (q.closed || deadline.is_some_and(|d| Instant::now() >= d)))
            {
                return Some(batch);
            }
            if q.closed {
                self.orphans.fetch_add(q.pending.len(), Ordering::Relaxed);
                self.dropped.fetch_add(
                    q.pending
                        .values()
                        .map(|p| p.parts.iter().flatten().count())
                        .sum(),
                    Ordering::Relaxed,
                );
                q.pending.clear();
                return None;
            }
            let wait = deadline.map_or(Duration::from_secs(1), |d| {
                d.saturating_duration_since(Instant::now())
            });
            let (next, _) = self
                .changed
                .wait_timeout(q, wait)
                .unwrap_or_else(|e| e.into_inner());
            q = next;
        }
    }
}
fn flush_ready(
    ready: &mut Vec<Ready>,
    store: &Mutex<FilePrefixStore>,
    errors: &AtomicU64,
    snapshot: &Mutex<(IoCounts, u64)>,
) {
    if ready.is_empty() {
        return;
    }
    let recs: Vec<_> = ready
        .iter()
        .map(|((key, kind, _), p)| BatchRecord {
            key: *key,
            kind: *kind,
            ranks: p.parts.iter().flatten().map(Vec::as_slice).collect(),
        })
        .collect();
    let mut store = lock(store);
    if store.put_batch(&recs).is_err() {
        errors.fetch_add(1, Ordering::Relaxed);
    }
    *lock(snapshot) = (store.counts(), store.used_bytes());
    ready.clear();
}
#[derive(Clone, Copy)]
struct Layout {
    ranks: usize,
    kv: usize,
    state: usize,
}
#[derive(Default, Debug, Clone, Copy)]
pub struct DiskMetrics {
    pub io: IoCounts,
    pub dropped: u64,
    pub orphan_records: u64,
    pub unmapped: u64,
    pub reserved_kv_bytes: u64,
    pub reserved_state_bytes: u64,
    pub lookup: LookupMetrics,
    pub failed_writes: u64,
    pub used: u64,
    pub restored_blocks: [u64; 2],
    pub restored_states: [u64; 2],
}
#[derive(Default, Debug, Clone, Copy)]
pub struct LookupMetrics {
    pub busy: u64,
    pub chain: u64,
    pub boundary: u64,
    pub budget: u64,
    pub not_better: u64,
    pub read: u64,
    pub verified: u64,
    pub last_requested_blocks: u64,
    pub last_contiguous_blocks: u64,
    pub last_boundary_blocks: u64,
}
#[derive(Default)]
struct Lookups {
    busy: AtomicU64,
    chain: AtomicU64,
    boundary: AtomicU64,
    budget: AtomicU64,
    not_better: AtomicU64,
    read: AtomicU64,
    verified: AtomicU64,
    last_requested_blocks: AtomicU64,
    last_contiguous_blocks: AtomicU64,
    last_boundary_blocks: AtomicU64,
}
impl Lookups {
    fn snapshot(&self) -> LookupMetrics {
        LookupMetrics {
            busy: self.busy.load(Ordering::Relaxed),
            chain: self.chain.load(Ordering::Relaxed),
            boundary: self.boundary.load(Ordering::Relaxed),
            budget: self.budget.load(Ordering::Relaxed),
            not_better: self.not_better.load(Ordering::Relaxed),
            read: self.read.load(Ordering::Relaxed),
            verified: self.verified.load(Ordering::Relaxed),
            last_requested_blocks: self.last_requested_blocks.load(Ordering::Relaxed),
            last_contiguous_blocks: self.last_contiguous_blocks.load(Ordering::Relaxed),
            last_boundary_blocks: self.last_boundary_blocks.load(Ordering::Relaxed),
        }
    }
}
pub struct DiskTier {
    store_snapshot: Arc<Mutex<(IoCounts, u64)>>,
    store: Arc<Mutex<FilePrefixStore>>,
    layout: Layout,
    names: Mutex<Names>,
    writer: Arc<Writer>,
    limits: QueueLimits,
    lookup_counts: Lookups,
    unmapped: AtomicU64,
    read: Arc<AtomicUsize>,
    thread: Option<thread::JoinHandle<()>>,
    failed_writes: Arc<AtomicU64>,
    restored_blocks: [AtomicU64; 2],
    restored_states: [AtomicU64; 2],
}
impl DiskTier {
    pub fn open(
        path: &Path,
        bytes: u64,
        ns: Digest,
        ranks: usize,
        kv: usize,
        state: usize,
    ) -> io::Result<Self> {
        Self::open_with_profile(path, bytes, ns, ranks, kv, state, IoProfile::default())
    }
    pub fn open_with_profile(
        path: &Path,
        bytes: u64,
        ns: Digest,
        ranks: usize,
        kv: usize,
        state: usize,
        profile: IoProfile,
    ) -> io::Result<Self> {
        Self::open_with_limits(
            path,
            bytes,
            ns,
            ranks,
            kv,
            state,
            profile,
            QueueLimits::default(),
        )
    }
    #[allow(clippy::too_many_arguments)]
    fn open_with_limits(
        path: &Path,
        bytes: u64,
        ns: Digest,
        ranks: usize,
        kv: usize,
        state: usize,
        profile: IoProfile,
        limits: QueueLimits,
    ) -> io::Result<Self> {
        if !(1..=2).contains(&ranks) || kv == 0 || state == 0 {
            return Err(io::Error::other("unsupported prefix payload layout"));
        }
        if kv > limits.bytes[0] / ranks || state > limits.bytes[1] / ranks {
            return Err(io::Error::other(
                "complete tensor-parallel record exceeds bounded writer staging",
            ));
        }
        let mut store =
            FilePrefixStore::open(path, bytes, ns, vec![kv; ranks], vec![state; ranks])?;
        store.profile = profile;
        let store_snapshot = Arc::new(Mutex::new((store.counts(), store.used_bytes())));
        let snapshot = store_snapshot.clone();
        let store = Arc::new(Mutex::new(store));
        let dest = store.clone();
        let failed_writes = Arc::new(AtomicU64::new(0));
        let errors = failed_writes.clone();
        let writer = Arc::new(Writer::default());
        let queue = writer.clone();
        let th = thread::Builder::new()
            .name("prefix-kv-writer".into())
            .spawn(move || {
                while let Some(mut batch) = queue.take_batch(profile) {
                    // No queue lock held during file operations.
                    flush_ready(&mut batch, &dest, &errors, &snapshot);
                }
            })?;
        Ok(Self {
            store_snapshot,
            store,
            layout: Layout { ranks, kv, state },
            names: Mutex::default(),
            writer,
            limits,
            lookup_counts: Lookups::default(),
            unmapped: AtomicU64::new(0),
            read: Arc::default(),
            thread: Some(th),
            failed_writes,
            restored_blocks: Default::default(),
            restored_states: Default::default(),
        })
    }
    pub fn layout_is(&self, r: usize, k: usize, s: usize) -> bool {
        (r, k, s) == (self.layout.ranks, self.layout.kv, self.layout.state)
    }
    /// Strong identity for each *text* block, including MTP's real lookahead when applicable.
    /// Do not persist or look up image/adapted requests with this method.
    pub fn register_text(
        &self,
        keys: &[u64],
        toks: &[i32],
        bs: usize,
        lookahead: bool,
    ) -> Vec<Digest> {
        if bs == 0 || keys.len() > toks.len().saturating_sub(usize::from(lookahead)) / bs {
            return Vec::new();
        }
        let mut hash = Context::new(&SHA256);
        hash.update(b"1Cat-prefix-text-v1");
        hash.update(&[lookahead as u8]);
        hash.update(&(bs as u64).to_le_bytes());
        let mut names = lock(&self.names); // Forget rather than associate an old eviction with a different prompt.
        // At capacity, unregistered addresses remain miss-only; a collision stays disabled for the lifetime of this engine.
        let mut ids = Vec::with_capacity(keys.len());
        for (i, &k) in keys.iter().enumerate() {
            for &t in &toks[i * bs..(i + 1) * bs] {
                hash.update(&t.to_le_bytes());
            }
            let mut d = hash.clone();
            if lookahead {
                d.update(&toks[(i + 1) * bs].to_le_bytes());
            }
            let mut id = [0; 32];
            id.copy_from_slice(d.finish().as_ref());
            if let Some(v) = names.get_mut(&k) {
                if *v != Some((id, i + 1)) {
                    *v = None
                }
            } else if names.len() < NAMES {
                names.insert(k, Some((id, i + 1)));
            }
            ids.push(id);
        }
        ids
    }
    /// Ascending order favors prefix ancestors on overloaded eviction waves.
    pub fn capture_priority(&self, hash: u64) -> usize {
        lock(&self.names)
            .get(&hash)
            .copied()
            .flatten()
            .map_or(usize::MAX, |(_, depth)| depth)
    }
    pub fn capture(&self, rank: usize, hash: u64, kind: Payload, bytes: &[u8]) {
        self.capture_at(rank, hash, kind, bytes, CaptureCohort::KvEviction(0));
    }
    pub fn capture_at(
        &self,
        rank: usize,
        hash: u64,
        kind: Payload,
        bytes: &[u8],
        cohort: CaptureCohort,
    ) {
        if rank >= self.layout.ranks
            || bytes.len()
                != if kind == Payload::Kv {
                    self.layout.kv
                } else {
                    self.layout.state
                }
        {
            self.writer.dropped.fetch_add(1, Ordering::Relaxed);
            return;
        }
        let Some((key, _)) = lock(&self.names).get(&hash).copied().flatten() else {
            self.unmapped.fetch_add(1, Ordering::Relaxed);
            return;
        };
        self.writer.capture(
            (key, kind, cohort),
            rank,
            bytes,
            self.layout.ranks,
            self.limits,
        );
    }
    /// Select the longest contiguous suffix after an already resident prefix for which the
    /// state AND all rank slices exist. No scheduler metadata is modified until every read passes.
    pub fn lookup(
        &self,
        ids: &[Digest],
        resident: usize,
        min_end: usize,
    ) -> Option<Vec<Arc<VerifiedBlock>>> {
        let mut store = match self.store.try_lock() {
            Ok(s) => s,
            Err(TryLockError::Poisoned(e)) => e.into_inner(),
            Err(TryLockError::WouldBlock) => {
                self.lookup_counts.busy.fetch_add(1, Ordering::Relaxed);
                return None;
            }
        };
        let result = (|| {
            let rest = ids.get(resident..)?;
            self.lookup_counts
                .last_requested_blocks
                .store(rest.len() as u64, Ordering::Relaxed);
            self.lookup_counts
                .last_contiguous_blocks
                .store(0, Ordering::Relaxed);
            self.lookup_counts
                .last_boundary_blocks
                .store(0, Ordering::Relaxed);
            let size = self.layout.kv.checked_mul(self.layout.ranks)?;
            let state = self.layout.state.checked_mul(self.layout.ranks)?;
            let Some(available) = READ_BYTES
                .checked_sub(self.read.load(Ordering::Relaxed))
                .and_then(|r| r.checked_sub(state))
            else {
                self.lookup_counts.budget.fetch_add(1, Ordering::Relaxed);
                return None;
            };
            if available / size == 0 {
                self.lookup_counts.budget.fetch_add(1, Ordering::Relaxed);
                return None;
            }
            let max = rest
                .iter()
                .take(available / size)
                .take_while(|&&k| store.contains(k, Payload::Kv))
                .count();
            self.lookup_counts
                .last_contiguous_blocks
                .store(max as u64, Ordering::Relaxed);
            if max == 0 {
                self.lookup_counts.chain.fetch_add(1, Ordering::Relaxed);
                return None;
            }
            let Some(n) = rest[..max]
                .iter()
                .rposition(|&k| store.contains(k, Payload::Boundary))
                .map(|i| i + 1)
            else {
                self.lookup_counts.boundary.fetch_add(1, Ordering::Relaxed);
                return None;
            };
            self.lookup_counts
                .last_boundary_blocks
                .store(n as u64, Ordering::Relaxed);
            if n + resident <= min_end {
                self.lookup_counts
                    .not_better
                    .fetch_add(1, Ordering::Relaxed);
                return None;
            }
            let Some(hold) = Lease::get(
                &self.read,
                n.checked_mul(size)?.checked_add(state)?,
                READ_BYTES,
            )
            .map(Arc::new) else {
                self.lookup_counts.budget.fetch_add(1, Ordering::Relaxed);
                return None;
            };
            let Some(mut boundary) = store.get(rest[n - 1], Payload::Boundary).ok().flatten()
            else {
                self.lookup_counts.read.fetch_add(1, Ordering::Relaxed);
                return None;
            };
            let mut records = Vec::with_capacity(n);
            for (i, &k) in rest[..n].iter().enumerate() {
                let Some(kv) = store.get(k, Payload::Kv).ok().flatten() else {
                    self.lookup_counts.read.fetch_add(1, Ordering::Relaxed);
                    return None;
                };
                records.push(Arc::new(VerifiedBlock {
                    kv,
                    boundary: (i + 1 == n).then(|| std::mem::take(&mut boundary)),
                    _hold: hold.clone(),
                }));
            }
            self.lookup_counts.verified.fetch_add(1, Ordering::Relaxed);
            Some(records)
        })();
        *lock(&self.store_snapshot) = (store.counts(), store.used_bytes());
        result
    }
    pub fn record_completed_dma(&self, rank: usize, blocks: u64, states: u64) {
        if rank < self.layout.ranks {
            self.restored_blocks[rank].fetch_add(blocks, Ordering::Relaxed);
            self.restored_states[rank].fetch_add(states, Ordering::Relaxed);
        }
    }
    pub fn telemetry(&self) -> Option<DiskMetrics> {
        let (io, used) = *lock(&self.store_snapshot);
        Some(DiskMetrics {
            io,
            dropped: self.writer.dropped.load(Ordering::Relaxed) as u64,
            orphan_records: self.writer.orphans.load(Ordering::Relaxed) as u64,
            unmapped: self.unmapped.load(Ordering::Relaxed),
            reserved_kv_bytes: self.writer.bytes[0].load(Ordering::Relaxed) as u64,
            reserved_state_bytes: self.writer.bytes[1].load(Ordering::Relaxed) as u64,
            lookup: self.lookup_counts.snapshot(),
            used,
            failed_writes: self.failed_writes.load(Ordering::Relaxed),
            restored_blocks: self
                .restored_blocks
                .each_ref()
                .map(|a| a.load(Ordering::Relaxed)),
            restored_states: self
                .restored_states
                .each_ref()
                .map(|a| a.load(Ordering::Relaxed)),
        })
    }
}
impl Drop for DiskTier {
    fn drop(&mut self) {
        lock(&self.writer.queue).closed = true;
        self.writer.changed.notify_one();
        if let Some(t) = self.thread.take() {
            let _ = t.join();
        }
    }
}

pub fn fingerprint(bytes: &[u8]) -> [u8; 32] {
    let mut id = [0; 32];
    id.copy_from_slice(ring::digest::digest(&SHA256, bytes).as_ref());
    id
}

#[cfg(test)]
#[path = "disk_tier_tests.rs"]
mod tests;
