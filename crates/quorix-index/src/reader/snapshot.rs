//! Lock-free point-in-time [`ShardReaderSnapshot`], [`SnapshotGuard`], [`ShardReaderManager`],
//! and ref-counted [`ShardReaderPinSet`] implementing [`SegmentPinSet`].
//!
//! Strictly 100% safe Rust (`#![deny(unsafe_code)]`, zero `unsafe` blocks).

use std::fmt;
use std::ops::Deref;
use std::path::Path;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, PoisonError, RwLock};

use arc_swap::ArcSwap;
use quorix_common::{CoarseMap, QuorixResult, SegmentUlid};
use quorix_storage::{AlignedBufPool, SegmentFileRef, SegmentPinSet, StorageIo};

use crate::merge::{ShardMergeCoordinator, del_filename};
use crate::qseg::qseg_filename;
use crate::reader::segment::{DlsBitsetProvider, QsegSegmentReader, SegmentReader};

#[derive(Debug, Default)]
struct PinTracker {
    counts: RwLock<CoarseMap<String, usize>>,
}

impl PinTracker {
    fn pin(&self, filenames: &[String]) {
        if filenames.is_empty() {
            return;
        }
        let mut counts = self.counts.write().unwrap_or_else(PoisonError::into_inner);
        for name in filenames {
            *counts.entry(name.clone()).or_insert(0) += 1;
        }
    }

    fn unpin(&self, filenames: &[String]) {
        if filenames.is_empty() {
            return;
        }
        let mut counts = self.counts.write().unwrap_or_else(PoisonError::into_inner);
        for name in filenames {
            if let Some(count) = counts.get_mut(name.as_str()) {
                if *count <= 1 {
                    counts.remove(name.as_str());
                } else {
                    *count -= 1;
                }
            }
        }
    }

    fn is_pinned(&self, filename: &str) -> bool {
        let counts = self.counts.read().unwrap_or_else(PoisonError::into_inner);
        counts.get(filename).copied().unwrap_or(0) > 0
    }

    fn pin_count(&self, filename: &str) -> usize {
        let counts = self.counts.read().unwrap_or_else(PoisonError::into_inner);
        counts.get(filename).copied().unwrap_or(0)
    }

    fn pinned_file_count(&self) -> usize {
        let counts = self.counts.read().unwrap_or_else(PoisonError::into_inner);
        counts.len()
    }
}

/// RAII lease keeping every filename referenced by a [`ShardReaderSnapshot`] pinned in
/// [`PinTracker`] until the final [`Arc<ShardReaderSnapshot>`] drops.
struct PinLease {
    tracker: Arc<PinTracker>,
    filenames: Box<[String]>,
}

impl PinLease {
    fn acquire(tracker: Arc<PinTracker>, mut filenames: Vec<String>) -> Self {
        filenames.sort();
        filenames.dedup();
        tracker.pin(&filenames);
        Self {
            tracker,
            filenames: filenames.into_boxed_slice(),
        }
    }

    fn filenames(&self) -> &[String] {
        &self.filenames
    }
}

impl Drop for PinLease {
    fn drop(&mut self) {
        self.tracker.unpin(&self.filenames);
    }
}

/// Cloneable handle implementing [`SegmentPinSet`] backed by active point-in-time reader
/// snapshots held across [`ShardReaderManager`].
#[derive(Clone, Debug)]
pub struct ShardReaderPinSet {
    tracker: Arc<PinTracker>,
}

impl ShardReaderPinSet {
    /// Returns the number of active snapshots pinning `filename` (relative to `shard_dir`).
    #[must_use]
    pub fn pin_count(&self, filename: &str) -> usize {
        self.tracker.pin_count(filename)
    }

    /// Returns the number of distinct filenames currently pinned by active snapshots.
    #[must_use]
    pub fn pinned_file_count(&self) -> usize {
        self.tracker.pinned_file_count()
    }
}

impl SegmentPinSet for ShardReaderPinSet {
    fn is_pinned(&self, filename: &str) -> bool {
        self.tracker.is_pinned(filename)
    }
}

/// Segment entry registered in a [`ShardReaderSnapshot`] together with its shard-relative artifact
/// filenames protected by [`ShardReaderPinSet`].
#[derive(Clone)]
pub struct SnapshotSegment {
    reader: Arc<dyn SegmentReader>,
    qseg_filename: String,
    qvec_filename: Option<String>,
    del_filename: Option<String>,
}

impl fmt::Debug for SnapshotSegment {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("SnapshotSegment")
            .field("segment_ulid", &self.reader.segment_ulid())
            .field("qseg_filename", &self.qseg_filename)
            .field("qvec_filename", &self.qvec_filename)
            .field("del_filename", &self.del_filename)
            .finish()
    }
}

impl SnapshotSegment {
    /// Wraps `reader` deriving the canonical `.qseg` filename from `reader.segment_ulid()`.
    #[must_use]
    pub fn new(reader: Arc<dyn SegmentReader>) -> Self {
        let qseg_name = qseg_filename(reader.segment_ulid());
        Self {
            reader,
            qseg_filename: qseg_name,
            qvec_filename: None,
            del_filename: None,
        }
    }

    /// Wraps a [`QsegSegmentReader`], deriving both canonical `.qseg` and optional `.del`
    /// filenames (when `reader.del_gen() > 0`).
    #[must_use]
    pub fn from_qseg_reader(reader: QsegSegmentReader) -> Self {
        let ulid = reader.segment_ulid();
        let del = (reader.del_gen() > 0).then(|| del_filename(ulid, reader.del_gen()));
        Self {
            reader: Arc::new(reader),
            qseg_filename: qseg_filename(ulid),
            qvec_filename: None,
            del_filename: del,
        }
    }

    /// Wraps `reader` using the exact artifact filenames recorded in `file_ref`.
    #[must_use]
    pub fn with_file_ref(reader: Arc<dyn SegmentReader>, file_ref: &SegmentFileRef) -> Self {
        Self {
            reader,
            qseg_filename: file_ref.qseg_filename.clone(),
            qvec_filename: file_ref.qvec_filename.clone(),
            del_filename: file_ref.del_filename.clone(),
        }
    }

    /// Attaches an optional `.qvec` filename to pin alongside `.qseg`.
    #[must_use]
    pub fn with_qvec_filename(mut self, name: impl Into<String>) -> Self {
        self.qvec_filename = Some(name.into());
        self
    }

    /// Attaches an optional `.del` filename to pin alongside `.qseg`.
    #[must_use]
    pub fn with_del_filename(mut self, name: impl Into<String>) -> Self {
        self.del_filename = Some(name.into());
        self
    }

    /// Borrows the underlying `dyn`-compatible [`SegmentReader`] handle.
    #[inline]
    #[must_use]
    pub fn reader(&self) -> &Arc<dyn SegmentReader> {
        &self.reader
    }

    /// Returns this segment's [`SegmentUlid`].
    #[inline]
    #[must_use]
    pub fn segment_ulid(&self) -> SegmentUlid {
        self.reader.segment_ulid()
    }

    /// Returns the shard-relative `.qseg` filename.
    #[inline]
    #[must_use]
    pub fn qseg_filename(&self) -> &str {
        &self.qseg_filename
    }

    /// Returns the shard-relative `.qvec` filename, if any.
    #[inline]
    #[must_use]
    pub fn qvec_filename(&self) -> Option<&str> {
        self.qvec_filename.as_deref()
    }

    /// Returns the shard-relative `.del` filename, if any.
    #[inline]
    #[must_use]
    pub fn del_filename(&self) -> Option<&str> {
        self.del_filename.as_deref()
    }

    /// Returns all shard-relative filenames referenced by this segment entry.
    #[must_use]
    pub fn referenced_filenames(&self) -> Vec<&str> {
        let mut out = Vec::with_capacity(3);
        out.push(self.qseg_filename.as_str());
        if let Some(ref qvec) = self.qvec_filename {
            out.push(qvec.as_str());
        }
        if let Some(ref del) = self.del_filename {
            out.push(del.as_str());
        }
        out
    }
}

/// Immutable point-in-time reader snapshot across all active segments of a shard.
///
/// Every referenced `.qseg`/`.qvec`/`.del` file stays pinned in [`ShardReaderPinSet`] for the
/// entire lifetime of this snapshot.
pub struct ShardReaderSnapshot {
    generation: u64,
    commit_gen: Option<u64>,
    segments: Box<[SnapshotSegment]>,
    readers: Box<[Arc<dyn SegmentReader>]>,
    pin_lease: PinLease,
}

impl fmt::Debug for ShardReaderSnapshot {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("ShardReaderSnapshot")
            .field("generation", &self.generation)
            .field("commit_gen", &self.commit_gen)
            .field("segment_count", &self.segments.len())
            .field("pinned_files", &self.pin_lease.filenames())
            .finish()
    }
}

impl ShardReaderSnapshot {
    fn new(
        generation: u64,
        commit_gen: Option<u64>,
        segments: Vec<SnapshotSegment>,
        tracker: Arc<PinTracker>,
    ) -> Self {
        let mut filenames = Vec::with_capacity(segments.len() * 2);
        let mut readers = Vec::with_capacity(segments.len());
        for seg in &segments {
            readers.push(Arc::clone(&seg.reader));
            for name in seg.referenced_filenames() {
                filenames.push(name.to_owned());
            }
        }
        let pin_lease = PinLease::acquire(tracker, filenames);
        Self {
            generation,
            commit_gen,
            segments: segments.into_boxed_slice(),
            readers: readers.into_boxed_slice(),
            pin_lease,
        }
    }

    /// Monotonically increasing snapshot publication generation.
    #[inline]
    #[must_use]
    pub const fn generation(&self) -> u64 {
        self.generation
    }

    /// Optional shard `commit_<gen>.qmeta` generation corresponding to this snapshot.
    #[inline]
    #[must_use]
    pub const fn commit_gen(&self) -> Option<u64> {
        self.commit_gen
    }

    /// Returns all segment entries included in this snapshot.
    #[inline]
    #[must_use]
    pub fn segments(&self) -> &[SnapshotSegment] {
        &self.segments
    }

    /// Returns all `Arc<dyn SegmentReader>` handles included in this snapshot.
    #[inline]
    #[must_use]
    pub fn readers(&self) -> &[Arc<dyn SegmentReader>] {
        &self.readers
    }

    /// Looks up a specific segment reader by [`SegmentUlid`].
    #[must_use]
    pub fn segment(&self, ulid: SegmentUlid) -> Option<&Arc<dyn SegmentReader>> {
        self.segments
            .iter()
            .find(|seg| seg.segment_ulid() == ulid)
            .map(SnapshotSegment::reader)
    }

    /// Returns the number of segments in this snapshot.
    #[inline]
    #[must_use]
    pub fn len(&self) -> usize {
        self.segments.len()
    }

    /// Returns `true` if this snapshot contains zero segments.
    #[inline]
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.segments.is_empty()
    }

    /// Returns the sorted, deduplicated shard-relative filenames pinned by this snapshot.
    #[inline]
    #[must_use]
    pub fn pinned_filenames(&self) -> &[String] {
        self.pin_lease.filenames()
    }
}

/// Owned guard keeping a point-in-time [`ShardReaderSnapshot`] alive and all of its segment
/// artifacts pinned until dropped.
#[derive(Clone, Debug)]
pub struct SnapshotGuard {
    snapshot: Arc<ShardReaderSnapshot>,
}

impl Deref for SnapshotGuard {
    type Target = ShardReaderSnapshot;

    #[inline]
    fn deref(&self) -> &Self::Target {
        &self.snapshot
    }
}

/// Lock-free `ArcSwap`-backed reader snapshot manager with integrated [`SegmentPinSet`]
/// protection against concurrent merges deleting files still held by active readers.
pub struct ShardReaderManager {
    current: ArcSwap<ShardReaderSnapshot>,
    tracker: Arc<PinTracker>,
    next_gen: AtomicU64,
    publish_lock: Mutex<CoarseMap<SegmentUlid, QsegSegmentReader>>,
    refresh_lock: tokio::sync::Mutex<()>,
}

impl fmt::Debug for ShardReaderManager {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let cur = self.current.load();
        f.debug_struct("ShardReaderManager")
            .field("generation", &cur.generation())
            .field("commit_gen", &cur.commit_gen())
            .field("segment_count", &cur.len())
            .field("pinned_file_count", &self.tracker.pinned_file_count())
            .finish()
    }
}

impl Default for ShardReaderManager {
    fn default() -> Self {
        Self::new_empty()
    }
}

impl ShardReaderManager {
    /// Creates an empty manager at snapshot generation `0`.
    #[must_use]
    pub fn new_empty() -> Self {
        let tracker = Arc::new(PinTracker::default());
        let initial = ShardReaderSnapshot::new(0, None, Vec::new(), Arc::clone(&tracker));
        Self {
            current: ArcSwap::from_pointee(initial),
            tracker,
            next_gen: AtomicU64::new(1),
            publish_lock: Mutex::new(CoarseMap::new()),
            refresh_lock: tokio::sync::Mutex::new(()),
        }
    }

    /// Creates a manager initialized with `segments` at snapshot generation `1`.
    #[must_use]
    pub fn new(segments: Vec<SnapshotSegment>, commit_gen: Option<u64>) -> Self {
        let tracker = Arc::new(PinTracker::default());
        let initial = ShardReaderSnapshot::new(1, commit_gen, segments, Arc::clone(&tracker));
        Self {
            current: ArcSwap::from_pointee(initial),
            tracker,
            next_gen: AtomicU64::new(2),
            publish_lock: Mutex::new(CoarseMap::new()),
            refresh_lock: tokio::sync::Mutex::new(()),
        }
    }

    /// Acquires a lock-free point-in-time [`SnapshotGuard`], keeping every referenced segment
    /// artifact pinned until the guard (and all clones) are dropped.
    #[inline]
    #[must_use]
    pub fn acquire_snapshot(&self) -> SnapshotGuard {
        SnapshotGuard {
            snapshot: self.current.load_full(),
        }
    }

    /// Returns the latest published snapshot generation.
    #[inline]
    #[must_use]
    pub fn current_generation(&self) -> u64 {
        self.current.load().generation()
    }

    /// Returns the commit generation of the latest published snapshot, if any.
    #[inline]
    #[must_use]
    pub fn current_commit_gen(&self) -> Option<u64> {
        self.current.load().commit_gen()
    }

    /// Returns a cloneable [`ShardReaderPinSet`] handle compatible with `ShardMergeCoordinator`
    /// and `ShardCommitManager::commit_next`.
    #[must_use]
    pub fn pin_set(&self) -> ShardReaderPinSet {
        ShardReaderPinSet {
            tracker: Arc::clone(&self.tracker),
        }
    }

    /// Returns a trait-object handle implementing [`SegmentPinSet`].
    #[must_use]
    pub fn pin_set_arc(&self) -> Arc<dyn SegmentPinSet> {
        Arc::new(self.pin_set())
    }

    /// Atomically publishes `segments` as the next point-in-time snapshot, acquiring pins for
    /// the new snapshot before swapping it into `ArcSwap`.
    pub fn publish(&self, segments: Vec<SnapshotSegment>, commit_gen: Option<u64>) -> u64 {
        let prev = {
            let _guard = self
                .publish_lock
                .lock()
                .unwrap_or_else(PoisonError::into_inner);
            let generation = self.next_gen.fetch_add(1, Ordering::AcqRel);
            let next = Arc::new(ShardReaderSnapshot::new(
                generation,
                commit_gen,
                segments,
                Arc::clone(&self.tracker),
            ));
            let old = self.current.swap(next);
            (generation, old)
        };
        drop(prev.1);
        prev.0
    }

    /// Refreshes the published snapshot from `coordinator`.
    ///
    /// Already-open immutable `.qseg` readers are reused zero-copy via
    /// [`QsegSegmentReader::try_with_live_docs`] (preserving their existing `dls_provider` and
    /// warm DLS cache), while newly merged or flushed segments are opened through
    /// [`QsegSegmentReader::open_from_storage`].
    pub async fn refresh_from_coordinator<S: StorageIo>(
        &self,
        coordinator: &ShardMergeCoordinator<S>,
        io: &S,
        buf_pool: Arc<AlignedBufPool>,
        shard_dir: &Path,
        dls_provider: Option<Arc<dyn DlsBitsetProvider>>,
    ) -> QuorixResult<u64> {
        let _refresh_guard = self.refresh_lock.lock().await;
        let active = coordinator.snapshot_active_segments();
        let commit_meta = coordinator.current_commit_meta();
        let commit_gen = (commit_meta.commit_gen > 0).then_some(commit_meta.commit_gen);

        let cached_snapshot: CoarseMap<SegmentUlid, QsegSegmentReader> = {
            let cache = self
                .publish_lock
                .lock()
                .unwrap_or_else(PoisonError::into_inner);
            cache.clone()
        };

        let mut next_cache = CoarseMap::with_capacity(active.len());
        let mut snapshot_segments = Vec::with_capacity(active.len());

        for seg in active {
            let ulid = seg.qseg.segment_ulid();
            let live_docs = seg
                .live_docs
                .has_deletions()
                .then(|| Arc::new(seg.live_docs));
            let reader = if let Some(existing) = cached_snapshot.get(&ulid) {
                existing.try_with_live_docs(live_docs)?
            } else {
                let path = shard_dir.join(&seg.file_ref.qseg_filename);
                QsegSegmentReader::open_from_storage(
                    io,
                    Arc::clone(&buf_pool),
                    &path,
                    live_docs,
                    dls_provider.clone(),
                )
                .await?
            };
            next_cache.insert(ulid, reader.clone());
            snapshot_segments.push(SnapshotSegment::with_file_ref(
                Arc::new(reader),
                &seg.file_ref,
            ));
        }

        let (generation, prev) = {
            let mut cache = self
                .publish_lock
                .lock()
                .unwrap_or_else(PoisonError::into_inner);
            let generation = self.next_gen.fetch_add(1, Ordering::AcqRel);
            let next = Arc::new(ShardReaderSnapshot::new(
                generation,
                commit_gen,
                snapshot_segments,
                Arc::clone(&self.tracker),
            ));
            let old = self.current.swap(next);
            for (ulid, old_reader) in &cached_snapshot {
                if !next_cache.contains_key(ulid) {
                    old_reader.mark_evict_on_drop();
                }
            }
            *cache = next_cache;
            (generation, old)
        };
        drop(cached_snapshot);
        drop(prev);
        Ok(generation)
    }
}

impl SegmentPinSet for ShardReaderManager {
    fn is_pinned(&self, filename: &str) -> bool {
        self.tracker.is_pinned(filename)
    }
}
