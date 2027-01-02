//! Multi-disk `path.data` durability backend implementing [`NodePersistence`] over
//! [`quorix_storage::NativeStorageIo`], `AlignedBufPool`, recycled `O_DIRECT` WAL segments,
//! `.qseg` file persistence, and atomic `commit_<gen:016x>.qmeta` commits.

use std::collections::{BTreeMap, HashMap, HashSet};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use quorix_common::{PrimaryTerm, QuorixError, QuorixResult, SegmentUlid, SeqNo, ShardKey};
pub use quorix_http::RecoveredIndexData;
use quorix_http::{
    Bytes, CommitOutcome, CommitPin, NO_SEQ_NO_COVERAGE, NodePersistence, OpKind, RecoveryStore,
    ReplicatedOp, SegmentFileStore, ShardWalBatch, WalBatchEntry, WalOp, WalOpKind,
};
use quorix_index::{
    LiveDocs, MAX_DEL_FILE_BYTES, QsegWriteSummary, QsegWriter, del_filename, parse_del_filename,
};
use quorix_storage::{
    AlignedBufPool, CommitMeta, GroupCommitConfig, GroupCommitWal, NativeStorageIo, PAGE_SIZE,
    QsegHeaderTrailerVerifier, SegmentFileRef, SegmentPinSet, ShardCommitManager, WalOpType,
    WalRecord, WalReplayOptions, WalSegmentPool, WalSegmentPoolConfig, WalSource, recover_shard,
};

use crate::config::stripe_shard_dir;
use crate::recovery_files::{
    BothPins, DiskRecoveryStore, RecoveryPins, RunningRecoveries, complete_swap, has_sealed_copy,
    pin_latest_commit,
};

/// Write buffer of the sequential `.qseg` file writer; payloads larger than it bypass it.
const SEGMENT_WRITE_BUF_BYTES: usize = 256 * 1024;

/// Maximum number of recycled `.qwal` segment files retained per shard pool.
pub const DEFAULT_MAX_RECYCLED_WAL_SEGMENTS: usize = 2;

/// Default CLI WAL segment size (`4 MiB` for fast local/CI allocation while still 4KB-aligned).
pub const DEFAULT_WAL_SEGMENT_BYTES: u64 = 4 * 1024 * 1024;

struct ShardDiskHandle {
    epoch: u64,
    /// Shared with [`ShardSegmentFiles`] handed to this handle's sink. Flipped to `false` under
    /// write lock before closing/removing/reopening the handle so late DWPT flushes cannot touch
    /// a replacement or deleted shard directory.
    file_gate: Arc<std::sync::RwLock<bool>>,
    shard_dir: PathBuf,
    shard_uuid: [u8; 16],
    wal: Arc<GroupCommitWal<NativeStorageIo>>,
    next_commit_gen: u64,
    active_wal_gen: u64,
    /// Segment files written through the shard's [`SegmentFileStore`] that no commit references
    /// yet; commit cleanup must keep them.
    uncommitted: UncommittedSegments,
    /// `max_seq_no` of the last commit that covered every acknowledged write (`-1` before the
    /// first one). Merge commits repeat it: writes acknowledged while a merge runs are in no
    /// segment file yet.
    covered_max_seq_no: i64,
    /// `min_wal_gen` that goes with `covered_max_seq_no`.
    covered_min_wal_gen: u64,
    /// Highest sequence number of the records appended to each WAL generation (recorded across
    /// every generation `start_gen..=end_gen` spanned by an append). A commit that covers less
    /// than everything appended keeps the generations that still hold records above its coverage.
    wal_gen_max_seq: BTreeMap<u64, i64>,
    /// Multi-generation continuation spans (`start_gen -> max end_gen`) so a generation where a
    /// continuation chain begins is never retired while a later file containing the rest of that
    /// chain is still retained.
    wal_chain_end: BTreeMap<u64, u64>,
    /// Newest durable `.del` file of each segment referenced by a committed manifest.
    del_refs: HashMap<SegmentUlid, DelRef>,
    /// `.del` files written by [`NodePersistence::persist_live_docs`] waiting for the commit that
    /// immediately follows; promoted into `del_refs` once the manifest is renamed/durable and
    /// discarded if the commit fails before `atomic_rename`.
    staged_del_refs: HashMap<SegmentUlid, DelRef>,
    /// Primary term of the index; every commit records it.
    primary_term: u64,
    /// Global checkpoint of a replicated index. Commits record it and keep the WAL files that
    /// hold operations above it.
    global_checkpoint: Option<i64>,
    /// Files that a recovery serves; cleanup keeps them.
    recovery_pins: RecoveryPins,
}

/// A durable live-docs file of one segment.
#[derive(Debug, Clone)]
struct DelRef {
    del_gen: u64,
    file_name: String,
    deleted_count: u32,
}

impl ShardDiskHandle {
    /// Records one WAL append of records up to `max_seq_no` spanning `start_gen..=end_gen`.
    fn note_wal_append(&mut self, start_gen: u64, end_gen: u64, max_seq_no: i64) {
        self.active_wal_gen = self.active_wal_gen.max(end_gen);
        for gen_no in start_gen..=end_gen {
            let slot = self.wal_gen_max_seq.entry(gen_no).or_insert(i64::MIN);
            *slot = (*slot).max(max_seq_no);
        }
        if end_gen > start_gen {
            let span_end = self.wal_chain_end.entry(start_gen).or_insert(end_gen);
            *span_end = (*span_end).max(end_gen);
        }
    }

    /// Records, before an append starts, that records up to `max_seq_no` are about to land in the
    /// active generation or a later one. A commit that runs between the append and
    /// [`Self::note_wal_append`] then still keeps the generation of the record: the active
    /// generation never exceeds the one the record lands in.
    fn reserve_wal_append(&mut self, max_seq_no: i64) {
        let active = self.active_wal_gen;
        self.note_wal_append(active, active, max_seq_no);
    }
}

/// Versions of WAL records that carry the real document version have this bit set. Older
/// releases wrote the placeholder `1` without it; such a record gets its version recomputed.
const WAL_VERSION_KNOWN: u64 = 1 << 63;

/// The WAL record of an operation.
fn wal_record(op: &WalOp<'_>, source: WalSource) -> QuorixResult<WalRecord> {
    let version = op.version.min(i64::MAX as u64) | WAL_VERSION_KNOWN;
    Ok(WalRecord {
        op_type: match op.kind {
            WalOpKind::Index => WalOpType::Index,
            WalOpKind::Delete => WalOpType::Delete,
            WalOpKind::NoOp => WalOpType::NoOp,
        },
        seq_no: SeqNo::new(op.seq_no)?,
        primary_term: PrimaryTerm::new(op.primary_term.max(1)),
        version,
        routing: op.routing.map(str::to_owned),
        id: op.id.to_owned(),
        source_codec: 0,
        source,
    })
}

/// The operation a WAL record stands for; `None` for a record that is no operation.
fn replicated_op(rec: &WalRecord) -> Option<ReplicatedOp> {
    let seq_no = u64::try_from(rec.seq_no.as_i64()).ok()?;
    let version = if rec.version & WAL_VERSION_KNOWN != 0 {
        rec.version & !WAL_VERSION_KNOWN
    } else {
        0
    };
    let kind = match rec.op_type {
        WalOpType::Index | WalOpType::Create => OpKind::Index {
            source: Bytes::copy_from_slice(&rec.source),
            routing: rec.routing.clone(),
        },
        WalOpType::Delete => OpKind::Delete,
        WalOpType::NoOp => OpKind::NoOp,
        WalOpType::Mapping => return None,
    };
    Some(ReplicatedOp {
        seq_no,
        primary_term: rec.primary_term.as_u64(),
        version,
        id: rec.id.clone(),
        kind,
    })
}

/// Orders the records of a recovery by sequence number. Bulk batches are appended to the WAL
/// after their documents were indexed, so the WAL order is not the sequence order; replay in WAL
/// order would let a refresh during the replay claim sequence numbers whose records are not
/// replayed yet. The sort is stable, so records of equal sequence number keep their WAL order.
fn sort_wal_records_by_seq(records: &mut [ReplicatedOp]) {
    records.sort_by_key(|record| record.seq_no);
}

/// Encodes a batch of [`WalBatchEntry`] values sharing request buffers and returns their max seq.
fn encode_wal_batch_entries(
    effective_term: u64,
    records: Vec<WalBatchEntry>,
) -> QuorixResult<(Vec<WalRecord>, i64)> {
    let mut wal_records = Vec::with_capacity(records.len());
    let mut batch_max_seq_no = i64::MIN;
    for entry in records {
        let mut op = entry.as_op();
        op.primary_term = op.primary_term.max(effective_term);
        // Shares the request buffer slice instead of copying it into the WAL record.
        let source = WalSource::from_shared(entry.canonical_source.clone());
        let record = wal_record(&op, source)?;
        batch_max_seq_no = batch_max_seq_no.max(record.seq_no.as_i64());
        wal_records.push(record);
    }
    Ok((wal_records, batch_max_seq_no))
}

/// Oldest WAL generation that has to be kept for a commit that covers every sequence number up to
/// `covered_max_seq_no`: the first one holding a record above it, or the active generation when
/// every appended record is covered, pulled back across any continuation chain spanning into a
/// retained file so `min_wal_gen` always points to a file starting with a whole record. A writer
/// starts a chain at the beginning of a file, so the pull-back ends there; only directories
/// written before that hold chains that link several files.
fn wal_floor_gen(
    wal_gen_max_seq: &BTreeMap<u64, i64>,
    wal_chain_end: &BTreeMap<u64, u64>,
    covered_max_seq_no: i64,
    active_wal_gen: u64,
) -> u64 {
    let mut floor = wal_gen_max_seq
        .iter()
        .find(|(_, max_seq_no)| **max_seq_no > covered_max_seq_no)
        .map_or(active_wal_gen, |(gen_no, _)| (*gen_no).min(active_wal_gen));
    loop {
        let pull_back = wal_chain_end
            .iter()
            .filter(|&(&start, &end)| start < floor && end >= floor)
            .map(|(&start, _)| start)
            .min();
        match pull_back {
            Some(start) => floor = start,
            None => break,
        }
    }
    floor
}

/// Next WAL generation after recovery: strictly above both surviving active WAL files and the
/// committed `min_wal_gen`, so a lazy restart after retiring older files never goes back to a
/// generation that replay skips.
fn next_wal_gen(last_replayed_gen: Option<u64>, committed_min_wal_gen: Option<u64>) -> u64 {
    let highest = last_replayed_gen
        .unwrap_or(0)
        .max(committed_min_wal_gen.unwrap_or(0));
    highest.saturating_add(1).max(1)
}

/// Names of segment files that were written but are not part of any commit manifest yet. Commit
/// cleanup deletes every unreferenced segment file, so a file of a flush or merge that is still
/// waiting for its manifest must be pinned.
#[derive(Debug, Clone, Default)]
struct UncommittedSegments(Arc<Mutex<HashSet<String>>>);

impl UncommittedSegments {
    fn file_name(ulid: SegmentUlid) -> String {
        format!("seg_{ulid}.qseg")
    }

    fn insert(&self, ulid: SegmentUlid) {
        self.0
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .insert(Self::file_name(ulid));
    }

    fn remove(&self, ulid: SegmentUlid) {
        self.0
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .remove(&Self::file_name(ulid));
    }

    /// Pins an arbitrary file (a `.del` file) until a commit references it.
    fn insert_name(&self, name: &str) {
        self.0
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .insert(name.to_owned());
    }

    fn remove_name(&self, name: &str) {
        self.0
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .remove(name);
    }

    fn is_empty(&self) -> bool {
        self.0.lock().unwrap_or_else(|p| p.into_inner()).is_empty()
    }

    /// Forgets the segments and live-docs files a commit just referenced.
    fn committed<'a>(
        &self,
        active: &[(SegmentUlid, u32, u64, u128)],
        del_files: impl IntoIterator<Item = &'a str>,
    ) {
        let mut set = self.0.lock().unwrap_or_else(|p| p.into_inner());
        for (ulid, ..) in active {
            set.remove(&Self::file_name(*ulid));
        }
        for name in del_files {
            set.remove(name);
        }
    }
}

impl SegmentPinSet for UncommittedSegments {
    fn is_pinned(&self, filename: &str) -> bool {
        self.0
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .contains(filename)
    }
}

/// Maximum queued bytes for `index.translog.durability: async` WAL batches across a node before
/// incoming batches flush the queue and write through synchronously.
pub const DEFAULT_ASYNC_WAL_MAX_BYTES: usize = 64 * 1024 * 1024;

struct AsyncWalBatch {
    index: String,
    key: ShardKey,
    primary_term: u64,
    handle_epoch: u64,
    records: Vec<WalBatchEntry>,
    enqueued_at: std::time::Instant,
    bytes: usize,
}

fn wal_entry_bytes(entry: &WalBatchEntry) -> usize {
    entry.canonical_source.len()
        + entry.doc_id.len()
        + entry.routing.as_deref().map_or(0, str::len)
        + 64
}

fn wal_batch_bytes(records: &[WalBatchEntry]) -> usize {
    records.iter().map(wal_entry_bytes).sum()
}

#[derive(Default)]
struct AsyncWalQueue {
    batches: Vec<AsyncWalBatch>,
    bytes: usize,
    /// Lowest seq_no per shard currently being written to `GroupCommitWal` (not yet durable).
    in_flight_floors: HashMap<ShardKey, u64>,
}

impl AsyncWalQueue {
    fn is_pending(&self) -> bool {
        !self.batches.is_empty() || !self.in_flight_floors.is_empty()
    }

    fn recompute_bytes(&mut self) {
        self.bytes = self.batches.iter().map(|b| b.bytes).sum();
    }

    fn drop_key(&mut self, key: ShardKey) {
        self.batches.retain(|b| b.key != key);
        self.recompute_bytes();
    }

    fn discard_through(&mut self, key: ShardKey, max_seq_no: u64) {
        for batch in &mut self.batches {
            if batch.key == key {
                batch.records.retain(|rec| rec.seq_no > max_seq_no);
                batch.bytes = wal_batch_bytes(&batch.records);
            }
        }
        self.batches.retain(|batch| !batch.records.is_empty());
        self.recompute_bytes();
    }
}

/// Real `quorix-storage`-backed [`NodePersistence`] implementation with multi-disk striping.
pub struct DiskNodePersistence {
    io: Arc<NativeStorageIo>,
    buf_pool: Arc<AlignedBufPool>,
    runtime: tokio::runtime::Handle,
    path_data: Vec<PathBuf>,
    wal_segment_size: u64,
    shards: Mutex<HashMap<ShardKey, ShardDiskHandle>>,
    async_wal: Mutex<AsyncWalQueue>,
    async_wal_pending: std::sync::atomic::AtomicBool,
    async_wal_max_bytes: std::sync::atomic::AtomicUsize,
    /// Serializes async WAL drains so concurrent flushes and sync-before-write keep seq order.
    async_wal_flush_lock: Mutex<()>,
    /// Unreported errors from drained async WAL batches (e.g. another shard evicted at the byte
    /// limit, or a drained batch failing before a sync write). Tagged with the handle epoch that
    /// failed so a newer reopened handle is never falsely marked failed.
    async_wal_errors: Mutex<Vec<(ShardKey, Option<u64>, QuorixError)>>,
    has_async_wal_errors: std::sync::atomic::AtomicBool,
    /// Shuts down the WAL writer when removed; never recreates a deleted shard.
    deleted: Mutex<HashSet<ShardKey>>,
    recoveries: RunningRecoveries,
    /// Returns `Some(number_of_shards)` for indices whose layout is split in cluster state.
    split_lookup: Mutex<Option<SplitLookup>>,
    /// Monotonic handle epoch assigned to every opened [`ShardDiskHandle`].
    next_shard_epoch: std::sync::atomic::AtomicU64,
    /// When `true` (clustered nodes), commits with `global_checkpoint == None` retain WAL
    /// records from seq 0 so promotion can compare real operations after a restart.
    keep_untracked_wal: std::sync::atomic::AtomicBool,
    #[cfg(test)]
    test_faults: Arc<TestFaults>,
}

#[cfg(test)]
type AsyncDrainHook = Box<dyn FnOnce(&[ShardKey]) + Send>;

#[cfg(test)]
#[derive(Default)]
struct TestFaults {
    fail_next_atomic_rename: std::sync::atomic::AtomicBool,
    fail_next_fsync_dir: std::sync::atomic::AtomicBool,
    fail_next_read_dir: std::sync::atomic::AtomicBool,
    fail_next_write_segment: std::sync::atomic::AtomicBool,
    fail_next_open_mmap: std::sync::atomic::AtomicBool,
    /// Invoked once right after `flush_async_wal_drained` drains batches and drops the queue lock,
    /// immediately before writing them to the shard WAL handles.
    after_async_drain_hook: Mutex<Option<AsyncDrainHook>>,
}

#[cfg(test)]
struct FaultingNativeIo {
    inner: Arc<NativeStorageIo>,
    faults: Arc<TestFaults>,
}

#[cfg(test)]
impl quorix_storage::StorageIo for FaultingNativeIo {
    type File = <NativeStorageIo as quorix_storage::StorageIo>::File;

    async fn open_direct(
        &self,
        path: &Path,
        flags: quorix_storage::OpenFlags,
    ) -> QuorixResult<Self::File> {
        self.inner.open_direct(path, flags).await
    }

    async fn open_buffered(
        &self,
        path: &Path,
        flags: quorix_storage::OpenFlags,
    ) -> QuorixResult<Self::File> {
        self.inner.open_buffered(path, flags).await
    }

    async fn mmap_read_only(&self, path: &Path) -> QuorixResult<quorix_storage::MmapSlice> {
        self.inner.mmap_read_only(path).await
    }

    async fn preallocate_zeroed(&self, file: &Self::File, len: u64) -> QuorixResult<()> {
        self.inner.preallocate_zeroed(file, len).await
    }

    async fn fsync_dir(&self, dir: &Path) -> QuorixResult<()> {
        if self
            .faults
            .fail_next_fsync_dir
            .swap(false, std::sync::atomic::Ordering::AcqRel)
        {
            return Err(QuorixError::Io {
                reason: "injected fsync_dir failure".to_owned(),
                caused_by: None,
            });
        }
        self.inner.fsync_dir(dir).await
    }

    async fn atomic_rename(&self, from: &Path, to: &Path) -> QuorixResult<()> {
        if self
            .faults
            .fail_next_atomic_rename
            .swap(false, std::sync::atomic::Ordering::AcqRel)
        {
            return Err(QuorixError::Io {
                reason: "injected atomic_rename failure".to_owned(),
                caused_by: None,
            });
        }
        self.inner.atomic_rename(from, to).await
    }

    async fn read_dir(&self, dir: &Path) -> QuorixResult<Vec<PathBuf>> {
        if self
            .faults
            .fail_next_read_dir
            .swap(false, std::sync::atomic::Ordering::AcqRel)
        {
            return Err(QuorixError::Io {
                reason: "injected read_dir failure".to_owned(),
                caused_by: None,
            });
        }
        self.inner.read_dir(dir).await
    }

    async fn remove_file(&self, path: &Path) -> QuorixResult<()> {
        self.inner.remove_file(path).await
    }
}

type SplitLookup = Arc<dyn Fn(quorix_common::IndexUuid) -> Option<u32> + Send + Sync>;

impl std::fmt::Debug for DiskNodePersistence {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("DiskNodePersistence")
            .field("backend", &self.io.backend_kind().as_str())
            .field("path_data", &self.path_data)
            .finish_non_exhaustive()
    }
}

impl DiskNodePersistence {
    /// Creates a new persistence backend using the provided native storage reactor and pool.
    #[must_use]
    pub fn new(
        io: Arc<NativeStorageIo>,
        buf_pool: Arc<AlignedBufPool>,
        runtime: tokio::runtime::Handle,
        path_data: Vec<PathBuf>,
        wal_segment_size: u64,
    ) -> Self {
        Self {
            io,
            buf_pool,
            runtime,
            path_data,
            wal_segment_size: wal_segment_size.max(PAGE_SIZE as u64),
            shards: Mutex::new(HashMap::new()),
            async_wal: Mutex::new(AsyncWalQueue::default()),
            async_wal_pending: std::sync::atomic::AtomicBool::new(false),
            async_wal_max_bytes: std::sync::atomic::AtomicUsize::new(DEFAULT_ASYNC_WAL_MAX_BYTES),
            async_wal_flush_lock: Mutex::new(()),
            async_wal_errors: Mutex::new(Vec::new()),
            has_async_wal_errors: std::sync::atomic::AtomicBool::new(false),
            deleted: Mutex::new(HashSet::new()),
            recoveries: RunningRecoveries::default(),
            split_lookup: Mutex::new(None),
            next_shard_epoch: std::sync::atomic::AtomicU64::new(1),
            keep_untracked_wal: std::sync::atomic::AtomicBool::new(false),
            #[cfg(test)]
            test_faults: Arc::new(TestFaults::default()),
        }
    }

    /// Enables retaining WAL records above `-1` when a commit has no persisted global checkpoint
    /// (used in cluster mode so restarts of unflushed indices keep ops for promotion).
    pub fn set_keep_untracked_wal(&self, keep: bool) {
        self.keep_untracked_wal
            .store(keep, std::sync::atomic::Ordering::Release);
    }

    /// Installs the lookup used when creating or recovering a shard directory so split indices
    /// receive `SPLIT_UNIT` before any commit, WAL, or recovery seal is written.
    pub fn set_split_lookup(
        &self,
        lookup: Arc<dyn Fn(quorix_common::IndexUuid) -> Option<u32> + Send + Sync>,
    ) {
        *self.split_lookup.lock().unwrap_or_else(|p| p.into_inner()) = Some(lookup);
    }

    fn split_shard_count(&self, uuid: quorix_common::IndexUuid) -> Option<u32> {
        let lookup = self
            .split_lookup
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .clone()?;
        lookup(uuid)
    }

    /// Overrides the node-wide byte limit at which queued `async` WAL batches write through.
    pub fn set_async_wal_max_bytes(&self, max_bytes: usize) {
        self.async_wal_max_bytes
            .store(max_bytes, std::sync::atomic::Ordering::Release);
    }

    /// Returns the total bytes currently queued in memory for `async` WAL writes.
    #[must_use]
    pub fn async_wal_queued_bytes(&self) -> usize {
        self.async_wal
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .bytes
    }

    fn update_async_wal_pending(&self, queue: &AsyncWalQueue) {
        self.async_wal_pending
            .store(queue.is_pending(), std::sync::atomic::Ordering::Release);
    }

    fn drop_async_wal_key(&self, key: ShardKey) {
        let mut queue = self.async_wal.lock().unwrap_or_else(|p| p.into_inner());
        queue.drop_key(key);
        self.update_async_wal_pending(&queue);
    }

    fn discard_async_wal_through(&self, key: ShardKey, max_seq_no: u64) {
        let mut queue = self.async_wal.lock().unwrap_or_else(|p| p.into_inner());
        queue.discard_through(key, max_seq_no);
        self.update_async_wal_pending(&queue);
    }

    fn record_async_wal_error(&self, key: ShardKey, epoch: Option<u64>, err: QuorixError) {
        self.async_wal_errors
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .push((key, epoch, err));
        self.has_async_wal_errors
            .store(true, std::sync::atomic::Ordering::Release);
    }

    /// Enqueues an `async` WAL batch stamped with `now`, or flushes only as many oldest batches
    /// (plus `key`'s own batches) as needed to stay within `async_wal_max_bytes` and writes the
    /// incoming batch through synchronously under `async_wal_flush_lock`.
    ///
    /// Any persistence error belonging to another shard evicted to free space is preserved in
    /// `async_wal_errors` for [`NodePersistence::take_async_wal_errors`], while this call returns
    /// only `key`'s own outcome.
    pub fn on_wal_records_batch_async_at(
        &self,
        index: &str,
        key: ShardKey,
        expected_epoch: u64,
        primary_term: u64,
        records: Vec<WalBatchEntry>,
        now: std::time::Instant,
    ) -> QuorixResult<()> {
        if records.is_empty() {
            return Ok(());
        }
        let handle_epoch = self.require_shard_epoch(index, key, expected_epoch)?;
        let batch_bytes = wal_batch_bytes(&records);
        let max_bytes = self
            .async_wal_max_bytes
            .load(std::sync::atomic::Ordering::Acquire);
        let need_bytes = {
            let mut queue = self.async_wal.lock().unwrap_or_else(|p| p.into_inner());
            if queue.bytes.saturating_add(batch_bytes) <= max_bytes {
                queue.batches.push(AsyncWalBatch {
                    index: index.to_owned(),
                    key,
                    primary_term,
                    handle_epoch,
                    records,
                    enqueued_at: now,
                    bytes: batch_bytes,
                });
                queue.bytes = queue.bytes.saturating_add(batch_bytes);
                self.update_async_wal_pending(&queue);
                return Ok(());
            }
            queue
                .bytes
                .saturating_add(batch_bytes)
                .saturating_sub(max_bytes)
        };
        let (errs, write_res) = self.flush_async_wal_to_free(
            need_bytes,
            Some((index, key, primary_term, handle_epoch, records)),
        );
        // Preserve every non-caller shard error so the engine marks those shards failed.
        for (err_key, (err_epoch, err)) in errs {
            if err_key != key {
                self.record_async_wal_error(err_key, err_epoch, err);
            }
        }
        write_res
    }

    fn write_wal_batch_no_drain(
        &self,
        index: &str,
        key: ShardKey,
        primary_term: u64,
        records: Vec<WalBatchEntry>,
        expected_epoch: u64,
    ) -> QuorixResult<()> {
        if records.is_empty() {
            return Ok(());
        }
        let wal_handle = {
            let shards = self.shards.lock().unwrap_or_else(|p| p.into_inner());
            let Some(h) = shards.get(&key) else {
                return Err(Self::stale_handle_error(index, key, expected_epoch, None));
            };
            if h.epoch != expected_epoch {
                return Err(Self::stale_handle_error(
                    index,
                    key,
                    expected_epoch,
                    Some(h.epoch),
                ));
            }
            h.wal.clone()
        };

        let effective_term = primary_term.max(1);
        let (wal_records, batch_max_seq_no) = encode_wal_batch_entries(effective_term, records)?;

        {
            let mut shards = self.shards.lock().unwrap_or_else(|p| p.into_inner());
            if let Some(h) = shards.get_mut(&key)
                && h.epoch == expected_epoch
            {
                h.reserve_wal_append(batch_max_seq_no);
            }
        }
        let receipt = self.block_on(wal_handle.append_batch(effective_term, wal_records))?;
        let mut shards = self.shards.lock().unwrap_or_else(|p| p.into_inner());
        if let Some(h) = shards.get_mut(&key)
            && h.epoch == expected_epoch
        {
            h.note_wal_append(receipt.start_wal_gen, receipt.end_wal_gen, batch_max_seq_no);
        }
        Ok(())
    }

    /// Writes a drained async batch strictly to the handle matching `expected_epoch`. If the
    /// shard was closed, deleted, or reopened with a different epoch, the stale batch is dropped
    /// silently without touching the replacement shard.
    fn write_wal_batch_for_epoch(
        &self,
        _index: &str,
        key: ShardKey,
        primary_term: u64,
        expected_epoch: u64,
        records: Vec<WalBatchEntry>,
    ) -> QuorixResult<()> {
        if records.is_empty() || self.is_deleted(key) {
            return Ok(());
        }
        let wal_handle = {
            let shards = self.shards.lock().unwrap_or_else(|p| p.into_inner());
            let Some(h) = shards.get(&key) else {
                return Ok(());
            };
            if h.epoch != expected_epoch {
                return Ok(());
            }
            h.wal.clone()
        };

        let effective_term = primary_term.max(1);
        let (wal_records, batch_max_seq_no) = encode_wal_batch_entries(effective_term, records)?;

        {
            let mut shards = self.shards.lock().unwrap_or_else(|p| p.into_inner());
            if let Some(h) = shards.get_mut(&key)
                && h.epoch == expected_epoch
            {
                h.reserve_wal_append(batch_max_seq_no);
            }
        }
        let receipt = self.block_on(wal_handle.append_batch(effective_term, wal_records))?;
        let mut shards = self.shards.lock().unwrap_or_else(|p| p.into_inner());
        if let Some(h) = shards.get_mut(&key)
            && h.epoch == expected_epoch
        {
            h.note_wal_append(receipt.start_wal_gen, receipt.end_wal_gen, batch_max_seq_no);
        }
        Ok(())
    }

    /// Drains queued `async` WAL batches matching `keys` (or all shards when `None`) in enqueue
    /// order, keeping `in_flight_floors` populated until `GroupCommitWal` confirms durability.
    fn flush_async_wal_keys(&self, keys: Option<&[ShardKey]>) -> BTreeMap<ShardKey, QuorixError> {
        let _flush_guard = self
            .async_wal_flush_lock
            .lock()
            .unwrap_or_else(|p| p.into_inner());
        let drained = self.drain_async_wal_where(|batch| match keys {
            Some(target) => target.contains(&batch.key),
            None => true,
        });
        self.write_drained_async_wal(drained)
            .into_iter()
            .map(|(k, (_, err))| (k, err))
            .collect()
    }

    /// Drains queued `async` WAL batches from the front of the queue until `need_bytes` are freed
    /// plus every queued batch belonging to `write_through`'s shard, then writes them (and the
    /// incoming batch, if provided) under `async_wal_flush_lock` so no concurrent batch can
    /// interleave out of sequence order.
    #[allow(clippy::type_complexity)]
    fn flush_async_wal_to_free(
        &self,
        need_bytes: usize,
        write_through: Option<(&str, ShardKey, u64, u64, Vec<WalBatchEntry>)>,
    ) -> (
        BTreeMap<ShardKey, (Option<u64>, QuorixError)>,
        QuorixResult<()>,
    ) {
        let _flush_guard = self
            .async_wal_flush_lock
            .lock()
            .unwrap_or_else(|p| p.into_inner());
        let target_key = write_through.as_ref().map(|(_, k, ..)| *k);
        let mut freed: usize = 0;
        let drained = self.drain_async_wal_where(|batch| {
            let for_target = target_key == Some(batch.key);
            if for_target || freed < need_bytes {
                freed = freed.saturating_add(batch.bytes);
                true
            } else {
                false
            }
        });
        let errors = self.write_drained_async_wal(drained);
        let write_res = match write_through {
            Some((index, key, term, epoch, records)) => {
                if let Some((_, err)) = errors.get(&key) {
                    Err(err.clone())
                } else {
                    self.write_wal_batch_no_drain(index, key, term, records, epoch)
                }
            }
            None => Ok(()),
        };
        (errors, write_res)
    }

    fn drain_async_wal_where<F>(&self, mut take_fn: F) -> Vec<AsyncWalBatch>
    where
        F: FnMut(&AsyncWalBatch) -> bool,
    {
        let mut queue = self.async_wal.lock().unwrap_or_else(|p| p.into_inner());
        if queue.batches.is_empty() {
            return Vec::new();
        }
        let mut taken = Vec::new();
        let mut kept = Vec::new();
        for batch in queue.batches.drain(..) {
            if take_fn(&batch) {
                taken.push(batch);
            } else {
                kept.push(batch);
            }
        }
        queue.batches = kept;
        queue.recompute_bytes();
        for batch in &taken {
            if let Some(min_seq) = batch.records.iter().map(|r| r.seq_no).min() {
                queue
                    .in_flight_floors
                    .entry(batch.key)
                    .and_modify(|cur| *cur = (*cur).min(min_seq))
                    .or_insert(min_seq);
            }
        }
        self.update_async_wal_pending(&queue);
        taken
    }

    fn write_drained_async_wal(
        &self,
        drained: Vec<AsyncWalBatch>,
    ) -> BTreeMap<ShardKey, (Option<u64>, QuorixError)> {
        if drained.is_empty() {
            return BTreeMap::new();
        }
        #[cfg(test)]
        if let Some(hook) = self
            .test_faults
            .after_async_drain_hook
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .take()
        {
            let hook_keys: Vec<ShardKey> = drained.iter().map(|b| b.key).collect();
            hook(&hook_keys);
        }
        let mut touched_keys = HashSet::new();
        let mut errors: BTreeMap<ShardKey, (Option<u64>, QuorixError)> = BTreeMap::new();
        // Flush per-(key, term, epoch) strictly in enqueue order so stale-epoch batches are never
        // merged into a replacement handle's batch.
        let mut per_key: BTreeMap<(ShardKey, u64, u64), (String, Vec<WalBatchEntry>)> =
            BTreeMap::new();
        let mut order: Vec<(ShardKey, u64, u64)> = Vec::new();
        for batch in drained {
            touched_keys.insert(batch.key);
            let k = (batch.key, batch.primary_term, batch.handle_epoch);
            if let Some((_, existing)) = per_key.get_mut(&k) {
                existing.extend(batch.records);
            } else {
                order.push(k);
                per_key.insert(k, (batch.index, batch.records));
            }
        }
        for (key, term, epoch) in order {
            if errors.contains_key(&key) {
                continue;
            }
            let Some((index, mut records)) = per_key.remove(&(key, term, epoch)) else {
                continue;
            };
            records.sort_unstable_by_key(|r| r.seq_no);
            if let Err(err) = self.write_wal_batch_for_epoch(&index, key, term, epoch, records) {
                errors.insert(key, (Some(epoch), err));
            }
        }
        let mut queue = self.async_wal.lock().unwrap_or_else(|p| p.into_inner());
        for key in touched_keys {
            queue.in_flight_floors.remove(&key);
        }
        self.update_async_wal_pending(&queue);
        errors
    }

    /// Opens a recovered `.qseg` file using read-only `MmapSlice` (zero heap copy).
    pub fn open_qseg_mmap(&self, path: &Path) -> QuorixResult<Arc<quorix_index::qseg::QsegReader>> {
        let io = Arc::clone(&self.io);
        let path_buf = path.to_path_buf();
        let qseg = self.block_on(async move {
            quorix_index::qseg::QsegReader::open_from_storage(io.as_ref(), &path_buf).await
        })?;
        Ok(Arc::new(qseg))
    }

    /// Returns the shard directory assigned to `(index_name, key)` via multi-disk striping.
    #[must_use]
    pub fn shard_dir_for(&self, index_name: &str, key: ShardKey) -> PathBuf {
        stripe_shard_dir(&self.path_data, index_name, key)
    }

    /// The file that says a shard had a commit on this node. It lies with the metadata, not
    /// with the shard, so that it stays when the directory of the shard is gone.
    fn shard_mark(&self, key: ShardKey) -> PathBuf {
        let root = self.path_data.first().cloned().unwrap_or_default();
        root.join("nodes/0/shard_marks").join(format!(
            "{}_{}",
            key.uuid.to_hyphenated_string(),
            key.shard
        ))
    }

    /// Writes the mark once the shard is durable with a commit. Before that, a crash while the
    /// index was created leaves no mark, and the shard is made anew.
    fn mark_shard(&self, index_name: &str, key: ShardKey) -> QuorixResult<()> {
        let dir = self.shard_dir_for(index_name, key);
        let mark = self.shard_mark(key);
        if mark.exists() || !crate::recovery_files::has_commit_file(&dir)? {
            return Ok(());
        }
        let Some(marks) = mark.parent() else {
            return Ok(());
        };
        for parent in dir.ancestors().skip(1).take(2) {
            sync_dir(parent)?;
        }
        std::fs::create_dir_all(marks)?;
        std::fs::File::create(&mark)?.sync_all()?;
        sync_dir(marks)?;
        if let Some(node) = marks.parent() {
            sync_dir(node)?;
        }
        Ok(())
    }

    fn unmark_shard(&self, key: ShardKey) -> QuorixResult<()> {
        let mark = self.shard_mark(key);
        match std::fs::remove_file(&mark) {
            Ok(()) => {
                if let Some(marks) = mark.parent() {
                    sync_dir(marks)?;
                }
                Ok(())
            }
            Err(err) if err.kind() == std::io::ErrorKind::NotFound => Ok(()),
            Err(err) => Err(err.into()),
        }
    }

    /// Refuses a shard that had a commit and has none now: its directory is gone or empty.
    /// An I/O error, as a volume that is not mounted can come back.
    pub fn check_shard_there(&self, index_name: &str, key: ShardKey) -> QuorixResult<()> {
        let dir = self.shard_dir_for(index_name, key);
        if !self.shard_mark(key).exists() || crate::recovery_files::has_commit_file(&dir)? {
            return Ok(());
        }
        Err(QuorixError::Io {
            reason: format!(
                "the files of shard [{index_name}][{}] are missing from [{}] (is its volume mounted?)",
                key.shard,
                dir.display()
            ),
            caused_by: None,
        })
    }

    /// Returns the `<uuid>` parent directory shared by all shard units of `(index_name, uuid)`.
    #[must_use]
    pub fn index_dir_for(&self, index_name: &str, uuid: quorix_common::IndexUuid) -> PathBuf {
        let shard0 = self.shard_dir_for(index_name, ShardKey::whole(uuid));
        shard0
            .parent()
            .map_or_else(|| shard0.clone(), Path::to_path_buf)
    }

    /// Shuts down the WAL writer for `key` and removes its open handle without deleting the
    /// directory or marking `key` deleted, so an in-place layout conversion can run safely and
    /// later reopen the shard directory.
    ///
    /// Fails without removing the handle when another operation still holds a clone of the WAL.
    pub fn close_shard_handle(&self, key: ShardKey) -> QuorixResult<()> {
        let wal = {
            let mut shards = self.shards.lock().unwrap_or_else(|p| p.into_inner());
            if let Some(handle) = shards.get(&key)
                && Arc::strong_count(&handle.wal) > 1
            {
                return Err(QuorixError::IllegalState {
                    reason: format!(
                        "cannot close shard handle [{}:{}]: WAL handle is still in use",
                        key.uuid, key.shard
                    ),
                });
            }
            shards.remove(&key).map(|h| h.wal)
        };
        self.drop_async_wal_key(key);
        if let Some(wal) = wal {
            let wal = Arc::try_unwrap(wal).map_err(|_| QuorixError::IllegalState {
                reason: format!(
                    "cannot close shard handle [{}:{}]: WAL handle remained in use",
                    key.uuid, key.shard
                ),
            })?;
            let _ = self.block_on(wal.shutdown());
        }
        Ok(())
    }

    /// Closes `key`'s WAL writer strictly before any directory removal, returning a retryable
    /// error without mutating `shards`, `deleted`, or `async_wal` while another clone holds the
    /// WAL handle.
    fn close_file_gate(gate: &std::sync::RwLock<bool>) {
        let mut open = gate.write().unwrap_or_else(|p| p.into_inner());
        *open = false;
    }

    fn close_handle_for_removal(&self, index: &str, key: ShardKey) -> QuorixResult<()> {
        let _flush_guard = self
            .async_wal_flush_lock
            .lock()
            .unwrap_or_else(|p| p.into_inner());
        let removed = {
            let mut shards = self.shards.lock().unwrap_or_else(|p| p.into_inner());
            if let Some(handle) = shards.get(&key)
                && Arc::strong_count(&handle.wal) > 1
            {
                return Err(QuorixError::ServiceUnavailable {
                    reason: format!(
                        "cannot reset or remove shard [{index}][{}] while its WAL handle is still in use; retry shortly",
                        key.shard
                    ),
                });
            }
            let removed = shards.remove(&key).map(|h| (h.wal, h.file_gate));
            self.deleted
                .lock()
                .unwrap_or_else(|p| p.into_inner())
                .insert(key);
            removed
        };
        self.drop_async_wal_key(key);
        if let Some((wal, file_gate)) = removed {
            Self::close_file_gate(&file_gate);
            let wal = Arc::try_unwrap(wal).map_err(|_| QuorixError::ServiceUnavailable {
                reason: format!(
                    "cannot reset or remove shard [{index}][{}] while its WAL handle remained in use; retry shortly",
                    key.shard
                ),
            })?;
            self.block_on(wal.shutdown())?;
        }
        Ok(())
    }

    /// Shuts down and removes `key`'s previous handle before reopening or swapping recovered
    /// files, without marking `key` deleted. Refuses while another clone still holds the WAL.
    fn close_handle_for_reopen(&self, index: &str, key: ShardKey) -> QuorixResult<()> {
        let removed = {
            let mut shards = self.shards.lock().unwrap_or_else(|p| p.into_inner());
            if let Some(handle) = shards.get(&key)
                && Arc::strong_count(&handle.wal) > 1
            {
                return Err(QuorixError::ServiceUnavailable {
                    reason: format!(
                        "cannot reopen shard [{index}][{}] while its WAL handle is still in use; retry shortly",
                        key.shard
                    ),
                });
            }
            shards.remove(&key).map(|h| (h.wal, h.file_gate))
        };
        if let Some((wal, file_gate)) = removed {
            Self::close_file_gate(&file_gate);
            let wal = Arc::try_unwrap(wal).map_err(|_| QuorixError::ServiceUnavailable {
                reason: format!(
                    "cannot reopen shard [{index}][{}] while its WAL handle remained in use; retry shortly",
                    key.shard
                ),
            })?;
            self.block_on(wal.shutdown())?;
        }
        Ok(())
    }

    fn alloc_shard_epoch(&self) -> u64 {
        self.next_shard_epoch
            .fetch_add(1, std::sync::atomic::Ordering::Relaxed)
    }

    fn stale_handle_error(
        index: &str,
        key: ShardKey,
        expected: u64,
        actual: Option<u64>,
    ) -> QuorixError {
        QuorixError::ServiceUnavailable {
            reason: format!(
                "shard [{index}][{}] persistence handle changed (expected epoch {expected}, found {actual:?}); retry",
                key.shard
            ),
        }
    }

    fn require_shard_epoch(
        &self,
        index: &str,
        key: ShardKey,
        expected_epoch: u64,
    ) -> QuorixResult<u64> {
        let shards = self.shards.lock().unwrap_or_else(|p| p.into_inner());
        match shards.get(&key) {
            Some(h) if h.epoch == expected_epoch => Ok(h.epoch),
            other => Err(Self::stale_handle_error(
                index,
                key,
                expected_epoch,
                other.map(|h| h.epoch),
            )),
        }
    }

    /// Returns `true` when this node has files of the shard (after a swap of directories that a
    /// crash interrupted is completed). A shard of the cluster without them has its copies on
    /// other nodes. `false` while a recovery of the copy runs: its files are not to be opened.
    pub fn has_local_copy(&self, index_name: &str, key: ShardKey) -> QuorixResult<bool> {
        if self.recoveries.contains(&key) {
            return Ok(false);
        }
        let shard_dir = self.shard_dir_for(index_name, key);
        complete_swap(&shard_dir)?;
        Ok(shard_dir.is_dir())
    }

    /// Recovers a single index shard from disk: cleans `*.tmp` orphans, loads the latest valid
    /// `commit_<gen>.qmeta`, verifies `.qseg` headers/trailers, reads committed `.qseg` bytes,
    /// replays trailing WAL records from `min_wal_gen`, and opens the live WAL writer.
    pub fn recover_index(
        &self,
        index_name: &str,
        key: ShardKey,
    ) -> QuorixResult<RecoveredIndexData> {
        self.recover_index_inner(index_name, key, false, false, false)
    }

    /// Like [`Self::recover_index`], but refuses missing, bare, or unreadable directories without
    /// creating a new empty shard (used when opening a sole `allocate_stale_primary` target).
    pub fn recover_existing_index(
        &self,
        index_name: &str,
        key: ShardKey,
    ) -> QuorixResult<RecoveredIndexData> {
        self.recover_index_inner(index_name, key, true, false, false)
    }

    /// Like [`Self::recover_existing_index`], and when `accept_data_loss` is `true` (explicit
    /// `POST /_cluster/reroute` `allocate_stale_primary`), opens a shard with interior WAL
    /// corruption or a leading-orphan `seq_no` hole by durably cutting at the damage and logging
    /// what was dropped at `error` level.
    pub fn recover_existing_index_with_data_loss(
        &self,
        index_name: &str,
        key: ShardKey,
        accept_data_loss: bool,
    ) -> QuorixResult<RecoveredIndexData> {
        self.recover_index_inner(index_name, key, true, accept_data_loss, false)
    }

    fn recover_index_inner(
        &self,
        index_name: &str,
        key: ShardKey,
        require_existing: bool,
        accept_data_loss: bool,
        // Report a file that could not be read as an I/O error, not as corruption.
        tell_io_apart: bool,
    ) -> QuorixResult<RecoveredIndexData> {
        let shard_dir = self.shard_dir_for(index_name, key);
        // A swap of directories that a crash interrupted is completed first.
        complete_swap(&shard_dir)?;
        let shard_uuid = *key.uuid.as_bytes();
        if require_existing {
            let (has_data, _) =
                crate::recovery_files::probe_shard_openable(&shard_dir, shard_uuid)?;
            if !has_data {
                return Err(QuorixError::StorageCorruption {
                    reason: format!(
                        "stale primary shard [{index_name}][{}] has no openable commit or WAL data",
                        key.shard
                    ),
                    caused_by: None,
                });
            }
        }
        // Never silently recreate a missing directory for a split index unit; report it as a
        // lost copy so it cannot reopen as an empty or unsplit shard without `SPLIT_UNIT`.
        if self.split_shard_count(key.uuid).is_some() {
            match std::fs::symlink_metadata(&shard_dir) {
                Ok(meta) if meta.file_type().is_dir() => {}
                Ok(meta) if meta.file_type().is_symlink() => {
                    return Err(QuorixError::StorageCorruption {
                        reason: format!(
                            "data directory [{}] for split index [{index_name}] shard [{}] must not be a symbolic link",
                            shard_dir.display(),
                            key.shard
                        ),
                        caused_by: None,
                    });
                }
                Ok(_) => {
                    return Err(QuorixError::StorageCorruption {
                        reason: format!(
                            "data path [{}] for split index [{index_name}] shard [{}] must be a directory",
                            shard_dir.display(),
                            key.shard
                        ),
                        caused_by: None,
                    });
                }
                Err(err) if err.kind() == std::io::ErrorKind::NotFound => {
                    return Err(QuorixError::StorageCorruption {
                        reason: format!(
                            "data directory [{}] for split index [{index_name}] shard [{}] is missing (lost copy)",
                            shard_dir.display(),
                            key.shard
                        ),
                        caused_by: None,
                    });
                }
                Err(err) => return Err(err.into()),
            }
        }
        let wal_dir = shard_dir.join("wal");
        if !require_existing {
            std::fs::create_dir_all(&shard_dir)?;
        }
        std::fs::create_dir_all(&wal_dir)?;

        let io = Arc::clone(&self.io);
        let buf_pool = Arc::clone(&self.buf_pool);
        let wal_seg_size = self.wal_segment_size;
        let epoch = self.alloc_shard_epoch();

        let (recovered_data, handle) = self.block_on(async move {
            let verifier = QsegHeaderTrailerVerifier::new(Arc::clone(&buf_pool));
            let wal_opts = WalReplayOptions::default();
            let state = recover_shard(
                io.as_ref(),
                &buf_pool,
                &shard_dir,
                &wal_dir,
                shard_uuid,
                &verifier,
                wal_opts,
            )
            .await
            .map_err(|err| {
                if tell_io_apart && err.may_pass() {
                    QuorixError::Io {
                        reason: err.to_string(),
                        caused_by: None,
                    }
                } else {
                    QuorixError::from(err)
                }
            })?;

            if require_existing
                && state.commit_meta.is_none()
                && !state.wal_replay.segments.iter().any(|s| s.valid_frames > 0)
            {
                return Err(QuorixError::StorageCorruption {
                    reason: format!(
                        "stale primary shard [{index_name}][{}] has no openable commit or WAL frames",
                        key.shard
                    ),
                    caused_by: None,
                });
            }

            let mut segment_paths = Vec::new();
            let mut live_docs = BTreeMap::new();
            let mut del_refs = HashMap::new();
            let (initial_commit_gen, next_commit_gen, committed_max_seq, covered_min_wal_gen) =
                if let Some(meta) = &state.commit_meta {
                    for seg_ref in &meta.segments {
                        let path = shard_dir.join(&seg_ref.qseg_filename);
                        let byte_len = std::fs::metadata(&path).map(|m| m.len()).unwrap_or(0);
                        let ulid_bytes: [u8; 16] =
                            seg_ref.segment_ulid.as_slice().try_into().map_err(|_| {
                                QuorixError::StorageCorruption {
                                    reason: "invalid 16-byte segment_ulid in commit metadata"
                                        .to_owned(),
                                    caused_by: None,
                                }
                            })?;
                        let xxh3 = u128::from_le_bytes(
                            seg_ref
                                .qseg_file_xxh3_128
                                .as_slice()
                                .try_into()
                                .unwrap_or([0u8; 16]),
                        );
                        let ulid = SegmentUlid::from_bytes(ulid_bytes);
                        if let Some((live, del_ref)) = load_live_docs(&shard_dir, seg_ref, ulid)? {
                            live_docs.insert(ulid, live);
                            del_refs.insert(ulid, del_ref);
                        }
                        segment_paths.push((ulid, path, byte_len, xxh3));
                    }
                    (
                        Some(meta.commit_gen),
                        meta.commit_gen.saturating_add(1),
                        meta.max_seq_no.as_i64(),
                        meta.min_wal_gen.max(1),
                    )
                } else {
                    (None, 1, -1, 1)
                };

            let mut cut_tails = state.wal_replay.torn_tails.clone();
            if state.wal_replay.skipped_leading_orphan_frames > 0 {
                let first_gen = state.wal_replay.segments.first().map(|s| s.wal_gen);
                if first_gen != Some(covered_min_wal_gen) {
                    if !accept_data_loss {
                        return Err(QuorixError::StorageCorruption {
                            reason: format!(
                                "WAL leading orphan chain in shard [{index_name}][{}] at gen [{first_gen:?}] does not match commit min_wal_gen [{covered_min_wal_gen}]",
                                key.shard
                            ),
                            caused_by: None,
                        });
                    }
                    eprintln!(
                        "level=error component=wal event=leading_orphan_accepted_data_loss index={index_name} shard={} first_gen={first_gen:?} commit_min_wal_gen={covered_min_wal_gen}",
                        key.shard
                    );
                }
                let mut seqs_above_commit: Vec<i64> = state
                    .wal_replay
                    .records()
                    .filter(|r| r.op_type != quorix_storage::WalOpType::Mapping)
                    .map(|r| r.seq_no.as_i64())
                    .filter(|&s| s > committed_max_seq)
                    .collect();
                seqs_above_commit.sort_unstable();
                if let Some((missing_lo, missing_hi)) =
                    quorix_storage::find_seq_hole(committed_max_seq, seqs_above_commit)
                {
                    if !accept_data_loss {
                        return Err(QuorixError::StorageCorruption {
                            reason: format!(
                                "WAL gap after leading orphan chain in shard [{index_name}][{}] file [wal_{:016x}.qwal]: missing seq_no [{missing_lo}..={missing_hi}] above commit max_seq_no [{committed_max_seq}]",
                                key.shard, covered_min_wal_gen
                            ),
                            caused_by: None,
                        });
                    }
                    eprintln!(
                        "level=error component=wal event=wal_seq_hole_accepted_data_loss index={index_name} shard={} file=wal_{:016x}.qwal missing_seq_range={missing_lo}..={missing_hi} commit_max_seq_no={committed_max_seq}",
                        key.shard, covered_min_wal_gen
                    );
                }
                eprintln!(
                    "level=warn component=wal event=leading_orphan_chain_skipped index={index_name} shard={} frames={} lsn_range={:?}",
                    key.shard,
                    state.wal_replay.skipped_leading_orphan_frames,
                    state.wal_replay.skipped_leading_orphan_lsn_range
                );
            }
            if let Some(ref trunc) = state.wal_replay.truncation {
                if trunc.is_interior_corruption {
                    if !accept_data_loss {
                        return Err(QuorixError::StorageCorruption {
                            reason: format!(
                                "WAL corruption in shard [{index_name}][{}] file [wal_{:016x}.qwal] offset [{}] lsn_range [{:?}..{:?}]: {}",
                                key.shard,
                                trunc.wal_gen,
                                trunc.offset,
                                trunc.last_valid_lsn,
                                trunc.next_valid_lsn,
                                trunc.reason
                            ),
                            caused_by: None,
                        });
                    }
                    eprintln!(
                        "level=error component=wal event=wal_corruption_cut_accepted_data_loss index={index_name} shard={} file=wal_{:016x}.qwal offset={} last_valid_lsn={:?} next_valid_lsn={:?} dropped_bytes={} reason=\"{}\"",
                        key.shard,
                        trunc.wal_gen,
                        trunc.offset,
                        trunc.last_valid_lsn,
                        trunc.next_valid_lsn,
                        trunc.dropped_bytes,
                        trunc.reason
                    );
                    cut_tails.push(quorix_storage::WalTornTail {
                        wal_gen: trunc.wal_gen,
                        offset: trunc.offset,
                        dropped_bytes: trunc.dropped_bytes,
                        reason: trunc.reason.clone(),
                    });
                    for seg in &state.wal_replay.segments {
                        if seg.wal_gen > trunc.wal_gen {
                            cut_tails.push(quorix_storage::WalTornTail {
                                wal_gen: seg.wal_gen,
                                offset: 0,
                                dropped_bytes: 0,
                                reason: trunc.reason.clone(),
                            });
                        }
                    }
                } else if !state.wal_replay.recycled_stale_tail_at_eof {
                    eprintln!(
                        "level=warn component=wal event=torn_tail_dropped index={index_name} shard={} file=wal_{:016x}.qwal offset={} last_lsn={:?} last_seq_no={} dropped_bytes={} reason=\"{}\"",
                        key.shard,
                        trunc.wal_gen,
                        trunc.offset,
                        trunc.last_valid_lsn,
                        state
                            .wal_replay
                            .records()
                            .map(|r| r.seq_no.as_i64())
                            .max()
                            .unwrap_or(committed_max_seq),
                        trunc.dropped_bytes,
                        trunc.reason
                    );
                }
            }
            // Durably zero every accepted torn tail (or explicit `accept_data_loss` cut) in
            // descending generation order before opening the new writer / accepting any write.
            if !cut_tails.is_empty() {
                quorix_storage::zero_torn_tails(io.as_ref(), &buf_pool, &wal_dir, &cut_tails)
                    .await?;
            }

            let primary_term = state
                .commit_meta
                .as_ref()
                .map_or(1, |meta| meta.primary_term.as_u64().max(1));
            let global_checkpoint = state
                .commit_meta
                .as_ref()
                .and_then(|meta| meta.global_checkpoint)
                .map(SeqNo::as_i64);
            // The records above the commit are replayed; those above the global checkpoint of
            // a replicated index are also kept for the other copies.
            let keep_untracked = self
                .keep_untracked_wal
                .load(std::sync::atomic::Ordering::Acquire);
            let keep_above = match global_checkpoint {
                Some(global) => global.min(committed_max_seq),
                None if keep_untracked => (-1_i64).min(committed_max_seq),
                None => committed_max_seq,
            };
            let mut wal_records = Vec::new();
            for entry in &state.wal_replay.entries {
                for rec in &entry.records {
                    if rec.seq_no.as_i64() <= keep_above {
                        continue;
                    }
                    if let Some(op) = replicated_op(rec) {
                        wal_records.push(op);
                    }
                }
            }
            // Equal sequence numbers keep their log order, so the last record of a number wins.
            sort_wal_records_by_seq(&mut wal_records);

            let wal_pool = Arc::new(WalSegmentPool::new(
                Arc::clone(&io),
                Arc::clone(&buf_pool),
                wal_dir.clone(),
                WalSegmentPoolConfig::default()
                    .with_segment_size(wal_seg_size)
                    .with_max_recycled_segments(DEFAULT_MAX_RECYCLED_WAL_SEGMENTS),
            )?);
            wal_pool.remove_leftover_recycled().await?;

            let committed_min_wal_gen = state.commit_meta.as_ref().map(|meta| meta.min_wal_gen);
            let initial_wal_gen = next_wal_gen(
                state.wal_replay.segments.last().map(|seg| seg.wal_gen),
                committed_min_wal_gen,
            );
            let initial_lsn = state
                .highest_lsn
                .unwrap_or(0)
                .saturating_add(1)
                .max(1);
            let max_frame_bytes = wal_seg_size
                .min(quorix_storage::DEFAULT_MAX_FRAME_BYTES as u64)
                .max(PAGE_SIZE as u64) as usize;
            let wal_cfg = GroupCommitConfig::new(shard_uuid)
                .with_initial_wal_gen(initial_wal_gen)
                .with_initial_lsn(initial_lsn)
                .with_initial_offset(0)
                .with_segment_size(wal_seg_size)
                .with_max_frame_bytes(max_frame_bytes);
            let wal = Arc::new(GroupCommitWal::open(wal_pool, wal_cfg).await?);

            let _ = initial_commit_gen;
            // Every record of the replayed generations is re-applied from memory, but every
            // generation it spans (and any continuation chain starting in an earlier file) stays
            // until a commit covers the highest sequence number.
            let mut wal_gen_max_seq: BTreeMap<u64, i64> = BTreeMap::new();
            let mut wal_chain_end: BTreeMap<u64, u64> = BTreeMap::new();
            for entry in &state.wal_replay.entries {
                if let Some(max_seq) = entry.records.iter().map(|rec| rec.seq_no.as_i64()).max() {
                    for gen_no in entry.start_wal_gen..=entry.end_wal_gen {
                        let slot = wal_gen_max_seq.entry(gen_no).or_insert(i64::MIN);
                        *slot = (*slot).max(max_seq);
                    }
                }
                if entry.end_wal_gen > entry.start_wal_gen {
                    let span_end = wal_chain_end
                        .entry(entry.start_wal_gen)
                        .or_insert(entry.end_wal_gen);
                    *span_end = (*span_end).max(entry.end_wal_gen);
                }
            }
            if let Some(max_replayed) = state
                .wal_replay
                .entries
                .iter()
                .flat_map(|entry| entry.records.iter())
                .map(|rec| rec.seq_no.as_i64())
                .max()
            {
                let slot = wal_gen_max_seq
                    .entry(covered_min_wal_gen)
                    .or_insert(i64::MIN);
                *slot = (*slot).max(max_replayed);
            }
            let data = RecoveredIndexData {
                name: index_name.to_owned(),
                uuid: key.uuid,
                shard: key.shard,
                shard_dir: shard_dir.clone(),
                live_docs,
                committed_max_seq_no: committed_max_seq,
                primary_term,
                global_checkpoint,
                segment_paths,
                wal_records,
            };
            let handle = ShardDiskHandle {
                epoch,
                file_gate: Arc::new(std::sync::RwLock::new(true)),
                shard_dir,
                shard_uuid,
                wal,
                next_commit_gen,
                active_wal_gen: initial_wal_gen,
                uncommitted: UncommittedSegments::default(),
                covered_max_seq_no: committed_max_seq,
                covered_min_wal_gen,
                wal_gen_max_seq,
                wal_chain_end,
                del_refs,
                staged_del_refs: HashMap::new(),
                primary_term,
                global_checkpoint,
                recovery_pins: RecoveryPins::default(),
            };
            Ok::<_, QuorixError>((data, handle))
        })?;

        self.shards
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .insert(key, handle);
        self.mark_shard(index_name, key)?;
        Ok(recovered_data)
    }

    /// Cleanly shuts down all open per-shard WAL writer tasks during graceful shutdown.
    pub fn shutdown_all_wals(&self) -> QuorixResult<()> {
        let errs = self.flush_async_wal_keys(None);
        if let Some((_, err)) = errs.into_iter().next() {
            return Err(err);
        }
        let handles: Vec<ShardDiskHandle> = {
            let mut shards = self.shards.lock().unwrap_or_else(|p| p.into_inner());
            shards.drain().map(|(_, h)| h).collect()
        };
        for handle in handles {
            // Only wait for `file_gate` when removing or reopening files. Node shutdown runs
            // after `stop_merges` and `flush_all`, so a cancelled merge still blocked inside
            // `write_segment` or `discard_segment` must not stall shutdown behind its read guard.
            if let Ok(mut open) = handle.file_gate.try_write() {
                *open = false;
            }
            if let Ok(wal) = Arc::try_unwrap(handle.wal) {
                let _ = self.block_on(wal.shutdown());
            }
        }
        Ok(())
    }

    fn is_deleted(&self, key: ShardKey) -> bool {
        self.deleted
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .contains(&key)
    }

    /// Stops the WAL writer of a shard that was removed and deletes its directory.
    fn discard_handle(&self, handle: ShardDiskHandle) {
        Self::close_file_gate(&handle.file_gate);
        let shard_dir = handle.shard_dir.clone();
        if let Ok(wal) = Arc::try_unwrap(handle.wal) {
            let _ = self.block_on(wal.shutdown());
        }
        let _ = std::fs::remove_dir_all(&shard_dir);
    }

    /// Makes sure the shard of `key` has a handle. Returns `false` without creating anything
    /// when the shard was deleted: a refresh, flush or merge that is still running for it has
    /// nothing left to write.
    fn ensure_shard(&self, index_name: &str, key: ShardKey) -> QuorixResult<bool> {
        if self.is_deleted(key) {
            return Ok(false);
        }
        {
            let shards = self.shards.lock().unwrap_or_else(|p| p.into_inner());
            if shards.contains_key(&key) {
                return Ok(true);
            }
        }
        let shard_dir = self.shard_dir_for(index_name, key);
        let wal_dir = shard_dir.join("wal");
        let created_dir = !shard_dir.exists();
        std::fs::create_dir_all(&shard_dir)?;
        if created_dir && let Some(number_of_shards) = self.split_shard_count(key.uuid) {
            crate::split_files::write_split_unit_marker(&shard_dir, number_of_shards)?;
        }
        std::fs::create_dir_all(&wal_dir)?;
        let shard_uuid = *key.uuid.as_bytes();
        let io = Arc::clone(&self.io);
        let buf_pool = Arc::clone(&self.buf_pool);
        let wal_seg_size = self.wal_segment_size;
        let epoch = self.alloc_shard_epoch();

        let handle = self.block_on(async move {
            let wal_pool = Arc::new(WalSegmentPool::new(
                Arc::clone(&io),
                Arc::clone(&buf_pool),
                wal_dir,
                WalSegmentPoolConfig::default()
                    .with_segment_size(wal_seg_size)
                    .with_max_recycled_segments(DEFAULT_MAX_RECYCLED_WAL_SEGMENTS),
            )?);
            wal_pool.remove_leftover_recycled().await?;
            let max_frame_bytes = wal_seg_size
                .min(quorix_storage::DEFAULT_MAX_FRAME_BYTES as u64)
                .max(PAGE_SIZE as u64) as usize;
            let wal_cfg = GroupCommitConfig::new(shard_uuid)
                .with_initial_wal_gen(1)
                .with_initial_lsn(1)
                .with_initial_offset(0)
                .with_segment_size(wal_seg_size)
                .with_max_frame_bytes(max_frame_bytes);
            let wal = Arc::new(GroupCommitWal::open(wal_pool, wal_cfg).await?);
            Ok::<_, QuorixError>(ShardDiskHandle {
                epoch,
                file_gate: Arc::new(std::sync::RwLock::new(true)),
                shard_dir,
                shard_uuid,
                wal,
                next_commit_gen: 1,
                active_wal_gen: 1,
                uncommitted: UncommittedSegments::default(),
                covered_max_seq_no: SeqNo::NO_OPS_PERFORMED.as_i64(),
                covered_min_wal_gen: 1,
                wal_gen_max_seq: BTreeMap::new(),
                wal_chain_end: BTreeMap::new(),
                del_refs: HashMap::new(),
                staged_del_refs: HashMap::new(),
                primary_term: 1,
                global_checkpoint: None,
                recovery_pins: RecoveryPins::default(),
            })
        })?;

        let mut shards = self.shards.lock().unwrap_or_else(|p| p.into_inner());
        // `on_index_deleted` marks the shard before it removes the handle, so a deletion that
        // raced with the creation above is seen here.
        if self.is_deleted(key) {
            drop(shards);
            self.discard_handle(handle);
            return Ok(false);
        }
        shards.entry(key).or_insert(handle);
        Ok(true)
    }

    /// Discards staged `.del` references from a failed pre-commit persistence step and removes
    /// their pins so future unrelated commits never reference them.
    fn discard_staged_del_refs(&self, key: ShardKey, expected_epoch: u64) {
        let mut shards = self.shards.lock().unwrap_or_else(|p| p.into_inner());
        if let Some(h) = shards.get_mut(&key)
            && h.epoch == expected_epoch
        {
            for (_, del_ref) in h.staged_del_refs.drain() {
                h.uncommitted.remove_name(&del_ref.file_name);
            }
        }
    }

    /// Commits `active_segments` as the shard's segment set.
    ///
    /// Returns [`CommitOutcome::VisibleNotDurable`] when `atomic_rename` exposed the manifest but
    /// `fsync_dir` failed, or [`CommitOutcome::DurableWithMaintenanceError`] when `fsync_dir`
    /// succeeded but obsolete-file cleanup or WAL retirement failed afterwards.
    fn commit_manifest(
        &self,
        key: ShardKey,
        expected_epoch: u64,
        active_segments: &[(SegmentUlid, u32, u64, u128)],
        max_seq_no: Option<u64>,
        primary_term: u64,
    ) -> QuorixResult<()> {
        self.commit_manifest_with_outcome(
            key,
            active_segments,
            max_seq_no,
            primary_term,
            expected_epoch,
        )?
        .into_result()
    }

    fn commit_manifest_with_outcome(
        &self,
        key: ShardKey,
        active_segments: &[(SegmentUlid, u32, u64, u128)],
        max_seq_no: Option<u64>,
        primary_term: u64,
        expected_epoch: u64,
    ) -> QuorixResult<CommitOutcome> {
        let (
            handle_epoch,
            shard_dir,
            shard_uuid,
            wal_handle,
            commit_gen,
            uncommitted,
            commit_max_seq_no,
            min_wal_gen,
            del_refs,
            commit_term,
            global_checkpoint,
            recovery_pins,
        ) = {
            let mut shards = self.shards.lock().unwrap_or_else(|p| p.into_inner());
            let Some(h) = shards.get_mut(&key) else {
                return Err(Self::stale_handle_error(
                    "unknown",
                    key,
                    expected_epoch,
                    None,
                ));
            };
            if h.epoch != expected_epoch {
                return Err(Self::stale_handle_error(
                    "unknown",
                    key,
                    expected_epoch,
                    Some(h.epoch),
                ));
            }
            let handle_epoch = h.epoch;
            let commit_gen = h.next_commit_gen;
            h.next_commit_gen = h.next_commit_gen.saturating_add(1);
            let (commit_max_seq_no, min_wal_gen) = match max_seq_no {
                Some(max_seq_no) => {
                    // Coverage never goes back, and the WAL floor never passes a record above it.
                    let claimed = i64::try_from(max_seq_no)
                        .unwrap_or(i64::MAX)
                        .max(h.covered_max_seq_no);
                    // Operations above the global checkpoint stay in the log for the copies.
                    let keep_untracked = self
                        .keep_untracked_wal
                        .load(std::sync::atomic::Ordering::Acquire);
                    let kept = match h.global_checkpoint {
                        Some(global) => claimed.min(global),
                        None if keep_untracked => claimed.min(-1),
                        None => claimed,
                    };
                    let floor =
                        wal_floor_gen(&h.wal_gen_max_seq, &h.wal_chain_end, kept, h.active_wal_gen);
                    (claimed, floor.max(h.covered_min_wal_gen))
                }
                None => (h.covered_max_seq_no, h.covered_min_wal_gen),
            };
            let mut effective_del_refs = h.del_refs.clone();
            for (ulid, staged) in &h.staged_del_refs {
                effective_del_refs.insert(*ulid, staged.clone());
            }
            (
                handle_epoch,
                h.shard_dir.clone(),
                h.shard_uuid,
                Arc::clone(&h.wal),
                commit_gen,
                h.uncommitted.clone(),
                commit_max_seq_no,
                min_wal_gen,
                effective_del_refs,
                h.primary_term.max(primary_term).max(1),
                h.global_checkpoint,
                h.recovery_pins.clone(),
            )
        };
        let commit_max_seq_no_meta = SeqNo::from_raw(commit_max_seq_no)?;
        let seg_refs: Vec<SegmentFileRef> = active_segments
            .iter()
            .map(|(s_ulid, doc_count, size_bytes, xxh3)| {
                // Every commit keeps referencing the newest durable live docs of a segment, so
                // a merge commit or a commit without deletes never drops them.
                let del_ref = del_refs.get(s_ulid);
                let live_doc_count =
                    doc_count.saturating_sub(del_ref.map_or(0, |d| d.deleted_count));
                let seg_ref = SegmentFileRef::new(
                    *s_ulid,
                    format!("seg_{s_ulid}.qseg"),
                    *doc_count,
                    live_doc_count,
                    *size_bytes,
                )
                .with_qseg_file_xxh3_128(xxh3.to_le_bytes());
                match del_ref {
                    Some(d) => seg_ref.with_del_filename(d.file_name.clone(), d.del_gen),
                    None => seg_ref,
                }
            })
            .collect();
        let io = Arc::clone(&self.io);
        #[cfg(test)]
        let test_faults = Arc::clone(&self.test_faults);
        let buf_pool = Arc::clone(&self.buf_pool);
        let pins = (uncommitted.clone(), recovery_pins);
        let commit_dir = shard_dir.clone();
        let wal_keep = Arc::clone(&wal_handle);
        if !uncommitted.is_empty()
            && let Err(err) = sync_dir(&shard_dir)
        {
            self.discard_staged_del_refs(key, expected_epoch);
            return Err(err.into());
        }
        let commit_res = self.block_on(async move {
            let mut commit_meta = CommitMeta::new(
                commit_gen,
                shard_uuid,
                PrimaryTerm::new(commit_term),
                commit_max_seq_no_meta,
                commit_max_seq_no_meta,
                min_wal_gen,
                seg_refs,
            );
            if let Some(global) = global_checkpoint.and_then(|g| SeqNo::from_raw(g).ok()) {
                commit_meta = commit_meta.with_global_checkpoint(global);
            }
            #[cfg(not(test))]
            let commit_io = Arc::clone(&io);
            #[cfg(test)]
            let commit_io = Arc::new(FaultingNativeIo {
                inner: Arc::clone(&io),
                faults: test_faults,
            });
            let commit_mgr = ShardCommitManager::new(
                commit_io,
                Arc::clone(&buf_pool),
                commit_dir,
                shard_uuid,
                if commit_gen > 1 {
                    Some(commit_gen - 1)
                } else {
                    None
                },
            );
            // Every .qseg file was written with sync_data (flush) or fully synced
            // (SegmentFileStore) already, so no new data files are passed here; commit_next
            // issues the single full durability barrier (F_FULLFSYNC on macOS via
            // tmp_file.fsync() + fsync_dir()) before the manifest is durable. Segment files that
            // still wait for their manifest are pinned against cleanup.
            commit_mgr
                .commit_next_detailed(&commit_meta, &[], None, &BothPins(&pins.0, &pins.1))
                .await
        });
        let (fsynced_dir, mut post_commit_err) = match commit_res {
            Ok(report) => {
                let err = report.post_commit_error.map(|reason| QuorixError::Io {
                    reason,
                    caused_by: None,
                });
                (true, err)
            }
            Err(quorix_storage::CommitError::AfterRename(err)) => (false, Some(err)),
            Err(quorix_storage::CommitError::BeforeCommit(err)) => {
                self.discard_staged_del_refs(key, expected_epoch);
                return Err(err);
            }
        };
        let (same_handle, has_any_handle) = {
            let mut shards = self.shards.lock().unwrap_or_else(|p| p.into_inner());
            if let Some(h) = shards.get_mut(&key) {
                if h.epoch == handle_epoch {
                    for (ulid, del_ref) in h.staged_del_refs.drain() {
                        h.del_refs.insert(ulid, del_ref);
                    }
                    if fsynced_dir && max_seq_no.is_some() {
                        if commit_max_seq_no >= h.covered_max_seq_no {
                            h.covered_max_seq_no = commit_max_seq_no;
                            h.covered_min_wal_gen = h.covered_min_wal_gen.max(min_wal_gen);
                        }
                        // Retired generations need no more bookkeeping.
                        h.wal_gen_max_seq.retain(|gen_no, _| *gen_no >= min_wal_gen);
                        h.wal_chain_end.retain(|gen_no, _| *gen_no >= min_wal_gen);
                    }
                    (true, true)
                } else {
                    (false, true)
                }
            } else {
                (false, false)
            }
        };
        if same_handle {
            uncommitted.committed(
                active_segments,
                active_segments
                    .iter()
                    .filter_map(|(ulid, ..)| del_refs.get(ulid))
                    .map(|d| d.file_name.as_str()),
            );
            // Only retire WAL once `fsync_dir` made the manifest durable.
            if fsynced_dir {
                if commit_max_seq_no >= 0 {
                    self.discard_async_wal_through(
                        key,
                        u64::try_from(commit_max_seq_no).unwrap_or(0),
                    );
                }
                if min_wal_gen > 1
                    && let Err(err) = self.block_on(wal_handle.retire_before(min_wal_gen))
                    && post_commit_err.is_none()
                {
                    post_commit_err = Some(err);
                }
            }
        }
        if self.is_deleted(key) && !has_any_handle {
            // The shard was deleted while this commit ran and `on_index_deleted` could not stop
            // the writer or remove the directory under it.
            if let Ok(wal) = Arc::try_unwrap(wal_keep) {
                let _ = self.block_on(wal.shutdown());
            }
            let _ = std::fs::remove_dir_all(&shard_dir);
        }
        Ok(match (fsynced_dir, post_commit_err) {
            (false, Some(err)) => CommitOutcome::VisibleNotDurable(err),
            (true, Some(err)) => CommitOutcome::DurableWithMaintenanceError(err),
            (_, None) => CommitOutcome::Committed,
        })
    }

    #[allow(clippy::too_many_arguments)]
    fn write_segments_and_commit(
        &self,
        index: &str,
        key: ShardKey,
        segs: &[(SegmentUlid, u32, &[u8], u128)],
        active_segments: &[(SegmentUlid, u32, u64, u128)],
        max_seq_no: Option<u64>,
        primary_term: u64,
        expected_epoch: u64,
    ) -> QuorixResult<CommitOutcome> {
        if segs.is_empty() {
            return Ok(CommitOutcome::Committed);
        }
        let shard_dir = {
            let shards = self.shards.lock().unwrap_or_else(|p| p.into_inner());
            let Some(h) = shards.get(&key) else {
                return Err(Self::stale_handle_error(index, key, expected_epoch, None));
            };
            if h.epoch != expected_epoch {
                return Err(Self::stale_handle_error(
                    index,
                    key,
                    expected_epoch,
                    Some(h.epoch),
                ));
            }
            h.shard_dir.clone()
        };

        // Write all .qseg files and issue plain sync_data (fdatasync on Linux, plain fsync on
        // macOS) before the single durability barrier inside commit_next.
        if segs.len() == 1 {
            let (ulid, _doc_count, qseg_bytes, _xxh3) = segs[0];
            if let Err(err) = write_qseg_file_and_sync_data(
                &shard_dir.join(format!("seg_{ulid}.qseg")),
                qseg_bytes,
            ) {
                self.discard_staged_del_refs(key, expected_epoch);
                return Err(err);
            }
        } else {
            let workers = segs.len().min(8);
            let chunk_size = segs.len().div_ceil(workers);
            let shard_dir_ref = shard_dir.as_path();
            let results: Vec<QuorixResult<()>> = std::thread::scope(|scope| {
                let handles: Vec<_> = segs
                    .chunks(chunk_size)
                    .map(|chunk| {
                        scope.spawn(move || {
                            for &(ulid, _doc_count, qseg_bytes, _xxh3) in chunk {
                                write_qseg_file_and_sync_data(
                                    &shard_dir_ref.join(format!("seg_{ulid}.qseg")),
                                    qseg_bytes,
                                )?;
                            }
                            Ok::<_, QuorixError>(())
                        })
                    })
                    .collect();
                handles
                    .into_iter()
                    .map(|h| {
                        h.join().unwrap_or_else(|_| {
                            Err(QuorixError::Internal {
                                reason: "parallel .qseg persistence worker panicked".to_owned(),
                                caused_by: None,
                            })
                        })
                    })
                    .collect()
            });
            for res in results {
                if let Err(err) = res {
                    self.discard_staged_del_refs(key, expected_epoch);
                    return Err(err);
                }
            }
        }

        // `write_qseg_file_and_sync_data` does not insert into `uncommitted`, so sync the
        // directory entry renames here before `commit_manifest` writes `commit_<gen>.qmeta`.
        if let Err(err) = sync_dir(&shard_dir) {
            self.discard_staged_del_refs(key, expected_epoch);
            return Err(err.into());
        }
        self.commit_manifest_with_outcome(
            key,
            active_segments,
            max_seq_no,
            primary_term,
            expected_epoch,
        )
    }

    /// Writes an empty `commit_0000000000000001.qmeta` for a freshly created shard so a
    /// legitimately opened 0-document shard passes [`Self::probe_local_shard`].
    fn ensure_initial_commit(&self, key: ShardKey) -> QuorixResult<()> {
        let (epoch, shard_dir, next_commit_gen, term) = {
            let shards = self.shards.lock().unwrap_or_else(|p| p.into_inner());
            let Some(h) = shards.get(&key) else {
                return Ok(());
            };
            (
                h.epoch,
                h.shard_dir.clone(),
                h.next_commit_gen,
                h.primary_term,
            )
        };
        if next_commit_gen == 1 && !crate::recovery_files::has_commit_file(&shard_dir)? {
            self.commit_manifest(key, epoch, &[], None, term)?;
        }
        Ok(())
    }

    fn block_on<F: std::future::Future>(&self, fut: F) -> F::Output {
        tokio::task::block_in_place(|| self.runtime.block_on(fut))
    }
}

impl NodePersistence for DiskNodePersistence {
    fn has_local_data(&self, index: &str, key: ShardKey) -> bool {
        self.shard_dir_for(index, key).is_dir()
    }

    fn on_index_created(&self, index: &str, key: ShardKey) -> QuorixResult<()> {
        self.deleted
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .remove(&key);
        if self.ensure_shard(index, key)? {
            self.ensure_initial_commit(key)?;
            self.mark_shard(index, key)?;
        }
        Ok(())
    }

    fn on_index_deleted(&self, _index: &str, key: ShardKey) -> QuorixResult<()> {
        let _flush_guard = self
            .async_wal_flush_lock
            .lock()
            .unwrap_or_else(|p| p.into_inner());
        // Marked before the handle goes away: a commit or flush that is already running sees
        // it and neither recreates the shard nor leaves files behind.
        self.deleted
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .insert(key);
        self.drop_async_wal_key(key);
        // Before the files go: a mark without its shard would keep the shard closed.
        self.unmark_shard(key)?;
        let removed = {
            let mut shards = self.shards.lock().unwrap_or_else(|p| p.into_inner());
            shards.remove(&key)
        };
        drop(_flush_guard);
        if let Some(handle) = removed {
            self.discard_handle(handle);
        }
        Ok(())
    }

    fn on_wal_record(
        &self,
        index: &str,
        key: ShardKey,
        expected_epoch: u64,
        op: &WalOp<'_>,
    ) -> QuorixResult<()> {
        self.require_shard_epoch(index, key, expected_epoch)?;
        if self
            .async_wal_pending
            .load(std::sync::atomic::Ordering::Acquire)
        {
            let errs = self.flush_async_wal_keys(Some(&[key]));
            if let Some(err) = errs.get(&key) {
                self.record_async_wal_error(key, Some(expected_epoch), err.clone());
                return Err(err.clone());
            }
        }
        let wal_handle = {
            let shards = self.shards.lock().unwrap_or_else(|p| p.into_inner());
            let Some(h) = shards.get(&key) else {
                return Err(Self::stale_handle_error(index, key, expected_epoch, None));
            };
            if h.epoch != expected_epoch {
                return Err(Self::stale_handle_error(
                    index,
                    key,
                    expected_epoch,
                    Some(h.epoch),
                ));
            }
            h.wal.clone()
        };

        let record = wal_record(op, op.source.to_vec().into())?;
        let max_seq_no = i64::try_from(op.seq_no).unwrap_or(i64::MAX);
        {
            let mut shards = self.shards.lock().unwrap_or_else(|p| p.into_inner());
            if let Some(h) = shards.get_mut(&key)
                && h.epoch == expected_epoch
            {
                h.reserve_wal_append(max_seq_no);
            }
        }
        let receipt = self.block_on(wal_handle.append(op.primary_term.max(1), record))?;
        let mut shards = self.shards.lock().unwrap_or_else(|p| p.into_inner());
        if let Some(h) = shards.get_mut(&key)
            && h.epoch == expected_epoch
        {
            h.note_wal_append(receipt.start_wal_gen, receipt.end_wal_gen, max_seq_no);
        }
        Ok(())
    }

    fn on_wal_records_batch(
        &self,
        index: &str,
        key: ShardKey,
        expected_epoch: u64,
        primary_term: u64,
        records: Vec<WalBatchEntry>,
    ) -> QuorixResult<()> {
        self.require_shard_epoch(index, key, expected_epoch)?;
        if self
            .async_wal_pending
            .load(std::sync::atomic::Ordering::Acquire)
        {
            let errs = self.flush_async_wal_keys(Some(&[key]));
            if let Some(err) = errs.get(&key) {
                return Err(err.clone());
            }
        }
        self.write_wal_batch_no_drain(index, key, primary_term, records, expected_epoch)
    }

    fn on_wal_records_batches(
        &self,
        batches: Vec<ShardWalBatch>,
    ) -> BTreeMap<ShardKey, QuorixError> {
        let mut errors = BTreeMap::new();
        if batches.is_empty() {
            return errors;
        }
        if self
            .async_wal_pending
            .load(std::sync::atomic::Ordering::Acquire)
        {
            let keys: Vec<ShardKey> = batches.iter().map(|b| b.key).collect();
            errors.extend(self.flush_async_wal_keys(Some(&keys)));
        }
        // Snapshot open WAL handles strictly matching each batch's `expected_epoch`.
        let mut handles: HashMap<ShardKey, (u64, Arc<GroupCommitWal<NativeStorageIo>>)> =
            HashMap::with_capacity(batches.len());
        {
            let shards = self.shards.lock().unwrap_or_else(|p| p.into_inner());
            for batch in &batches {
                if batch.records.is_empty() || errors.contains_key(&batch.key) {
                    continue;
                }
                match shards.get(&batch.key) {
                    Some(h) if h.epoch == batch.expected_epoch => {
                        handles.insert(batch.key, (h.epoch, h.wal.clone()));
                    }
                    other => {
                        errors.insert(
                            batch.key,
                            Self::stale_handle_error(
                                &batch.index,
                                batch.key,
                                batch.expected_epoch,
                                other.map(|h| h.epoch),
                            ),
                        );
                    }
                }
            }
        }
        let mut prepared = Vec::with_capacity(batches.len());
        for batch in batches {
            if batch.records.is_empty() || errors.contains_key(&batch.key) {
                continue;
            }
            let Some((epoch, wal_handle)) = handles.get(&batch.key).cloned() else {
                errors.insert(
                    batch.key,
                    Self::stale_handle_error(&batch.index, batch.key, batch.expected_epoch, None),
                );
                continue;
            };
            let effective_term = batch.primary_term.max(1);
            match encode_wal_batch_entries(effective_term, batch.records) {
                Ok((wal_records, batch_max_seq_no)) => {
                    prepared.push((
                        batch.key,
                        epoch,
                        wal_handle,
                        effective_term,
                        batch_max_seq_no,
                        wal_records,
                    ));
                }
                Err(err) => {
                    errors.insert(batch.key, err);
                }
            }
        }
        if prepared.is_empty() {
            return errors;
        }
        // Reserve every shard's seq range before any append starts so concurrent commits never
        // advance the WAL floor past an in-flight batch. No lock is held while awaiting disk I/O.
        {
            let mut shards = self.shards.lock().unwrap_or_else(|p| p.into_inner());
            for (key, epoch, _, _, batch_max_seq_no, _) in &prepared {
                if let Some(h) = shards.get_mut(key)
                    && h.epoch == *epoch
                {
                    h.reserve_wal_append(*batch_max_seq_no);
                }
            }
        }
        let (submit_errors, outcomes) = self.block_on(async move {
            let mut submit_errors = Vec::new();
            let mut pending = Vec::with_capacity(prepared.len());
            // Enqueue every touched shard before awaiting any sync so all shard writers run
            // concurrently and overlapping requests coalesce on each shard's queue.
            for (key, epoch, wal_handle, effective_term, batch_max_seq_no, wal_records) in prepared
            {
                match wal_handle.submit_batch(effective_term, wal_records).await {
                    Ok(waiter) => pending.push((key, epoch, batch_max_seq_no, wal_handle, waiter)),
                    Err(err) => submit_errors.push((key, err)),
                }
            }
            // Wait for every submitted shard even if an earlier shard fails.
            let mut outcomes = Vec::with_capacity(pending.len());
            for (key, epoch, batch_max_seq_no, _wal_handle, waiter) in pending {
                outcomes.push((key, epoch, batch_max_seq_no, waiter.wait().await));
            }
            (submit_errors, outcomes)
        });
        for (key, err) in submit_errors {
            errors.insert(key, err);
        }
        let mut shards = self.shards.lock().unwrap_or_else(|p| p.into_inner());
        for (key, epoch, batch_max_seq_no, res) in outcomes {
            match res {
                Ok(receipt) => {
                    if let Some(h) = shards.get_mut(&key)
                        && h.epoch == epoch
                    {
                        h.note_wal_append(
                            receipt.start_wal_gen,
                            receipt.end_wal_gen,
                            batch_max_seq_no,
                        );
                    }
                }
                Err(err) => {
                    errors.insert(key, err);
                }
            }
        }
        errors
    }

    fn on_wal_records_batch_async(
        &self,
        index: &str,
        key: ShardKey,
        expected_epoch: u64,
        primary_term: u64,
        records: Vec<WalBatchEntry>,
    ) -> QuorixResult<()> {
        self.on_wal_records_batch_async_at(
            index,
            key,
            expected_epoch,
            primary_term,
            records,
            std::time::Instant::now(),
        )
    }

    fn async_wal_floor(&self, key: ShardKey) -> Option<i64> {
        let queue = self.async_wal.lock().unwrap_or_else(|p| p.into_inner());
        let queued = queue
            .batches
            .iter()
            .filter(|batch| batch.key == key)
            .flat_map(|batch| batch.records.iter().map(|record| record.seq_no))
            .min();
        let in_flight = queue.in_flight_floors.get(&key).copied();
        match (queued, in_flight) {
            (Some(a), Some(b)) => Some(a.min(b)),
            (Some(a), None) | (None, Some(a)) => Some(a),
            (None, None) => None,
        }
        .and_then(|seq| i64::try_from(seq).ok())
    }

    fn pending_async_wal_shards(
        &self,
        now: std::time::Instant,
    ) -> Vec<(ShardKey, Duration, usize)> {
        if !self
            .async_wal_pending
            .load(std::sync::atomic::Ordering::Acquire)
        {
            return Vec::new();
        }
        let queue = self.async_wal.lock().unwrap_or_else(|p| p.into_inner());
        let mut by_key: HashMap<ShardKey, (std::time::Instant, usize)> = HashMap::new();
        for batch in &queue.batches {
            by_key
                .entry(batch.key)
                .and_modify(|(oldest, bytes)| {
                    if batch.enqueued_at < *oldest {
                        *oldest = batch.enqueued_at;
                    }
                    *bytes = bytes.saturating_add(batch.bytes);
                })
                .or_insert((batch.enqueued_at, batch.bytes));
        }
        by_key
            .into_iter()
            .map(|(k, (oldest, bytes))| (k, now.saturating_duration_since(oldest), bytes))
            .collect()
    }

    fn flush_async_wal(&self, keys: &[ShardKey]) -> BTreeMap<ShardKey, QuorixError> {
        self.flush_async_wal_keys(Some(keys))
    }

    fn take_async_wal_errors(&self) -> BTreeMap<ShardKey, QuorixError> {
        if !self
            .has_async_wal_errors
            .load(std::sync::atomic::Ordering::Acquire)
        {
            return BTreeMap::new();
        }
        let pending = {
            let mut errs = self
                .async_wal_errors
                .lock()
                .unwrap_or_else(|p| p.into_inner());
            self.has_async_wal_errors
                .store(false, std::sync::atomic::Ordering::Release);
            std::mem::take(&mut *errs)
        };
        let shards = self.shards.lock().unwrap_or_else(|p| p.into_inner());
        let mut out = BTreeMap::new();
        for (key, failed_epoch, err) in pending {
            let still_same_handle = match (failed_epoch, shards.get(&key)) {
                (Some(expected), Some(h)) => h.epoch == expected,
                (Some(_), None) => true,
                (None, _) => true,
            };
            if still_same_handle {
                out.entry(key).or_insert(err);
            }
        }
        out
    }

    fn recover_closed_shard(
        &self,
        meta: &quorix_common::IndexMetadata,
        key: ShardKey,
        node: &quorix_common::NodeId,
    ) -> Option<QuorixResult<RecoveredIndexData>> {
        let refused = |reason: String| {
            Some(Err(QuorixError::StorageCorruption {
                reason,
                caused_by: None,
            }))
        };
        let layout =
            crate::split_files::inspect_index_layout(&self.index_dir_for(&meta.name, key.uuid));
        match layout.map(|l| crate::split_files::reconcile_disk_layout(l, meta, node)) {
            Ok(
                crate::split_files::LayoutAction::Open | crate::split_files::LayoutAction::Absent,
            ) => {}
            Ok(_) => return refused("its files do not fit the index".to_owned()),
            Err(err) => return Some(Err(err)),
        }
        // A missing directory may be a disk that is not there: never an empty shard for it.
        if let Err(err) = self
            .check_shard_there(&meta.name, key)
            .and_then(|()| Ok(std::fs::read_dir(self.shard_dir_for(&meta.name, key))?))
        {
            return Some(Err(err));
        }
        {
            let _flush_guard = self
                .async_wal_flush_lock
                .lock()
                .unwrap_or_else(|p| p.into_inner());
            self.drop_async_wal_key(key);
        }
        Some(self.recover_index_inner(&meta.name, key, false, false, true))
    }

    fn reopen_shard_data(
        &self,
        index: &str,
        key: ShardKey,
    ) -> Option<QuorixResult<RecoveredIndexData>> {
        {
            let _flush_guard = self
                .async_wal_flush_lock
                .lock()
                .unwrap_or_else(|p| p.into_inner());
            self.drop_async_wal_key(key);
            if let Err(err) = self.close_handle_for_reopen(index, key) {
                return Some(Err(err));
            }
        }
        Some(self.recover_existing_index(index, key))
    }

    fn on_checkpoints(
        &self,
        _index: &str,
        key: ShardKey,
        primary_term: u64,
        global_checkpoint: Option<i64>,
    ) -> QuorixResult<()> {
        let mut shards = self.shards.lock().unwrap_or_else(|p| p.into_inner());
        if let Some(h) = shards.get_mut(&key) {
            h.primary_term = h.primary_term.max(primary_term);
            h.global_checkpoint = match (h.global_checkpoint, global_checkpoint) {
                (Some(old), Some(new)) => Some(old.max(new)),
                (old, new) => new.or(old),
            };
        }
        Ok(())
    }

    fn on_segment_flushed(
        &self,
        index: &str,
        key: ShardKey,
        expected_epoch: u64,
        ulid: SegmentUlid,
        doc_count: u32,
        qseg_bytes: &[u8],
        file_xxh3_128: u128,
        active_segments: &[(SegmentUlid, u32, u64, u128)],
        max_seq_no: u64,
        primary_term: u64,
    ) -> QuorixResult<()> {
        self.on_segments_flushed(
            index,
            key,
            expected_epoch,
            &[(ulid, doc_count, qseg_bytes, file_xxh3_128)],
            active_segments,
            max_seq_no,
            primary_term,
        )
    }

    fn on_segments_flushed(
        &self,
        index: &str,
        key: ShardKey,
        expected_epoch: u64,
        segs: &[(SegmentUlid, u32, &[u8], u128)],
        active_segments: &[(SegmentUlid, u32, u64, u128)],
        max_seq_no: u64,
        primary_term: u64,
    ) -> QuorixResult<()> {
        self.on_segments_flushed_with_outcome(
            index,
            key,
            expected_epoch,
            segs,
            active_segments,
            max_seq_no,
            primary_term,
        )?
        .into_result()
    }

    fn shard_handle_epoch(&self, key: ShardKey) -> Option<u64> {
        self.shards
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .get(&key)
            .map(|h| h.epoch)
    }

    fn on_segments_flushed_with_outcome(
        &self,
        index: &str,
        key: ShardKey,
        expected_epoch: u64,
        segs: &[(SegmentUlid, u32, &[u8], u128)],
        active_segments: &[(SegmentUlid, u32, u64, u128)],
        max_seq_no: u64,
        primary_term: u64,
    ) -> QuorixResult<CommitOutcome> {
        self.write_segments_and_commit(
            index,
            key,
            segs,
            active_segments,
            (max_seq_no != NO_SEQ_NO_COVERAGE).then_some(max_seq_no),
            primary_term,
            expected_epoch,
        )
    }

    fn on_merged_segment_flushed(
        &self,
        index: &str,
        key: ShardKey,
        expected_epoch: u64,
        ulid: SegmentUlid,
        doc_count: u32,
        qseg_bytes: &[u8],
        file_xxh3_128: u128,
        active_segments: &[(SegmentUlid, u32, u64, u128)],
        primary_term: u64,
    ) -> QuorixResult<()> {
        self.on_merged_segment_flushed_with_outcome(
            index,
            key,
            expected_epoch,
            ulid,
            doc_count,
            qseg_bytes,
            file_xxh3_128,
            active_segments,
            primary_term,
        )?
        .into_result()
    }

    fn on_merged_segment_flushed_with_outcome(
        &self,
        index: &str,
        key: ShardKey,
        expected_epoch: u64,
        ulid: SegmentUlid,
        doc_count: u32,
        qseg_bytes: &[u8],
        file_xxh3_128: u128,
        active_segments: &[(SegmentUlid, u32, u64, u128)],
        primary_term: u64,
    ) -> QuorixResult<CommitOutcome> {
        self.write_segments_and_commit(
            index,
            key,
            &[(ulid, doc_count, qseg_bytes, file_xxh3_128)],
            active_segments,
            None,
            primary_term,
            expected_epoch,
        )
    }

    fn on_segments_replaced(
        &self,
        index: &str,
        key: ShardKey,
        expected_epoch: u64,
        active_segments: &[(SegmentUlid, u32, u64, u128)],
        max_seq_no: u64,
        primary_term: u64,
    ) -> QuorixResult<()> {
        self.on_segments_replaced_with_outcome(
            index,
            key,
            expected_epoch,
            active_segments,
            max_seq_no,
            primary_term,
        )?
        .into_result()
    }

    fn on_segments_replaced_with_outcome(
        &self,
        index: &str,
        key: ShardKey,
        expected_epoch: u64,
        active_segments: &[(SegmentUlid, u32, u64, u128)],
        max_seq_no: u64,
        primary_term: u64,
    ) -> QuorixResult<CommitOutcome> {
        self.require_shard_epoch(index, key, expected_epoch)?;
        self.commit_manifest_with_outcome(
            key,
            active_segments,
            (max_seq_no != NO_SEQ_NO_COVERAGE).then_some(max_seq_no),
            primary_term,
            expected_epoch,
        )
    }

    fn on_segments_merged(
        &self,
        index: &str,
        key: ShardKey,
        expected_epoch: u64,
        active_segments: &[(SegmentUlid, u32, u64, u128)],
        primary_term: u64,
    ) -> QuorixResult<()> {
        self.on_segments_merged_with_outcome(
            index,
            key,
            expected_epoch,
            active_segments,
            primary_term,
        )?
        .into_result()
    }

    fn on_segments_merged_with_outcome(
        &self,
        _index: &str,
        key: ShardKey,
        expected_epoch: u64,
        active_segments: &[(SegmentUlid, u32, u64, u128)],
        primary_term: u64,
    ) -> QuorixResult<CommitOutcome> {
        self.commit_manifest_with_outcome(key, active_segments, None, primary_term, expected_epoch)
    }

    fn segment_file_store(
        &self,
        index: &str,
        key: ShardKey,
        expected_epoch: u64,
    ) -> QuorixResult<Option<Arc<dyn SegmentFileStore>>> {
        let (shard_dir, uncommitted, file_gate) = {
            let shards = self.shards.lock().unwrap_or_else(|p| p.into_inner());
            let Some(h) = shards.get(&key) else {
                return Err(Self::stale_handle_error(index, key, expected_epoch, None));
            };
            if h.epoch != expected_epoch {
                return Err(Self::stale_handle_error(
                    index,
                    key,
                    expected_epoch,
                    Some(h.epoch),
                ));
            }
            (
                h.shard_dir.clone(),
                h.uncommitted.clone(),
                Arc::clone(&h.file_gate),
            )
        };
        Ok(Some(Arc::new(ShardSegmentFiles {
            index: index.to_owned(),
            key,
            epoch: expected_epoch,
            file_gate,
            shard_dir,
            uncommitted,
            #[cfg(test)]
            test_faults: Arc::clone(&self.test_faults),
        })))
    }

    fn open_segment_mmap(
        &self,
        _index: &str,
        key: ShardKey,
        ulid: SegmentUlid,
    ) -> QuorixResult<Option<Arc<quorix_index::qseg::QsegReader>>> {
        let shard_dir = {
            let shards = self.shards.lock().unwrap_or_else(|p| p.into_inner());
            let Some(h) = shards.get(&key) else {
                return Ok(None);
            };
            h.shard_dir.clone()
        };
        let seg_path = shard_dir.join(format!("seg_{ulid}.qseg"));
        if !seg_path.exists() {
            return Ok(None);
        }
        let io = Arc::clone(&self.io);
        let qseg = self.block_on(async move {
            quorix_index::qseg::QsegReader::open_from_storage(io.as_ref(), &seg_path)
                .await
                .map_err(QuorixError::from)
        })?;
        Ok(Some(Arc::new(qseg)))
    }

    fn persists_live_docs(&self) -> bool {
        true
    }

    fn persist_live_docs(
        &self,
        index: &str,
        key: ShardKey,
        expected_epoch: u64,
        live_docs: &[Arc<LiveDocs>],
    ) -> QuorixResult<()> {
        if live_docs.is_empty() {
            return Ok(());
        }
        let (handle_epoch, shard_dir, uncommitted) = {
            let shards = self.shards.lock().unwrap_or_else(|p| p.into_inner());
            let Some(h) = shards.get(&key) else {
                return Err(Self::stale_handle_error(index, key, expected_epoch, None));
            };
            if h.epoch != expected_epoch {
                return Err(Self::stale_handle_error(
                    index,
                    key,
                    expected_epoch,
                    Some(h.epoch),
                ));
            }
            (h.epoch, h.shard_dir.clone(), h.uncommitted.clone())
        };
        let mut written: Vec<(SegmentUlid, DelRef)> = Vec::with_capacity(live_docs.len());
        let mut result = Ok(());
        for live in live_docs {
            let ulid = live.segment_ulid();
            let file_name = del_filename(ulid, live.del_gen());
            // Pinned before the file appears: a commit cleanup that lists the directory in
            // between must not delete it.
            uncommitted.insert_name(&file_name);
            if let Err(err) = write_del_file(&shard_dir, &file_name, live) {
                uncommitted.remove_name(&file_name);
                result = Err(err);
                break;
            }
            written.push((
                ulid,
                DelRef {
                    del_gen: live.del_gen(),
                    file_name,
                    deleted_count: live.deleted_count(),
                },
            ));
        }
        // One directory sync makes every rename durable before the manifest references them.
        if result.is_ok()
            && let Err(err) = sync_dir(&shard_dir)
        {
            result = Err(err.into());
        }
        if let Err(err) = result {
            for (_, del_ref) in &written {
                uncommitted.remove_name(&del_ref.file_name);
            }
            return Err(err);
        }
        let mut shards = self.shards.lock().unwrap_or_else(|p| p.into_inner());
        if let Some(h) = shards.get_mut(&key)
            && h.epoch == handle_epoch
        {
            for (ulid, del_ref) in written {
                if let Some(old) = h.staged_del_refs.insert(ulid, del_ref)
                    && old.file_name != h.staged_del_refs[&ulid].file_name
                {
                    // A staged file that no commit referenced yet is not pinned anymore once
                    // replaced; the cleanup of the next commit removes it.
                    uncommitted.remove_name(&old.file_name);
                }
            }
        }
        Ok(())
    }

    fn pin_commit(&self, index: &str, key: ShardKey) -> QuorixResult<Box<dyn CommitPin>> {
        if !self.ensure_shard(index, key)? {
            return Err(QuorixError::IllegalState {
                reason: format!("index [{index}] was deleted"),
            });
        }
        for _ in 0..2 {
            let (epoch, dir, pins, term) = {
                let shards = self.shards.lock().unwrap_or_else(|p| p.into_inner());
                let Some(h) = shards.get(&key) else {
                    return Err(QuorixError::Internal {
                        reason: format!("missing shard handle for index [{index}]"),
                        caused_by: None,
                    });
                };
                (
                    h.epoch,
                    h.shard_dir.clone(),
                    h.recovery_pins.clone(),
                    h.primary_term,
                )
            };
            if let Some(pin) = pin_latest_commit(&dir, *key.uuid.as_bytes(), &pins)? {
                return Ok(Box::new(pin));
            }
            // A shard that never flushed a segment has no commit yet: write an empty one.
            self.commit_manifest(key, epoch, &[], None, term)?;
        }
        Err(QuorixError::Internal {
            reason: format!("index [{index}] has no commit to serve"),
            caused_by: None,
        })
    }

    fn begin_recovery(&self, index: &str, key: ShardKey) -> QuorixResult<Box<dyn RecoveryStore>> {
        self.begin_recovery_with_history(index, key, 0)
    }

    fn begin_recovery_with_history(
        &self,
        index: &str,
        key: ShardKey,
        history_id: u64,
    ) -> QuorixResult<Box<dyn RecoveryStore>> {
        let live = self.shard_dir_for(index, key);
        let store = DiskRecoveryStore::begin(
            live,
            key,
            &self.recoveries,
            self.split_shard_count(key.uuid),
            history_id,
        )?;
        // A copy that was removed here before (it was placed elsewhere) comes back.
        self.deleted
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .remove(&key);
        Ok(Box::new(store))
    }

    fn local_history_id(&self, index: &str, key: ShardKey) -> QuorixResult<Option<u64>> {
        crate::recovery_files::read_history_id(&self.shard_dir_for(index, key))
    }

    fn set_local_history_id(
        &self,
        index: &str,
        key: ShardKey,
        history_id: u64,
    ) -> QuorixResult<()> {
        let live = self.shard_dir_for(index, key);
        if !live.is_dir() {
            return Err(QuorixError::NoLocalCopy {
                index: format!("{index}[{}]", key.shard),
            });
        }
        crate::recovery_files::write_history_id(&live, history_id)
    }

    fn probe_local_shard(&self, index: &str, key: ShardKey) -> QuorixResult<(bool, Option<u64>)> {
        if self.recoveries.contains(&key) {
            return Ok((false, None));
        }
        let live = self.shard_dir_for(index, key);
        complete_swap(&live)?;
        crate::recovery_files::probe_shard_openable(&live, *key.uuid.as_bytes())
    }

    fn reset_empty_shard(&self, index: &str, key: ShardKey, history_id: u64) -> QuorixResult<()> {
        let Some(_hold) = self.recoveries.try_hold(key) else {
            return Err(QuorixError::ServiceUnavailable {
                reason: format!(
                    "cannot reset shard [{index}][{}] while recovery is running; retry shortly",
                    key.shard
                ),
            });
        };
        self.close_handle_for_removal(index, key)?;
        self.unmark_shard(key)?;
        let live = self.shard_dir_for(index, key);
        crate::recovery_files::remove_shard_dirs(&live)?;
        self.deleted
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .remove(&key);
        if !self.ensure_shard(index, key)? {
            return Err(QuorixError::IllegalState {
                reason: format!(
                    "shard [{index}][{}] could not be recreated empty",
                    key.shard
                ),
            });
        }
        if history_id > 0 {
            crate::recovery_files::write_history_id(&live, history_id)?;
        }
        self.ensure_initial_commit(key)?;
        Ok(())
    }

    fn discard_stale_disk_copy(&self, index: &str, key: ShardKey) -> QuorixResult<()> {
        let Some(_hold) = self.recoveries.try_hold(key) else {
            return Ok(());
        };
        self.close_handle_for_removal(index, key)?;
        self.unmark_shard(key)?;
        let live = self.shard_dir_for(index, key);
        crate::recovery_files::remove_shard_dirs(&live)
    }

    fn install_recovered(&self, index: &str, key: ShardKey) -> QuorixResult<RecoveredIndexData> {
        let live = self.shard_dir_for(index, key);
        // Without a sealed new directory an earlier attempt did the swap already.
        {
            let _flush_guard = self
                .async_wal_flush_lock
                .lock()
                .unwrap_or_else(|p| p.into_inner());
            self.drop_async_wal_key(key);
            self.close_handle_for_reopen(index, key)?;
        }
        if has_sealed_copy(&live) {
            complete_swap(&live)?;
        }
        self.recover_index(index, key)
    }

    fn on_segments_retired(
        &self,
        index: &str,
        key: ShardKey,
        expected_epoch: u64,
        ulids: &[SegmentUlid],
    ) -> QuorixResult<()> {
        if ulids.is_empty() {
            return Ok(());
        }
        let (shard_dir, uncommitted, del_files, recovery_pins) = {
            let mut shards = self.shards.lock().unwrap_or_else(|p| p.into_inner());
            let Some(h) = shards.get_mut(&key) else {
                return Err(Self::stale_handle_error(index, key, expected_epoch, None));
            };
            if h.epoch != expected_epoch {
                return Err(Self::stale_handle_error(
                    index,
                    key,
                    expected_epoch,
                    Some(h.epoch),
                ));
            }
            let del_files: Vec<String> = ulids
                .iter()
                .flat_map(|ulid| {
                    h.staged_del_refs
                        .remove(ulid)
                        .into_iter()
                        .chain(h.del_refs.remove(ulid))
                })
                .map(|d| d.file_name)
                .collect();
            (
                h.shard_dir.clone(),
                h.uncommitted.clone(),
                del_files,
                h.recovery_pins.clone(),
            )
        };
        // Files that a recovery serves stay; the next commit cleanup removes them once the
        // recovery released them.
        for ulid in ulids {
            let name = format!("seg_{ulid}.qseg");
            if recovery_pins.is_pinned(&name) {
                continue;
            }
            let seg_path = shard_dir.join(&name);
            match std::fs::remove_file(&seg_path) {
                Ok(()) => {}
                Err(err) if err.kind() == std::io::ErrorKind::NotFound => {}
                Err(err) => return Err(err.into()),
            }
            for suffix in quorix_storage::SEGMENT_SIDECAR_SUFFIXES {
                let sidecar_path = shard_dir.join(format!("{name}{suffix}"));
                match std::fs::remove_file(&sidecar_path) {
                    Ok(()) => {}
                    Err(err) if err.kind() == std::io::ErrorKind::NotFound => {}
                    Err(err) => return Err(err.into()),
                }
            }
        }
        // The live docs of a retired segment go with it; older generations are removed by the
        // commit cleanup once the retained manifests stop referencing them.
        for name in del_files {
            uncommitted.remove_name(&name);
            if recovery_pins.is_pinned(&name) {
                continue;
            }
            match std::fs::remove_file(shard_dir.join(&name)) {
                Ok(()) => {}
                Err(err) if err.kind() == std::io::ErrorKind::NotFound => {}
                Err(err) => return Err(err.into()),
            }
        }
        Ok(())
    }
}

fn del_corruption(reason: String) -> QuorixError {
    QuorixError::StorageCorruption {
        reason,
        caused_by: None,
    }
}

/// Reads and validates the live-docs file that `seg_ref` references. A referenced file that is
/// missing, truncated, corrupt or that belongs to another segment, document count or generation
/// fails the recovery: the segment would otherwise show documents that were deleted.
fn load_live_docs(
    shard_dir: &Path,
    seg_ref: &SegmentFileRef,
    ulid: SegmentUlid,
) -> QuorixResult<Option<(LiveDocs, DelRef)>> {
    let Some(file_name) = seg_ref.del_filename.as_deref() else {
        return Ok(None);
    };
    let path = shard_dir.join(file_name);
    let len = std::fs::metadata(&path)
        .map_err(|err| {
            del_corruption(format!(
                "live-docs file [{file_name}] of segment [{ulid}] is unreadable: {err}"
            ))
        })?
        .len();
    if len > MAX_DEL_FILE_BYTES as u64 {
        return Err(del_corruption(format!(
            "live-docs file [{file_name}] of segment [{ulid}] is {len} bytes, above the limit"
        )));
    }
    let bytes = std::fs::read(&path).map_err(|err| {
        del_corruption(format!(
            "live-docs file [{file_name}] of segment [{ulid}] is unreadable: {err}"
        ))
    })?;
    // The generation in the canonical file name has to match the header; manifests written by
    // replication carry their own `del_gen`, so that field is not compared.
    let name_gen = match parse_del_filename(file_name) {
        Some((name_ulid, name_gen)) if name_ulid == ulid => Some(name_gen),
        Some(_) => {
            return Err(del_corruption(format!(
                "live-docs file [{file_name}] does not belong to segment [{ulid}]"
            )));
        }
        None => None,
    };
    let (live, _header) = LiveDocs::decode_bytes(&bytes).map_err(|err| {
        del_corruption(format!(
            "live-docs file [{file_name}] of segment [{ulid}] is invalid: {err}"
        ))
    })?;
    // The segment itself is checked again against its `.qseg` when the engine restores it.
    if live.segment_ulid() != ulid
        || (seg_ref.doc_count != 0 && live.doc_count() != seg_ref.doc_count)
        || name_gen.is_some_and(|name_gen| name_gen != live.del_gen())
    {
        return Err(del_corruption(format!(
            "live-docs file [{file_name}] does not match segment [{ulid}] (documents {}, generation {})",
            live.doc_count(),
            live.del_gen()
        )));
    }
    let del_ref = DelRef {
        del_gen: live.del_gen(),
        file_name: file_name.to_owned(),
        deleted_count: live.deleted_count(),
    };
    Ok(Some((live, del_ref)))
}

/// Durably writes one `.del` file under its final name: temporary file, data `fsync`, rename.
/// The directory is synced by the caller once for all files of a batch.
fn write_del_file(shard_dir: &Path, file_name: &str, live: &LiveDocs) -> QuorixResult<()> {
    let (bytes, _header) = live.encode_bytes()?;
    let path = shard_dir.join(file_name);
    let tmp = qseg_temp_path(&path);
    let written = (|| -> std::io::Result<()> {
        let mut file = std::fs::File::create(&tmp)?;
        file.write_all(&bytes)?;
        quorix_common::durability::sync_all(&file)?;
        drop(file);
        std::fs::rename(&tmp, &path)
    })();
    if let Err(err) = written {
        let _ = std::fs::remove_file(&tmp);
        return Err(err.into());
    }
    Ok(())
}

/// Returns the sibling temporary path (`<name>.tmp`) that recovery treats as an orphan.
fn qseg_temp_path(path: &Path) -> PathBuf {
    let mut name = path.as_os_str().to_owned();
    name.push(".tmp");
    PathBuf::from(name)
}

fn write_qseg_file_and_sync_data(path: &Path, data: &[u8]) -> QuorixResult<()> {
    let tmp = qseg_temp_path(path);
    let written = (|| -> std::io::Result<()> {
        let mut file = std::fs::File::create(&tmp)?;
        file.write_all(data)?;
        quorix_common::durability::sync_data(&file)?;
        drop(file);
        std::fs::rename(&tmp, path)
    })();
    if let Err(err) = written {
        let _ = std::fs::remove_file(&tmp);
        return Err(err.into());
    }
    Ok(())
}

/// Syncs the directory entry changes (creates, renames) of `dir` to disk.
fn sync_dir(dir: &Path) -> std::io::Result<()> {
    #[cfg(unix)]
    {
        quorix_common::durability::sync_dir(dir)
    }
    #[cfg(not(unix))]
    {
        let _ = dir;
        Ok(())
    }
}

/// Streams finished `.qseg` bundles of one shard directory straight to their durable files.
struct ShardSegmentFiles {
    index: String,
    key: ShardKey,
    epoch: u64,
    file_gate: Arc<std::sync::RwLock<bool>>,
    shard_dir: PathBuf,
    uncommitted: UncommittedSegments,
    #[cfg(test)]
    test_faults: Arc<TestFaults>,
}

impl ShardSegmentFiles {
    fn final_path(&self, ulid: SegmentUlid) -> PathBuf {
        self.shard_dir.join(format!("seg_{ulid}.qseg"))
    }

    fn write_to_final_path(
        &self,
        writer: QsegWriter,
        tmp: &Path,
        path: &Path,
    ) -> QuorixResult<(QsegWriteSummary, Arc<quorix_index::qseg::QsegReader>)> {
        #[cfg(test)]
        if self
            .test_faults
            .fail_next_write_segment
            .swap(false, std::sync::atomic::Ordering::AcqRel)
        {
            // Create the partial temp file first so the error cleanup path is exercised.
            let _ = std::fs::File::create(tmp);
            return Err(QuorixError::Io {
                reason: "injected write_segment failure".to_owned(),
                caused_by: None,
            });
        }
        let mut summary = if writer.direct_prefix_matches_path(tmp) {
            writer.write_in_place_to_path(tmp, SEGMENT_WRITE_BUF_BYTES)?
        } else {
            let file = std::fs::File::create(tmp)?;
            let mut out = std::io::BufWriter::with_capacity(SEGMENT_WRITE_BUF_BYTES, file);
            let summary = writer.write_to_writer(&mut out)?;
            let file = out
                .into_inner()
                .map_err(std::io::IntoInnerError::into_error)?;
            quorix_common::durability::sync_data(&file)?;
            drop(file);
            summary
        };
        std::fs::rename(tmp, path)?;
        // `commit_manifest` issues one directory sync before writing `commit_<gen>.qmeta`.
        #[cfg(test)]
        let open_res = if self
            .test_faults
            .fail_next_open_mmap
            .swap(false, std::sync::atomic::Ordering::AcqRel)
        {
            Err(QuorixError::Io {
                reason: "injected open_path_mmap failure".to_owned(),
                caused_by: None,
            })
        } else {
            quorix_index::qseg::QsegReader::open_path_mmap(path).map_err(QuorixError::from)
        };
        #[cfg(not(test))]
        let open_res =
            quorix_index::qseg::QsegReader::open_path_mmap(path).map_err(QuorixError::from);
        let qseg = match open_res {
            Ok(qseg) => qseg,
            Err(err) => {
                // Remove the newly renamed file so a failed open leaves no orphan artifact.
                let _ = std::fs::remove_file(path);
                return Err(err);
            }
        };
        summary.path = path.to_path_buf();
        Ok((summary, Arc::new(qseg)))
    }
}

impl SegmentFileStore for ShardSegmentFiles {
    fn write_segment(
        &self,
        writer: QsegWriter,
    ) -> QuorixResult<(QsegWriteSummary, Arc<quorix_index::qseg::QsegReader>)> {
        let _open = self.file_gate.read().unwrap_or_else(|p| p.into_inner());
        if !*_open {
            return Err(DiskNodePersistence::stale_handle_error(
                &self.index,
                self.key,
                self.epoch,
                None,
            ));
        }
        let ulid = writer.segment_ulid();
        let path = self.final_path(ulid);
        let tmp = qseg_temp_path(&path);
        // Pinned before the file appears under its final name: a commit cleanup that lists the
        // directory in between must not delete it.
        self.uncommitted.insert(ulid);
        let result = self.write_to_final_path(writer, &tmp, &path);
        if result.is_err() {
            let _ = std::fs::remove_file(&tmp);
            self.uncommitted.remove(ulid);
        }
        result
    }

    fn discard_segment(&self, ulid: SegmentUlid) {
        let _open = self.file_gate.read().unwrap_or_else(|p| p.into_inner());
        if !*_open {
            return;
        }
        let remove_or_missing = |p: &Path| match std::fs::remove_file(p) {
            Ok(()) => true,
            Err(err) if err.kind() == std::io::ErrorKind::NotFound => true,
            Err(err) => {
                eprintln!(
                    "quorix: failed to remove discarded segment file {}: {err}",
                    p.display()
                );
                false
            }
        };
        let path = self.final_path(ulid);
        let mut all_removed = remove_or_missing(&qseg_temp_path(&path));
        all_removed &= remove_or_missing(&path);
        for suffix in quorix_storage::SEGMENT_SIDECAR_SUFFIXES {
            let mut os = path.as_os_str().to_os_string();
            os.push(suffix);
            all_removed &= remove_or_missing(&PathBuf::from(os));
        }
        // Keep the record pinned when any file could not be removed so a later cleanup retries it.
        if all_removed {
            self.uncommitted.remove(ulid);
        }
    }

    fn spill_dir(&self) -> Option<&Path> {
        Some(&self.shard_dir)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use quorix_common::IndexUuid;

    #[test]
    fn wal_record_keeps_version_and_marks_old_records_unknown() {
        let op = WalOp {
            seq_no: 4,
            primary_term: 3,
            version: 1_007,
            kind: WalOpKind::Index,
            routing: Some("r"),
            id: "a",
            source: b"{}",
        };
        let mut rec = wal_record(&op, WalSource::from(Vec::from(&b"{}"[..]))).expect("record");
        let back = replicated_op(&rec).expect("op");
        assert_eq!(
            (back.seq_no, back.primary_term, back.version),
            (4, 3, 1_007)
        );
        // A record from before versions were stored carries the placeholder `1` without the tag.
        rec.version = 1;
        assert_eq!(replicated_op(&rec).expect("op").version, 0);
    }

    fn make_async_entry(seq_no: u64, doc_id: &str, payload: &[u8]) -> WalBatchEntry {
        WalBatchEntry {
            seq_no,
            primary_term: 1,
            version: 1,
            kind: WalOpKind::Index,
            routing: None,
            doc_id: doc_id.to_owned(),
            canonical_source: Bytes::copy_from_slice(payload),
        }
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn async_wal_syncs_after_interval_and_survives_drop_without_shutdown() {
        let dir = std::env::temp_dir().join(format!(
            "quorix-async-wal-interval-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map_or(0, |d| d.as_nanos())
        ));
        std::fs::create_dir_all(&dir).expect("create temp dir");
        let io = Arc::new(NativeStorageIo::default_new().expect("native io"));
        let buf_pool = AlignedBufPool::new();
        let handle = tokio::runtime::Handle::current();
        let key = ShardKey::whole(IndexUuid::from_bytes([0xF3; 16]));
        let t0 = std::time::Instant::now();

        {
            let persistence = DiskNodePersistence::new(
                Arc::clone(&io),
                Arc::clone(&buf_pool),
                handle.clone(),
                vec![dir.clone()],
                1024 * 1024,
            );
            persistence
                .on_index_created("async_idx", key)
                .expect("create");
            let epoch = persistence.shard_handle_epoch(key).expect("open epoch");
            persistence
                .on_wal_records_batch_async_at(
                    "async_idx",
                    key,
                    epoch,
                    1,
                    vec![make_async_entry(0, "d0", b"{\"v\":0}")],
                    t0,
                )
                .expect("enqueue batch 0");
            assert_eq!(persistence.async_wal_floor(key), Some(0));

            // Before sync_interval (5 s): batch is not yet due.
            let before = persistence.pending_async_wal_shards(t0 + Duration::from_secs(4));
            assert_eq!(before.len(), 1);
            assert!(before[0].1 < Duration::from_secs(5));

            // At sync_interval (5 s): flush persists it to the WAL and clears the queue.
            let due = persistence.pending_async_wal_shards(t0 + Duration::from_secs(5));
            assert_eq!(due.len(), 1);
            assert!(due[0].1 >= Duration::from_secs(5));
            let errs = persistence.flush_async_wal(&[key]);
            assert!(errs.is_empty(), "unexpected flush errors: {errs:?}");
            assert_eq!(persistence.async_wal_floor(key), None);
            assert_eq!(persistence.async_wal_queued_bytes(), 0);

            // Drop without shutdown_all_wals (simulates SIGKILL after sync_interval).
            drop(persistence);
        }

        let reopened =
            DiskNodePersistence::new(io, buf_pool, handle, vec![dir.clone()], 1024 * 1024);
        let recovered = reopened
            .recover_existing_index("async_idx", key)
            .expect("recover after kill");
        assert_eq!(recovered.wal_records.len(), 1);
        assert_eq!(recovered.wal_records[0].seq_no, 0);
        assert_eq!(recovered.wal_records[0].id, "d0");
        reopened.shutdown_all_wals().expect("shutdown");
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn async_wal_queue_stays_bounded_with_write_through() {
        let dir = std::env::temp_dir().join(format!(
            "quorix-async-wal-bound-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map_or(0, |d| d.as_nanos())
        ));
        std::fs::create_dir_all(&dir).expect("create temp dir");
        let io = Arc::new(NativeStorageIo::default_new().expect("native io"));
        let buf_pool = AlignedBufPool::new();
        let handle = tokio::runtime::Handle::current();
        let key = ShardKey::whole(IndexUuid::from_bytes([0xF4; 16]));
        let limit = 2 * 1024;
        let payload = vec![b'x'; 512];

        {
            let persistence = DiskNodePersistence::new(
                Arc::clone(&io),
                Arc::clone(&buf_pool),
                handle.clone(),
                vec![dir.clone()],
                1024 * 1024,
            );
            persistence.set_async_wal_max_bytes(limit);
            persistence
                .on_index_created("bulk_async", key)
                .expect("create");
            let epoch = persistence.shard_handle_epoch(key).expect("open epoch");
            for seq in 0u64..16 {
                persistence
                    .on_wal_records_batch_async(
                        "bulk_async",
                        key,
                        epoch,
                        1,
                        vec![make_async_entry(seq, &format!("d{seq}"), &payload)],
                    )
                    .expect("enqueue or write through");
                assert!(
                    persistence.async_wal_queued_bytes() <= limit,
                    "queue exceeded limit: {} > {limit}",
                    persistence.async_wal_queued_bytes()
                );
            }
            // Drop without shutdown_all_wals: earlier batches must already be durable.
            drop(persistence);
        }

        let reopened =
            DiskNodePersistence::new(io, buf_pool, handle, vec![dir.clone()], 1024 * 1024);
        let recovered = reopened
            .recover_existing_index("bulk_async", key)
            .expect("recover");
        assert!(
            recovered.wal_records.len() >= 12,
            "expected write-through batches to survive kill, got {}",
            recovered.wal_records.len()
        );
        reopened.shutdown_all_wals().expect("shutdown");
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn async_wal_preserves_order_with_sync_write_and_discard() {
        let dir = std::env::temp_dir().join(format!(
            "quorix-async-wal-order-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map_or(0, |d| d.as_nanos())
        ));
        std::fs::create_dir_all(&dir).expect("create temp dir");
        let io = Arc::new(NativeStorageIo::default_new().expect("native io"));
        let buf_pool = AlignedBufPool::new();
        let handle = tokio::runtime::Handle::current();
        let key = ShardKey::whole(IndexUuid::from_bytes([0xF5; 16]));

        {
            let persistence = DiskNodePersistence::new(
                Arc::clone(&io),
                Arc::clone(&buf_pool),
                handle.clone(),
                vec![dir.clone()],
                1024 * 1024,
            );
            persistence
                .on_index_created("order_idx", key)
                .expect("create");
            let epoch = persistence.shard_handle_epoch(key).expect("open epoch");
            persistence
                .on_wal_records_batch_async(
                    "order_idx",
                    key,
                    epoch,
                    1,
                    vec![
                        make_async_entry(0, "d0", b"{\"v\":0}"),
                        make_async_entry(1, "d1", b"{\"v\":1}"),
                    ],
                )
                .expect("async enqueue");
            // Synchronous append must drain pending async batches first so seq order is 0, 1, 2.
            persistence
                .on_wal_record(
                    "order_idx",
                    key,
                    epoch,
                    &WalOp {
                        seq_no: 2,
                        primary_term: 1,
                        version: 1,
                        kind: WalOpKind::Index,
                        routing: None,
                        id: "d2",
                        source: b"{\"v\":2}",
                    },
                )
                .expect("sync append");
            assert_eq!(persistence.async_wal_queued_bytes(), 0);
            assert_eq!(persistence.async_wal_floor(key), None);

            // discard_async_wal_through keeps queued byte accounting consistent.
            persistence
                .on_wal_records_batch_async(
                    "order_idx",
                    key,
                    epoch,
                    1,
                    vec![
                        make_async_entry(3, "d3", b"{\"v\":3}"),
                        make_async_entry(4, "d4", b"{\"v\":4}"),
                    ],
                )
                .expect("async enqueue 2");
            assert!(persistence.async_wal_queued_bytes() > 0);
            persistence.discard_async_wal_through(key, 3);
            assert_eq!(persistence.async_wal_floor(key), Some(4));
            persistence.discard_async_wal_through(key, 4);
            assert_eq!(persistence.async_wal_queued_bytes(), 0);
            assert_eq!(persistence.async_wal_floor(key), None);
            drop(persistence);
        }

        let reopened =
            DiskNodePersistence::new(io, buf_pool, handle, vec![dir.clone()], 1024 * 1024);
        let recovered = reopened
            .recover_existing_index("order_idx", key)
            .expect("recover");
        let seqs: Vec<u64> = recovered.wal_records.iter().map(|op| op.seq_no).collect();
        assert_eq!(seqs, vec![0, 1, 2]);
        reopened.shutdown_all_wals().expect("shutdown");
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn async_wal_limit_eviction_preserves_other_shard_error() {
        struct FailDirObserver {
            target_dir: PathBuf,
            fail: std::sync::atomic::AtomicBool,
        }

        fn is_in_dir_qwal(dir: &Path, inode: u64) -> bool {
            use std::os::unix::fs::MetadataExt;
            std::fs::read_dir(dir)
                .into_iter()
                .flatten()
                .flatten()
                .any(|entry| {
                    let path = entry.path();
                    if path.is_dir() {
                        return is_in_dir_qwal(&path, inode);
                    }
                    path.extension().is_some_and(|ext| ext == "qwal")
                        && path.metadata().is_ok_and(|m| m.ino() == inode)
                })
        }

        impl quorix_common::durability::Observer for FailDirObserver {
            fn file_sync(&self, file: &std::fs::File) -> std::io::Result<()> {
                use std::os::unix::fs::MetadataExt;
                if self.fail.load(std::sync::atomic::Ordering::Acquire)
                    && is_in_dir_qwal(&self.target_dir, file.metadata()?.ino())
                {
                    return Err(std::io::Error::from_raw_os_error(5));
                }
                file.sync_all()
            }

            fn dir_sync(&self, dir: &Path) -> std::io::Result<()> {
                std::fs::File::open(dir)?.sync_all()
            }

            fn wal_segment_bytes(&self) -> u64 {
                1024 * 1024
            }
        }

        let dir = std::env::temp_dir().join(format!(
            "quorix-async-wal-evict-err-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map_or(0, |d| d.as_nanos())
        ));
        std::fs::create_dir_all(&dir).expect("create temp dir");
        let io = Arc::new(NativeStorageIo::default_new().expect("native io"));
        let buf_pool = AlignedBufPool::new();
        let handle = tokio::runtime::Handle::current();
        let key_b = ShardKey::whole(IndexUuid::from_bytes([0xB1; 16]));
        let key_c = ShardKey::whole(IndexUuid::from_bytes([0xC1; 16]));
        let key_a = ShardKey::whole(IndexUuid::from_bytes([0xA1; 16]));
        let limit = 1000;
        let payload = vec![b'x'; 320]; // ~390 bytes per entry

        let persistence = DiskNodePersistence::new(
            Arc::clone(&io),
            Arc::clone(&buf_pool),
            handle.clone(),
            vec![dir.clone()],
            1024 * 1024,
        );
        persistence.set_async_wal_max_bytes(limit);
        persistence
            .on_index_created("idx_b", key_b)
            .expect("create b");
        persistence
            .on_index_created("idx_c", key_c)
            .expect("create c");
        persistence
            .on_index_created("idx_a", key_a)
            .expect("create a");
        let eb = persistence.shard_handle_epoch(key_b).expect("epoch b");
        let ec = persistence.shard_handle_epoch(key_c).expect("epoch c");
        let ea = persistence.shard_handle_epoch(key_a).expect("epoch a");

        let obs = Arc::new(FailDirObserver {
            target_dir: persistence.shard_dir_for("idx_b", key_b),
            fail: std::sync::atomic::AtomicBool::new(false),
        });
        quorix_common::durability::observe(Some(
            Arc::clone(&obs) as Arc<dyn quorix_common::durability::Observer>
        ));

        let t0 = std::time::Instant::now();
        persistence
            .on_wal_records_batch_async_at(
                "idx_b",
                key_b,
                eb,
                1,
                vec![make_async_entry(0, "b0", &payload)],
                t0,
            )
            .expect("enqueue b");
        persistence
            .on_wal_records_batch_async_at(
                "idx_c",
                key_c,
                ec,
                1,
                vec![make_async_entry(0, "c0", &payload)],
                t0,
            )
            .expect("enqueue c");

        // Fail shard B's WAL sync when shard A forces eviction of the oldest batch (B).
        obs.fail.store(true, std::sync::atomic::Ordering::Release);
        persistence
            .on_wal_records_batch_async_at(
                "idx_a",
                key_a,
                ea,
                1,
                vec![make_async_entry(0, "a0", &payload)],
                t0,
            )
            .expect("shard A write-through must succeed even when shard B fails");
        quorix_common::durability::observe(None);

        let reported = persistence.take_async_wal_errors();
        assert!(
            reported.contains_key(&key_b),
            "shard B error was swallowed: {reported:?}"
        );
        assert!(
            !reported.contains_key(&key_a),
            "healthy shard A must not be marked failed: {reported:?}"
        );
        assert!(
            !reported.contains_key(&key_c),
            "unrelated shard C must remain untouched: {reported:?}"
        );
        assert!(
            persistence.async_wal_floor(key_c).is_some(),
            "only oldest batch (B) needed to be evicted; C should still be queued"
        );
        assert!(persistence.async_wal_queued_bytes() <= limit);

        drop(persistence);
        let reopened =
            DiskNodePersistence::new(io, buf_pool, handle, vec![dir.clone()], 1024 * 1024);
        let rec_a = reopened
            .recover_existing_index("idx_a", key_a)
            .expect("recover a");
        assert_eq!(rec_a.wal_records.len(), 1);
        assert_eq!(rec_a.wal_records[0].id, "a0");
        reopened.shutdown_all_wals().expect("shutdown");
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn async_wal_drained_batch_is_dropped_after_shard_reopen() {
        let dir = std::env::temp_dir().join(format!(
            "quorix-async-wal-stale-epoch-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map_or(0, |d| d.as_nanos())
        ));
        std::fs::create_dir_all(&dir).expect("create temp dir");
        let io = Arc::new(NativeStorageIo::default_new().expect("native io"));
        let buf_pool = AlignedBufPool::new();
        let handle = tokio::runtime::Handle::current();
        let key = ShardKey::whole(IndexUuid::from_bytes([0xE1; 16]));

        let persistence = Arc::new(DiskNodePersistence::new(
            Arc::clone(&io),
            Arc::clone(&buf_pool),
            handle.clone(),
            vec![dir.clone()],
            1024 * 1024,
        ));
        persistence
            .on_index_created("stale_idx", key)
            .expect("create");
        let epoch_before = persistence.shard_handle_epoch(key).expect("epoch before");
        persistence
            .on_wal_records_batch_async(
                "stale_idx",
                key,
                epoch_before,
                1,
                vec![make_async_entry(0, "stale0", b"{\"v\":0}")],
            )
            .expect("enqueue");

        // Simulate a shard reopen completing strictly between drain and write (bypassing
        // async_wal_flush_lock so the epoch check itself is proven).
        let p_hook = Arc::clone(&persistence);
        *persistence
            .test_faults
            .after_async_drain_hook
            .lock()
            .unwrap_or_else(|p| p.into_inner()) = Some(Box::new(move |_| {
            p_hook
                .close_handle_for_reopen("stale_idx", key)
                .expect("close handle");
            p_hook
                .recover_existing_index("stale_idx", key)
                .expect("recover new handle");
        }));

        let errs = persistence.flush_async_wal(&[key]);
        assert!(
            errs.is_empty(),
            "stale drained batch must be dropped, not error: {errs:?}"
        );
        let epoch_after = persistence.shard_handle_epoch(key).expect("epoch after");
        assert!(epoch_after > epoch_before, "expected new shard epoch");

        // A new write on the reopened shard must succeed cleanly.
        persistence
            .on_wal_records_batch(
                "stale_idx",
                key,
                epoch_after,
                1,
                vec![make_async_entry(1, "fresh1", b"{\"v\":1}")],
            )
            .expect("write fresh record");
        persistence.shutdown_all_wals().expect("shutdown");

        let reopened =
            DiskNodePersistence::new(io, buf_pool, handle, vec![dir.clone()], 1024 * 1024);
        let recovered = reopened
            .recover_existing_index("stale_idx", key)
            .expect("recover");
        let ids: Vec<&str> = recovered
            .wal_records
            .iter()
            .map(|r| r.id.as_str())
            .collect();
        assert_eq!(ids, vec!["fresh1"], "stale batch leaked into reopened WAL");
        reopened.shutdown_all_wals().expect("shutdown");
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn async_wal_reopen_waits_for_in_flight_flush() {
        let dir = std::env::temp_dir().join(format!(
            "quorix-async-wal-reopen-wait-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map_or(0, |d| d.as_nanos())
        ));
        std::fs::create_dir_all(&dir).expect("create temp dir");
        let io = Arc::new(NativeStorageIo::default_new().expect("native io"));
        let buf_pool = AlignedBufPool::new();
        let handle = tokio::runtime::Handle::current();
        let key = ShardKey::whole(IndexUuid::from_bytes([0xE2; 16]));

        let persistence = Arc::new(DiskNodePersistence::new(
            Arc::clone(&io),
            Arc::clone(&buf_pool),
            handle.clone(),
            vec![dir.clone()],
            1024 * 1024,
        ));
        persistence
            .on_index_created("wait_idx", key)
            .expect("create");
        let epoch = persistence.shard_handle_epoch(key).expect("open epoch");
        persistence
            .on_wal_records_batch_async(
                "wait_idx",
                key,
                epoch,
                1,
                vec![make_async_entry(0, "inflight0", b"{\"v\":0}")],
            )
            .expect("enqueue");

        let (entered_tx, entered_rx) = std::sync::mpsc::sync_channel(0);
        let (release_tx, release_rx) = std::sync::mpsc::sync_channel(0);
        *persistence
            .test_faults
            .after_async_drain_hook
            .lock()
            .unwrap_or_else(|p| p.into_inner()) = Some(Box::new(move |_| {
            entered_tx.send(()).expect("signal entered");
            release_rx.recv().expect("wait release");
        }));

        let p_flush = Arc::clone(&persistence);
        let flush_thread = std::thread::spawn(move || p_flush.flush_async_wal(&[key]));
        entered_rx.recv().expect("flush entered hook");

        assert!(
            persistence.async_wal_flush_lock.try_lock().is_err(),
            "in-flight flush must hold async_wal_flush_lock"
        );

        let (reopen_started_tx, reopen_started_rx) = std::sync::mpsc::sync_channel(0);
        let p_reopen = Arc::clone(&persistence);
        let reopen_thread = std::thread::spawn(move || {
            reopen_started_tx.send(()).expect("signal reopen start");
            p_reopen.reopen_shard_data("wait_idx", key)
        });
        reopen_started_rx.recv().expect("reopen started");
        // Release the flush only after reopen has entered the call; because reopen waits on
        // async_wal_flush_lock, the recovered WAL must already contain `inflight0`.
        release_tx.send(()).expect("release flush");

        let errs = flush_thread.join().expect("flush thread");
        assert!(errs.is_empty(), "unexpected flush errors: {errs:?}");
        let recovered = reopen_thread
            .join()
            .expect("reopen thread")
            .expect("some reopen result")
            .expect("reopen ok");
        let ids: Vec<&str> = recovered
            .wal_records
            .iter()
            .map(|r| r.id.as_str())
            .collect();
        assert_eq!(
            ids,
            vec!["inflight0"],
            "reopen must wait for in-flight flush before closing and recovering"
        );
        persistence.shutdown_all_wals().expect("shutdown");
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn wal_batch_and_segment_flush_recycle_obsolete_wal_segments() {
        let dir = std::env::temp_dir().join(format!(
            "quorix-wal-recycle-test-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map_or(0, |d| d.as_nanos())
        ));
        std::fs::create_dir_all(&dir).expect("create temp dir");
        let io = Arc::new(NativeStorageIo::default_new().expect("native io"));
        let buf_pool = AlignedBufPool::new();
        let handle = tokio::runtime::Handle::current();
        let wal_seg_size = 1024 * 1024;
        let persistence = DiskNodePersistence::new(
            Arc::clone(&io),
            Arc::clone(&buf_pool),
            handle.clone(),
            vec![dir.clone()],
            wal_seg_size,
        );

        let uuid = ShardKey::whole(IndexUuid::from_bytes([7u8; 16]));
        persistence
            .on_index_created("logs", uuid)
            .expect("create index");

        // Write enough batched WAL records to roll across several 1 MiB WAL segments.
        let payload = vec![b'a'; 128 * 1024];
        let mut seq = 1u64;
        for _ in 0..8 {
            let batch: Vec<WalBatchEntry> = (0..4)
                .map(|_| {
                    let s = seq;
                    seq += 1;
                    WalBatchEntry {
                        seq_no: s,
                        primary_term: 1,
                        version: 1,
                        kind: WalOpKind::Index,
                        routing: None,
                        doc_id: format!("d-{s}"),
                        canonical_source: payload.clone().into(),
                    }
                })
                .collect();
            persistence
                .on_wal_records_batch(
                    "logs",
                    uuid,
                    persistence.shard_handle_epoch(uuid).expect("epoch"),
                    1,
                    batch,
                )
                .expect("wal batch");
        }

        let wal_dir = persistence.shard_dir_for("logs", uuid).join("wal");
        let active_before = std::fs::read_dir(&wal_dir)
            .expect("read wal dir")
            .filter_map(Result::ok)
            .filter(|e| {
                let n = e.file_name();
                let s = n.to_string_lossy();
                s.starts_with("wal_") && s.ends_with(".qwal") && !s.starts_with("wal_recycle_")
            })
            .count();
        assert!(
            active_before >= 3,
            "expected at least 3 active WAL segments before flush, got {active_before}"
        );

        // Flush a segment commit referencing the current active WAL gen.
        let ulid = SegmentUlid::from_bytes([1u8; 16]);
        let mut writer = QsegWriter::new(ulid, 1).expect("qseg writer");
        writer
            .add_section(quorix_index::qseg::SectionKind::Postings, vec![0x5A; 4096])
            .expect("section");
        let (qseg_bytes, summary) = writer.into_bytes().expect("qseg bytes");
        persistence
            .on_segment_flushed(
                "logs",
                uuid,
                persistence.shard_handle_epoch(uuid).expect("epoch"),
                ulid,
                1,
                &qseg_bytes,
                summary.file_xxh3_128,
                &[(ulid, 1, qseg_bytes.len() as u64, summary.file_xxh3_128)],
                seq - 1,
                1,
            )
            .expect("flush segment");

        let mut active_after = 0usize;
        let mut recycled_after = 0usize;
        for entry in std::fs::read_dir(&wal_dir).expect("read wal dir") {
            let name = entry.expect("entry").file_name();
            let s = name.to_string_lossy();
            if s.starts_with("wal_recycle_") && s.ends_with(".qwal") {
                recycled_after += 1;
            } else if s.starts_with("wal_") && s.ends_with(".qwal") {
                active_after += 1;
            }
        }
        assert!(
            active_after <= 2,
            "expected obsolete active WAL segments to be retired, got {active_after}"
        );
        assert!(
            recycled_after <= DEFAULT_MAX_RECYCLED_WAL_SEGMENTS,
            "expected recycled WAL segments <= {DEFAULT_MAX_RECYCLED_WAL_SEGMENTS}, got {recycled_after}"
        );

        // Write one trailing batch after flush and verify clean shutdown succeeds.
        persistence
            .on_wal_records_batch(
                "logs",
                uuid,
                persistence.shard_handle_epoch(uuid).expect("epoch"),
                1,
                vec![WalBatchEntry {
                    seq_no: seq,
                    primary_term: 1,
                    version: 1,
                    kind: WalOpKind::Index,
                    routing: None,
                    doc_id: format!("d-{seq}"),
                    canonical_source: br#"{"ok":true}"#.to_vec().into(),
                }],
            )
            .expect("trailing wal batch");
        persistence.shutdown_all_wals().expect("shutdown wals");
        drop(persistence);

        // The next start does not know the retired files of this run: they must not stay.
        let restarted =
            DiskNodePersistence::new(io, buf_pool, handle, vec![dir.clone()], wal_seg_size);
        tokio::task::block_in_place(|| restarted.recover_existing_index("logs", uuid))
            .expect("recover");
        let left: Vec<_> = std::fs::read_dir(&wal_dir)
            .expect("read wal dir")
            .filter_map(Result::ok)
            .map(|e| e.file_name().to_string_lossy().into_owned())
            .filter(|name| name.starts_with("wal_recycle_"))
            .collect();
        assert!(
            left.is_empty(),
            "retired WAL files stay after a restart: {left:?}"
        );
        restarted.shutdown_all_wals().expect("shutdown wals");
        let _ = std::fs::remove_dir_all(&dir);
    }

    fn latest_commit_meta(shard_dir: &Path) -> CommitMeta {
        let mut best: Option<(u64, PathBuf)> = None;
        for entry in std::fs::read_dir(shard_dir).expect("read shard dir") {
            let path = entry.expect("entry").path();
            let Some(commit_gen) = path
                .file_name()
                .and_then(|n| n.to_str())
                .and_then(quorix_storage::parse_commit_meta_filename)
            else {
                continue;
            };
            if best.as_ref().is_none_or(|(g, _)| commit_gen > *g) {
                best = Some((commit_gen, path));
            }
        }
        let (_, path) = best.expect("a commit manifest exists");
        quorix_storage::decode_commit_meta(&std::fs::read(path).expect("read manifest"))
            .expect("decode manifest")
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn merge_commit_keeps_coverage_and_pins_unregistered_segments() {
        let dir = std::env::temp_dir().join(format!(
            "quorix-merge-commit-test-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map_or(0, |d| d.as_nanos())
        ));
        std::fs::create_dir_all(&dir).expect("create temp dir");
        let io = Arc::new(NativeStorageIo::default_new().expect("native io"));
        let persistence = DiskNodePersistence::new(
            Arc::clone(&io),
            AlignedBufPool::new(),
            tokio::runtime::Handle::current(),
            vec![dir.clone()],
            1024 * 1024,
        );
        let uuid = ShardKey::whole(IndexUuid::from_bytes([8u8; 16]));
        persistence
            .on_index_created("logs", uuid)
            .expect("create index");
        let shard_dir = persistence.shard_dir_for("logs", uuid);

        let entry = |seq_no: u64| WalBatchEntry {
            seq_no,
            primary_term: 1,
            version: 1,
            kind: WalOpKind::Index,
            routing: None,
            doc_id: format!("d-{seq_no}"),
            canonical_source: br#"{"a":1}"#.to_vec().into(),
        };
        let epoch = persistence.shard_handle_epoch(uuid).expect("epoch");
        persistence
            .on_wal_records_batch("logs", uuid, epoch, 1, (0..3).map(entry).collect())
            .expect("wal batch");
        let covered = SegmentUlid::from_bytes([1u8; 16]);
        let bytes = b"dummy-qseg-bytes-for-merge-commit-test";
        persistence
            .on_segment_flushed(
                "logs",
                uuid,
                epoch,
                covered,
                3,
                bytes,
                0,
                &[(covered, 3, bytes.len() as u64, 0)],
                2,
                1,
            )
            .expect("flush segment");
        assert_eq!(latest_commit_meta(&shard_dir).max_seq_no.as_i64(), 2);

        // A segment written by an auto-flush that no manifest references yet.
        let store = persistence
            .segment_file_store("logs", uuid, epoch)
            .expect("file store")
            .expect("persistence has a file store");
        let mut writer = QsegWriter::new(SegmentUlid::from_bytes([2u8; 16]), 2).expect("writer");
        writer
            .add_section(
                quorix_index::qseg::SectionKind::Postings,
                vec![0x5Au8; 4096],
            )
            .expect("section");
        let unregistered = writer.segment_ulid();
        store.write_segment(writer).expect("write unregistered");

        // Writes acknowledged while the merge ran.
        persistence
            .on_wal_records_batch("logs", uuid, epoch, 1, (3..8).map(entry).collect())
            .expect("wal batch");
        persistence
            .on_segments_merged(
                "logs",
                uuid,
                epoch,
                &[(covered, 3, bytes.len() as u64, 0)],
                1,
            )
            .expect("merge commit");

        let meta = latest_commit_meta(&shard_dir);
        assert_eq!(
            meta.max_seq_no.as_i64(),
            2,
            "a merge commit must not claim writes that are in no segment file"
        );
        assert!(
            shard_dir.join(format!("seg_{unregistered}.qseg")).exists(),
            "cleanup must keep a written segment that no manifest references yet"
        );

        // A merge of a deleted index is refused before touching disk.
        persistence
            .on_index_deleted("logs", uuid)
            .expect("delete index");
        assert!(matches!(
            persistence.on_segments_merged(
                "logs",
                uuid,
                epoch,
                &[(covered, 3, bytes.len() as u64, 0)],
                1,
            ),
            Err(QuorixError::ServiceUnavailable { .. })
        ));
        assert!(!shard_dir.exists());
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn wal_floor_gen_keeps_the_first_generation_with_a_record_above_the_coverage() {
        let marks = BTreeMap::from([(3u64, 10i64), (4, 20), (6, 35)]);
        let no_chains = BTreeMap::new();
        assert_eq!(
            wal_floor_gen(&marks, &no_chains, 35, 7),
            7,
            "everything is covered"
        );
        assert_eq!(wal_floor_gen(&marks, &no_chains, 20, 7), 6);
        assert_eq!(wal_floor_gen(&marks, &no_chains, 19, 7), 4);
        assert_eq!(wal_floor_gen(&marks, &no_chains, 9, 7), 3);
        assert_eq!(wal_floor_gen(&marks, &no_chains, -1, 7), 3);
        assert_eq!(wal_floor_gen(&BTreeMap::new(), &no_chains, 5, 2), 2);
        assert_eq!(
            wal_floor_gen(&marks, &no_chains, 0, 2),
            2,
            "never above the active generation"
        );
        // Continuation chains spanning 48 -> 49 -> 50 keep gen 48 while gen 50 is still needed.
        let marks_chain = BTreeMap::from([(48u64, 10i64), (49, 10), (50, 20)]);
        let chains = BTreeMap::from([(48u64, 49u64), (49u64, 50u64)]);
        assert_eq!(wal_floor_gen(&marks_chain, &chains, 15, 50), 48);
        assert_eq!(wal_floor_gen(&marks_chain, &chains, 20, 51), 51);
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn refresh_commit_keeps_wal_generations_above_its_coverage() {
        let dir = std::env::temp_dir().join(format!(
            "quorix-partial-coverage-test-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map_or(0, |d| d.as_nanos())
        ));
        std::fs::create_dir_all(&dir).expect("create temp dir");
        let io = Arc::new(NativeStorageIo::default_new().expect("native io"));
        let persistence = DiskNodePersistence::new(
            Arc::clone(&io),
            AlignedBufPool::new(),
            tokio::runtime::Handle::current(),
            vec![dir.clone()],
            1024 * 1024,
        );
        let uuid = ShardKey::whole(IndexUuid::from_bytes([9u8; 16]));
        persistence
            .on_index_created("logs", uuid)
            .expect("create index");
        let shard_dir = persistence.shard_dir_for("logs", uuid);

        let payload = vec![b'a'; 128 * 1024];
        let mut seq = 0u64;
        for _ in 0..6 {
            let batch: Vec<WalBatchEntry> = (0..4)
                .map(|_| {
                    let s = seq;
                    seq += 1;
                    WalBatchEntry {
                        seq_no: s,
                        primary_term: 1,
                        version: 1,
                        kind: WalOpKind::Index,
                        routing: None,
                        doc_id: format!("d-{s}"),
                        canonical_source: payload.clone().into(),
                    }
                })
                .collect();
            persistence
                .on_wal_records_batch(
                    "logs",
                    uuid,
                    persistence.shard_handle_epoch(uuid).expect("epoch"),
                    1,
                    batch,
                )
                .expect("wal batch");
        }

        // Only seq 0..=5 are in the flushed segment; the records above it sit in later
        // generations, which a commit must not retire.
        let ulid = SegmentUlid::from_bytes([1u8; 16]);
        let bytes = b"dummy-qseg-bytes-for-partial-coverage-test";
        persistence
            .on_segment_flushed(
                "logs",
                uuid,
                persistence.shard_handle_epoch(uuid).expect("epoch"),
                ulid,
                6,
                bytes,
                0,
                &[(ulid, 6, bytes.len() as u64, 0)],
                5,
                1,
            )
            .expect("flush segment");
        let (expected_floor, active) = {
            let shards = persistence.shards.lock().expect("shards");
            let h = shards.get(&uuid).expect("handle");
            (
                wal_floor_gen(&h.wal_gen_max_seq, &h.wal_chain_end, 5, h.active_wal_gen),
                h.active_wal_gen,
            )
        };
        assert!(
            expected_floor < active,
            "records above seq 5 are in older generations"
        );
        let meta = latest_commit_meta(&shard_dir);
        assert_eq!(meta.max_seq_no.as_i64(), 5);
        assert_eq!(meta.min_wal_gen, expected_floor);

        // A commit that covers nothing claims nothing, not even seq 0.
        persistence
            .on_segments_replaced(
                "logs",
                uuid,
                persistence.shard_handle_epoch(uuid).expect("epoch"),
                &[(ulid, 6, bytes.len() as u64, 0)],
                NO_SEQ_NO_COVERAGE,
                1,
            )
            .expect("commit without coverage");
        assert_eq!(latest_commit_meta(&shard_dir).max_seq_no.as_i64(), 5);

        persistence.shutdown_all_wals().expect("shutdown wals");
        let _ = std::fs::remove_dir_all(&dir);
    }

    fn temp_test_dir(tag: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!(
            "quorix-{tag}-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map_or(0, |d| d.as_nanos())
        ));
        std::fs::create_dir_all(&dir).expect("create temp dir");
        dir
    }

    fn live_docs_with(
        ulid: SegmentUlid,
        doc_count: u32,
        deleted: &[u32],
        del_gen: u64,
    ) -> LiveDocs {
        let mut live = LiveDocs::new_all_live(ulid, doc_count).expect("live docs");
        for doc in deleted {
            live.delete(*doc).expect("delete");
        }
        live.set_del_gen(del_gen);
        live
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn commits_reference_the_newest_live_docs_and_drop_superseded_files() {
        let dir = temp_test_dir("live-docs-commit");
        let persistence = DiskNodePersistence::new(
            Arc::new(NativeStorageIo::default_new().expect("native io")),
            AlignedBufPool::new(),
            tokio::runtime::Handle::current(),
            vec![dir.clone()],
            1024 * 1024,
        );
        let uuid = ShardKey::whole(IndexUuid::from_bytes([11u8; 16]));
        persistence
            .on_index_created("logs", uuid)
            .expect("create index");
        let shard_dir = persistence.shard_dir_for("logs", uuid);
        let ulid = SegmentUlid::from_bytes([3u8; 16]);
        let active = [(ulid, 100u32, 4096u64, 0u128)];
        assert!(persistence.persists_live_docs());

        let epoch = persistence.shard_handle_epoch(uuid).expect("epoch");
        let gen1 = Arc::new(live_docs_with(ulid, 100, &[1, 2], 1));
        persistence
            .persist_live_docs("logs", uuid, epoch, &[Arc::clone(&gen1)])
            .expect("persist gen 1");
        let gen1_name = del_filename(ulid, 1);
        assert!(shard_dir.join(&gen1_name).is_file());
        assert!(
            std::fs::read_dir(&shard_dir)
                .expect("read dir")
                .filter_map(Result::ok)
                .all(|e| !e.file_name().to_string_lossy().ends_with(".tmp")),
            "no temporary file is left behind"
        );
        persistence
            .on_segments_replaced("logs", uuid, epoch, &active, NO_SEQ_NO_COVERAGE, 1)
            .expect("commit 1");
        let meta = latest_commit_meta(&shard_dir);
        assert_eq!(meta.segments[0].del_filename.as_deref(), Some(&*gen1_name));
        assert_eq!(meta.segments[0].del_gen, 1);
        assert_eq!(meta.segments[0].live_doc_count, 98);

        // A merge commit that knows nothing about the live docs must not drop them.
        persistence
            .on_segments_merged("logs", uuid, epoch, &active, 1)
            .expect("merge commit");
        assert_eq!(
            latest_commit_meta(&shard_dir).segments[0]
                .del_filename
                .as_deref(),
            Some(&*gen1_name)
        );

        let gen2 = Arc::new(live_docs_with(ulid, 100, &[1, 2, 7], 2));
        persistence
            .persist_live_docs("logs", uuid, epoch, &[gen2])
            .expect("persist gen 2");
        let gen2_name = del_filename(ulid, 2);
        persistence
            .on_segments_replaced("logs", uuid, epoch, &active, NO_SEQ_NO_COVERAGE, 1)
            .expect("commit 3");
        let meta = latest_commit_meta(&shard_dir);
        assert_eq!(meta.segments[0].del_filename.as_deref(), Some(&*gen2_name));
        assert_eq!(meta.segments[0].live_doc_count, 97);
        assert!(
            shard_dir.join(&gen1_name).is_file(),
            "the retained previous manifest still references generation 1"
        );
        persistence
            .on_segments_replaced("logs", uuid, epoch, &active, NO_SEQ_NO_COVERAGE, 1)
            .expect("commit 4");
        assert!(
            !shard_dir.join(&gen1_name).exists(),
            "no manifest references generation 1 anymore"
        );
        assert!(shard_dir.join(&gen2_name).is_file());

        persistence
            .on_segments_retired("logs", uuid, epoch, &[ulid])
            .expect("retire");
        assert!(!shard_dir.join(&gen2_name).exists());

        persistence.shutdown_all_wals().expect("shutdown wals");
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn recovery_loads_live_docs_and_fails_on_a_missing_or_corrupt_file() {
        let dir = temp_test_dir("live-docs-load");
        let ulid = SegmentUlid::from_bytes([5u8; 16]);
        let live = live_docs_with(ulid, 50, &[0, 49], 3);
        let name = del_filename(ulid, 3);
        write_del_file(&dir, &name, &live).expect("write del file");
        let seg_ref = SegmentFileRef::new(ulid, format!("seg_{ulid}.qseg"), 50, 48, 4096)
            .with_del_filename(name.clone(), 3);

        let (loaded, del_ref) = load_live_docs(&dir, &seg_ref, ulid)
            .expect("load")
            .expect("live docs");
        assert_eq!(loaded, live);
        assert_eq!(del_ref.deleted_count, 2);
        assert_eq!(del_ref.del_gen, 3);

        // A segment without a live-docs reference has none.
        let plain = SegmentFileRef::new(ulid, format!("seg_{ulid}.qseg"), 50, 50, 4096);
        assert!(load_live_docs(&dir, &plain, ulid).expect("plain").is_none());

        // The file of another document count is rejected.
        let wrong_count = SegmentFileRef::new(ulid, format!("seg_{ulid}.qseg"), 51, 49, 4096)
            .with_del_filename(name.clone(), 3);
        assert!(load_live_docs(&dir, &wrong_count, ulid).is_err());

        // A flipped byte fails the checksum instead of showing the deleted documents.
        let path = dir.join(&name);
        let mut bytes = std::fs::read(&path).expect("read");
        let mid = bytes.len() / 2;
        bytes[mid] ^= 0x40;
        std::fs::write(&path, &bytes).expect("corrupt");
        assert!(matches!(
            load_live_docs(&dir, &seg_ref, ulid),
            Err(QuorixError::StorageCorruption { .. })
        ));

        // A truncated file and a missing file fail too.
        std::fs::write(&path, &bytes[..10]).expect("truncate");
        assert!(load_live_docs(&dir, &seg_ref, ulid).is_err());
        std::fs::remove_file(&path).expect("remove");
        assert!(matches!(
            load_live_docs(&dir, &seg_ref, ulid),
            Err(QuorixError::StorageCorruption { .. })
        ));
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn commits_and_writes_of_a_deleted_index_do_not_recreate_its_shard() {
        let dir = std::env::temp_dir().join(format!(
            "quorix-deleted-index-test-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map_or(0, |d| d.as_nanos())
        ));
        std::fs::create_dir_all(&dir).expect("create temp dir");
        let io = Arc::new(NativeStorageIo::default_new().expect("native io"));
        let persistence = DiskNodePersistence::new(
            Arc::clone(&io),
            AlignedBufPool::new(),
            tokio::runtime::Handle::current(),
            vec![dir.clone()],
            1024 * 1024,
        );
        let uuid = ShardKey::whole(IndexUuid::from_bytes([10u8; 16]));
        persistence
            .on_index_created("logs", uuid)
            .expect("create index");
        let epoch = persistence.shard_handle_epoch(uuid).expect("epoch");
        let shard_dir = persistence.shard_dir_for("logs", uuid);
        persistence
            .on_index_deleted("logs", uuid)
            .expect("delete index");
        assert!(!shard_dir.exists());

        // A refresh that already held the shard when the index went away is refused cleanly.
        let ulid = SegmentUlid::from_bytes([2u8; 16]);
        let bytes = b"dummy-qseg-bytes-for-deleted-index-test";
        assert!(matches!(
            persistence.on_segments_replaced(
                "logs",
                uuid,
                epoch,
                &[(ulid, 1, bytes.len() as u64, 0)],
                0,
                1,
            ),
            Err(QuorixError::ServiceUnavailable { .. })
        ));
        assert!(matches!(
            persistence.on_segment_flushed(
                "logs",
                uuid,
                epoch,
                ulid,
                1,
                bytes,
                0,
                &[(ulid, 1, bytes.len() as u64, 0)],
                0,
                1,
            ),
            Err(QuorixError::ServiceUnavailable { .. })
        ));
        assert!(matches!(
            persistence.segment_file_store("logs", uuid, epoch),
            Err(QuorixError::ServiceUnavailable { .. })
        ));
        assert!(matches!(
            persistence.on_wal_record(
                "logs",
                uuid,
                epoch,
                &WalOp {
                    seq_no: 0,
                    primary_term: 1,
                    version: 1,
                    kind: WalOpKind::Index,
                    routing: None,
                    id: "d-0",
                    source: b"{}",
                },
            ),
            Err(QuorixError::ServiceUnavailable { .. })
        ));
        assert!(!shard_dir.exists(), "the deleted shard must not come back");
        assert!(
            persistence
                .shards
                .lock()
                .expect("shards")
                .get(&uuid)
                .is_none()
        );
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn segment_file_store_streams_to_final_path_and_discards() {
        let dir = std::env::temp_dir().join(format!(
            "quorix-segment-files-test-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map_or(0, |d| d.as_nanos())
        ));
        std::fs::create_dir_all(&dir).expect("create temp dir");
        let store = ShardSegmentFiles {
            index: "test".to_owned(),
            key: ShardKey::whole(IndexUuid::from_bytes([0x99; 16])),
            epoch: 1,
            file_gate: Arc::new(std::sync::RwLock::new(true)),
            shard_dir: dir.clone(),
            uncommitted: UncommittedSegments::default(),
            test_faults: Arc::new(TestFaults::default()),
        };
        let ulid = SegmentUlid::from_bytes([9u8; 16]);
        let build = || {
            let mut writer = QsegWriter::new(ulid, 7).expect("writer");
            writer
                .add_section(
                    quorix_index::qseg::SectionKind::Postings,
                    vec![0xA5u8; 10_000],
                )
                .expect("section");
            writer
        };
        let (expected, expected_summary) = build().into_bytes().expect("in-memory bytes");

        let (summary, reader) = store.write_segment(build()).expect("write segment");
        let path = dir.join(format!("seg_{ulid}.qseg"));
        assert!(
            store
                .uncommitted
                .is_pinned(&UncommittedSegments::file_name(ulid)),
            "a written segment is pinned until a commit references it"
        );
        assert_eq!(summary.path, path);
        assert_eq!(summary.file_xxh3_128, expected_summary.file_xxh3_128);
        assert_eq!(summary.file_len, expected.len() as u64);
        assert!(reader.is_mmap());
        assert_eq!(reader.doc_count(), 7);
        assert_eq!(std::fs::read(&path).expect("read file"), expected);
        assert!(
            !qseg_temp_path(&path).exists(),
            "temporary file must be renamed away"
        );

        store.discard_segment(ulid);
        assert!(
            !store
                .uncommitted
                .is_pinned(&UncommittedSegments::file_name(ulid))
        );
        assert!(!path.exists());
        assert!(!qseg_temp_path(&path).exists());
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn on_wal_records_batches_handles_duplicate_shard_key() {
        let dir = temp_test_dir("dup-wal-batch-key");
        let persistence = DiskNodePersistence::new(
            Arc::new(NativeStorageIo::default_new().expect("native io")),
            AlignedBufPool::new(),
            tokio::runtime::Handle::current(),
            vec![dir.clone()],
            1024 * 1024,
        );
        let key = ShardKey::whole(IndexUuid::from_bytes([12u8; 16]));
        persistence
            .on_index_created("logs", key)
            .expect("create index");
        let entry = |seq_no: u64, id: &str| WalBatchEntry {
            seq_no,
            primary_term: 1,
            version: 1,
            kind: WalOpKind::Delete,
            routing: None,
            doc_id: id.to_owned(),
            canonical_source: Default::default(),
        };
        let epoch = persistence.shard_handle_epoch(key).expect("epoch");
        let errs = persistence.on_wal_records_batches(vec![
            ShardWalBatch {
                index: "logs".to_owned(),
                key,
                expected_epoch: epoch,
                primary_term: 1,
                records: vec![entry(0, "a")],
            },
            ShardWalBatch {
                index: "logs".to_owned(),
                key,
                expected_epoch: epoch,
                primary_term: 1,
                records: vec![entry(1, "b")],
            },
        ]);
        assert!(errs.is_empty(), "unexpected WAL errors: {errs:?}");
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn uncommitted_segments_are_unpinned_once_a_commit_references_them() {
        let pins = UncommittedSegments::default();
        let kept = SegmentUlid::from_bytes([1u8; 16]);
        let committed = SegmentUlid::from_bytes([2u8; 16]);
        pins.insert(kept);
        pins.insert(committed);
        pins.committed(&[(committed, 1, 4096, 0)], std::iter::empty());
        assert!(pins.is_pinned(&UncommittedSegments::file_name(kept)));
        assert!(!pins.is_pinned(&UncommittedSegments::file_name(committed)));
    }

    #[test]
    fn segment_file_store_removes_temporary_file_on_failure() {
        let dir = std::env::temp_dir().join(format!(
            "quorix-segment-files-missing-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map_or(0, |d| d.as_nanos())
        ));
        // The shard directory does not exist, so creating the temporary file fails.
        let store = ShardSegmentFiles {
            index: "test".to_owned(),
            key: ShardKey::whole(IndexUuid::from_bytes([0x99; 16])),
            epoch: 1,
            file_gate: Arc::new(std::sync::RwLock::new(true)),
            shard_dir: dir.clone(),
            uncommitted: UncommittedSegments::default(),
            test_faults: Arc::new(TestFaults::default()),
        };
        let writer = QsegWriter::new(SegmentUlid::from_bytes([3u8; 16]), 1).expect("writer");
        assert!(store.write_segment(writer).is_err());
        assert!(!dir.exists());
        assert!(
            !store
                .uncommitted
                .is_pinned(&UncommittedSegments::file_name(SegmentUlid::from_bytes(
                    [3u8; 16]
                ))),
            "a failed write leaves no pin behind"
        );
    }

    #[test]
    fn plain_segment_write_goes_through_a_temporary_file() {
        let dir = std::env::temp_dir().join(format!(
            "quorix-plain-segment-test-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map_or(0, |d| d.as_nanos())
        ));
        std::fs::create_dir_all(&dir).expect("create temp dir");
        let path = dir.join("seg_x.qseg");
        write_qseg_file_and_sync_data(&path, b"payload").expect("write");
        assert_eq!(std::fs::read(&path).expect("read"), b"payload");
        assert!(!qseg_temp_path(&path).exists());
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn replay_records_are_ordered_by_sequence_number() {
        let rec = |seq: u64, id: &str| -> ReplicatedOp {
            ReplicatedOp {
                seq_no: seq,
                primary_term: 1,
                version: 1,
                id: id.to_owned(),
                kind: OpKind::Delete,
            }
        };
        // A single write at seq 20 reached the WAL before the bulk batch holding 10..13.
        let mut records = vec![
            rec(20, "a"),
            rec(10, "b"),
            rec(12, "c"),
            rec(12, "d"),
            rec(11, "e"),
        ];
        sort_wal_records_by_seq(&mut records);
        let order: Vec<(u64, &str)> = records.iter().map(|r| (r.seq_no, r.id.as_str())).collect();
        assert_eq!(
            order,
            vec![(10, "b"), (11, "e"), (12, "c"), (12, "d"), (20, "a")],
            "ascending by seq, equal seqs keep their WAL order"
        );
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn a_reserved_append_keeps_its_generation_when_the_wal_rotates_meanwhile() {
        let dir = temp_test_dir("wal-reserve");
        let io = Arc::new(NativeStorageIo::default_new().expect("native io"));
        let persistence = DiskNodePersistence::new(
            Arc::clone(&io),
            AlignedBufPool::new(),
            tokio::runtime::Handle::current(),
            vec![dir.clone()],
            1024 * 1024,
        );
        let uuid = ShardKey::whole(IndexUuid::from_bytes([12u8; 16]));
        persistence
            .on_index_created("logs", uuid)
            .expect("create index");
        {
            let mut shards = persistence.shards.lock().expect("shards");
            let h = shards.get_mut(&uuid).expect("handle");
            h.active_wal_gen = 3;
            // Batch A (seq up to 10) is being appended to generation 3; its receipt is not
            // noted yet. A single write rotates the WAL to generation 4 and notes seq 20.
            h.reserve_wal_append(10);
            h.note_wal_append(4, 4, 20);
            assert_eq!(h.active_wal_gen, 4);
            assert_eq!(
                wal_floor_gen(&h.wal_gen_max_seq, &h.wal_chain_end, 9, h.active_wal_gen,),
                3,
                "a commit that covers less than seq 10 must keep generation 3"
            );
            // Once batch A is noted under its real generation and covered, it no longer pins.
            h.note_wal_append(3, 3, 10);
            assert_eq!(
                wal_floor_gen(&h.wal_gen_max_seq, &h.wal_chain_end, 10, h.active_wal_gen,),
                4
            );
        }
        persistence.shutdown_all_wals().expect("shutdown wals");
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn retiring_a_merged_away_segment_removes_its_live_docs_file() {
        let dir = temp_test_dir("retire-del");
        let io = Arc::new(NativeStorageIo::default_new().expect("native io"));
        let persistence = DiskNodePersistence::new(
            Arc::clone(&io),
            AlignedBufPool::new(),
            tokio::runtime::Handle::current(),
            vec![dir.clone()],
            1024 * 1024,
        );
        let uuid = ShardKey::whole(IndexUuid::from_bytes([13u8; 16]));
        persistence
            .on_index_created("logs", uuid)
            .expect("create index");
        let shard_dir = persistence.shard_dir_for("logs", uuid);
        let merged_away = SegmentUlid::from_bytes([1u8; 16]);
        let kept = SegmentUlid::from_bytes([2u8; 16]);
        let bytes = b"dummy-qseg-bytes-for-retire-del-test";
        let len = bytes.len() as u64;
        let epoch = persistence.shard_handle_epoch(uuid).expect("epoch");
        persistence
            .on_segment_flushed(
                "logs",
                uuid,
                epoch,
                merged_away,
                3,
                bytes,
                0,
                &[(merged_away, 3, len, 0)],
                NO_SEQ_NO_COVERAGE,
                1,
            )
            .expect("flush first segment");
        persistence
            .on_segment_flushed(
                "logs",
                uuid,
                epoch,
                kept,
                3,
                bytes,
                0,
                &[(merged_away, 3, len, 0), (kept, 3, len, 0)],
                NO_SEQ_NO_COVERAGE,
                1,
            )
            .expect("flush second segment");
        let live = live_docs_with(merged_away, 3, &[0], 1);
        persistence
            .persist_live_docs("logs", uuid, epoch, &[Arc::new(live)])
            .expect("persist live docs");
        let del_path = shard_dir.join(del_filename(merged_away, 1));
        assert!(del_path.exists());
        let retired_qpos = shard_dir.join(format!("seg_{merged_away}.qseg.qpos"));
        let retired_idtab = shard_dir.join(format!("seg_{merged_away}.qseg.idtab"));
        let kept_qpos = shard_dir.join(format!("seg_{kept}.qseg.qpos"));
        std::fs::write(&retired_qpos, b"sidecar").expect("write retired qpos");
        std::fs::write(&retired_idtab, b"sidecar").expect("write retired idtab");
        std::fs::write(&kept_qpos, b"sidecar").expect("write kept qpos");

        // The merge commit no longer lists the segment; its files go when it is retired.
        persistence
            .on_segments_merged("logs", uuid, epoch, &[(kept, 3, len, 0)], 1)
            .expect("merge commit");
        persistence
            .on_segments_retired("logs", uuid, epoch, &[merged_away])
            .expect("retire");
        assert!(
            !del_path.exists(),
            "the live docs file of a retired segment must be removed with it"
        );
        assert!(!shard_dir.join(format!("seg_{merged_away}.qseg")).exists());
        assert!(!retired_qpos.exists());
        assert!(!retired_idtab.exists());
        assert!(kept_qpos.exists());
        persistence.shutdown_all_wals().expect("shutdown wals");
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn a_pinned_commit_keeps_its_files_and_a_target_receives_and_reuses_them() {
        use quorix_http::RecoveryFile;

        let src_dir = temp_test_dir("recovery-source");
        let dst_dir = temp_test_dir("recovery-target");
        let open = |dir: &PathBuf| {
            DiskNodePersistence::new(
                Arc::new(NativeStorageIo::default_new().expect("native io")),
                AlignedBufPool::new(),
                tokio::runtime::Handle::current(),
                vec![dir.clone()],
                1024 * 1024,
            )
        };
        let source = open(&src_dir);
        let target = open(&dst_dir);
        let uuid = ShardKey::whole(IndexUuid::from_bytes([21u8; 16]));
        source.on_index_created("logs", uuid).expect("create");
        let shard_dir = source.shard_dir_for("logs", uuid);
        let first = SegmentUlid::from_bytes([1u8; 16]);
        let second = SegmentUlid::from_bytes([2u8; 16]);
        let first_bytes: Vec<u8> = (0..5000u32).map(|i| (i % 251) as u8).collect();
        let second_bytes = vec![9u8; 300];
        let epoch = source.shard_handle_epoch(uuid).expect("epoch");
        source
            .on_segment_flushed(
                "logs",
                uuid,
                epoch,
                first,
                10,
                &first_bytes,
                0,
                &[(first, 10, 5000, 0)],
                NO_SEQ_NO_COVERAGE,
                1,
            )
            .expect("flush");

        let pin = source.pin_commit("logs", uuid).expect("pin");
        assert_eq!(pin.files().len(), 1);
        assert_eq!(pin.files()[0].len, 5000);
        assert_eq!(
            pin.files()[0].xxh3,
            xxhash_rust::xxh3::xxh3_128(&first_bytes)
        );
        assert_eq!(
            &pin.read(&pin.files()[0].name, 4990, 100).expect("read")[..],
            &first_bytes[4990..]
        );
        assert!(pin.read("seg_other.qseg", 0, 1).is_err());

        // A merge replaces the first segment while the pin is held: its file stays.
        source
            .on_merged_segment_flushed(
                "logs",
                uuid,
                epoch,
                second,
                10,
                &second_bytes,
                0,
                &[(second, 10, 300, 0)],
                1,
            )
            .expect("merge commit");
        source
            .on_segments_retired("logs", uuid, epoch, &[first])
            .expect("retire");
        let first_file = shard_dir.join(format!("seg_{first}.qseg"));
        assert!(first_file.is_file(), "a pinned file is not removed");
        drop(pin);
        source
            .on_segments_retired("logs", uuid, epoch, &[first])
            .expect("retire again");
        assert!(!first_file.exists());

        // The target receives the newest commit in pieces.
        let pin = source.pin_commit("logs", uuid).expect("pin");
        let files = pin.files().to_vec();
        assert_eq!(files.len(), 1);
        let mut store = target.begin_recovery("logs", uuid).expect("begin");
        assert!(store.existing_files().expect("existing").is_empty());
        let mut offset = 0u64;
        while offset < files[0].len {
            let piece = pin.read(&files[0].name, offset, 64).expect("read");
            store.write(&files[0].name, offset, &piece).expect("write");
            offset += piece.len() as u64;
        }
        let wrong = RecoveryFile {
            xxh3: files[0].xxh3 ^ 1,
            ..files[0].clone()
        };
        assert!(
            store.seal(pin.commit(), &[wrong]).is_err(),
            "a wrong hash is refused"
        );
        store.seal(pin.commit(), &files).expect("seal");
        let live = target.shard_dir_for("logs", uuid);
        assert!(has_sealed_copy(&live));
        assert!(
            !live.exists(),
            "the live directory is replaced only at the swap"
        );
        drop(store);
        assert!(
            !has_sealed_copy(&live),
            "an abandoned recovery leaves nothing behind"
        );

        // Received again, then installed: the commit starts a log of its own.
        let mut store = target.begin_recovery("logs", uuid).expect("begin");
        for file in &files {
            let data = pin.read(&file.name, 0, 1 << 20).expect("read");
            store.write(&file.name, 0, &data).expect("write");
        }
        store.seal(pin.commit(), &files).expect("seal");
        assert!(complete_swap(&live).expect("swap"));
        assert_eq!(latest_commit_meta(&live).min_wal_gen, 1);
        assert_eq!(latest_commit_meta(&live).global_checkpoint, None);
        drop(store);
        assert_eq!(
            std::fs::read(live.join(&files[0].name)).expect("file"),
            second_bytes
        );

        // A copy that exists is reused, so nothing needs to be received.
        let mut store = target.begin_recovery("logs", uuid).expect("begin");
        assert_eq!(store.existing_files().expect("existing"), files);
        store
            .seal(pin.commit(), &files)
            .expect("seal without transfer");
        drop(pin);
        drop(store);
        target.shutdown_all_wals().expect("shutdown wals");
        source.shutdown_all_wals().expect("shutdown wals");
        let _ = std::fs::remove_dir_all(&src_dir);
        let _ = std::fs::remove_dir_all(&dst_dir);
    }

    #[test]
    fn next_wal_gen_never_goes_below_files_or_commit() {
        assert_eq!(next_wal_gen(None, None), 1);
        assert_eq!(next_wal_gen(None, Some(0)), 1);
        assert_eq!(next_wal_gen(Some(3), None), 4);
        assert_eq!(next_wal_gen(None, Some(3)), 4);
        assert_eq!(next_wal_gen(Some(2), Some(5)), 6);
        assert_eq!(next_wal_gen(Some(5), Some(2)), 6);
        assert_eq!(next_wal_gen(Some(u64::MAX), Some(1)), u64::MAX);
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn lazy_wal_survives_flush_retire_restart_and_crash_without_flush() {
        fn active_wal_files(wal_dir: &Path) -> Vec<String> {
            let mut names: Vec<String> = std::fs::read_dir(wal_dir)
                .expect("read wal dir")
                .filter_map(Result::ok)
                .filter_map(|e| e.file_name().into_string().ok())
                .filter(|s| {
                    s.starts_with("wal_") && s.ends_with(".qwal") && !s.starts_with("wal_recycle_")
                })
                .collect();
            names.sort();
            names
        }

        fn valid_qseg(ulid_byte: u8, doc_count: u32) -> (SegmentUlid, Vec<u8>, u128) {
            let ulid = SegmentUlid::from_bytes([ulid_byte; 16]);
            let mut writer = QsegWriter::new(ulid, doc_count).expect("qseg writer");
            writer
                .add_section(
                    quorix_index::qseg::SectionKind::Postings,
                    vec![0x5Au8; 4096],
                )
                .expect("section");
            let (bytes, summary) = writer.into_bytes().expect("qseg bytes");
            (ulid, bytes, summary.file_xxh3_128)
        }

        for (tag, uuid_byte, extra_restarts, last_id) in [
            ("lazy-wal-1-restart", 17u8, 0usize, "last-one"),
            ("lazy-wal-2-restarts", 18u8, 1usize, "last-two"),
        ] {
            let dir = temp_test_dir(tag);
            let io = Arc::new(NativeStorageIo::default_new().expect("native io"));
            let handle = tokio::runtime::Handle::current();
            let make = || {
                DiskNodePersistence::new(
                    Arc::clone(&io),
                    AlignedBufPool::new(),
                    handle.clone(),
                    vec![dir.clone()],
                    1024 * 1024,
                )
            };
            let key = ShardKey::whole(IndexUuid::from_bytes([uuid_byte; 16]));

            // Create index without writing: no active WAL segment file may exist.
            let p1 = make();
            p1.on_index_created("logs", key).expect("create index");
            let shard_dir = p1.shard_dir_for("logs", key);
            let wal_dir = shard_dir.join("wal");
            assert!(active_wal_files(&wal_dir).is_empty());

            // Write enough batches to roll across multiple 1 MiB WAL segments, then flush.
            let payload = vec![b'a'; 128 * 1024];
            let mut seq = 0u64;
            for _ in 0..6 {
                let batch: Vec<WalBatchEntry> = (0..4)
                    .map(|_| {
                        let s = seq;
                        seq += 1;
                        WalBatchEntry {
                            seq_no: s,
                            primary_term: 1,
                            version: 1,
                            kind: WalOpKind::Index,
                            routing: None,
                            doc_id: format!("d-{s}"),
                            canonical_source: payload.clone().into(),
                        }
                    })
                    .collect();
                p1.on_wal_records_batch(
                    "logs",
                    key,
                    p1.shard_handle_epoch(key).expect("epoch"),
                    1,
                    batch,
                )
                .expect("wal batch");
            }
            let (ulid, qseg_bytes, xxh3) = valid_qseg(uuid_byte, seq as u32);
            let active_segs = [(ulid, seq as u32, qseg_bytes.len() as u64, xxh3)];
            p1.on_segment_flushed(
                "logs",
                key,
                p1.shard_handle_epoch(key).expect("epoch"),
                ulid,
                seq as u32,
                &qseg_bytes,
                xxh3,
                &active_segs,
                seq - 1,
                1,
            )
            .expect("flush segment");
            let before_count = active_wal_files(&wal_dir).len();
            let min_after_flush = latest_commit_meta(&shard_dir).min_wal_gen;
            assert!(min_after_flush >= 2);
            p1.shutdown_all_wals().expect("shutdown p1");

            // Restart creates no new file; committing with no new writes retires all older files.
            let p2 = make();
            let _ = p2.recover_index("logs", key).expect("recover p2");
            assert_eq!(active_wal_files(&wal_dir).len(), before_count);
            p2.on_segments_replaced(
                "logs",
                key,
                p2.shard_handle_epoch(key).expect("epoch"),
                &active_segs,
                seq - 1,
                1,
            )
            .expect("commit and retire remaining WAL files");
            assert!(active_wal_files(&wal_dir).is_empty());
            let floor = latest_commit_meta(&shard_dir).min_wal_gen;
            assert!(floor > min_after_flush);
            p2.shutdown_all_wals().expect("shutdown p2");

            // Additional idle restarts must create no WAL file.
            for _ in 0..extra_restarts {
                let p_idle = make();
                let r_idle = p_idle.recover_index("logs", key).expect("recover idle");
                assert!(r_idle.wal_records.is_empty());
                assert!(active_wal_files(&wal_dir).is_empty());
                p_idle.shutdown_all_wals().expect("shutdown idle");
            }

            // Write one record without flushing and drop/shutdown without a commit.
            let p_write = make();
            let r_write = p_write.recover_index("logs", key).expect("recover write");
            assert!(r_write.wal_records.is_empty());
            assert!(active_wal_files(&wal_dir).is_empty());
            {
                let shards = p_write.shards.lock().expect("shards");
                assert_eq!(shards.get(&key).expect("handle").active_wal_gen, floor + 1);
            }
            p_write
                .on_wal_records_batch(
                    "logs",
                    key,
                    p_write.shard_handle_epoch(key).expect("epoch"),
                    1,
                    vec![WalBatchEntry {
                        seq_no: seq,
                        primary_term: 1,
                        version: 1,
                        kind: WalOpKind::Index,
                        routing: None,
                        doc_id: last_id.to_owned(),
                        canonical_source: br#"{"last":true}"#.to_vec().into(),
                    }],
                )
                .expect("write last record");
            p_write.shutdown_all_wals().expect("shutdown p_write");

            // Recovery must find the unflushed write above the retired generation floor.
            let p_final = make();
            let r_final = p_final.recover_index("logs", key).expect("recover final");
            let ids: Vec<&str> = r_final.wal_records.iter().map(|r| r.id.as_str()).collect();
            assert_eq!(ids, vec![last_id]);
            p_final.shutdown_all_wals().expect("shutdown p_final");
            let _ = std::fs::remove_dir_all(&dir);
        }
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn split_unit_marker_written_for_new_restored_and_recovered_unit_zero() {
        use crate::split_files::{
            DiskShardLayout, LayoutAction, SPLIT_UNIT_MARKER, inspect_index_layout,
            reconcile_disk_layout,
        };

        let src_dir = temp_test_dir("split-unit-src");
        let dst_dir = temp_test_dir("split-unit-dst");
        let open = |dir: &PathBuf, split_count: Option<u32>| {
            let p = DiskNodePersistence::new(
                Arc::new(NativeStorageIo::default_new().expect("native io")),
                AlignedBufPool::new(),
                tokio::runtime::Handle::current(),
                vec![dir.clone()],
                1024 * 1024,
            );
            p.set_split_lookup(Arc::new(move |_| split_count));
            p
        };

        // 1. New split index with only unit 0 gets SPLIT_UNIT before any commit or WAL file.
        let new_uuid = IndexUuid::from_bytes([31u8; 16]);
        let key0 = ShardKey::whole(new_uuid);
        let source = open(&src_dir, Some(3));
        source.on_index_created("split-new", key0).expect("create");
        let index_dir = source.index_dir_for("split-new", new_uuid);
        assert!(index_dir.join("0").join(SPLIT_UNIT_MARKER).is_file());
        let layout = inspect_index_layout(&index_dir).expect("inspect new");
        assert_eq!(
            layout,
            DiskShardLayout::Split {
                recorded_shards: Some(3),
                highest_shard: 0
            }
        );

        // Flush one segment so pin_commit has files to copy for restore and recovery tests.
        let seg = SegmentUlid::from_bytes([3u8; 16]);
        let bytes = vec![7u8; 512];
        source
            .on_segment_flushed(
                "split-new",
                key0,
                source.shard_handle_epoch(key0).expect("epoch"),
                seg,
                1,
                &bytes,
                0,
                &[(seg, 1, bytes.len() as u64, 0)],
                0,
                1,
            )
            .expect("flush");
        let pin = source.pin_commit("split-new", key0).expect("pin");
        let files = pin.files().to_vec();

        // 2. Restored split index (seal_restored) and recovered split index (seal) both carry
        // SPLIT_UNIT inside .recovering before RECOVERY_SEALED and inside 0 after swap.
        let target = open(&dst_dir, Some(3));
        for (idx_name, raw_id, restored) in [
            ("split-restored", 32u8, true),
            ("split-recovered", 31u8, false),
        ] {
            let uuid = IndexUuid::from_bytes([raw_id; 16]);
            let key = ShardKey::whole(uuid);
            let mut store = target.begin_recovery(idx_name, key).expect("begin");
            for file in &files {
                let data = pin.read(&file.name, 0, 1 << 20).expect("read");
                store.write(&file.name, 0, &data).expect("write");
            }
            if restored {
                store
                    .seal_restored(pin.commit(), &files)
                    .expect("seal restored");
            } else {
                store.seal(pin.commit(), &files).expect("seal recovered");
            }
            let live = target.shard_dir_for(idx_name, key);
            assert!(
                crate::recovery_files::recovering_dir(&live)
                    .join(SPLIT_UNIT_MARKER)
                    .is_file(),
                "{idx_name}: SPLIT_UNIT must exist before swap"
            );
            assert!(complete_swap(&live).expect("swap"));
            let idx_dir = target.index_dir_for(idx_name, uuid);
            let layout = inspect_index_layout(&idx_dir).expect("inspect swapped");
            assert_eq!(
                layout,
                DiskShardLayout::Split {
                    recorded_shards: Some(3),
                    highest_shard: 0
                }
            );
            drop(store);
        }

        // 3. Pre-existing whole shard 0 without SPLIT_UNIT is never stamped by ensure_shard,
        // and reconcile_disk_layout keeps its files when the node is in_sync.
        let whole_uuid = IndexUuid::from_bytes([34u8; 16]);
        let whole_dir = temp_test_dir("split-unit-whole");
        let whole_p = open(&whole_dir, None);
        whole_p
            .on_index_created("legacy", ShardKey::whole(whole_uuid))
            .expect("create whole");
        whole_p.shutdown_all_wals().expect("shutdown whole");
        let whole_p_split = open(&whole_dir, Some(3));
        whole_p_split
            .on_index_created("legacy", ShardKey::whole(whole_uuid))
            .expect("reopen existing dir");
        assert!(
            !whole_p_split
                .shard_dir_for("legacy", ShardKey::whole(whole_uuid))
                .join(SPLIT_UNIT_MARKER)
                .exists()
        );
        let me = quorix_common::NodeId::new("a").expect("node id");
        let alloc = quorix_common::IndexAllocation {
            primary_term: 1,
            primary: Some(me.clone()),
            in_sync: vec![me.clone()],
            ..quorix_common::IndexAllocation::default()
        };
        let meta = quorix_common::IndexMetadata {
            uuid: whole_uuid,
            name: "legacy".to_owned(),
            settings: quorix_common::IndexSettings::new(3, 0),
            mapping: quorix_common::IndexMapping::default(),
            shards: Arc::from(Vec::<quorix_common::ShardRouting>::new()),
            allocation: alloc.clone(),
            shard_allocations: vec![alloc.clone(), alloc],
        };
        assert_eq!(
            reconcile_disk_layout(
                inspect_index_layout(&whole_p_split.index_dir_for("legacy", whole_uuid))
                    .expect("inspect"),
                &meta,
                &me
            ),
            LayoutAction::RefuseMissingSplitMarker
        );

        drop(pin);
        source.shutdown_all_wals().expect("shutdown source");
        target.shutdown_all_wals().expect("shutdown target");
        whole_p_split.shutdown_all_wals().expect("shutdown whole");
        let _ = std::fs::remove_dir_all(&src_dir);
        let _ = std::fs::remove_dir_all(&dst_dir);
        let _ = std::fs::remove_dir_all(&whole_dir);
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn close_shard_handle_refuses_while_wal_clone_is_held() {
        let dir = std::env::temp_dir().join(format!(
            "quorix-close-wal-busy-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map_or(0, |d| d.as_nanos())
        ));
        std::fs::create_dir_all(&dir).expect("create temp dir");
        let io = Arc::new(NativeStorageIo::default_new().expect("native io"));
        let buf_pool = AlignedBufPool::new();
        let persistence = DiskNodePersistence::new(
            io,
            buf_pool,
            tokio::runtime::Handle::current(),
            vec![dir.clone()],
            1024 * 1024,
        );
        let key = ShardKey::whole(IndexUuid::from_bytes([0x55; 16]));
        persistence
            .on_index_created("busy", key)
            .expect("create shard");
        let held = {
            let shards = persistence.shards.lock().unwrap_or_else(|p| p.into_inner());
            Arc::clone(&shards.get(&key).expect("handle").wal)
        };
        assert!(matches!(
            persistence.close_shard_handle(key),
            Err(QuorixError::IllegalState { .. })
        ));
        assert!(
            persistence
                .shards
                .lock()
                .unwrap_or_else(|p| p.into_inner())
                .contains_key(&key)
        );
        drop(held);
        persistence
            .close_shard_handle(key)
            .expect("close succeeds once WAL clone drops");
        assert!(
            !persistence
                .shards
                .lock()
                .unwrap_or_else(|p| p.into_inner())
                .contains_key(&key)
        );
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn recover_index_reports_missing_split_unit_dir_as_lost_copy() {
        use crate::split_files::SPLIT_UNIT_MARKER;

        let dir = std::env::temp_dir().join(format!(
            "quorix-recover-lost-split-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map_or(0, |d| d.as_nanos())
        ));
        std::fs::create_dir_all(&dir).expect("create temp dir");
        let io = Arc::new(NativeStorageIo::default_new().expect("native io"));
        let buf_pool = AlignedBufPool::new();
        let persistence = DiskNodePersistence::new(
            io,
            buf_pool,
            tokio::runtime::Handle::current(),
            vec![dir.clone()],
            1024 * 1024,
        );
        let split_uuid = IndexUuid::from_bytes([0x66; 16]);
        persistence.set_split_lookup(Arc::new(move |uuid| (uuid == split_uuid).then_some(2)));
        let missing_key = ShardKey::new(split_uuid, 0);
        let shard_dir = persistence.shard_dir_for("split-lost", missing_key);
        let err = persistence
            .recover_index("split-lost", missing_key)
            .expect_err("missing split unit dir must fail");
        assert!(matches!(err, QuorixError::StorageCorruption { .. }));
        assert!(err.to_string().contains("lost copy"));
        assert!(!shard_dir.exists());

        persistence
            .on_index_created("split-lost", missing_key)
            .expect("create split unit dir");
        assert!(shard_dir.join(SPLIT_UNIT_MARKER).is_file());
        persistence.close_shard_handle(missing_key).expect("close");
        let _ = persistence
            .recover_index("split-lost", missing_key)
            .expect("existing split unit dir recovers");
        persistence.shutdown_all_wals().expect("shutdown");
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn wal_batch_tracks_unsorted_max_seq_and_recovers_terms() {
        let dir = std::env::temp_dir().join(format!(
            "quorix-wal-batch-order-test-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map_or(0, |d| d.as_nanos())
        ));
        std::fs::create_dir_all(&dir).expect("create temp dir");
        let io = Arc::new(NativeStorageIo::default_new().expect("native io"));
        let make = || {
            DiskNodePersistence::new(
                Arc::clone(&io),
                AlignedBufPool::new(),
                tokio::runtime::Handle::current(),
                vec![dir.clone()],
                1024 * 1024,
            )
        };
        let key = ShardKey::whole(IndexUuid::from_bytes([0x77; 16]));
        let entry = |seq_no: u64, term: u64, id: &str| WalBatchEntry {
            seq_no,
            primary_term: term,
            version: seq_no + 1,
            kind: WalOpKind::Index,
            routing: None,
            doc_id: id.to_owned(),
            canonical_source: br#"{"ok":true}"#.to_vec().into(),
        };

        let p1 = make();
        p1.on_index_created("logs", key).expect("create index");
        let e1 = p1.shard_handle_epoch(key).expect("epoch");
        p1.on_wal_records_batch(
            "logs",
            key,
            e1,
            1,
            vec![entry(5, 1, "d5"), entry(2, 1, "d2")],
        )
        .expect("term 1 batch");
        p1.on_wal_records_batch("logs", key, e1, 2, vec![entry(6, 2, "d6")])
            .expect("term 2 batch");
        {
            let shards = p1.shards.lock().expect("shards");
            let handle = shards.get(&key).expect("handle");
            assert_eq!(handle.wal_gen_max_seq.values().copied().max(), Some(6));
            assert_eq!(handle.wal_gen_max_seq.get(&1).copied(), Some(6));
        }
        p1.shutdown_all_wals().expect("shutdown p1");

        let p2 = make();
        let recovered = p2.recover_index("logs", key).expect("recover p2");
        let got: Vec<(u64, u64, &str)> = recovered
            .wal_records
            .iter()
            .map(|r| (r.seq_no, r.primary_term, r.id.as_str()))
            .collect();
        assert_eq!(got, vec![(2, 1, "d2"), (5, 1, "d5"), (6, 2, "d6")]);
        p2.shutdown_all_wals().expect("shutdown p2");
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn wal_records_batches_isolates_failure_and_recovers_all_valid_shards() {
        let dir = std::env::temp_dir().join(format!(
            "quorix-wal-batches-test-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map_or(0, |d| d.as_nanos())
        ));
        std::fs::create_dir_all(&dir).expect("create temp dir");
        let io = Arc::new(
            NativeStorageIo::new_with_blocking_workers(quorix_storage::ReactorConfig::default(), 4)
                .expect("native io"),
        );
        let make = || {
            DiskNodePersistence::new(
                Arc::clone(&io),
                AlignedBufPool::new(),
                tokio::runtime::Handle::current(),
                vec![dir.clone()],
                1024 * 1024,
            )
        };
        let uuid = IndexUuid::from_bytes([0x88; 16]);
        let key0 = ShardKey::new(uuid, 0);
        let key1 = ShardKey::new(uuid, 1);
        let key2 = ShardKey::new(uuid, 2);
        let entry = |seq_no: u64, id: &str| WalBatchEntry {
            seq_no,
            primary_term: 1,
            version: seq_no + 1,
            kind: WalOpKind::Index,
            routing: None,
            doc_id: id.to_owned(),
            canonical_source: br#"{"ok":true}"#.to_vec().into(),
        };

        let p1 = make();
        p1.on_index_created("logs", key0).expect("create shard 0");
        p1.on_index_created("logs", key2).expect("create shard 2");
        // Block shard 1 creation by placing a regular file where its directory would be created.
        let shard1_dir = p1.shard_dir_for("logs", key1);
        std::fs::create_dir_all(shard1_dir.parent().expect("parent")).expect("parent dir");
        std::fs::write(&shard1_dir, b"not a directory").expect("block shard1 dir");

        let e0 = p1.shard_handle_epoch(key0).expect("epoch 0");
        let e2 = p1.shard_handle_epoch(key2).expect("epoch 2");
        let errors = p1.on_wal_records_batches(vec![
            ShardWalBatch {
                index: "logs".to_owned(),
                key: key0,
                expected_epoch: e0,
                primary_term: 1,
                records: vec![entry(1, "s0-1"), entry(2, "s0-2")],
            },
            ShardWalBatch {
                index: "logs".to_owned(),
                key: key1,
                expected_epoch: 1,
                primary_term: 1,
                records: vec![entry(1, "s1-1")],
            },
            ShardWalBatch {
                index: "logs".to_owned(),
                key: key2,
                expected_epoch: e2,
                primary_term: 1,
                records: vec![entry(3, "s2-3"), entry(1, "s2-1")],
            },
        ]);
        assert_eq!(errors.len(), 1);
        assert!(errors.contains_key(&key1));
        {
            let shards = p1.shards.lock().expect("shards");
            assert_eq!(
                shards
                    .get(&key0)
                    .expect("s0")
                    .wal_gen_max_seq
                    .get(&1)
                    .copied(),
                Some(2)
            );
            assert_eq!(
                shards
                    .get(&key2)
                    .expect("s2")
                    .wal_gen_max_seq
                    .get(&1)
                    .copied(),
                Some(3)
            );
        }
        p1.shutdown_all_wals().expect("shutdown p1");

        let p2 = make();
        let rec0 = p2.recover_index("logs", key0).expect("recover s0");
        let rec2 = p2.recover_index("logs", key2).expect("recover s2");
        assert_eq!(
            rec0.wal_records
                .iter()
                .map(|r| (r.seq_no, r.id.as_str()))
                .collect::<Vec<_>>(),
            vec![(1, "s0-1"), (2, "s0-2")]
        );
        assert_eq!(
            rec2.wal_records
                .iter()
                .map(|r| (r.seq_no, r.id.as_str()))
                .collect::<Vec<_>>(),
            vec![(1, "s2-1"), (3, "s2-3")]
        );
        p2.shutdown_all_wals().expect("shutdown p2");
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn discard_and_reset_refuse_while_recovery_holds_shard() {
        let dir = std::env::temp_dir().join(format!(
            "quorix-recovery-hold-test-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map_or(0, |d| d.as_nanos())
        ));
        std::fs::create_dir_all(&dir).expect("create temp dir");
        let io = Arc::new(
            NativeStorageIo::new_with_blocking_workers(quorix_storage::ReactorConfig::default(), 2)
                .expect("native io"),
        );
        let persistence = DiskNodePersistence::new(
            io,
            AlignedBufPool::new(),
            tokio::runtime::Handle::current(),
            vec![dir.clone()],
            1024 * 1024,
        );
        let key = ShardKey::new(IndexUuid::from_bytes([0x77; 16]), 0);
        persistence.ensure_shard("logs", key).expect("ensure");
        let live = persistence.shard_dir_for("logs", key);
        assert!(live.is_dir());

        let hold = persistence.recoveries.try_hold(key).expect("hold");
        persistence
            .discard_stale_disk_copy("logs", key)
            .expect("skips while held");
        assert!(
            live.is_dir(),
            "must not delete shard dir while recovery holds it"
        );
        assert!(
            persistence.reset_empty_shard("logs", key, 2).is_err(),
            "reset_empty_shard must refuse while recovery holds shard"
        );
        drop(hold);

        persistence
            .discard_stale_disk_copy("logs", key)
            .expect("discards once released");
        assert!(!live.exists(), "shard dir removed after hold dropped");
        persistence.shutdown_all_wals().expect("shutdown");
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn reset_empty_shard_refuses_and_keeps_files_while_wal_handle_is_in_use() {
        let dir = std::env::temp_dir().join(format!(
            "quorix-reset-wal-busy-test-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map_or(0, |d| d.as_nanos())
        ));
        std::fs::create_dir_all(&dir).expect("create temp dir");
        let io = Arc::new(
            NativeStorageIo::new_with_blocking_workers(quorix_storage::ReactorConfig::default(), 2)
                .expect("native io"),
        );
        let persistence = DiskNodePersistence::new(
            io,
            AlignedBufPool::new(),
            tokio::runtime::Handle::current(),
            vec![dir.clone()],
            1024 * 1024,
        );
        let key = ShardKey::new(IndexUuid::from_bytes([0x88; 16]), 0);
        persistence.ensure_shard("logs", key).expect("ensure");
        let live = persistence.shard_dir_for("logs", key);
        let sentinel = live.join("keep.marker");
        std::fs::write(&sentinel, b"old").expect("sentinel");

        let held_wal = {
            let shards = persistence.shards.lock().unwrap();
            Arc::clone(&shards.get(&key).expect("handle").wal)
        };
        let err = persistence
            .reset_empty_shard("logs", key, 5)
            .expect_err("must refuse while WAL handle is cloned");
        assert_eq!(err.status_code(), 503, "{err}");
        assert!(sentinel.exists(), "files must stay untouched");
        assert!(!persistence.is_deleted(key), "must not mark shard deleted");
        assert!(
            persistence.shards.lock().unwrap().contains_key(&key),
            "handle must stay registered"
        );
        let err2 = persistence
            .discard_stale_disk_copy("logs", key)
            .expect_err("discard must refuse while WAL handle is cloned");
        assert_eq!(err2.status_code(), 503, "{err2}");
        assert!(sentinel.exists(), "discard must keep files untouched");
        drop(held_wal);

        persistence
            .reset_empty_shard("logs", key, 5)
            .expect("reset succeeds once WAL handle is released");
        assert!(!sentinel.exists(), "old files removed after WAL shutdown");
        assert_eq!(persistence.local_history_id("logs", key).unwrap(), Some(5));
        assert_eq!(
            persistence.probe_local_shard("logs", key).unwrap(),
            (true, Some(5))
        );
        persistence.shutdown_all_wals().expect("shutdown");
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn zero_doc_shard_is_openable_and_stale_primary_refuses_vanished_or_bare_files() {
        let dir = std::env::temp_dir().join(format!(
            "quorix-stale-open-test-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map_or(0, |d| d.as_nanos())
        ));
        std::fs::create_dir_all(&dir).expect("create temp dir");
        let io = Arc::new(
            NativeStorageIo::new_with_blocking_workers(quorix_storage::ReactorConfig::default(), 2)
                .expect("native io"),
        );
        let persistence = DiskNodePersistence::new(
            io,
            AlignedBufPool::new(),
            tokio::runtime::Handle::current(),
            vec![dir.clone()],
            1024 * 1024,
        );

        // Legitimately created shard with zero documents passes probe_local_shard.
        let zero_key = ShardKey::new(IndexUuid::from_bytes([0x91; 16]), 0);
        persistence
            .on_index_created("empty-ok", zero_key)
            .expect("create zero-doc shard");
        assert_eq!(
            persistence.probe_local_shard("empty-ok", zero_key).unwrap(),
            (true, Some(0))
        );

        // Bare directory left by an aborted creation fails both probe and recover_existing_index.
        let bare_key = ShardKey::new(IndexUuid::from_bytes([0x92; 16]), 0);
        let bare_dir = persistence.shard_dir_for("bare", bare_key);
        std::fs::create_dir_all(bare_dir.join("wal")).expect("bare dir");
        assert_eq!(
            persistence.probe_local_shard("bare", bare_key).unwrap(),
            (false, Some(0))
        );
        assert!(matches!(
            persistence.recover_existing_index("bare", bare_key),
            Err(QuorixError::StorageCorruption { .. })
        ));

        // Files gone between probe and opening: recover_existing_index fails without recreating dir.
        let gone_key = ShardKey::new(IndexUuid::from_bytes([0x93; 16]), 0);
        let gone_dir = persistence.shard_dir_for("gone", gone_key);
        assert!(matches!(
            persistence.recover_existing_index("gone", gone_key),
            Err(QuorixError::StorageCorruption { .. })
        ));
        assert!(
            !gone_dir.exists(),
            "recover_existing_index must never create a new empty shard directory"
        );
        persistence.shutdown_all_wals().expect("shutdown");
        let _ = std::fs::remove_dir_all(&dir);
    }

    fn reopen_engine(
        persistence: &Arc<DiskNodePersistence>,
        store: &Arc<quorix_common::LocalWalMetadataStore>,
        pools: &Arc<quorix_common::ThreadPoolRegistry>,
        index_name: &str,
        key: ShardKey,
    ) -> Arc<quorix_http::SingleNodeEngine> {
        let rec = persistence.recover_index(index_name, key).expect("recover");
        let engine = quorix_http::engine_with_store_and_persistence(
            Arc::clone(store),
            Arc::clone(pools),
            8 * 1024 * 1024,
            Some(Arc::clone(persistence) as Arc<dyn NodePersistence>),
        )
        .expect("reopen engine");
        engine
            .restore_unit_from_storage(index_name, key, rec.segment_paths, rec.live_docs, |path| {
                persistence.open_qseg_mmap(path)
            })
            .expect("restore");
        engine
            .finish_unit_recovery(
                index_name,
                key.shard,
                rec.committed_max_seq_no,
                rec.primary_term,
                rec.global_checkpoint,
                rec.wal_records,
                true,
            )
            .expect("finish recovery");
        engine
    }

    fn active_wal_gens(shard_dir: &Path) -> Vec<u64> {
        let wal_dir = shard_dir.join("wal");
        let mut gens = Vec::new();
        if let Ok(entries) = std::fs::read_dir(&wal_dir) {
            for entry in entries.flatten() {
                let name = entry.file_name().to_string_lossy().to_string();
                if let Some(hex) = name
                    .strip_prefix("wal_")
                    .and_then(|s| s.strip_suffix(".qwal"))
                    && let Ok(g) = u64::from_str_radix(hex, 16)
                {
                    gens.push(g);
                }
            }
        }
        gens.sort_unstable();
        gens
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn failed_disk_flush_keeps_wal_until_recovery_and_restart_sees_all_docs() {
        let dir = temp_test_dir("failed-disk-flush-wal");
        let io = Arc::new(
            NativeStorageIo::new_with_blocking_workers(quorix_storage::ReactorConfig::default(), 2)
                .expect("native io"),
        );
        let make_p = || {
            Arc::new(DiskNodePersistence::new(
                Arc::clone(&io),
                AlignedBufPool::new(),
                tokio::runtime::Handle::current(),
                vec![dir.clone()],
                1024 * 1024,
            ))
        };
        let p1 = make_p();
        let store = Arc::new(quorix_common::LocalWalMetadataStore::in_memory(
            IndexUuid::from_bytes([0xA1; 16]),
            "disk-fault-test",
        ));
        let pools = Arc::new(
            quorix_common::ThreadPoolRegistry::with_default_for_cores(2).expect("thread pools"),
        );
        let engine = quorix_http::engine_with_store_and_persistence(
            Arc::clone(&store),
            Arc::clone(&pools),
            8 * 1024 * 1024,
            Some(Arc::clone(&p1) as Arc<dyn NodePersistence>),
        )
        .expect("engine");
        let meta = engine
            .create_index(
                "logs",
                br#"{"settings":{"number_of_replicas":0,"refresh_interval":"-1"}}"#,
            )
            .expect("create");
        let key = ShardKey::whole(meta.uuid);
        let shard_dir = p1.shard_dir_for("logs", key);
        let payload = "x".repeat(140 * 1024);
        for i in 0..8 {
            engine
                .index_doc(
                    "logs",
                    Some(&format!("o{i}")),
                    format!(r#"{{"p":"s","i":{i}}}"#).as_bytes(),
                    &quorix_http::WriteOptions::default(),
                )
                .expect("index o");
        }
        engine.refresh_index("logs").expect("initial refresh");
        let base_meta = latest_commit_meta(&shard_dir);
        assert_eq!(base_meta.max_seq_no.as_i64(), 7);

        // Rotate WAL into new generations with batch 2 so we can verify WAL trimming holds back
        // until the kept buffer finally flushes.
        for i in 0..10 {
            engine
                .index_doc(
                    "logs",
                    Some(&format!("n{i}")),
                    format!(r#"{{"p":"{payload}","i":{i}}}"#).as_bytes(),
                    &quorix_http::WriteOptions::default(),
                )
                .expect("index n");
        }
        engine
            .delete_doc("logs", "o2", &quorix_http::WriteOptions::default())
            .expect("delete o2");
        let gens_before_fail = active_wal_gens(&shard_dir);
        assert!(
            gens_before_fail.len() >= 2,
            "expected WAL rotation, got {gens_before_fail:?}"
        );
        let min_gen_before_fail = gens_before_fail[0];

        p1.test_faults
            .fail_next_write_segment
            .store(true, std::sync::atomic::Ordering::Release);
        assert!(engine.refresh_index("logs").is_err(), "refresh must fail");
        assert!(
            std::fs::read_dir(&shard_dir)
                .expect("read_dir")
                .filter_map(Result::ok)
                .all(|e| !e.file_name().to_string_lossy().ends_with(".tmp")),
            "failed write_segment must remove its .tmp file"
        );
        assert_eq!(
            latest_commit_meta(&shard_dir).max_seq_no.as_i64(),
            base_meta.max_seq_no.as_i64(),
            "failed flush must not advance committed max_seq_no"
        );
        assert!(
            active_wal_gens(&shard_dir).contains(&min_gen_before_fail),
            "WAL segment holding failed flush ops must not be retired"
        );
        assert!(
            engine
                .get_doc("logs", "n5", true, false)
                .expect("get n5")
                .is_some(),
            "n5 must stay visible to realtime get"
        );
        assert!(
            engine
                .get_doc("logs", "o2", true, false)
                .expect("get o2")
                .is_none(),
            "deleted o2 must stay deleted"
        );

        // Restart right after the failed flush: WAL replay must reconstruct all 17 live docs.
        p1.shutdown_all_wals().expect("shutdown p1");
        let p2 = make_p();
        let engine2 = reopen_engine(&p2, &store, &pools, "logs", key);
        for i in 0..10 {
            assert!(
                engine2
                    .get_doc("logs", &format!("n{i}"), false, false)
                    .expect("get n")
                    .is_some(),
                "n{i} missing after restart"
            );
        }
        assert!(
            engine2
                .get_doc("logs", "o2", false, false)
                .expect("get o2")
                .is_none(),
            "o2 resurrected after restart"
        );

        // Next refresh advances coverage and trims older WAL files.
        engine2
            .refresh_index("logs")
            .expect("refresh after restart");
        let recovered_meta = latest_commit_meta(&shard_dir);
        assert!(
            recovered_meta.max_seq_no.as_i64() >= 18,
            "coverage must advance after flush succeeds: {}",
            recovered_meta.max_seq_no.as_i64()
        );
        assert!(
            recovered_meta.min_wal_gen > min_gen_before_fail,
            "min_wal_gen must advance once flushed: {} vs {}",
            recovered_meta.min_wal_gen,
            min_gen_before_fail
        );
        assert!(
            !active_wal_gens(&shard_dir).contains(&min_gen_before_fail),
            "retired WAL segment must be removed once flushed"
        );

        p2.shutdown_all_wals().expect("shutdown p2");
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn post_commit_error_and_after_rename_keep_commit_across_merge_and_retry_cleanup() {
        let dir = temp_test_dir("post-commit-and-after-rename");
        let io = Arc::new(
            NativeStorageIo::new_with_blocking_workers(quorix_storage::ReactorConfig::default(), 2)
                .expect("native io"),
        );
        let make_p = || {
            Arc::new(DiskNodePersistence::new(
                Arc::clone(&io),
                AlignedBufPool::new(),
                tokio::runtime::Handle::current(),
                vec![dir.clone()],
                1024 * 1024,
            ))
        };
        let p = make_p();
        let store = Arc::new(quorix_common::LocalWalMetadataStore::in_memory(
            IndexUuid::from_bytes([0xA2; 16]),
            "post-commit-test",
        ));
        let pools = Arc::new(
            quorix_common::ThreadPoolRegistry::with_default_for_cores(2).expect("thread pools"),
        );
        let engine = quorix_http::engine_with_store_and_persistence(
            Arc::clone(&store),
            Arc::clone(&pools),
            8 * 1024 * 1024,
            Some(Arc::clone(&p) as Arc<dyn NodePersistence>),
        )
        .expect("engine");
        let meta = engine
            .create_index(
                "logs",
                br#"{"settings":{"number_of_replicas":0,"refresh_interval":"-1"}}"#,
            )
            .expect("create");
        let key = ShardKey::whole(meta.uuid);
        let shard_dir = p.shard_dir_for("logs", key);

        // Part 1: post-commit cleanup error (`read_dir` fails after `fsync_dir`).
        engine
            .index_doc(
                "logs",
                Some("s0"),
                br#"{"v":0}"#,
                &quorix_http::WriteOptions::default(),
            )
            .expect("index s0");
        engine.refresh_index("logs").expect("refresh 1");
        engine
            .index_doc(
                "logs",
                Some("s1"),
                br#"{"v":1}"#,
                &quorix_http::WriteOptions::default(),
            )
            .expect("index s1");
        p.test_faults
            .fail_next_read_dir
            .store(true, std::sync::atomic::Ordering::Release);
        assert!(
            engine.refresh_index("logs").is_err(),
            "post-commit cleanup error must be returned"
        );
        let meta_after_cleanup_err = latest_commit_meta(&shard_dir);
        assert_eq!(
            meta_after_cleanup_err.segments.len(),
            2,
            "manifest already contains both committed segments"
        );
        // Merge immediately after the failure must not discard committed segments.
        engine
            .forcemerge_indices(&["logs".to_owned()], Some(1), false, false)
            .expect("forcemerge after post-commit error");

        // Restart right after merge must load both documents without missing files.
        p.shutdown_all_wals().expect("shutdown p");
        let p2 = make_p();
        let engine2 = reopen_engine(&p2, &store, &pools, "logs", key);
        assert!(
            engine2
                .get_doc("logs", "s0", false, false)
                .expect("s0")
                .is_some()
        );
        assert!(
            engine2
                .get_doc("logs", "s1", false, false)
                .expect("s1")
                .is_some()
        );

        // Part 2: `fsync_dir` fails right after `atomic_rename` (`CommitError::AfterRename`).
        let seq_before = latest_commit_meta(&shard_dir).max_seq_no.as_i64();
        engine2
            .index_doc(
                "logs",
                Some("s2"),
                br#"{"v":2}"#,
                &quorix_http::WriteOptions::default(),
            )
            .expect("index s2");
        p2.test_faults
            .fail_next_fsync_dir
            .store(true, std::sync::atomic::Ordering::Release);
        assert!(
            engine2.refresh_index("logs").is_err(),
            "fsync_dir failure after rename must be returned"
        );
        let renamed_meta = latest_commit_meta(&shard_dir);
        assert_eq!(
            renamed_meta.segments.len(),
            2,
            "renamed manifest references merged segment plus s2"
        );
        {
            let shards = p2.shards.lock().expect("shards");
            let h = shards.get(&key).expect("handle");
            assert_eq!(
                h.covered_max_seq_no, seq_before,
                "covered_max_seq_no must not advance before fsync_dir succeeds"
            );
        }
        let prev_segs: Vec<SegmentUlid> = renamed_meta
            .segments
            .iter()
            .map(|s| SegmentUlid::from_bytes(s.segment_ulid.as_slice().try_into().expect("ulid")))
            .collect();

        // A merge whose manifest is renamed but fails `fsync_dir` (`VisibleNotDurable`) must NOT
        // delete the segment files named by the previous durable manifest.
        p2.test_faults
            .fail_next_fsync_dir
            .store(true, std::sync::atomic::Ordering::Release);
        assert!(
            engine2
                .forcemerge_indices(&["logs".to_owned()], Some(1), false, false)
                .is_err(),
            "merge fsync_dir failure must be returned"
        );
        for ulid in &prev_segs {
            assert!(
                shard_dir.join(format!("seg_{ulid}.qseg")).exists(),
                "merged input seg_{ulid}.qseg must stay on disk after VisibleNotDurable"
            );
        }
        // Durable refresh afterwards must drain `deferred_retire` and delete the old input files.
        engine2
            .refresh_index("logs")
            .expect("durable refresh drains deferred_retire");
        for ulid in &prev_segs {
            assert!(
                !shard_dir.join(format!("seg_{ulid}.qseg")).exists(),
                "deferred segment seg_{ulid}.qseg must be deleted after durable refresh"
            );
        }

        // Simulate power loss where a non-durable merge manifest never reached disk: removing it
        // leaves the previous durable manifest, and recovery must still open every document.
        engine2
            .index_doc(
                "logs",
                Some("s3"),
                br#"{"v":3}"#,
                &quorix_http::WriteOptions::default(),
            )
            .expect("index s3");
        engine2.refresh_index("logs").expect("durable refresh s3");
        let meta_before_loss = latest_commit_meta(&shard_dir);
        let segs_before_loss: Vec<SegmentUlid> = meta_before_loss
            .segments
            .iter()
            .map(|s| SegmentUlid::from_bytes(s.segment_ulid.as_slice().try_into().expect("ulid")))
            .collect();
        assert!(segs_before_loss.len() >= 2);
        p2.test_faults
            .fail_next_fsync_dir
            .store(true, std::sync::atomic::Ordering::Release);
        assert!(
            engine2
                .forcemerge_indices(&["logs".to_owned()], Some(1), false, false)
                .is_err(),
            "second merge fsync_dir failure must be returned"
        );
        for ulid in &segs_before_loss {
            assert!(
                shard_dir.join(format!("seg_{ulid}.qseg")).exists(),
                "merged input seg_{ulid}.qseg must stay on disk after VisibleNotDurable"
            );
        }
        let latest_after_merge = latest_commit_meta(&shard_dir);
        assert!(latest_after_merge.commit_gen > meta_before_loss.commit_gen);
        let non_durable_path = shard_dir.join(quorix_storage::commit_meta_filename(
            latest_after_merge.commit_gen,
        ));
        std::fs::remove_file(&non_durable_path).expect("simulate old manifest surviving");
        p2.shutdown_all_wals().expect("shutdown p2");

        let p3 = make_p();
        let engine3 = reopen_engine(&p3, &store, &pools, "logs", key);
        for id in ["s0", "s1", "s2", "s3"] {
            assert!(
                engine3
                    .get_doc("logs", id, false, false)
                    .expect("get")
                    .is_some(),
                "{id} missing when previous manifest survived power loss"
            );
        }
        p3.shutdown_all_wals().expect("shutdown p3");
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn persist_live_docs_followed_by_before_commit_discards_staged_del_refs() {
        let dir = temp_test_dir("staged-del-refs-before-commit");
        let io = Arc::new(
            NativeStorageIo::new_with_blocking_workers(quorix_storage::ReactorConfig::default(), 2)
                .expect("native io"),
        );
        let persistence = DiskNodePersistence::new(
            Arc::clone(&io),
            AlignedBufPool::new(),
            tokio::runtime::Handle::current(),
            vec![dir.clone()],
            1024 * 1024,
        );
        let key = ShardKey::whole(IndexUuid::from_bytes([0xA3; 16]));
        persistence
            .on_index_created("logs", key)
            .expect("create index");
        let shard_dir = persistence.shard_dir_for("logs", key);

        let s1 = SegmentUlid::from_bytes([1u8; 16]);
        let s2 = SegmentUlid::from_bytes([2u8; 16]);
        let s3 = SegmentUlid::from_bytes([3u8; 16]);
        let s_merged = SegmentUlid::from_bytes([4u8; 16]);
        let bytes = b"dummy-qseg-bytes-for-staged-del-refs-test";
        let len = bytes.len() as u64;
        let epoch = persistence.shard_handle_epoch(key).expect("epoch");
        persistence
            .on_segments_flushed(
                "logs",
                key,
                epoch,
                &[(s1, 10, bytes, 0), (s2, 10, bytes, 0), (s3, 10, bytes, 0)],
                &[(s1, 10, len, 0), (s2, 10, len, 0), (s3, 10, len, 0)],
                29,
                1,
            )
            .expect("flush initial segments");

        // Stage a gen-1 `.del` for s1, then fail the following manifest commit before rename.
        let gen1_a = Arc::new(live_docs_with(s1, 10, &[0], 1));
        persistence
            .persist_live_docs("logs", key, epoch, &[gen1_a])
            .expect("persist s1 del gen 1");
        persistence
            .test_faults
            .fail_next_atomic_rename
            .store(true, std::sync::atomic::Ordering::Release);
        assert!(
            persistence
                .on_segments_replaced(
                    "logs",
                    key,
                    epoch,
                    &[(s1, 10, len, 0), (s2, 10, len, 0), (s3, 10, len, 0)],
                    30,
                    1,
                )
                .is_err(),
            "before-commit rename failure must return Err"
        );

        // An unrelated merge of [s2, s3] -> s_merged must NOT commit the discarded s1 `.del`.
        persistence
            .on_merged_segment_flushed(
                "logs",
                key,
                epoch,
                s_merged,
                20,
                bytes,
                0,
                &[(s1, 10, len, 0), (s_merged, 20, len, 0)],
                1,
            )
            .expect("unrelated merge commit");
        let after_merge = latest_commit_meta(&shard_dir);
        let s1_ref = after_merge
            .segments
            .iter()
            .find(|s| s.segment_ulid.as_slice() == s1.as_bytes())
            .expect("s1 in manifest");
        assert!(
            s1_ref.del_filename.is_none(),
            "discarded staged .del must not leak into unrelated merge commit: {:?}",
            s1_ref.del_filename
        );

        // After rollback, the next refresh reuses del_gen=1 with both deletes [0, 1].
        let gen1_b = Arc::new(live_docs_with(s1, 10, &[0, 1], 1));
        persistence
            .persist_live_docs("logs", key, epoch, &[Arc::clone(&gen1_b)])
            .expect("persist s1 del gen 1 again");
        persistence
            .on_segments_replaced(
                "logs",
                key,
                epoch,
                &[(s1, 10, len, 0), (s_merged, 20, len, 0)],
                31,
                1,
            )
            .expect("commit final");
        let final_meta = latest_commit_meta(&shard_dir);
        let s1_final = final_meta
            .segments
            .iter()
            .find(|s| s.segment_ulid.as_slice() == s1.as_bytes())
            .expect("s1 in final manifest");
        assert_eq!(s1_final.live_doc_count, 8);
        let (loaded, del_ref) = load_live_docs(&shard_dir, s1_final, s1)
            .expect("load final del")
            .expect("del present");
        assert_eq!(loaded, *gen1_b);
        assert_eq!(del_ref.deleted_count, 2);

        persistence.shutdown_all_wals().expect("shutdown");
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn open_path_mmap_failure_removes_renamed_qseg_file() {
        let dir = temp_test_dir("open-mmap-fail-cleanup");
        let faults = Arc::new(TestFaults::default());
        faults
            .fail_next_open_mmap
            .store(true, std::sync::atomic::Ordering::Release);
        let store = ShardSegmentFiles {
            index: "test".to_owned(),
            key: ShardKey::whole(IndexUuid::from_bytes([0xA4; 16])),
            epoch: 1,
            file_gate: Arc::new(std::sync::RwLock::new(true)),
            shard_dir: dir.clone(),
            uncommitted: UncommittedSegments::default(),
            test_faults: faults,
        };
        let ulid = SegmentUlid::from_bytes([0xA4; 16]);
        let mut writer = QsegWriter::new(ulid, 3).expect("writer");
        writer
            .add_section(
                quorix_index::qseg::SectionKind::Postings,
                vec![0x5Au8; 1024],
            )
            .expect("section");
        assert!(store.write_segment(writer).is_err());
        let path = dir.join(format!("seg_{ulid}.qseg"));
        assert!(
            !path.exists(),
            "renamed .qseg must be removed when open_path_mmap fails"
        );
        assert!(
            !qseg_temp_path(&path).exists(),
            ".qseg.tmp must be removed when open_path_mmap fails"
        );
        assert!(
            !store
                .uncommitted
                .is_pinned(&UncommittedSegments::file_name(ulid)),
            "pin must be cleared on failure"
        );
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn discard_segment_keeps_pin_when_file_removal_fails() {
        let dir = temp_test_dir("discard-fail-keeps-pin");
        let store = ShardSegmentFiles {
            index: "test".to_owned(),
            key: ShardKey::whole(IndexUuid::from_bytes([0x99; 16])),
            epoch: 1,
            file_gate: Arc::new(std::sync::RwLock::new(true)),
            shard_dir: dir.clone(),
            uncommitted: UncommittedSegments::default(),
            test_faults: Arc::new(TestFaults::default()),
        };
        let ulid = SegmentUlid::from_bytes([0xA5; 16]);
        let path = store.final_path(ulid);
        let tmp = qseg_temp_path(&path);
        // Place a directory at `path` so `remove_file` fails with a non-NotFound error while `tmp`
        // is still cleaned up.
        std::fs::write(&tmp, b"tmp").expect("write tmp");
        std::fs::create_dir(&path).expect("create blocking dir");
        store.uncommitted.insert(ulid);

        store.discard_segment(ulid);
        assert!(!tmp.exists(), "removable temp file must still be deleted");
        assert!(
            store
                .uncommitted
                .is_pinned(&UncommittedSegments::file_name(ulid)),
            "uncommitted pin must stay when removing any discarded file fails"
        );

        std::fs::remove_dir(&path).expect("remove blocking dir");
        store.discard_segment(ulid);
        assert!(
            !store
                .uncommitted
                .is_pinned(&UncommittedSegments::file_name(ulid)),
            "pin must clear once files are gone or NotFound"
        );
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn reopen_shard_data_refuses_missing_directory() {
        let rt = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .expect("rt");
        let dir = std::env::temp_dir().join(format!(
            "quorix-reopen-missing-test-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map_or(0, |d| d.as_nanos())
        ));
        std::fs::create_dir_all(&dir).expect("create temp dir");
        let io = Arc::new(NativeStorageIo::default_new().expect("native io"));
        let buf_pool = AlignedBufPool::new();
        let persistence = DiskNodePersistence::new(
            io,
            buf_pool,
            rt.handle().clone(),
            vec![dir.clone()],
            64 * 1024,
        );
        let key = ShardKey::whole(IndexUuid::from_bytes([0x42; 16]));
        let shard_dir = persistence.shard_dir_for("missing", key);

        let res = persistence
            .reopen_shard_data("missing", key)
            .expect("reopen supported");
        assert!(res.is_err(), "missing shard directory must fail reopen");
        assert!(
            !shard_dir.exists(),
            "reopen must not create an empty shard directory"
        );
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn stale_handle_epoch_is_refused_without_touching_replacement() {
        let dir = std::env::temp_dir().join(format!(
            "quorix-stale-epoch-test-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map_or(0, |d| d.as_nanos())
        ));
        std::fs::create_dir_all(&dir).expect("create temp dir");
        let io = Arc::new(NativeStorageIo::default_new().expect("native io"));
        let buf_pool = AlignedBufPool::new();
        let persistence = DiskNodePersistence::new(
            io,
            buf_pool,
            tokio::runtime::Handle::current(),
            vec![dir.clone()],
            64 * 1024,
        );
        let key = ShardKey::whole(IndexUuid::from_bytes([0x55; 16]));
        persistence.on_index_created("logs", key).expect("create");
        let old_epoch = persistence.shard_handle_epoch(key).expect("old epoch");
        let shard_dir = persistence.shard_dir_for("logs", key);
        let commit_before = latest_commit_meta(&shard_dir).commit_gen;

        let old_store = persistence
            .segment_file_store("logs", key, old_epoch)
            .expect("old file store")
            .expect("file store present");
        // Reopen replaces the ShardDiskHandle with a strictly higher epoch and closes old_store.
        let rec = persistence
            .reopen_shard_data("logs", key)
            .expect("reopen supported")
            .expect("reopen ok");
        assert_eq!(rec.committed_max_seq_no, -1);
        let new_epoch = persistence.shard_handle_epoch(key).expect("new epoch");
        assert!(new_epoch > old_epoch);

        let seg_ulid = SegmentUlid::from_bytes([0x11; 16]);
        let mut late_writer = QsegWriter::new(seg_ulid, 1).expect("late writer");
        late_writer
            .add_section(quorix_index::qseg::SectionKind::Postings, vec![0x5A; 64])
            .expect("section");
        let late_store_err = old_store.write_segment(late_writer).unwrap_err();
        assert!(
            matches!(late_store_err, QuorixError::ServiceUnavailable { .. }),
            "late SegmentFileStore write must fail after handle close: {late_store_err:?}"
        );
        // discard_segment on a closed handle must not delete a file created in the new handle.
        let new_seg_path = shard_dir.join(format!("seg_{seg_ulid}.qseg"));
        std::fs::write(&new_seg_path, b"new-handle-seg").expect("write new seg");
        old_store.discard_segment(seg_ulid);
        assert!(
            new_seg_path.exists(),
            "stale SegmentFileStore::discard_segment removed replacement file"
        );
        std::fs::remove_file(&new_seg_path).expect("cleanup new seg");

        let live = Arc::new(LiveDocs::new_all_live(seg_ulid, 1).expect("live"));
        let errs = [
            persistence
                .on_wal_record(
                    "logs",
                    key,
                    old_epoch,
                    &WalOp {
                        seq_no: 0,
                        primary_term: 1,
                        version: 1,
                        kind: WalOpKind::NoOp,
                        routing: None,
                        id: "",
                        source: &[],
                    },
                )
                .unwrap_err(),
            persistence
                .on_wal_records_batch_async_at(
                    "logs",
                    key,
                    old_epoch,
                    1,
                    vec![make_async_entry(0, "stale", b"{}")],
                    std::time::Instant::now(),
                )
                .unwrap_err(),
            persistence
                .on_segments_flushed(
                    "logs",
                    key,
                    old_epoch,
                    &[(seg_ulid, 1, b"fake", 0)],
                    &[],
                    0,
                    1,
                )
                .unwrap_err(),
            persistence
                .on_segments_replaced("logs", key, old_epoch, &[], 0, 1)
                .unwrap_err(),
            persistence
                .on_segments_merged("logs", key, old_epoch, &[], 1)
                .unwrap_err(),
            persistence
                .on_merged_segment_flushed("logs", key, old_epoch, seg_ulid, 1, b"fake", 0, &[], 1)
                .unwrap_err(),
            persistence
                .persist_live_docs("logs", key, old_epoch, &[live])
                .unwrap_err(),
            persistence
                .on_segments_retired("logs", key, old_epoch, &[seg_ulid])
                .unwrap_err(),
            persistence
                .segment_file_store("logs", key, old_epoch)
                .err()
                .expect("stale segment_file_store must fail"),
        ];
        for err in errs {
            assert!(
                matches!(err, QuorixError::ServiceUnavailable { .. }),
                "expected ServiceUnavailable for stale epoch, got {err:?}"
            );
        }
        assert_eq!(
            latest_commit_meta(&shard_dir).commit_gen,
            commit_before,
            "stale epoch calls must not write a new commit manifest"
        );
        assert!(
            !shard_dir.join(format!("seg_{seg_ulid}.qseg")).exists(),
            "stale epoch calls must not write segment files"
        );
        assert_eq!(
            persistence.shard_handle_epoch(key),
            Some(new_epoch),
            "replacement handle epoch must stay intact"
        );
        // Same check with the current epoch succeeds.
        persistence
            .on_segments_replaced("logs", key, new_epoch, &[], 0, 1)
            .expect("current epoch commit succeeds");
        assert!(latest_commit_meta(&shard_dir).commit_gen > commit_before);

        persistence.shutdown_all_wals().expect("shutdown");
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// Generated multi-crash test through the REAL `DiskNodePersistence` / `ShardDiskHandle` /
    /// `wal_floor_gen` / commit / retire / `zero_torn_tails` path with 16 KiB WAL segments and
    /// 4 KiB frames. Exercises 1-, 2-, and 3-file appends, retires after chains, up to 4 crashes
    /// in a row (including two crashes without a commit, torn tails with trailing orphan fragments,
    /// and partial recovery cleanup), and asserts every confirmed write survives intact in order.
    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn real_persistence_multi_crash_chains_retire_and_corruption_oracle() {
        let wal_seg_size = 16 * 1024u64;
        let mut cross_file_chains = 0usize;
        let mut retires_after_chain = 0usize;
        let mut two_crashes_no_commit = 0usize;
        let mut tail_with_orphan_frag = 0usize;
        let mut recovery_crashes = 0usize;

        let make_persistence = |dir: &Path| {
            let io = Arc::new(NativeStorageIo::default_new().expect("native io"));
            DiskNodePersistence::new(
                io,
                AlignedBufPool::new(),
                tokio::runtime::Handle::current(),
                vec![dir.to_path_buf()],
                wal_seg_size,
            )
        };
        let append_doc = |p: &DiskNodePersistence, key: ShardKey, seq: u64, payload_len: usize| {
            let src = Bytes::from(vec![b'a' + (seq % 26) as u8; payload_len]);
            let entry = WalBatchEntry {
                kind: WalOpKind::Index,
                seq_no: seq,
                primary_term: 1,
                version: 1,
                doc_id: format!("doc-{seq}"),
                routing: None,
                canonical_source: src.clone(),
            };
            p.on_wal_records_batch(
                "waltest",
                key,
                p.shard_handle_epoch(key).expect("epoch"),
                1,
                vec![entry],
            )
            .expect("append wal batch");
            (format!("doc-{seq}"), src)
        };
        let flush_commit =
            |p: &DiskNodePersistence, key: ShardKey, ulid_seed: u8, covered_seq: u64| {
                let ulid = SegmentUlid::from_bytes([ulid_seed; 16]);
                let mut writer = QsegWriter::new(ulid, 1).expect("qseg writer");
                writer
                    .add_section(
                        quorix_index::qseg::SectionKind::Postings,
                        vec![ulid_seed; 4096],
                    )
                    .expect("section");
                let (bytes, summary) = writer.into_bytes().expect("qseg bytes");
                let len = bytes.len() as u64;
                p.on_segment_flushed(
                    "waltest",
                    key,
                    p.shard_handle_epoch(key).expect("epoch"),
                    ulid,
                    1,
                    &bytes,
                    summary.file_xxh3_128,
                    &[(ulid, 1, len, summary.file_xxh3_128)],
                    covered_seq,
                    1,
                )
                .expect("flush commit");
            };
        let active_wal_files = |p: &DiskNodePersistence, key: ShardKey| {
            let wal_dir = p.shard_dir_for("waltest", key).join("wal");
            let mut out = Vec::new();
            if let Ok(rd) = std::fs::read_dir(&wal_dir) {
                for e in rd.flatten() {
                    if let Some(name) = e.file_name().to_str()
                        && let Some(g) = quorix_storage::parse_wal_segment_filename(name)
                    {
                        out.push((g, e.path()));
                    }
                }
            }
            out.sort_by_key(|(g, _)| *g);
            out
        };

        // --- Generator 1: honest multi-crash sequences (up to 4 crashes in a row) ---
        let seeds: u64 = std::env::var("WAL_REAL_SEEDS")
            .ok()
            .and_then(|s| s.trim().parse().ok())
            .unwrap_or(8);
        for seed in 0..seeds {
            let dir = temp_test_dir(&format!("wal-real-gen-{seed}"));
            let key = ShardKey::whole(IndexUuid::from_bytes(
                [0x30_u8.wrapping_add(seed as u8); 16],
            ));
            let mut oracle: BTreeMap<u64, (String, Bytes)> = BTreeMap::new();
            let mut next_seq = 0u64;
            let mut committed_max: i64 = -1;
            let p = make_persistence(&dir);
            p.on_index_created("waltest", key).expect("create");
            let shard_uuid = *key.uuid.as_bytes();

            // Round 0: write 1-, 2-, and 3-file appends through real ShardDiskHandle.
            let sizes = match seed % 3 {
                0 => [64usize, 20 * 1024, 36 * 1024],
                1 => [20 * 1024, 64, 36 * 1024],
                _ => [36 * 1024, 20 * 1024, 64],
            };
            let before_gens = active_wal_files(&p, key).len();
            for sz in sizes {
                let (id, src) = append_doc(&p, key, next_seq, sz);
                oracle.insert(next_seq, (id, src));
                next_seq += 1;
            }
            let after_files = active_wal_files(&p, key);
            if after_files.len() > before_gens + 1 {
                cross_file_chains += 1;
            }
            let first_gen_before_commit = after_files.first().map(|(g, _)| *g).unwrap_or(1);

            // Commit covering first doc only (forces wal_floor_gen to keep chain start files).
            let commit_target = if seed % 2 == 0 { 0 } else { next_seq - 1 };
            flush_commit(&p, key, 10_u8.wrapping_add(seed as u8), commit_target);
            committed_max = committed_max.max(commit_target as i64);

            // If we committed all, write a filler doc in a newer gen and commit again to retire past the chain.
            if seed % 2 == 1 {
                let (id, src) = append_doc(&p, key, next_seq, 20 * 1024);
                oracle.insert(next_seq, (id, src));
                next_seq += 1;
                flush_commit(&p, key, 40_u8.wrapping_add(seed as u8), next_seq - 1);
                committed_max = (next_seq - 1) as i64;
                // Everything is covered: at most the files of the last append stay.
                let kept = active_wal_files(&p, key).len();
                assert!(
                    kept <= 3,
                    "seed {seed}: {kept} WAL files after a full commit"
                );
                let (id2, src2) = append_doc(&p, key, next_seq, 64);
                oracle.insert(next_seq, (id2, src2));
                next_seq += 1;
                let first_gen_after = active_wal_files(&p, key)
                    .first()
                    .map(|(g, _)| *g)
                    .unwrap_or(1);
                if first_gen_after > first_gen_before_commit {
                    retires_after_chain += 1;
                }
            }

            // Crash #1: inject torn tail (or torn CONT_START + trailing orphan CONT_END) in active gen.
            let files_c1 = active_wal_files(&p, key);
            let (active_gen, active_path) = files_c1.last().expect("active wal").clone();
            p.shutdown_all_wals().expect("stop wals 1");
            drop(p);

            let mut raw = std::fs::read(&active_path).expect("read active");
            // Find first zero block (tail offset) where we can place an unconfirmed torn write.
            let tail_off = raw
                .chunks(quorix_storage::WAL_BLOCK_SIZE)
                .position(|c| c.iter().all(|&b| b == 0))
                .map(|i| i * quorix_storage::WAL_BLOCK_SIZE);
            if let Some(off) = tail_off
                && off + quorix_storage::WAL_BLOCK_SIZE <= raw.len()
            {
                if seed % 2 == 0 && off + 2 * quorix_storage::WAL_BLOCK_SIZE <= raw.len() {
                    // Simulate torn CONT_START (zeroed) + intact orphan CONT_END right after it.
                    let orphan = quorix_storage::encode_frame_to_vec(
                        quorix_storage::WalFrameContext {
                            shard_uuid,
                            wal_gen: active_gen,
                            frame_offset: (off + quorix_storage::WAL_BLOCK_SIZE) as u64,
                        },
                        quorix_storage::WalFrameMeta {
                            flags: quorix_storage::FLAG_CONT_END,
                            record_count: 0,
                            lsn: 9999,
                            term: 1,
                        },
                        &[0xEE; 32],
                    )
                    .expect("orphan end");
                    raw[off + quorix_storage::WAL_BLOCK_SIZE
                        ..off + quorix_storage::WAL_BLOCK_SIZE + orphan.len()]
                        .copy_from_slice(&orphan);
                    std::fs::write(&active_path, &raw).expect("write orphan tail");
                    tail_with_orphan_frag += 1;
                } else {
                    // Simulate torn standalone frame (bad trailer).
                    let mut torn = quorix_storage::encode_frame_to_vec(
                        quorix_storage::WalFrameContext {
                            shard_uuid,
                            wal_gen: active_gen,
                            frame_offset: off as u64,
                        },
                        quorix_storage::WalFrameMeta {
                            flags: quorix_storage::FLAG_NONE,
                            record_count: 1,
                            lsn: 9998,
                            term: 1,
                        },
                        &[0xAA; 16],
                    )
                    .expect("torn frame");
                    let last = torn.len() - 1;
                    torn[last] ^= 0xFF;
                    raw[off..off + torn.len()].copy_from_slice(&torn);
                    std::fs::write(&active_path, &raw).expect("write torn tail");
                }
            }

            // Simulate crash inside recovery: zero only the first half of the file's tail before reopening.
            if seed == 0
                && let Some(off) = tail_off
            {
                let mut partial = std::fs::read(&active_path).expect("read");
                let end = (off + quorix_storage::WAL_BLOCK_SIZE).min(partial.len());
                partial[off..end].fill(0);
                std::fs::write(&active_path, &partial).expect("partial zero");
                recovery_crashes += 1;
            }

            // Recover #1 (must clean torn tail durably), write in gen N+1 WITHOUT committing.
            let p2 = make_persistence(&dir);
            let rec1 = p2.recover_index("waltest", key).expect("recover 1");
            for (seq, (id, _)) in &oracle {
                if (*seq as i64) > committed_max {
                    assert!(
                        rec1.wal_records
                            .iter()
                            .any(|op| op.seq_no == *seq && op.id == *id),
                        "seed {seed} recover1 lost confirmed seq {seq}"
                    );
                }
            }
            let (id_g2, src_g2) = append_doc(&p2, key, next_seq, 128);
            oracle.insert(next_seq, (id_g2, src_g2));
            next_seq += 1;

            // Crash #2 (NO commit since Crash #1!).
            p2.shutdown_all_wals().expect("stop wals 2");
            drop(p2);
            two_crashes_no_commit += 1;

            // Recover #2, write a 2-file chain, Crash #3.
            let p3 = make_persistence(&dir);
            let rec2 = p3.recover_index("waltest", key).expect("recover 2");
            for (seq, (id, _)) in &oracle {
                if (*seq as i64) > committed_max {
                    assert!(
                        rec2.wal_records
                            .iter()
                            .any(|op| op.seq_no == *seq && op.id == *id),
                        "seed {seed} recover2 lost confirmed seq {seq}"
                    );
                }
            }
            let (id_g3, src_g3) = append_doc(&p3, key, next_seq, 20 * 1024);
            oracle.insert(next_seq, (id_g3, src_g3));
            p3.shutdown_all_wals().expect("stop wals 3");
            drop(p3);

            // Recover #3, verify every uncheckpointed confirmed write in strict order, Crash #4.
            let p4 = make_persistence(&dir);
            let rec3 = p4.recover_index("waltest", key).expect("recover 3");
            let expected: Vec<u64> = oracle
                .keys()
                .copied()
                .filter(|&s| (s as i64) > committed_max)
                .collect();
            let got: Vec<u64> = rec3.wal_records.iter().map(|op| op.seq_no).collect();
            assert_eq!(got, expected, "seed {seed} recover3 seq mismatch");
            p4.shutdown_all_wals().expect("stop wals 4");
            let _ = std::fs::remove_dir_all(&dir);
        }

        // --- Generator 2: corrupt/zero one sector of confirmed data -> MUST refuse to open ---
        for mode in 0..2 {
            let dir = temp_test_dir(&format!("wal-real-corrupt-{mode}"));
            let key = ShardKey::whole(IndexUuid::from_bytes([0x60 + mode as u8; 16]));
            let p = make_persistence(&dir);
            p.on_index_created("waltest", key).expect("create");
            append_doc(&p, key, 0, 64);
            append_doc(&p, key, 1, 64);
            append_doc(&p, key, 2, 64);
            let files = active_wal_files(&p, key);
            let path = files[0].1.clone();
            p.shutdown_all_wals().expect("stop");
            drop(p);

            let mut bytes = std::fs::read(&path).expect("read wal");
            let off = quorix_storage::WAL_BLOCK_SIZE; // confirmed doc-1 followed by doc-2
            if mode == 0 {
                bytes[off + 128] ^= 0xFF;
            } else {
                bytes[off..off + 512].fill(0);
            }
            std::fs::write(&path, &bytes).expect("corrupt wal");

            let p2 = make_persistence(&dir);
            let err = p2
                .recover_index("waltest", key)
                .expect_err("corrupted confirmed data must refuse to open");
            assert!(
                matches!(err, QuorixError::StorageCorruption { .. }),
                "mode {mode}: expected StorageCorruption, got {err:?}"
            );
            let _ = std::fs::remove_dir_all(&dir);
        }

        eprintln!(
            "REAL_WAL_COUNTS cross_file_chains={cross_file_chains} retires_after_chain={retires_after_chain} two_crashes_no_commit={two_crashes_no_commit} tail_with_orphan_frag={tail_with_orphan_frag} recovery_crashes={recovery_crashes}"
        );
        assert!(cross_file_chains > 0);
        assert!(retires_after_chain > 0);
        assert!(two_crashes_no_commit > 0);
        assert!(tail_with_orphan_frag > 0);
        assert!(recovery_crashes > 0);
    }

    /// Appends and commits through the real persistence with 16 KiB WAL files.
    struct SmallWal {
        dir: PathBuf,
        key: ShardKey,
        p: DiskNodePersistence,
        next_seq: u64,
    }

    impl SmallWal {
        const SEGMENT: u64 = 16 * 1024;

        fn create(name: &str) -> Self {
            let dir = temp_test_dir(name);
            let key = ShardKey::whole(IndexUuid::from_bytes([0x5A; 16]));
            let p = Self::persistence(&dir);
            p.on_index_created("waltest", key).expect("create");
            Self {
                dir,
                key,
                p,
                next_seq: 0,
            }
        }

        fn persistence(dir: &Path) -> DiskNodePersistence {
            DiskNodePersistence::new(
                Arc::new(NativeStorageIo::default_new().expect("native io")),
                AlignedBufPool::new(),
                tokio::runtime::Handle::current(),
                vec![dir.to_path_buf()],
                Self::SEGMENT,
            )
        }

        fn append(&mut self, payload_len: usize) {
            let entry = WalBatchEntry {
                kind: WalOpKind::Index,
                seq_no: self.next_seq,
                primary_term: 1,
                version: 1,
                doc_id: format!("doc-{}", self.next_seq),
                routing: None,
                canonical_source: Bytes::from(vec![b'x'; payload_len]),
            };
            self.p
                .on_wal_records_batch(
                    "waltest",
                    self.key,
                    self.p.shard_handle_epoch(self.key).expect("epoch"),
                    1,
                    vec![entry],
                )
                .expect("append");
            self.next_seq += 1;
        }

        /// A commit that covers everything appended.
        fn commit(&self, seed: u8) {
            let ulid = SegmentUlid::from_bytes([seed; 16]);
            let mut writer = QsegWriter::new(ulid, 1).expect("qseg writer");
            writer
                .add_section(quorix_index::qseg::SectionKind::Postings, vec![seed; 4096])
                .expect("section");
            let (bytes, summary) = writer.into_bytes().expect("qseg bytes");
            let len = bytes.len() as u64;
            self.p
                .on_segment_flushed(
                    "waltest",
                    self.key,
                    self.p.shard_handle_epoch(self.key).expect("epoch"),
                    ulid,
                    1,
                    &bytes,
                    summary.file_xxh3_128,
                    &[(ulid, 1, len, summary.file_xxh3_128)],
                    self.next_seq - 1,
                    1,
                )
                .expect("commit");
        }

        fn wal_dir(&self) -> PathBuf {
            self.p.shard_dir_for("waltest", self.key).join("wal")
        }

        fn wal_files(&self) -> usize {
            std::fs::read_dir(self.wal_dir())
                .expect("wal dir")
                .flatten()
                .filter(|e| {
                    e.file_name()
                        .to_str()
                        .and_then(quorix_storage::parse_wal_segment_filename)
                        .is_some()
                })
                .count()
        }
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn large_appends_do_not_keep_wal_files_after_a_full_commit() {
        let third = SmallWal::SEGMENT as usize / 3;
        for factor in [6, 21, 50] {
            let mut wal = SmallWal::create(&format!("wal-bound-{factor}"));
            for round in 0..30_u8 {
                for _ in 0..1 + usize::from(round % 3) {
                    wal.append(third * factor / 10);
                }
                wal.commit(round);
                // The files of the last append: at most two for these sizes.
                let files = wal.wal_files();
                assert!(
                    files <= 2,
                    "factor {factor}, round {round}: {files} WAL files"
                );
            }
            wal.p.shutdown_all_wals().expect("stop");
            let _ = std::fs::remove_dir_all(&wal.dir);
        }
    }

    /// Earlier writers started an append in the rest of the active file, so chains linked one
    /// file to the next. Such a log opens, and its files go once the writer has moved on.
    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn a_log_of_linked_chains_opens_and_is_retired() {
        let mut wal = SmallWal::create("wal-linked");
        let shard_uuid = *wal.key.uuid.as_bytes();
        wal.p.shutdown_all_wals().expect("stop");
        let mut cursor = quorix_storage::WalWriteCursor::new(shard_uuid, 1, 1, SmallWal::SEGMENT)
            .expect("cursor")
            .with_max_frame_bytes(quorix_storage::WAL_BLOCK_SIZE)
            .expect("frame size");
        let mut files: BTreeMap<u64, Vec<u8>> = BTreeMap::new();
        for seq in 0..8_u64 {
            let record = WalRecord::index(
                SeqNo::new(seq).expect("seq"),
                PrimaryTerm::new(1),
                1,
                None,
                format!("doc-{seq}"),
                vec![b'x'; 11 * 1024],
            );
            for frame in cursor.encode_records(1, &[record]).expect("encode") {
                let file = files.entry(frame.plan.ctx.wal_gen).or_default();
                let offset = frame.plan.ctx.frame_offset as usize;
                file.resize(offset + frame.bytes.len(), 0);
                file[offset..].copy_from_slice(&frame.bytes);
            }
        }
        for (wal_gen, bytes) in &files {
            let name = quorix_storage::wal_segment_filename(*wal_gen);
            std::fs::write(wal.wal_dir().join(name), bytes).expect("write");
        }
        assert!(files.len() >= 5, "{}", files.len());

        wal.p = SmallWal::persistence(&wal.dir);
        let recovered = wal.p.recover_index("waltest", wal.key).expect("recover");
        assert_eq!(recovered.wal_records.len(), 8);
        wal.next_seq = 8;
        for round in 0..3 {
            wal.append(11 * 1024);
            wal.commit(round);
        }
        let kept = wal.wal_files();
        assert!(kept <= 2, "{kept} WAL files of the linked log are left");
        wal.p.shutdown_all_wals().expect("stop");
        let _ = std::fs::remove_dir_all(&wal.dir);
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn recover_index_refuses_leading_orphan_with_seq_hole() {
        let dir = temp_test_dir("orphan-seq-hole");
        let key = ShardKey::whole(IndexUuid::from_bytes([0x77; 16]));
        let shard_uuid = *key.uuid.as_bytes();
        let io = Arc::new(NativeStorageIo::default_new().expect("native io"));
        let p = DiskNodePersistence::new(
            Arc::clone(&io),
            AlignedBufPool::new(),
            tokio::runtime::Handle::current(),
            vec![dir.clone()],
            16 * 1024,
        );
        let shard_dir = p.shard_dir_for("hole", key);
        let wal_dir = shard_dir.join("wal");
        std::fs::create_dir_all(&wal_dir).expect("mkdir wal");

        // Commit covering seq 10 at min_wal_gen = 50.
        let meta = CommitMeta::new(
            5,
            shard_uuid,
            PrimaryTerm::new(1),
            SeqNo::new(10).expect("s10"),
            SeqNo::new(10).expect("s10"),
            50,
            Vec::new(),
        );
        let meta_bytes = quorix_storage::encode_commit_meta(&meta).expect("enc meta");
        std::fs::write(
            shard_dir.join(quorix_storage::commit_meta_filename(5)),
            meta_bytes,
        )
        .expect("write commit");

        // gen 50 begins with orphan CONT_END (covering missing seq 11!), followed by seq 12.
        let end = quorix_storage::encode_frame_to_vec(
            quorix_storage::WalFrameContext {
                shard_uuid,
                wal_gen: 50,
                frame_offset: 0,
            },
            quorix_storage::WalFrameMeta {
                flags: quorix_storage::FLAG_CONT_END,
                record_count: 0,
                lsn: 20,
                term: 1,
            },
            &[0xBB; 32],
        )
        .expect("end");
        let rec12 = WalRecord::index(
            SeqNo::new(12).expect("s12"),
            PrimaryTerm::new(1),
            1,
            None,
            "doc-12",
            br#"{"v":1}"#.to_vec(),
        );
        let payload = quorix_storage::encode_records(&[rec12]).expect("enc rec");
        let f12 = quorix_storage::encode_frame_to_vec(
            quorix_storage::WalFrameContext {
                shard_uuid,
                wal_gen: 50,
                frame_offset: end.len() as u64,
            },
            quorix_storage::WalFrameMeta {
                flags: quorix_storage::FLAG_NONE,
                record_count: 1,
                lsn: 21,
                term: 1,
            },
            &payload,
        )
        .expect("f12");
        let mut seg = Vec::new();
        seg.extend_from_slice(&end);
        seg.extend_from_slice(&f12);
        std::fs::write(wal_dir.join(quorix_storage::wal_segment_filename(50)), seg)
            .expect("write seg");

        let err = p
            .recover_index("hole", key)
            .expect_err("seq hole after leading orphan must fail");
        let msg = err.to_string();
        assert!(
            msg.contains("11..=11"),
            "expected missing range 11..=11: {msg}"
        );
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn recover_existing_with_data_loss_cuts_at_damage_and_reopens_cleanly() {
        let dir = temp_test_dir("accept-data-loss-cut");
        let key = ShardKey::whole(IndexUuid::from_bytes([0x83; 16]));
        let make = || {
            let io = Arc::new(NativeStorageIo::default_new().expect("native io"));
            DiskNodePersistence::new(
                io,
                AlignedBufPool::new(),
                tokio::runtime::Handle::current(),
                vec![dir.clone()],
                16 * 1024,
            )
        };
        let p = make();
        p.on_index_created("cut", key).expect("create");
        let epoch = p.shard_handle_epoch(key).expect("epoch");
        for seq in 0..3u64 {
            p.on_wal_records_batch(
                "cut",
                key,
                epoch,
                1,
                vec![WalBatchEntry {
                    kind: WalOpKind::Index,
                    seq_no: seq,
                    primary_term: 1,
                    version: 1,
                    doc_id: format!("d{seq}"),
                    routing: None,
                    canonical_source: Bytes::from_static(b"{\"v\":1}"),
                }],
            )
            .expect("append");
        }
        let wal_dir = p.shard_dir_for("cut", key).join("wal");
        let wal_path = wal_dir.join(quorix_storage::wal_segment_filename(1));
        p.shutdown_all_wals().expect("stop");
        drop(p);

        // Corrupt confirmed doc d1 (offset 4096) while d2 (offset 8192) remains intact.
        let mut raw = std::fs::read(&wal_path).expect("read wal");
        raw[quorix_storage::WAL_BLOCK_SIZE + 64] ^= 0xFF;
        std::fs::write(&wal_path, &raw).expect("write corrupt");

        // Normal recovery MUST refuse.
        let p_refuse = make();
        let err = p_refuse
            .recover_existing_index("cut", key)
            .expect_err("normal recovery must refuse interior corruption");
        assert!(matches!(err, QuorixError::StorageCorruption { .. }));
        drop(p_refuse);

        // Explicit `accept_data_loss` (allocate_stale_primary) MUST open cut at damage, keeping d0.
        let p_cut = make();
        let rec = p_cut
            .recover_existing_index_with_data_loss("cut", key, true)
            .expect("accept_data_loss must open cut copy");
        assert_eq!(
            rec.wal_records
                .iter()
                .map(|r| r.id.as_str())
                .collect::<Vec<_>>(),
            vec!["d0"]
        );
        p_cut.shutdown_all_wals().expect("stop cut");
        drop(p_cut);

        // Verify the cut durably zeroed the file from offset 4096 to EOF.
        let cleaned = std::fs::read(&wal_path).expect("read cleaned wal");
        assert!(
            cleaned[quorix_storage::WAL_BLOCK_SIZE..]
                .iter()
                .all(|&b| b == 0),
            "expected wal tail from 4096..EOF to be zeroed"
        );

        // Subsequent normal recovery must now open cleanly without data-loss flags.
        let p_after = make();
        let rec2 = p_after
            .recover_existing_index("cut", key)
            .expect("clean reopen after durable cut");
        assert_eq!(
            rec2.wal_records
                .iter()
                .map(|r| r.id.as_str())
                .collect::<Vec<_>>(),
            vec!["d0"]
        );
        p_after.shutdown_all_wals().expect("stop after");
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn zero_torn_tails_descending_order_survives_mid_cleanup_crash() {
        use quorix_storage::{
            FLAG_CONT_START, FLAG_NONE, OpenFlags, RandomReadWrite, SimStorageIo, StorageIo,
            SyncMode, WAL_BLOCK_SIZE, WalFrameContext, WalFrameMeta, WalReplayOptions, WalTornTail,
            encode_frame_to_vec, replay_wal_dir, zero_torn_tails,
        };
        let io = Arc::new(SimStorageIo::new());
        let buf_pool = AlignedBufPool::with_capacity(4);
        let wal_dir = PathBuf::from("/sim/zero-order/wal");
        io.create_dir_all(&wal_dir).expect("mkdir");
        let shard = [0xC3; 16];

        let r0 = WalRecord::index(
            SeqNo::new(0).expect("s0"),
            PrimaryTerm::new(1),
            1,
            None,
            "ok0",
            b"v0".to_vec(),
        );
        let f0 = encode_frame_to_vec(
            WalFrameContext {
                shard_uuid: shard,
                wal_gen: 1,
                frame_offset: 0,
            },
            WalFrameMeta {
                flags: FLAG_NONE,
                record_count: 1,
                lsn: 1,
                term: 1,
            },
            &quorix_storage::encode_records(&[r0]).expect("enc"),
        )
        .expect("f0");
        let f_start = encode_frame_to_vec(
            WalFrameContext {
                shard_uuid: shard,
                wal_gen: 1,
                frame_offset: WAL_BLOCK_SIZE as u64,
            },
            WalFrameMeta {
                flags: FLAG_CONT_START,
                record_count: 1,
                lsn: 2,
                term: 1,
            },
            &[0xAA; 64],
        )
        .expect("start");
        let mut g1 = vec![0u8; 4 * WAL_BLOCK_SIZE];
        g1[..f0.len()].copy_from_slice(&f0);
        g1[WAL_BLOCK_SIZE..WAL_BLOCK_SIZE + f_start.len()].copy_from_slice(&f_start);

        let f_end = encode_frame_to_vec(
            WalFrameContext {
                shard_uuid: shard,
                wal_gen: 2,
                frame_offset: 0,
            },
            WalFrameMeta {
                flags: quorix_storage::FLAG_CONT_MID,
                record_count: 0,
                lsn: 3,
                term: 1,
            },
            &[0xBB; 32],
        )
        .expect("mid");
        let mut g2 = vec![0u8; 4 * WAL_BLOCK_SIZE];
        g2[..f_end.len()].copy_from_slice(&f_end);

        for (g, data) in [(1u64, g1), (2u64, g2)] {
            let p = wal_dir.join(quorix_storage::wal_segment_filename(g));
            let f = io
                .open_direct(&p, OpenFlags::create_truncate())
                .await
                .expect("open");
            let mut b = buf_pool.acquire(data.len());
            b.copy_from_slice(&data);
            let (res, _) = f.write_at(0, b, SyncMode::Dsync).await;
            res.expect("write");
        }
        io.fsync_dir(&wal_dir).await.expect("fsync");

        let first_replay = replay_wal_dir(
            io.as_ref(),
            &buf_pool,
            &wal_dir,
            shard,
            1,
            WalReplayOptions::default(),
        )
        .await
        .expect("replay 1");
        assert!(first_replay.truncation.is_some());
        assert!(!first_replay.torn_tails.is_empty());

        // Zeroing in descending generation order clears gen 2 FIRST; even if we crash before
        // gen 1 is zeroed, gen 2 is clean and gen 1 still holds its unclosed CONT_START.
        let mut highest_first = first_replay.torn_tails.clone();
        highest_first.sort_unstable_by_key(|a| std::cmp::Reverse(a.wal_gen));
        let first_cleaned = WalTornTail {
            wal_gen: highest_first[0].wal_gen,
            offset: highest_first[0].offset,
            dropped_bytes: 0,
            reason: highest_first[0].reason.clone(),
        };
        assert_eq!(first_cleaned.wal_gen, 2);
        zero_torn_tails(io.as_ref(), &buf_pool, &wal_dir, &[first_cleaned])
            .await
            .expect("zero gen 2");
        let _ = io.simulate_power_loss(501);

        let second_replay = replay_wal_dir(
            io.as_ref(),
            &buf_pool,
            &wal_dir,
            shard,
            1,
            WalReplayOptions::default(),
        )
        .await
        .expect("replay 2 after mid-cleanup crash");
        let trunc = second_replay
            .truncation
            .as_ref()
            .expect("gen 1 unclosed chain");
        assert!(
            !trunc.is_interior_corruption,
            "mid-cleanup crash must never turn into interior corruption: {trunc:?}"
        );
        assert_eq!(
            second_replay
                .records()
                .map(|r| r.id.as_str())
                .collect::<Vec<_>>(),
            vec!["ok0"]
        );
    }

    /// Deterministic `SimStorageIo` DST generator running the REAL `wal_floor_gen`,
    /// `WalSegmentPool`, `GroupCommitWal` (including concurrent coalesced groups),
    /// `ShardCommitManager`, `recover_shard`, `zero_torn_tails`, `replay_options_for_commit`,
    /// and `find_seq_hole`. Default: 2,000 seeds (~1-3s); override with `WAL_DST_SEEDS`.
    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn sim_wal_dst_real_logic_multi_crash_and_corruption_oracle() {
        use quorix_common::{QuorixRng, SimRng};
        use quorix_storage::{
            NoPinnedSegments, OpenFlags, QsegHeaderTrailerVerifier, RandomReadWrite,
            ShardCommitManager, SimStorageIo, StorageIo, SyncMode, WAL_BLOCK_SIZE, recover_shard,
            replay_options_for_commit, zero_torn_tails,
        };

        let seed_count: u64 = std::env::var("WAL_DST_SEEDS")
            .ok()
            .and_then(|s| s.trim().parse().ok())
            .unwrap_or(2_000);
        let corrupt_seeds: u64 = std::env::var("WAL_DST_CORRUPT_SEEDS")
            .ok()
            .and_then(|s| s.trim().parse().ok())
            .unwrap_or(200);
        let seg_size: u64 = 16 * 1024;
        let max_frame: usize = WAL_BLOCK_SIZE;

        let mut cross_file_chains = 0usize;
        let mut retires_after_chain = 0usize;
        let mut two_crashes_no_commit = 0usize;
        let mut concurrent_coalesced_groups = 0usize;
        let mut tail_with_orphan_frag = 0usize;
        let mut recovery_zero_crashes = 0usize;
        let mut kills = 0usize;
        let mut power_losses = 0usize;
        let mut higher_version_overwrites = 0usize;
        let mut deletes = 0usize;
        let mut three_file_unfinished_chains = 0usize;
        let mut recycled_rotated_empty_crashes = 0usize;
        let mut io_error_retries = 0usize;
        let mut failover_gap_checks = 0usize;
        let mut peer_recovery_checks = 0usize;
        let mut corrupt_start_mid_end_refused = 0usize;
        let mut failed_append_retries = 0usize;
        let mut recycled_plus_torn_same_run = 0usize;
        let mut mid_file_cleanup_crashes = 0usize;

        struct NoopNet;
        impl quorix_transport::QuorixNetwork for NoopNet {
            fn peer_capabilities(
                &self,
                peer: quorix_common::NodeId,
            ) -> quorix_common::BoxFuture<'_, QuorixResult<quorix_transport::PeerCapabilities>>
            {
                Box::pin(async move {
                    Ok(quorix_transport::PeerCapabilities {
                        node_id: peer,
                        cluster_name: "dst".to_owned(),
                        version: "1.2.1".to_owned(),
                        capabilities: Vec::new(),
                        min_wire_version: 1,
                        max_wire_version: 2,
                        min_schema_version: 1,
                        max_schema_version: 1,
                        negotiated_wire_version: 1,
                        feature_bits: 0,
                        negotiated_features: 0,
                        node_version: 1,
                        min_cluster_version: 1,
                        max_cluster_version: 1,
                        node_roles: vec!["data".to_owned()],
                    })
                })
            }
            fn send_control(
                &self,
                _peer: quorix_common::NodeId,
                _frame: quorix_transport::TransportFrame,
            ) -> quorix_common::BoxFuture<'_, QuorixResult<quorix_transport::TransportFrame>>
            {
                Box::pin(async {
                    Err(QuorixError::ServiceUnavailable {
                        reason: "unused".to_owned(),
                    })
                })
            }
            fn send_bulk_wal(
                &self,
                _peer: quorix_common::NodeId,
                _batch: quorix_transport::BulkWalBatch,
            ) -> quorix_common::BoxFuture<'_, QuorixResult<quorix_transport::TransportFrame>>
            {
                Box::pin(async {
                    Err(QuorixError::ServiceUnavailable {
                        reason: "unused".to_owned(),
                    })
                })
            }
            fn open_search_stream(
                &self,
                _peer: quorix_common::NodeId,
                _request: quorix_transport::TransportSearchRequest,
            ) -> quorix_common::BoxFuture<'_, QuorixResult<quorix_transport::SearchStreamReceiver>>
            {
                Box::pin(async {
                    Err(QuorixError::ServiceUnavailable {
                        reason: "unused".to_owned(),
                    })
                })
            }
            fn fetch_segment_chunks(
                &self,
                _peer: quorix_common::NodeId,
                _request: quorix_transport::SegmentFetchRequest,
            ) -> quorix_common::BoxFuture<'_, QuorixResult<quorix_transport::SegmentChunkStream>>
            {
                Box::pin(async {
                    Err(QuorixError::ServiceUnavailable {
                        reason: "unused".to_owned(),
                    })
                })
            }
        }
        let noop_net: Arc<dyn quorix_transport::QuorixNetwork> = Arc::new(NoopNet);

        let make_rec = |seq: u64, term: u64, ver: u64, id: String, len: usize| -> WalRecord {
            WalRecord::index(
                SeqNo::new(seq).expect("seq"),
                PrimaryTerm::new(term),
                ver,
                None,
                id,
                vec![b'a' + (seq % 26) as u8; len],
            )
        };
        let open_wal = |io: Arc<SimStorageIo>,
                        buf_pool: Arc<AlignedBufPool>,
                        wal_dir: PathBuf,
                        shard_uuid: [u8; 16],
                        init_gen: u64,
                        init_lsn: u64| async move {
            let pool = Arc::new(
                WalSegmentPool::new(
                    io,
                    buf_pool,
                    wal_dir,
                    WalSegmentPoolConfig::default()
                        .with_segment_size(seg_size)
                        .with_max_recycled_segments(2),
                )
                .expect("pool"),
            );
            let cfg = GroupCommitConfig::new(shard_uuid)
                .with_initial_wal_gen(init_gen)
                .with_initial_lsn(init_lsn)
                .with_initial_offset(0)
                .with_segment_size(seg_size)
                .with_max_frame_bytes(max_frame);
            GroupCommitWal::open(pool, cfg).await.expect("open wal")
        };

        for seed in 0..seed_count {
            let mut rng = SimRng::from_seed(seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) ^ 0x2260);
            let io = Arc::new(SimStorageIo::new());
            let buf_pool = AlignedBufPool::with_capacity(4);
            let shard_dir = PathBuf::from(format!("/dst/{seed}"));
            let wal_dir = shard_dir.join("wal");
            io.create_dir_all(&wal_dir).expect("mkdir");
            let mut shard_uuid = [0u8; 16];
            shard_uuid[0..8].copy_from_slice(&seed.to_le_bytes());
            shard_uuid[8..16].copy_from_slice(&0x226u64.to_le_bytes());

            let mut oracle: BTreeMap<u64, WalRecord> = BTreeMap::new();
            let mut doc_versions: BTreeMap<String, u64> = BTreeMap::new();
            let mut wal_gen_max_seq: BTreeMap<u64, i64> = BTreeMap::new();
            let mut wal_chain_end: BTreeMap<u64, u64> = BTreeMap::new();
            let mut next_seq = 0u64;
            let mut current_term = 1u64;
            let mut next_commit_gen = 1u64;
            let mut covered_max_seq: i64 = -1;
            let mut covered_min_wal_gen: u64 = 1;
            let mut active_wal_gen: u64 = 1;
            let mut crashes = 0usize;
            let mut committed_since_last_crash = false;
            let mut saw_chain_this_seed = false;
            let mut wal = open_wal(
                Arc::clone(&io),
                Arc::clone(&buf_pool),
                wal_dir.clone(),
                shard_uuid,
                1,
                1,
            )
            .await;

            for _step in 0..12 {
                let op = rng.gen_range_u64(10);
                match op {
                    0..=3 => {
                        // Occasionally bump term and overwrite an existing id with a higher version,
                        // or issue a delete record.
                        let next_doc_rec = |rng: &mut SimRng,
                                            seq: u64,
                                            term: &mut u64,
                                            doc_versions: &mut BTreeMap<String, u64>,
                                            len: usize,
                                            overwrites: &mut usize,
                                            dels: &mut usize|
                         -> WalRecord {
                            let mode = rng.gen_range_u64(8);
                            if mode == 0 && !doc_versions.is_empty() {
                                let key = doc_versions.keys().next().cloned().expect("doc");
                                let ver = doc_versions.get(&key).copied().unwrap_or(1) + 1;
                                doc_versions.insert(key.clone(), ver);
                                *term = (*term).saturating_add(1);
                                *overwrites += 1;
                                make_rec(seq, *term, ver, key, len)
                            } else if mode == 1 && !doc_versions.is_empty() {
                                let key = doc_versions.keys().next_back().cloned().expect("doc");
                                let ver = doc_versions.get(&key).copied().unwrap_or(1) + 1;
                                doc_versions.insert(key.clone(), ver);
                                *dels += 1;
                                WalRecord::delete(
                                    SeqNo::new(seq).expect("seq"),
                                    PrimaryTerm::new(*term),
                                    ver,
                                    None,
                                    key,
                                )
                            } else {
                                let key = format!("d{seq}");
                                doc_versions.insert(key.clone(), 1);
                                make_rec(seq, *term, 1, key, len)
                            }
                        };

                        // Append: single or 2-3 concurrent coalesced appenders spanning 1-3 files.
                        if rng.gen_range_u64(3) == 0 {
                            let n = 2 + (rng.gen_range_u64(2) as usize);
                            let mut waiters = Vec::with_capacity(n);
                            let mut recs = Vec::with_capacity(n);
                            for _ in 0..n {
                                let len = 64 + (rng.gen_range_u64(512) as usize);
                                let rec = next_doc_rec(
                                    &mut rng,
                                    next_seq,
                                    &mut current_term,
                                    &mut doc_versions,
                                    len,
                                    &mut higher_version_overwrites,
                                    &mut deletes,
                                );
                                next_seq += 1;
                                recs.push(rec.clone());
                                if let Ok(w) = wal.submit_batch(current_term, vec![rec]).await {
                                    waiters.push(w);
                                }
                            }
                            let mut all_ok = waiters.len() == n;
                            // Each receipt is noted on its own, as `note_wal_append` does: the
                            // appends of a group need not share one batch.
                            let mut done = Vec::with_capacity(n);
                            for (w, rec) in waiters.into_iter().zip(recs.into_iter()) {
                                match w.wait().await {
                                    Ok(r) => done.push((r, rec)),
                                    Err(_) => all_ok = false,
                                }
                            }
                            let acked = !done.is_empty();
                            for (r, rec) in done {
                                let seq = rec.seq_no.as_i64();
                                active_wal_gen = active_wal_gen.max(r.end_wal_gen);
                                for g in r.start_wal_gen..=r.end_wal_gen {
                                    let slot = wal_gen_max_seq.entry(g).or_insert(i64::MIN);
                                    *slot = (*slot).max(seq);
                                }
                                if r.end_wal_gen > r.start_wal_gen {
                                    let span = wal_chain_end
                                        .entry(r.start_wal_gen)
                                        .or_insert(r.end_wal_gen);
                                    *span = (*span).max(r.end_wal_gen);
                                    cross_file_chains += 1;
                                    saw_chain_this_seed = true;
                                }
                                oracle.insert(seq as u64, rec);
                            }
                            if all_ok && acked {
                                concurrent_coalesced_groups += 1;
                            }
                        } else {
                            let len = match rng.gen_range_u64(3) {
                                0 => 64 + (rng.gen_range_u64(1024) as usize), // 1 file
                                1 => 18 * 1024,                               // 2 files
                                _ => 35 * 1024,                               // 3 files
                            };
                            let rec = next_doc_rec(
                                &mut rng,
                                next_seq,
                                &mut current_term,
                                &mut doc_versions,
                                len,
                                &mut higher_version_overwrites,
                                &mut deletes,
                            );
                            let seq = next_seq;
                            next_seq += 1;
                            // Occasionally inject an EIO or ENOSPC mid-append and retry with a
                            // smaller record at the exact same sequence number/cursor.
                            let do_fail_append =
                                len >= 18 * 1024 && !oracle.is_empty() && rng.gen_range_u64(8) == 0;
                            if do_fail_append {
                                let kind = if rng.gen_range_u64(2) == 0 {
                                    quorix_storage::SimFaultKind::Io
                                } else {
                                    quorix_storage::SimFaultKind::NoSpace
                                };
                                io.inject_fault(quorix_storage::SimFaultRule::one_shot(
                                    quorix_storage::SimFaultOp::WriteAt,
                                    kind,
                                ));
                                let fail_res = wal.append(current_term, rec.clone()).await;
                                if fail_res.is_err() {
                                    // Retry with a different (smaller) payload at the same seq.
                                    let small_rec = make_rec(
                                        seq,
                                        current_term,
                                        rec.version,
                                        rec.id.clone(),
                                        64,
                                    );
                                    if let Ok(r2) =
                                        wal.append(current_term, small_rec.clone()).await
                                    {
                                        failed_append_retries += 1;
                                        active_wal_gen = active_wal_gen.max(r2.end_wal_gen);
                                        for g in r2.start_wal_gen..=r2.end_wal_gen {
                                            let slot = wal_gen_max_seq.entry(g).or_insert(i64::MIN);
                                            *slot = (*slot).max(seq as i64);
                                        }
                                        oracle.insert(seq, small_rec);
                                    } else {
                                        // Poisoned writer (cleanup failed): reopen cleanly.
                                        let _ = wal.shutdown().await;
                                        let v_re =
                                            QsegHeaderTrailerVerifier::new(Arc::clone(&buf_pool));
                                        let st_re = recover_shard(
                                            io.as_ref(),
                                            &buf_pool,
                                            &shard_dir,
                                            &wal_dir,
                                            shard_uuid,
                                            &v_re,
                                            replay_options_for_commit(covered_min_wal_gen),
                                        )
                                        .await
                                        .expect("reopen after poison");
                                        if !st_re.wal_replay.torn_tails.is_empty() {
                                            zero_torn_tails(
                                                io.as_ref(),
                                                &buf_pool,
                                                &wal_dir,
                                                &st_re.wal_replay.torn_tails,
                                            )
                                            .await
                                            .expect("clean after poison");
                                        }
                                        let g_re = next_wal_gen(
                                            st_re.wal_replay.segments.last().map(|s| s.wal_gen),
                                            st_re.commit_meta.as_ref().map(|m| m.min_wal_gen),
                                        );
                                        let lsn_re = st_re
                                            .wal_replay
                                            .last_lsn
                                            .unwrap_or(0)
                                            .saturating_add(1)
                                            .max(1);
                                        active_wal_gen = g_re;
                                        wal = open_wal(
                                            Arc::clone(&io),
                                            Arc::clone(&buf_pool),
                                            wal_dir.clone(),
                                            shard_uuid,
                                            g_re,
                                            lsn_re,
                                        )
                                        .await;
                                        let r2 = wal
                                            .append(current_term, small_rec.clone())
                                            .await
                                            .expect("retry after reopen");
                                        failed_append_retries += 1;
                                        active_wal_gen = active_wal_gen.max(r2.end_wal_gen);
                                        for g in r2.start_wal_gen..=r2.end_wal_gen {
                                            let slot = wal_gen_max_seq.entry(g).or_insert(i64::MIN);
                                            *slot = (*slot).max(seq as i64);
                                        }
                                        oracle.insert(seq, small_rec);
                                    }
                                    continue;
                                } else if let Ok(receipt) = fail_res {
                                    active_wal_gen = active_wal_gen.max(receipt.end_wal_gen);
                                    for g in receipt.start_wal_gen..=receipt.end_wal_gen {
                                        let slot = wal_gen_max_seq.entry(g).or_insert(i64::MIN);
                                        *slot = (*slot).max(seq as i64);
                                    }
                                    if receipt.end_wal_gen > receipt.start_wal_gen {
                                        let span = wal_chain_end
                                            .entry(receipt.start_wal_gen)
                                            .or_insert(receipt.end_wal_gen);
                                        *span = (*span).max(receipt.end_wal_gen);
                                        cross_file_chains += 1;
                                        saw_chain_this_seed = true;
                                    }
                                    oracle.insert(seq, rec);
                                    continue;
                                }
                            }
                            if let Ok(receipt) = wal.append(current_term, rec.clone()).await {
                                active_wal_gen = active_wal_gen.max(receipt.end_wal_gen);
                                for g in receipt.start_wal_gen..=receipt.end_wal_gen {
                                    let slot = wal_gen_max_seq.entry(g).or_insert(i64::MIN);
                                    *slot = (*slot).max(seq as i64);
                                }
                                if receipt.end_wal_gen > receipt.start_wal_gen {
                                    let span = wal_chain_end
                                        .entry(receipt.start_wal_gen)
                                        .or_insert(receipt.end_wal_gen);
                                    *span = (*span).max(receipt.end_wal_gen);
                                    cross_file_chains += 1;
                                    saw_chain_this_seed = true;
                                }
                                oracle.insert(seq, rec);
                            }
                        }
                    }
                    4..=5 if !oracle.is_empty() => {
                        // Commit & retire using the REAL `wal_floor_gen`.
                        let max_acked = *oracle.keys().next_back().expect("non-empty") as i64;
                        let target = if rng.gen_range_u64(2) == 0 {
                            max_acked
                        } else {
                            covered_max_seq.max(0).min(max_acked)
                        };
                        let floor =
                            wal_floor_gen(&wal_gen_max_seq, &wal_chain_end, target, active_wal_gen)
                                .max(covered_min_wal_gen);
                        let meta = CommitMeta::new(
                            next_commit_gen,
                            shard_uuid,
                            PrimaryTerm::new(1),
                            SeqNo::from_raw(target).expect("seq"),
                            SeqNo::from_raw(target).expect("seq"),
                            floor,
                            Vec::new(),
                        );
                        let mgr = ShardCommitManager::new(
                            Arc::clone(&io),
                            Arc::clone(&buf_pool),
                            shard_dir.clone(),
                            shard_uuid,
                            (next_commit_gen > 1).then_some(next_commit_gen - 1),
                        );
                        if mgr
                            .commit_next_detailed(&meta, &[], None, &NoPinnedSegments)
                            .await
                            .is_ok()
                        {
                            next_commit_gen += 1;
                            if target == max_acked {
                                // Everything is covered: at most the files of one append (up to
                                // three of them) stay.
                                assert!(
                                    active_wal_gen.saturating_sub(floor) <= 2,
                                    "seed {seed}: floor {floor} far below active {active_wal_gen}"
                                );
                            }
                            if target >= covered_max_seq {
                                covered_max_seq = target;
                                covered_min_wal_gen = covered_min_wal_gen.max(floor);
                            }
                            let prev_min = *wal_gen_max_seq.keys().next().unwrap_or(&1);
                            wal_gen_max_seq.retain(|g, _| *g >= floor);
                            wal_chain_end.retain(|g, _| *g >= floor);
                            if floor > 1
                                && let Ok(stats) = wal.retire_before(floor).await
                                && stats.total() > 0
                                && saw_chain_this_seed
                                && floor > prev_min
                            {
                                retires_after_chain += 1;
                            }
                            committed_since_last_crash = true;
                        }
                    }
                    6 => {
                        // Clean close and reopen.
                        let _ = wal.shutdown().await;
                        let verifier = QsegHeaderTrailerVerifier::new(Arc::clone(&buf_pool));
                        let st = recover_shard(
                            io.as_ref(),
                            &buf_pool,
                            &shard_dir,
                            &wal_dir,
                            shard_uuid,
                            &verifier,
                            replay_options_for_commit(covered_min_wal_gen),
                        )
                        .await
                        .unwrap_or_else(|e| panic!("seed {seed}: clean reopen failed: {e}"));
                        assert!(
                            st.wal_replay
                                .truncation
                                .as_ref()
                                .is_none_or(|t| !t.is_interior_corruption),
                            "seed {seed}: clean reopen saw corruption: {:?}",
                            st.wal_replay.truncation
                        );
                        if !st.wal_replay.torn_tails.is_empty() {
                            zero_torn_tails(
                                io.as_ref(),
                                &buf_pool,
                                &wal_dir,
                                &st.wal_replay.torn_tails,
                            )
                            .await
                            .expect("zero");
                        }
                        let init_gen = next_wal_gen(
                            st.wal_replay.segments.last().map(|s| s.wal_gen),
                            st.commit_meta.as_ref().map(|m| m.min_wal_gen),
                        );
                        let init_lsn = st.wal_replay.last_lsn.unwrap_or(0).saturating_add(1).max(1);
                        active_wal_gen = init_gen;
                        wal = open_wal(
                            Arc::clone(&io),
                            Arc::clone(&buf_pool),
                            wal_dir.clone(),
                            shard_uuid,
                            init_gen,
                            init_lsn,
                        )
                        .await;
                    }
                    _ if crashes < 5 => {
                        crashes += 1;
                        let is_power_loss = rng.gen_range_u64(2) == 0;
                        let inject_tail = rng.gen_range_u64(3) == 0;
                        let inject_3file_unfinished = rng.gen_range_u64(8) == 0;
                        let inject_recycled_empty = rng.gen_range_u64(7) == 0;
                        let inject_io_err_zero = rng.gen_range_u64(8) == 0;
                        let crash_in_zero = rng.gen_range_u64(4) == 0;
                        if crashes >= 2 && !committed_since_last_crash {
                            two_crashes_no_commit += 1;
                        }
                        committed_since_last_crash = false;
                        // Drop writer handle without graceful shutdown (kill or power loss).
                        drop(wal);

                        if is_power_loss {
                            power_losses += 1;
                            let _ = io.simulate_power_loss(seed * 31 + crashes as u64);
                        } else {
                            kills += 1;
                        }

                        if inject_3file_unfinished {
                            // Inject an unfinished 3-file chain: START in active_gen, MID in +1, torn END in +2.
                            // Must keep all prior confirmed writes intact and queue ALL 3 gens for zeroing.
                            let pre_chk = QsegHeaderTrailerVerifier::new(Arc::clone(&buf_pool));
                            let pre_st = recover_shard(
                                io.as_ref(),
                                &buf_pool,
                                &shard_dir,
                                &wal_dir,
                                shard_uuid,
                                &pre_chk,
                                replay_options_for_commit(covered_min_wal_gen),
                            )
                            .await
                            .expect("pre 3-file recover");
                            let base_lsn =
                                pre_st.wal_replay.last_lsn.unwrap_or(0).saturating_add(1);
                            let base_term = pre_st
                                .wal_replay
                                .last_term
                                .unwrap_or(current_term)
                                .max(current_term);
                            let g1 = active_wal_gen;
                            let g2 = g1 + 1;
                            let g3 = g1 + 2;
                            let p1 = wal_dir.join(quorix_storage::wal_segment_filename(g1));
                            if pre_st.wal_replay.torn_tails.is_empty()
                                && pre_st.wal_replay.truncation.is_none()
                                && let Ok(f1) = io.open_direct(&p1, OpenFlags::read_write()).await
                                && let Ok(len1) = f1.len().await
                            {
                                let buf = buf_pool.acquire(len1.min(64 * 1024) as usize);
                                let (rr, buf) =
                                    f1.read_at(0, len1.min(64 * 1024) as usize, buf).await;
                                if rr.is_ok()
                                    && let Some(off1) = buf
                                        .chunks(WAL_BLOCK_SIZE)
                                        .position(|c| c.iter().all(|&b| b == 0))
                                        .map(|i| (i * WAL_BLOCK_SIZE) as u64)
                                {
                                    let f_start = quorix_storage::encode_frame_to_vec(
                                        quorix_storage::WalFrameContext {
                                            shard_uuid,
                                            wal_gen: g1,
                                            frame_offset: off1,
                                        },
                                        quorix_storage::WalFrameMeta {
                                            flags: quorix_storage::FLAG_CONT_START,
                                            record_count: 1,
                                            lsn: base_lsn,
                                            term: base_term,
                                        },
                                        &[0x11; 32],
                                    )
                                    .expect("start");
                                    // Fill remainder of g1 (f_start + any trailing CONT_MID slots)
                                    // and all of g2 with 4 KB CONT_MID frames (matching real
                                    // GroupCommitWal with max_frame_bytes = WAL_BLOCK_SIZE) so
                                    // neither g1 nor g2 has a premature zero tail before g3.
                                    let mut next_chain_lsn = base_lsn + 1;
                                    let mut g1_bytes = f_start;
                                    let mut g1_off = off1 + WAL_BLOCK_SIZE as u64;
                                    while g1_off < seg_size {
                                        let m = quorix_storage::encode_frame_to_vec(
                                            quorix_storage::WalFrameContext {
                                                shard_uuid,
                                                wal_gen: g1,
                                                frame_offset: g1_off,
                                            },
                                            quorix_storage::WalFrameMeta {
                                                flags: quorix_storage::FLAG_CONT_MID,
                                                record_count: 0,
                                                lsn: next_chain_lsn,
                                                term: base_term,
                                            },
                                            &[0x12; 32],
                                        )
                                        .expect("g1 mid");
                                        g1_bytes.extend_from_slice(&m);
                                        next_chain_lsn += 1;
                                        g1_off += WAL_BLOCK_SIZE as u64;
                                    }
                                    let mid_frames_per_seg = (seg_size as usize) / WAL_BLOCK_SIZE;
                                    let mut g2_bytes = Vec::with_capacity(seg_size as usize);
                                    for i in 0..mid_frames_per_seg {
                                        let m = quorix_storage::encode_frame_to_vec(
                                            quorix_storage::WalFrameContext {
                                                shard_uuid,
                                                wal_gen: g2,
                                                frame_offset: (i * WAL_BLOCK_SIZE) as u64,
                                            },
                                            quorix_storage::WalFrameMeta {
                                                flags: quorix_storage::FLAG_CONT_MID,
                                                record_count: 0,
                                                lsn: next_chain_lsn,
                                                term: base_term,
                                            },
                                            &[0x22; 32],
                                        )
                                        .expect("mid");
                                        g2_bytes.extend_from_slice(&m);
                                        next_chain_lsn += 1;
                                    }
                                    let mut f_end = quorix_storage::encode_frame_to_vec(
                                        quorix_storage::WalFrameContext {
                                            shard_uuid,
                                            wal_gen: g3,
                                            frame_offset: 0,
                                        },
                                        quorix_storage::WalFrameMeta {
                                            flags: quorix_storage::FLAG_CONT_END,
                                            record_count: 0,
                                            lsn: next_chain_lsn,
                                            term: base_term,
                                        },
                                        &[0x33; 32],
                                    )
                                    .expect("end");
                                    let last = f_end.len() - 1;
                                    f_end[last] ^= 0xFF;

                                    let mut wb1 = buf_pool.acquire(g1_bytes.len());
                                    wb1.copy_from_slice(&g1_bytes);
                                    let (w1, _) = f1.write_at(off1, wb1, SyncMode::Dsync).await;
                                    drop(f1);

                                    let p2 = wal_dir.join(quorix_storage::wal_segment_filename(g2));
                                    let p3 = wal_dir.join(quorix_storage::wal_segment_filename(g3));
                                    let f2_opt = match io
                                        .open_direct(&p2, OpenFlags::create_truncate())
                                        .await
                                    {
                                        Ok(f)
                                            if io
                                                .preallocate_zeroed(&f, seg_size)
                                                .await
                                                .is_ok() =>
                                        {
                                            Some(f)
                                        }
                                        _ => None,
                                    };
                                    let f3_opt = match io
                                        .open_direct(&p3, OpenFlags::create_truncate())
                                        .await
                                    {
                                        Ok(f)
                                            if io
                                                .preallocate_zeroed(&f, seg_size)
                                                .await
                                                .is_ok() =>
                                        {
                                            Some(f)
                                        }
                                        _ => None,
                                    };
                                    if w1.is_ok()
                                        && let Some(f2) = f2_opt
                                        && let Some(f3) = f3_opt
                                    {
                                        let mut wb2 = buf_pool.acquire(g2_bytes.len());
                                        wb2.copy_from_slice(&g2_bytes);
                                        let (r2, _) = f2.write_at(0, wb2, SyncMode::Dsync).await;
                                        let _ = r2;
                                        drop(f2);

                                        let mut wb3 = buf_pool.acquire(f_end.len());
                                        wb3.copy_from_slice(&f_end);
                                        let (r3, _) = f3.write_at(0, wb3, SyncMode::Dsync).await;
                                        let _ = r3;
                                        drop(f3);
                                        let _ = io.fsync_dir(&wal_dir).await;
                                        let ver_chk =
                                            QsegHeaderTrailerVerifier::new(Arc::clone(&buf_pool));
                                        let st_3f = recover_shard(
                                            io.as_ref(),
                                            &buf_pool,
                                            &shard_dir,
                                            &wal_dir,
                                            shard_uuid,
                                            &ver_chk,
                                            replay_options_for_commit(covered_min_wal_gen),
                                        )
                                        .await
                                        .expect("3-file unfinished recover");
                                        let tail_gens: Vec<u64> = st_3f
                                            .wal_replay
                                            .torn_tails
                                            .iter()
                                            .map(|t| t.wal_gen)
                                            .collect();
                                        if tail_gens.contains(&g1)
                                            && tail_gens.contains(&g2)
                                            && tail_gens.contains(&g3)
                                        {
                                            three_file_unfinished_chains += 1;
                                        }
                                        assert!(
                                            st_3f
                                                .wal_replay
                                                .truncation
                                                .as_ref()
                                                .is_none_or(|t| !t.is_interior_corruption),
                                            "seed {seed}: 3-file unfinished chain falsely refused: {:?}",
                                            st_3f.wal_replay.truncation
                                        );
                                        zero_torn_tails(
                                            io.as_ref(),
                                            &buf_pool,
                                            &wal_dir,
                                            &st_3f.wal_replay.torn_tails,
                                        )
                                        .await
                                        .expect("zero 3-file unfinished");
                                        let _ = io.remove_file(&p3).await;
                                        let _ = io.remove_file(&p2).await;
                                        let _ = io.fsync_dir(&wal_dir).await;
                                    }
                                }
                            }
                        } else if inject_recycled_empty {
                            // Simulate rotated recycled segment(s) containing stale frames from an
                            // older wal_gen, renamed and synced before any frame of the new gen.
                            let g_next = active_wal_gen + 1;
                            let p_next = wal_dir.join(quorix_storage::wal_segment_filename(g_next));
                            if let Ok(f) =
                                io.open_direct(&p_next, OpenFlags::create_truncate()).await
                                && io.preallocate_zeroed(&f, seg_size).await.is_ok()
                            {
                                let stale = quorix_storage::encode_frame_to_vec(
                                    quorix_storage::WalFrameContext {
                                        shard_uuid,
                                        wal_gen: 0,
                                        frame_offset: 0,
                                    },
                                    quorix_storage::WalFrameMeta {
                                        flags: quorix_storage::FLAG_NONE,
                                        record_count: 1,
                                        lsn: 1,
                                        term: 1,
                                    },
                                    &[0xAA; 16],
                                )
                                .expect("stale recycled frame");
                                let mut wb = buf_pool.acquire(stale.len());
                                wb.copy_from_slice(&stale);
                                let (wr, _) = f.write_at(0, wb, SyncMode::Dsync).await;
                                let _ = wr;
                                // Half the time also put a torn first write (intact header, bad
                                // trailer) in G+2 with nothing intact behind (Review 3 point 1).
                                if rng.gen_range_u64(2) == 0 {
                                    let g_torn = g_next + 1;
                                    let p_torn =
                                        wal_dir.join(quorix_storage::wal_segment_filename(g_torn));
                                    if let Ok(ft) =
                                        io.open_direct(&p_torn, OpenFlags::create_truncate()).await
                                        && io.preallocate_zeroed(&ft, seg_size).await.is_ok()
                                    {
                                        let mut torn = quorix_storage::encode_frame_to_vec(
                                            quorix_storage::WalFrameContext {
                                                shard_uuid,
                                                wal_gen: g_torn,
                                                frame_offset: 0,
                                            },
                                            quorix_storage::WalFrameMeta {
                                                flags: quorix_storage::FLAG_NONE,
                                                record_count: 1,
                                                lsn: 1,
                                                term: current_term,
                                            },
                                            &[0xBB; 32],
                                        )
                                        .expect("torn frame");
                                        let last = torn.len() - 1;
                                        torn[last] ^= 0xFF;
                                        let mut tb = buf_pool.acquire(torn.len());
                                        tb.copy_from_slice(&torn);
                                        let (tw, _) = ft.write_at(0, tb, SyncMode::Dsync).await;
                                        let _ = tw;
                                        recycled_plus_torn_same_run += 1;
                                    }
                                }
                                let _ = io.fsync_dir(&wal_dir).await;
                                recycled_rotated_empty_crashes += 1;
                            }
                        } else if inject_tail {
                            let cur_path =
                                wal_dir.join(quorix_storage::wal_segment_filename(active_wal_gen));
                            if let Ok(f) = io.open_direct(&cur_path, OpenFlags::read_write()).await
                                && let Ok(len) = f.len().await
                            {
                                // Find first zero block and inject either torn trailer or orphan CONT_END.
                                let buf = buf_pool.acquire(len.min(64 * 1024) as usize);
                                let (res, buf) =
                                    f.read_at(0, len.min(64 * 1024) as usize, buf).await;
                                if res.is_ok() {
                                    let tail_off = buf
                                        .chunks(WAL_BLOCK_SIZE)
                                        .position(|c| c.iter().all(|&b| b == 0))
                                        .map(|i| (i * WAL_BLOCK_SIZE) as u64);
                                    if let Some(off) = tail_off
                                        && off + 2 * WAL_BLOCK_SIZE as u64 <= len
                                    {
                                        let orphan = quorix_storage::encode_frame_to_vec(
                                            quorix_storage::WalFrameContext {
                                                shard_uuid,
                                                wal_gen: active_wal_gen,
                                                frame_offset: off + WAL_BLOCK_SIZE as u64,
                                            },
                                            quorix_storage::WalFrameMeta {
                                                flags: quorix_storage::FLAG_CONT_END,
                                                record_count: 0,
                                                lsn: 99_999,
                                                term: current_term,
                                            },
                                            &[0xCC; 32],
                                        )
                                        .expect("orphan");
                                        let mut wb = buf_pool.acquire(orphan.len());
                                        wb.copy_from_slice(&orphan);
                                        let (wr, _) = f
                                            .write_at(
                                                off + WAL_BLOCK_SIZE as u64,
                                                wb,
                                                SyncMode::Dsync,
                                            )
                                            .await;
                                        let _ = wr;
                                        tail_with_orphan_frag += 1;
                                    }
                                }
                            }
                        }

                        // Recover (and optionally crash mid-`zero_torn_tails` or hit transient I/O error + retry).
                        let verifier = QsegHeaderTrailerVerifier::new(Arc::clone(&buf_pool));
                        let mut st = recover_shard(
                            io.as_ref(),
                            &buf_pool,
                            &shard_dir,
                            &wal_dir,
                            shard_uuid,
                            &verifier,
                            replay_options_for_commit(covered_min_wal_gen),
                        )
                        .await
                        .unwrap_or_else(|e| {
                            panic!("seed {seed} crash {crashes}: recover failed: {e}")
                        });
                        assert!(
                            st.wal_replay
                                .truncation
                                .as_ref()
                                .is_none_or(|t| !t.is_interior_corruption),
                            "seed {seed} crash {crashes}: honest crash falsely refused: {:?}",
                            st.wal_replay.truncation
                        );
                        if crash_in_zero && !st.wal_replay.torn_tails.is_empty() {
                            recovery_zero_crashes += 1;
                            let mut ordered = st.wal_replay.torn_tails.clone();
                            ordered.sort_unstable_by_key(|a| std::cmp::Reverse(a.wal_gen));
                            let _ = zero_torn_tails(
                                io.as_ref(),
                                &buf_pool,
                                &wal_dir,
                                &[ordered[0].clone()],
                            )
                            .await;
                            let _ = io.simulate_power_loss(seed * 97 + crashes as u64);
                            st = recover_shard(
                                io.as_ref(),
                                &buf_pool,
                                &shard_dir,
                                &wal_dir,
                                shard_uuid,
                                &verifier,
                                replay_options_for_commit(covered_min_wal_gen),
                            )
                            .await
                            .unwrap_or_else(|e| {
                                panic!("seed {seed} crash {crashes}: re-recover after zero crash failed: {e}")
                            });
                            assert!(
                                st.wal_replay
                                    .truncation
                                    .as_ref()
                                    .is_none_or(|t| !t.is_interior_corruption),
                                "seed {seed} crash {crashes}: re-recover after zero crash falsely refused: {:?}",
                                st.wal_replay.truncation
                            );
                        }
                        if !st.wal_replay.torn_tails.is_empty() {
                            if inject_io_err_zero {
                                let fault_op = if rng.gen_range_u64(2) == 0 {
                                    quorix_storage::SimFaultOp::WriteAt
                                } else {
                                    quorix_storage::SimFaultOp::Fsync
                                };
                                io.inject_fault(quorix_storage::SimFaultRule::one_shot(
                                    fault_op,
                                    quorix_storage::SimFaultKind::Io,
                                ));
                                let err = zero_torn_tails(
                                    io.as_ref(),
                                    &buf_pool,
                                    &wal_dir,
                                    &st.wal_replay.torn_tails,
                                )
                                .await;
                                if err.is_err() {
                                    io_error_retries += 1;
                                    if fault_op == quorix_storage::SimFaultOp::WriteAt {
                                        let _ = io.simulate_power_loss(seed * 131 + crashes as u64);
                                        mid_file_cleanup_crashes += 1;
                                    }
                                }
                            }
                            zero_torn_tails(
                                io.as_ref(),
                                &buf_pool,
                                &wal_dir,
                                &st.wal_replay.torn_tails,
                            )
                            .await
                            .expect("zero torn tails");
                        }

                        // Oracle check: every confirmed uncheckpointed write appears exactly once in order.
                        let got_seqs: Vec<u64> = st
                            .wal_replay
                            .records()
                            .filter(|r| r.seq_no.as_i64() > covered_max_seq)
                            .map(|r| {
                                let s = r.seq_no.as_i64() as u64;
                                if let Some(exp) = oracle.get(&s) {
                                    assert_eq!(
                                        r, exp,
                                        "seed {seed} crash {crashes}: seq {s} content mismatch"
                                    );
                                }
                                s
                            })
                            .collect();
                        let exp_seqs: Vec<u64> = oracle
                            .keys()
                            .copied()
                            .filter(|&s| s as i64 > covered_max_seq)
                            .collect();
                        assert_eq!(
                            got_seqs, exp_seqs,
                            "seed {seed} crash {crashes}: confirmed seq mismatch (covered={covered_max_seq})"
                        );
                        // Feed generated replay logs into the REAL `promote_replica_to_primary`
                        // and `PeerRecoveryCoordinator::recover` (every 10th seed to keep 50k fast).
                        if let Some(&last_s) = got_seqs.last()
                            && seed % 10 == 0
                        {
                            let n1 = quorix_common::NodeId::new("n1").expect("n1");
                            let n2 = quorix_common::NodeId::new("n2").expect("n2");
                            let tmp_pool = Arc::new(
                                WalSegmentPool::new(
                                    Arc::clone(&io),
                                    Arc::clone(&buf_pool),
                                    wal_dir.clone(),
                                    WalSegmentPoolConfig::default()
                                        .with_segment_size(seg_size)
                                        .with_max_recycled_segments(2),
                                )
                                .expect("pool"),
                            );
                            let tmp_wal = Arc::new(tokio::sync::Mutex::new(
                                quorix_storage::WalWriter::open(
                                    tmp_pool,
                                    GroupCommitConfig::new(shard_uuid)
                                        .with_initial_wal_gen(covered_min_wal_gen.max(1))
                                        .with_initial_lsn(1)
                                        .with_segment_size(seg_size)
                                        .with_max_frame_bytes(max_frame),
                                )
                                .await
                                .expect("tmp wal"),
                            ));
                            let ok_dec = quorix_cluster::FailoverDecision {
                                old_primary: n1.clone(),
                                new_primary: n2.clone(),
                                allocation_id: "dst-alloc".to_owned(),
                                old_term: current_term,
                                new_term: current_term + 1,
                                expected_min_seq_no: last_s as i64,
                            };
                            let (_c, rep) = quorix_cluster::promote_replica_to_primary(
                                quorix_cluster::PromoteReplicaParams {
                                    index_name: "dst".to_owned(),
                                    shard_id: 0,
                                    shard_uuid,
                                    decision: &ok_dec,
                                    flushed_checkpoint: covered_max_seq,
                                    min_wal_gen: covered_min_wal_gen,
                                    wal_dir: &wal_dir,
                                    io: Arc::clone(&io),
                                    buf_pool: AlignedBufPool::with_capacity(2),
                                    wal: Arc::clone(&tmp_wal),
                                    network: Arc::clone(&noop_net),
                                    write_config: quorix_cluster::PrimaryWriteConfig::new("dst", 0),
                                    in_sync_replicas: Vec::new(),
                                },
                                |_rec| Ok(()),
                            )
                            .await
                            .unwrap_or_else(|e| {
                                panic!("seed {seed}: real promote_replica_to_primary failed: {e}")
                            });
                            assert_eq!(rep.end_seq_no, last_s as i64);
                            let short_dec = quorix_cluster::FailoverDecision {
                                expected_min_seq_no: last_s as i64 + 2,
                                ..ok_dec
                            };
                            let short_err = quorix_cluster::promote_replica_to_primary(
                                quorix_cluster::PromoteReplicaParams {
                                    index_name: "dst".to_owned(),
                                    shard_id: 0,
                                    shard_uuid,
                                    decision: &short_dec,
                                    flushed_checkpoint: covered_max_seq,
                                    min_wal_gen: covered_min_wal_gen,
                                    wal_dir: &wal_dir,
                                    io: Arc::clone(&io),
                                    buf_pool: AlignedBufPool::with_capacity(2),
                                    wal: tmp_wal,
                                    network: Arc::clone(&noop_net),
                                    write_config: quorix_cluster::PrimaryWriteConfig::new("dst", 0),
                                    in_sync_replicas: Vec::new(),
                                },
                                |_rec| Ok(()),
                            )
                            .await;
                            assert!(
                                matches!(short_err, Err(QuorixError::StorageCorruption { .. })),
                                "seed {seed}: expected StorageCorruption on missing end"
                            );
                            failover_gap_checks += 1;

                            // Real PeerRecoveryCoordinator::recover over generated tail WAL.
                            if covered_max_seq >= 0 {
                                let pr_dir = PathBuf::from(format!("/dst-pr/{seed}-{crashes}"));
                                io.create_dir_all(&pr_dir).expect("pr dir");
                                let lease_mgr =
                                    Arc::new(quorix_cluster::SegmentPinningLeaseManager::new(
                                        30_000,
                                        quorix_cluster::DiskWatermarkConfig::default(),
                                    ));
                                let barrier = quorix_raft::MappingVersionBarrier::new();
                                let pr_pool = AlignedBufPool::with_capacity(2);
                                let pull = Arc::new(quorix_cluster::ReplicaPullCoordinator::new(
                                    Arc::clone(&io),
                                    Arc::clone(&pr_pool),
                                    pr_dir.clone(),
                                    "dst",
                                    0,
                                    shard_uuid,
                                    n1,
                                    Arc::clone(&noop_net),
                                    barrier,
                                    quorix_cluster::ReplicaPullConfig::default(),
                                ));
                                let pr = quorix_cluster::PeerRecoveryCoordinator::new(
                                    Arc::clone(&io),
                                    pr_pool,
                                    pr_dir,
                                    quorix_cluster::ShardIntegrityVerifier::new(),
                                    lease_mgr,
                                    pull,
                                );
                                let cp = quorix_cluster::ReplicationCheckpoint {
                                    index_name: "dst".to_owned(),
                                    shard_id: 0,
                                    primary_term: current_term,
                                    segment_gen: 1,
                                    max_seq_no: covered_max_seq as u64,
                                    global_checkpoint: covered_max_seq as u64,
                                    mapping_version: 0,
                                    files: Vec::new(),
                                    published_at_ms: 0,
                                };
                                let pr_rep = pr
                                    .recover(
                                        quorix_cluster::PeerRecoveryParams {
                                            replica_node_id: n2,
                                            shard_uuid,
                                            local_term: current_term,
                                            stale_term_files: Vec::new(),
                                            primary_checkpoint: cp,
                                            primary_max_seq_no: last_s as i64,
                                            tail_wal_dir: Some(&wal_dir),
                                            min_wal_gen: covered_min_wal_gen,
                                        },
                                        |_rec| Ok(()),
                                        |_n, _t, _s| Ok(()),
                                    )
                                    .await
                                    .unwrap_or_else(|e| {
                                        panic!(
                                            "seed {seed}: real PeerRecoveryCoordinator failed: {e}"
                                        )
                                    });
                                assert_eq!(pr_rep.final_seq_no, last_s as i64);
                                peer_recovery_checks += 1;
                            }
                        }
                        if let Some(meta) = &st.commit_meta {
                            covered_max_seq = covered_max_seq.max(meta.max_seq_no.as_i64());
                            covered_min_wal_gen = covered_min_wal_gen.max(meta.min_wal_gen);
                        }
                        wal_gen_max_seq.clear();
                        wal_chain_end.clear();
                        for entry in &st.wal_replay.entries {
                            if let Some(ms) = entry.records.iter().map(|r| r.seq_no.as_i64()).max()
                            {
                                for g in entry.start_wal_gen..=entry.end_wal_gen {
                                    let slot = wal_gen_max_seq.entry(g).or_insert(i64::MIN);
                                    *slot = (*slot).max(ms);
                                }
                            }
                            if entry.end_wal_gen > entry.start_wal_gen {
                                let span = wal_chain_end
                                    .entry(entry.start_wal_gen)
                                    .or_insert(entry.end_wal_gen);
                                *span = (*span).max(entry.end_wal_gen);
                            }
                        }
                        let init_gen = next_wal_gen(
                            st.wal_replay.segments.last().map(|s| s.wal_gen),
                            st.commit_meta.as_ref().map(|m| m.min_wal_gen),
                        );
                        let init_lsn = st.wal_replay.last_lsn.unwrap_or(0).saturating_add(1).max(1);
                        active_wal_gen = init_gen;
                        wal = open_wal(
                            Arc::clone(&io),
                            Arc::clone(&buf_pool),
                            wal_dir.clone(),
                            shard_uuid,
                            init_gen,
                            init_lsn,
                        )
                        .await;
                    }
                    _ => {}
                }
            }
            let _ = wal.shutdown().await;
        }

        // --- Generator 2: destroy one confirmed 4 KB block at start/middle/end -> MUST refuse ---
        for cseed in 0..corrupt_seeds {
            let io = Arc::new(SimStorageIo::new());
            let buf_pool = AlignedBufPool::with_capacity(4);
            let shard_dir = PathBuf::from(format!("/corrupt/{cseed}"));
            let wal_dir = shard_dir.join("wal");
            io.create_dir_all(&wal_dir).expect("mkdir");
            let shard_uuid = [0xD0; 16];
            let wal = open_wal(
                Arc::clone(&io),
                Arc::clone(&buf_pool),
                wal_dir.clone(),
                shard_uuid,
                1,
                1,
            )
            .await;
            // Write 4 records (offset 0, 4096, 8192, 12288 in gen 1) plus 1 record in gen 2.
            for s in 0..4u64 {
                wal.append(1, make_rec(s, 1, 1, format!("d{s}"), 64))
                    .await
                    .expect("append g1");
            }
            wal.append(1, make_rec(4, 1, 1, "d4".to_owned(), 64))
                .await
                .expect("append g2");
            let _ = wal.shutdown().await;

            // Rotate target block across start (0), middle (4096), and end (12288) of gen 1.
            let target_off = match cseed % 3 {
                0 => 0u64,
                1 => WAL_BLOCK_SIZE as u64,
                _ => (WAL_BLOCK_SIZE * 3) as u64,
            };
            let seg_path = wal_dir.join(quorix_storage::wal_segment_filename(1));
            let f = io
                .open_direct(&seg_path, OpenFlags::read_write())
                .await
                .expect("open seg");
            let b = buf_pool.acquire(WAL_BLOCK_SIZE);
            let (rr, mut b) = f.read_at(target_off, WAL_BLOCK_SIZE, b).await;
            rr.expect("read");
            if cseed % 2 == 0 {
                b.as_mut_slice()[64 + (cseed as usize % 64)] ^= 0xFF;
            } else {
                b.as_mut_slice().fill(0);
            }
            let (wr, _) = f.write_at(target_off, b, SyncMode::Dsync).await;
            wr.expect("write");

            let verifier = QsegHeaderTrailerVerifier::new(Arc::clone(&buf_pool));
            let st = recover_shard(
                io.as_ref(),
                &buf_pool,
                &shard_dir,
                &wal_dir,
                shard_uuid,
                &verifier,
                replay_options_for_commit(1),
            )
            .await
            .expect("recover returns truncation");
            let trunc = st
                .wal_replay
                .truncation
                .expect("destroyed confirmed block must be flagged");
            assert!(
                trunc.is_interior_corruption,
                "cseed {cseed} target_off={target_off}: destroyed confirmed block must refuse: {trunc:?}"
            );
            corrupt_start_mid_end_refused += 1;
        }

        eprintln!(
            "SIM_WAL_DST seeds={seed_count} corrupt_seeds={corrupt_seeds} cross_file_chains={cross_file_chains} retires_after_chain={retires_after_chain} two_crashes_no_commit={two_crashes_no_commit} concurrent_coalesced_groups={concurrent_coalesced_groups} tail_with_orphan_frag={tail_with_orphan_frag} recovery_zero_crashes={recovery_zero_crashes} kills={kills} power_losses={power_losses} higher_version_overwrites={higher_version_overwrites} deletes={deletes} three_file_unfinished_chains={three_file_unfinished_chains} recycled_rotated_empty_crashes={recycled_rotated_empty_crashes} recycled_plus_torn_same_run={recycled_plus_torn_same_run} failed_append_retries={failed_append_retries} mid_file_cleanup_crashes={mid_file_cleanup_crashes} io_error_retries={io_error_retries} failover_gap_checks={failover_gap_checks} peer_recovery_checks={peer_recovery_checks} corrupt_start_mid_end_refused={corrupt_start_mid_end_refused}"
        );
        if seed_count >= 2_000 {
            assert!(cross_file_chains >= 100);
            assert!(retires_after_chain >= 100);
            assert!(two_crashes_no_commit >= 100);
            assert!(concurrent_coalesced_groups >= 100);
            assert!(tail_with_orphan_frag >= 100);
            assert!(recovery_zero_crashes >= 100);
            assert!(kills >= 100);
            assert!(power_losses >= 100);
            assert!(higher_version_overwrites >= 100);
            assert!(deletes >= 100);
            assert!(three_file_unfinished_chains >= 100);
            assert!(recycled_rotated_empty_crashes >= 100);
            assert!(recycled_plus_torn_same_run >= 100);
            assert!(failed_append_retries >= 50);
            assert!(mid_file_cleanup_crashes >= 50);
            assert!(io_error_retries >= 100);
            assert!(failover_gap_checks >= 100);
            assert!(peer_recovery_checks >= 100);
        }
    }
}
