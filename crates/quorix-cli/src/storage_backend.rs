//! Multi-disk `path.data` durability backend implementing [`NodePersistence`] over
//! [`quorix_storage::NativeStorageIo`], `AlignedBufPool`, recycled `O_DIRECT` WAL segments,
//! `.qseg` file persistence, and atomic `commit_<gen:016x>.qmeta` commits.

use std::collections::{BTreeMap, HashMap, HashSet};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};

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
    /// Highest sequence number of the records appended to each WAL generation (keyed by the
    /// generation that holds the first frame of the append). A commit that covers less than
    /// everything appended keeps the generations that still hold records above its coverage.
    wal_gen_max_seq: BTreeMap<u64, i64>,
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
        let slot = self.wal_gen_max_seq.entry(start_gen).or_insert(i64::MIN);
        *slot = (*slot).max(max_seq_no);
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
/// every appended record is covered.
fn wal_floor_gen(
    wal_gen_max_seq: &BTreeMap<u64, i64>,
    covered_max_seq_no: i64,
    active_wal_gen: u64,
) -> u64 {
    wal_gen_max_seq
        .iter()
        .find(|(_, max_seq_no)| **max_seq_no > covered_max_seq_no)
        .map_or(active_wal_gen, |(gen_no, _)| (*gen_no).min(active_wal_gen))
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

struct AsyncWalBatch {
    index: String,
    key: ShardKey,
    primary_term: u64,
    records: Vec<WalBatchEntry>,
}

/// Real `quorix-storage`-backed [`NodePersistence`] implementation with multi-disk striping.
pub struct DiskNodePersistence {
    io: Arc<NativeStorageIo>,
    buf_pool: Arc<AlignedBufPool>,
    runtime: tokio::runtime::Handle,
    path_data: Vec<PathBuf>,
    wal_segment_size: u64,
    shards: Mutex<HashMap<ShardKey, ShardDiskHandle>>,
    async_wal: Mutex<Vec<AsyncWalBatch>>,
    /// Shuts down the WAL writer when removed; never recreates a deleted shard.
    deleted: Mutex<HashSet<ShardKey>>,
    recoveries: RunningRecoveries,
    /// Returns `Some(number_of_shards)` for indices whose layout is split in cluster state.
    split_lookup: Mutex<Option<SplitLookup>>,
    /// When `true` (clustered nodes), commits with `global_checkpoint == None` retain WAL
    /// records from seq 0 so promotion can compare real operations after a restart.
    keep_untracked_wal: std::sync::atomic::AtomicBool,
    #[cfg(test)]
    test_faults: Arc<TestFaults>,
}

#[cfg(test)]
#[derive(Default)]
struct TestFaults {
    fail_next_atomic_rename: std::sync::atomic::AtomicBool,
    fail_next_fsync_dir: std::sync::atomic::AtomicBool,
    fail_next_read_dir: std::sync::atomic::AtomicBool,
    fail_next_write_segment: std::sync::atomic::AtomicBool,
    fail_next_open_mmap: std::sync::atomic::AtomicBool,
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
            async_wal: Mutex::new(Vec::new()),
            deleted: Mutex::new(HashSet::new()),
            recoveries: RunningRecoveries::default(),
            split_lookup: Mutex::new(None),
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

    fn discard_async_wal_through(&self, key: ShardKey, max_seq_no: u64) {
        let mut queue = self.async_wal.lock().unwrap_or_else(|p| p.into_inner());
        for batch in queue.iter_mut() {
            if batch.key == key {
                batch.records.retain(|rec| rec.seq_no > max_seq_no);
            }
        }
        queue.retain(|batch| !batch.records.is_empty());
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
        self.async_wal
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .retain(|batch| batch.key != key);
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
    fn close_handle_for_removal(&self, index: &str, key: ShardKey) -> QuorixResult<()> {
        let wal = {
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
            let removed = shards.remove(&key).map(|h| h.wal);
            self.deleted
                .lock()
                .unwrap_or_else(|p| p.into_inner())
                .insert(key);
            removed
        };
        self.async_wal
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .retain(|batch| batch.key != key);
        if let Some(wal) = wal {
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
        self.recover_index_inner(index_name, key, false)
    }

    /// Like [`Self::recover_index`], but refuses missing, bare, or unreadable directories without
    /// creating a new empty shard (used when opening a sole `allocate_stale_primary` target).
    pub fn recover_existing_index(
        &self,
        index_name: &str,
        key: ShardKey,
    ) -> QuorixResult<RecoveredIndexData> {
        self.recover_index_inner(index_name, key, true)
    }

    fn recover_index_inner(
        &self,
        index_name: &str,
        key: ShardKey,
        require_existing: bool,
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
            .map_err(QuorixError::from)?;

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

            let committed_min_wal_gen = state.commit_meta.as_ref().map(|meta| meta.min_wal_gen);
            let initial_wal_gen = next_wal_gen(
                state.wal_replay.segments.last().map(|seg| seg.wal_gen),
                committed_min_wal_gen,
            );
            let initial_lsn = state
                .wal_replay
                .last_lsn
                .unwrap_or(0)
                .saturating_add(1)
                .max(1);
            let wal_cfg = GroupCommitConfig::new(shard_uuid)
                .with_initial_wal_gen(initial_wal_gen)
                .with_initial_lsn(initial_lsn)
                .with_initial_offset(0)
                .with_segment_size(wal_seg_size);
            let wal = Arc::new(GroupCommitWal::open(wal_pool, wal_cfg).await?);

            let _ = initial_commit_gen;
            // Every record of the replayed generations is re-applied from memory, but its WAL
            // generation stays until a commit covers the highest of those sequence numbers.
            let mut wal_gen_max_seq = BTreeMap::new();
            if let Some(max_replayed) = state
                .wal_replay
                .entries
                .iter()
                .flat_map(|entry| entry.records.iter())
                .map(|rec| rec.seq_no.as_i64())
                .max()
            {
                wal_gen_max_seq.insert(covered_min_wal_gen, max_replayed);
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
                shard_dir,
                shard_uuid,
                wal,
                next_commit_gen,
                active_wal_gen: initial_wal_gen,
                uncommitted: UncommittedSegments::default(),
                covered_max_seq_no: committed_max_seq,
                covered_min_wal_gen,
                wal_gen_max_seq,
                del_refs,
                staged_del_refs: HashMap::new(),
                primary_term,
                global_checkpoint,
                recovery_pins: RecoveryPins::default(),
            };
            Ok::<_, QuorixError>((data, handle))
        })?;

        let mut shards = self.shards.lock().unwrap_or_else(|p| p.into_inner());
        shards.insert(key, handle);
        Ok(recovered_data)
    }

    /// Cleanly shuts down all open per-shard WAL writer tasks during graceful shutdown.
    pub fn shutdown_all_wals(&self) -> QuorixResult<()> {
        let queued = {
            let mut queue = self.async_wal.lock().unwrap_or_else(|p| p.into_inner());
            std::mem::take(&mut *queue)
        };
        for batch in queued {
            self.on_wal_records_batch(&batch.index, batch.key, batch.primary_term, batch.records)?;
        }
        let handles: Vec<ShardDiskHandle> = {
            let mut shards = self.shards.lock().unwrap_or_else(|p| p.into_inner());
            shards.drain().map(|(_, h)| h).collect()
        };
        for handle in handles {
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

        let handle = self.block_on(async move {
            let wal_pool = Arc::new(WalSegmentPool::new(
                Arc::clone(&io),
                Arc::clone(&buf_pool),
                wal_dir,
                WalSegmentPoolConfig::default()
                    .with_segment_size(wal_seg_size)
                    .with_max_recycled_segments(DEFAULT_MAX_RECYCLED_WAL_SEGMENTS),
            )?);
            let wal_cfg = GroupCommitConfig::new(shard_uuid)
                .with_initial_wal_gen(1)
                .with_initial_lsn(1)
                .with_initial_offset(0)
                .with_segment_size(wal_seg_size);
            let wal = Arc::new(GroupCommitWal::open(wal_pool, wal_cfg).await?);
            Ok::<_, QuorixError>(ShardDiskHandle {
                shard_dir,
                shard_uuid,
                wal,
                next_commit_gen: 1,
                active_wal_gen: 1,
                uncommitted: UncommittedSegments::default(),
                covered_max_seq_no: SeqNo::NO_OPS_PERFORMED.as_i64(),
                covered_min_wal_gen: 1,
                wal_gen_max_seq: BTreeMap::new(),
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
    fn discard_staged_del_refs(&self, key: ShardKey) {
        let mut shards = self.shards.lock().unwrap_or_else(|p| p.into_inner());
        if let Some(h) = shards.get_mut(&key) {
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
        active_segments: &[(SegmentUlid, u32, u64, u128)],
        max_seq_no: Option<u64>,
        primary_term: u64,
    ) -> QuorixResult<()> {
        self.commit_manifest_with_outcome(key, active_segments, max_seq_no, primary_term)?
            .into_result()
    }

    fn commit_manifest_with_outcome(
        &self,
        key: ShardKey,
        active_segments: &[(SegmentUlid, u32, u64, u128)],
        max_seq_no: Option<u64>,
        primary_term: u64,
    ) -> QuorixResult<CommitOutcome> {
        let (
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
                if max_seq_no.is_none() || self.is_deleted(key) {
                    // The shard was deleted while its commit ran: nothing is left to commit.
                    return Ok(CommitOutcome::Committed);
                }
                return Err(QuorixError::Internal {
                    reason: format!(
                        "missing shard handle for index uuid [{}] shard [{}]",
                        key.uuid, key.shard
                    ),
                    caused_by: None,
                });
            };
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
                    let floor = wal_floor_gen(&h.wal_gen_max_seq, kept, h.active_wal_gen);
                    (claimed, floor.max(h.covered_min_wal_gen))
                }
                None => (h.covered_max_seq_no, h.covered_min_wal_gen),
            };
            let mut effective_del_refs = h.del_refs.clone();
            for (ulid, staged) in &h.staged_del_refs {
                effective_del_refs.insert(*ulid, staged.clone());
            }
            (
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
            self.discard_staged_del_refs(key);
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
                self.discard_staged_del_refs(key);
                return Err(err);
            }
        };
        {
            let mut shards = self.shards.lock().unwrap_or_else(|p| p.into_inner());
            if let Some(h) = shards.get_mut(&key) {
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
                }
            }
        }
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
                self.discard_async_wal_through(key, u64::try_from(commit_max_seq_no).unwrap_or(0));
            }
            if min_wal_gen > 1
                && let Err(err) = self.block_on(wal_handle.retire_before(min_wal_gen))
                && post_commit_err.is_none()
            {
                post_commit_err = Some(err);
            }
        }
        if self.is_deleted(key) {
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

    fn write_segments_and_commit(
        &self,
        index: &str,
        key: ShardKey,
        segs: &[(SegmentUlid, u32, &[u8], u128)],
        active_segments: &[(SegmentUlid, u32, u64, u128)],
        max_seq_no: Option<u64>,
        primary_term: u64,
    ) -> QuorixResult<CommitOutcome> {
        if segs.is_empty() {
            return Ok(CommitOutcome::Committed);
        }
        match self.ensure_shard(index, key) {
            Ok(true) => {}
            Ok(false) => {
                self.discard_staged_del_refs(key);
                return Ok(CommitOutcome::Committed);
            }
            Err(err) => {
                self.discard_staged_del_refs(key);
                return Err(err);
            }
        }
        let shard_dir = {
            let shards = self.shards.lock().unwrap_or_else(|p| p.into_inner());
            let Some(h) = shards.get(&key) else {
                drop(shards);
                self.discard_staged_del_refs(key);
                return Err(QuorixError::Internal {
                    reason: format!("missing shard handle for index [{index}]"),
                    caused_by: None,
                });
            };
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
                self.discard_staged_del_refs(key);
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
                    self.discard_staged_del_refs(key);
                    return Err(err);
                }
            }
        }

        // `write_qseg_file_and_sync_data` does not insert into `uncommitted`, so sync the
        // directory entry renames here before `commit_manifest` writes `commit_<gen>.qmeta`.
        if let Err(err) = sync_dir(&shard_dir) {
            self.discard_staged_del_refs(key);
            return Err(err.into());
        }
        self.commit_manifest_with_outcome(key, active_segments, max_seq_no, primary_term)
    }

    /// Writes an empty `commit_0000000000000001.qmeta` for a freshly created shard so a
    /// legitimately opened 0-document shard passes [`Self::probe_local_shard`].
    fn ensure_initial_commit(&self, key: ShardKey) -> QuorixResult<()> {
        let (shard_dir, next_commit_gen, term) = {
            let shards = self.shards.lock().unwrap_or_else(|p| p.into_inner());
            let Some(h) = shards.get(&key) else {
                return Ok(());
            };
            (h.shard_dir.clone(), h.next_commit_gen, h.primary_term)
        };
        if next_commit_gen == 1 && !crate::recovery_files::has_commit_file(&shard_dir)? {
            self.commit_manifest(key, &[], None, term)?;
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
        if self.ensure_shard(index, key)? {
            self.ensure_initial_commit(key)?;
        }
        Ok(())
    }

    fn on_index_deleted(&self, _index: &str, key: ShardKey) -> QuorixResult<()> {
        // Marked before the handle goes away: a commit or flush that is already running sees
        // it and neither recreates the shard nor leaves files behind.
        self.deleted
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .insert(key);
        self.async_wal
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .retain(|batch| batch.key != key);
        let removed = {
            let mut shards = self.shards.lock().unwrap_or_else(|p| p.into_inner());
            shards.remove(&key)
        };
        if let Some(handle) = removed {
            self.discard_handle(handle);
        }
        Ok(())
    }

    fn on_wal_record(&self, index: &str, key: ShardKey, op: &WalOp<'_>) -> QuorixResult<()> {
        if !self.ensure_shard(index, key)? {
            return Ok(());
        }
        let wal_handle = {
            let shards = self.shards.lock().unwrap_or_else(|p| p.into_inner());
            let Some(h) = shards.get(&key) else {
                return Err(QuorixError::Internal {
                    reason: format!("missing WAL handle for index [{index}]"),
                    caused_by: None,
                });
            };
            h.wal.clone()
        };

        let record = wal_record(op, op.source.to_vec().into())?;
        let max_seq_no = i64::try_from(op.seq_no).unwrap_or(i64::MAX);
        {
            let mut shards = self.shards.lock().unwrap_or_else(|p| p.into_inner());
            if let Some(h) = shards.get_mut(&key) {
                h.reserve_wal_append(max_seq_no);
            }
        }
        let receipt = self.block_on(wal_handle.append(op.primary_term.max(1), record))?;
        let mut shards = self.shards.lock().unwrap_or_else(|p| p.into_inner());
        if let Some(h) = shards.get_mut(&key) {
            h.note_wal_append(receipt.start_wal_gen, receipt.end_wal_gen, max_seq_no);
        }
        Ok(())
    }

    fn on_wal_records_batch(
        &self,
        index: &str,
        key: ShardKey,
        primary_term: u64,
        records: Vec<WalBatchEntry>,
    ) -> QuorixResult<()> {
        if records.is_empty() {
            return Ok(());
        }
        if !self.ensure_shard(index, key)? {
            return Ok(());
        }
        let wal_handle = {
            let shards = self.shards.lock().unwrap_or_else(|p| p.into_inner());
            let Some(h) = shards.get(&key) else {
                return Err(QuorixError::Internal {
                    reason: format!("missing WAL handle for index [{index}]"),
                    caused_by: None,
                });
            };
            h.wal.clone()
        };

        let effective_term = primary_term.max(1);
        let (wal_records, batch_max_seq_no) = encode_wal_batch_entries(effective_term, records)?;

        // Delegate directly to GroupCommitWal: it coalesces concurrent same-term appends while a
        // Dsync write is in flight without imposing an artificial linger delay on single callers.
        {
            let mut shards = self.shards.lock().unwrap_or_else(|p| p.into_inner());
            if let Some(h) = shards.get_mut(&key) {
                h.reserve_wal_append(batch_max_seq_no);
            }
        }
        let receipt = self.block_on(wal_handle.append_batch(effective_term, wal_records))?;
        let mut shards = self.shards.lock().unwrap_or_else(|p| p.into_inner());
        if let Some(h) = shards.get_mut(&key) {
            h.note_wal_append(receipt.start_wal_gen, receipt.end_wal_gen, batch_max_seq_no);
        }
        Ok(())
    }

    fn on_wal_records_batches(
        &self,
        batches: Vec<ShardWalBatch>,
    ) -> BTreeMap<ShardKey, QuorixError> {
        let mut errors = BTreeMap::new();
        if batches.is_empty() {
            return errors;
        }
        // Snapshot already-opened WAL handles under one short lock; only call `ensure_shard`
        // for keys that have not been opened yet.
        let mut missing_keys = Vec::new();
        let mut handles: HashMap<ShardKey, Arc<GroupCommitWal<NativeStorageIo>>> =
            HashMap::with_capacity(batches.len());
        {
            let shards = self.shards.lock().unwrap_or_else(|p| p.into_inner());
            for batch in &batches {
                if batch.records.is_empty() {
                    continue;
                }
                if let Some(h) = shards.get(&batch.key) {
                    handles.insert(batch.key, h.wal.clone());
                } else {
                    missing_keys.push((batch.index.clone(), batch.key));
                }
            }
        }
        for (index, key) in missing_keys {
            match self.ensure_shard(&index, key) {
                Ok(true) => {
                    let shards = self.shards.lock().unwrap_or_else(|p| p.into_inner());
                    if let Some(h) = shards.get(&key) {
                        handles.insert(key, h.wal.clone());
                    }
                }
                Ok(false) => {}
                Err(err) => {
                    errors.insert(key, err);
                }
            }
        }
        let mut prepared = Vec::with_capacity(batches.len());
        for batch in batches {
            if batch.records.is_empty() || errors.contains_key(&batch.key) {
                continue;
            }
            let Some(wal_handle) = handles.get(&batch.key).cloned() else {
                if self.is_deleted(batch.key) {
                    continue;
                }
                errors.insert(
                    batch.key,
                    QuorixError::Internal {
                        reason: format!("missing WAL handle for index [{}]", batch.index),
                        caused_by: None,
                    },
                );
                continue;
            };
            let effective_term = batch.primary_term.max(1);
            match encode_wal_batch_entries(effective_term, batch.records) {
                Ok((wal_records, batch_max_seq_no)) => {
                    prepared.push((
                        batch.key,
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
            for (key, _, _, batch_max_seq_no, _) in &prepared {
                if let Some(h) = shards.get_mut(key) {
                    h.reserve_wal_append(*batch_max_seq_no);
                }
            }
        }
        let (submit_errors, outcomes) = self.block_on(async move {
            let mut submit_errors = Vec::new();
            let mut pending = Vec::with_capacity(prepared.len());
            // Enqueue every touched shard before awaiting any sync so all shard writers run
            // concurrently and overlapping requests coalesce on each shard's queue.
            for (key, wal_handle, effective_term, batch_max_seq_no, wal_records) in prepared {
                match wal_handle.submit_batch(effective_term, wal_records).await {
                    Ok(waiter) => pending.push((key, batch_max_seq_no, wal_handle, waiter)),
                    Err(err) => submit_errors.push((key, err)),
                }
            }
            // Wait for every submitted shard even if an earlier shard fails.
            let mut outcomes = Vec::with_capacity(pending.len());
            for (key, batch_max_seq_no, _wal_handle, waiter) in pending {
                outcomes.push((key, batch_max_seq_no, waiter.wait().await));
            }
            (submit_errors, outcomes)
        });
        for (key, err) in submit_errors {
            errors.insert(key, err);
        }
        let mut shards = self.shards.lock().unwrap_or_else(|p| p.into_inner());
        for (key, batch_max_seq_no, res) in outcomes {
            match res {
                Ok(receipt) => {
                    if let Some(h) = shards.get_mut(&key) {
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
        primary_term: u64,
        records: Vec<WalBatchEntry>,
    ) -> QuorixResult<()> {
        if records.is_empty() {
            return Ok(());
        }
        if !self.ensure_shard(index, key)? {
            return Ok(());
        }
        self.async_wal
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .push(AsyncWalBatch {
                index: index.to_owned(),
                key,
                primary_term,
                records,
            });
        Ok(())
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
        segs: &[(SegmentUlid, u32, &[u8], u128)],
        active_segments: &[(SegmentUlid, u32, u64, u128)],
        max_seq_no: u64,
        primary_term: u64,
    ) -> QuorixResult<()> {
        self.on_segments_flushed_with_outcome(
            index,
            key,
            segs,
            active_segments,
            max_seq_no,
            primary_term,
        )?
        .into_result()
    }

    fn on_segments_flushed_with_outcome(
        &self,
        index: &str,
        key: ShardKey,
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
        )
    }

    fn on_merged_segment_flushed(
        &self,
        index: &str,
        key: ShardKey,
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
        )
    }

    fn on_segments_replaced(
        &self,
        index: &str,
        key: ShardKey,
        active_segments: &[(SegmentUlid, u32, u64, u128)],
        max_seq_no: u64,
        primary_term: u64,
    ) -> QuorixResult<()> {
        self.on_segments_replaced_with_outcome(
            index,
            key,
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
        active_segments: &[(SegmentUlid, u32, u64, u128)],
        max_seq_no: u64,
        primary_term: u64,
    ) -> QuorixResult<CommitOutcome> {
        match self.ensure_shard(index, key) {
            Ok(true) => {}
            Ok(false) => {
                self.discard_staged_del_refs(key);
                return Ok(CommitOutcome::Committed);
            }
            Err(err) => {
                self.discard_staged_del_refs(key);
                return Err(err);
            }
        }
        self.commit_manifest_with_outcome(
            key,
            active_segments,
            (max_seq_no != NO_SEQ_NO_COVERAGE).then_some(max_seq_no),
            primary_term,
        )
    }

    fn on_segments_merged(
        &self,
        index: &str,
        key: ShardKey,
        active_segments: &[(SegmentUlid, u32, u64, u128)],
        primary_term: u64,
    ) -> QuorixResult<()> {
        self.on_segments_merged_with_outcome(index, key, active_segments, primary_term)?
            .into_result()
    }

    fn on_segments_merged_with_outcome(
        &self,
        _index: &str,
        key: ShardKey,
        active_segments: &[(SegmentUlid, u32, u64, u128)],
        primary_term: u64,
    ) -> QuorixResult<CommitOutcome> {
        self.commit_manifest_with_outcome(key, active_segments, None, primary_term)
    }

    fn segment_file_store(
        &self,
        index: &str,
        key: ShardKey,
    ) -> QuorixResult<Option<Arc<dyn SegmentFileStore>>> {
        if !self.ensure_shard(index, key)? {
            // Deleted shard: its flushes are dropped, so the raw bytes path is as good as any.
            return Ok(None);
        }
        let (shard_dir, uncommitted) = {
            let shards = self.shards.lock().unwrap_or_else(|p| p.into_inner());
            let Some(h) = shards.get(&key) else {
                return Err(QuorixError::Internal {
                    reason: format!("missing shard handle for index [{index}]"),
                    caused_by: None,
                });
            };
            (h.shard_dir.clone(), h.uncommitted.clone())
        };
        Ok(Some(Arc::new(ShardSegmentFiles {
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
        live_docs: &[Arc<LiveDocs>],
    ) -> QuorixResult<()> {
        if live_docs.is_empty() || !self.ensure_shard(index, key)? {
            return Ok(());
        }
        let (shard_dir, uncommitted) = {
            let shards = self.shards.lock().unwrap_or_else(|p| p.into_inner());
            let Some(h) = shards.get(&key) else {
                return Ok(());
            };
            (h.shard_dir.clone(), h.uncommitted.clone())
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
        if let Some(h) = shards.get_mut(&key) {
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
            let (dir, pins, term) = {
                let shards = self.shards.lock().unwrap_or_else(|p| p.into_inner());
                let Some(h) = shards.get(&key) else {
                    return Err(QuorixError::Internal {
                        reason: format!("missing shard handle for index [{index}]"),
                        caused_by: None,
                    });
                };
                (h.shard_dir.clone(), h.recovery_pins.clone(), h.primary_term)
            };
            if let Some(pin) = pin_latest_commit(&dir, *key.uuid.as_bytes(), &pins)? {
                return Ok(Box::new(pin));
            }
            // A shard that never flushed a segment has no commit yet: write an empty one.
            self.commit_manifest(key, &[], None, term)?;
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
        let live = self.shard_dir_for(index, key);
        crate::recovery_files::remove_shard_dirs(&live)
    }

    fn install_recovered(&self, index: &str, key: ShardKey) -> QuorixResult<RecoveredIndexData> {
        let live = self.shard_dir_for(index, key);
        // Without a sealed new directory an earlier attempt did the swap already.
        self.async_wal
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .retain(|batch| batch.key != key);
        let removed = self
            .shards
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .remove(&key);
        if let Some(handle) = removed
            && let Ok(wal) = Arc::try_unwrap(handle.wal)
        {
            let _ = self.block_on(wal.shutdown());
        }
        if has_sealed_copy(&live) {
            complete_swap(&live)?;
        }
        self.recover_index(index, key)
    }

    fn on_segments_retired(
        &self,
        _index: &str,
        key: ShardKey,
        ulids: &[SegmentUlid],
    ) -> QuorixResult<()> {
        if ulids.is_empty() {
            return Ok(());
        }
        let (shard_dir, uncommitted, del_files, recovery_pins) = {
            let mut shards = self.shards.lock().unwrap_or_else(|p| p.into_inner());
            let Some(h) = shards.get_mut(&key) else {
                return Ok(());
            };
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
        file.sync_all()?;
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
        file.sync_data()?;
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
        std::fs::File::open(dir)?.sync_all()
    }
    #[cfg(not(unix))]
    {
        let _ = dir;
        Ok(())
    }
}

/// Streams finished `.qseg` bundles of one shard directory straight to their durable files.
struct ShardSegmentFiles {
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
            file.sync_data()?;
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
                .on_wal_records_batch("logs", uuid, 1, batch)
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
        let qseg_bytes = b"dummy-qseg-bytes-for-wal-recycle-test";
        persistence
            .on_segment_flushed(
                "logs",
                uuid,
                ulid,
                1,
                qseg_bytes,
                0,
                &[(ulid, 1, qseg_bytes.len() as u64, 0)],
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
        persistence
            .on_wal_records_batch("logs", uuid, 1, (0..3).map(entry).collect())
            .expect("wal batch");
        let covered = SegmentUlid::from_bytes([1u8; 16]);
        let bytes = b"dummy-qseg-bytes-for-merge-commit-test";
        persistence
            .on_segment_flushed(
                "logs",
                uuid,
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
            .segment_file_store("logs", uuid)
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
            .on_wal_records_batch("logs", uuid, 1, (3..8).map(entry).collect())
            .expect("wal batch");
        persistence
            .on_segments_merged("logs", uuid, &[(covered, 3, bytes.len() as u64, 0)], 1)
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

        // A merge of a deleted index commits nothing.
        persistence
            .on_index_deleted("logs", uuid)
            .expect("delete index");
        persistence
            .on_segments_merged("logs", uuid, &[(covered, 3, bytes.len() as u64, 0)], 1)
            .expect("merge commit of a deleted index is skipped");
        assert!(!shard_dir.exists());
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn wal_floor_gen_keeps_the_first_generation_with_a_record_above_the_coverage() {
        let marks = BTreeMap::from([(3u64, 10i64), (4, 20), (6, 35)]);
        assert_eq!(wal_floor_gen(&marks, 35, 7), 7, "everything is covered");
        assert_eq!(wal_floor_gen(&marks, 20, 7), 6);
        assert_eq!(wal_floor_gen(&marks, 19, 7), 4);
        assert_eq!(wal_floor_gen(&marks, 9, 7), 3);
        assert_eq!(wal_floor_gen(&marks, -1, 7), 3);
        assert_eq!(wal_floor_gen(&BTreeMap::new(), 5, 2), 2);
        assert_eq!(
            wal_floor_gen(&marks, 0, 2),
            2,
            "never above the active generation"
        );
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
                .on_wal_records_batch("logs", uuid, 1, batch)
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
                wal_floor_gen(&h.wal_gen_max_seq, 5, h.active_wal_gen),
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

        let gen1 = Arc::new(live_docs_with(ulid, 100, &[1, 2], 1));
        persistence
            .persist_live_docs("logs", uuid, &[Arc::clone(&gen1)])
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
            .on_segments_replaced("logs", uuid, &active, NO_SEQ_NO_COVERAGE, 1)
            .expect("commit 1");
        let meta = latest_commit_meta(&shard_dir);
        assert_eq!(meta.segments[0].del_filename.as_deref(), Some(&*gen1_name));
        assert_eq!(meta.segments[0].del_gen, 1);
        assert_eq!(meta.segments[0].live_doc_count, 98);

        // A merge commit that knows nothing about the live docs must not drop them.
        persistence
            .on_segments_merged("logs", uuid, &active, 1)
            .expect("merge commit");
        assert_eq!(
            latest_commit_meta(&shard_dir).segments[0]
                .del_filename
                .as_deref(),
            Some(&*gen1_name)
        );

        let gen2 = Arc::new(live_docs_with(ulid, 100, &[1, 2, 7], 2));
        persistence
            .persist_live_docs("logs", uuid, &[gen2])
            .expect("persist gen 2");
        let gen2_name = del_filename(ulid, 2);
        persistence
            .on_segments_replaced("logs", uuid, &active, NO_SEQ_NO_COVERAGE, 1)
            .expect("commit 3");
        let meta = latest_commit_meta(&shard_dir);
        assert_eq!(meta.segments[0].del_filename.as_deref(), Some(&*gen2_name));
        assert_eq!(meta.segments[0].live_doc_count, 97);
        assert!(
            shard_dir.join(&gen1_name).is_file(),
            "the retained previous manifest still references generation 1"
        );
        persistence
            .on_segments_replaced("logs", uuid, &active, NO_SEQ_NO_COVERAGE, 1)
            .expect("commit 4");
        assert!(
            !shard_dir.join(&gen1_name).exists(),
            "no manifest references generation 1 anymore"
        );
        assert!(shard_dir.join(&gen2_name).is_file());

        persistence
            .on_segments_retired("logs", uuid, &[ulid])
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
        let shard_dir = persistence.shard_dir_for("logs", uuid);
        persistence
            .on_index_deleted("logs", uuid)
            .expect("delete index");
        assert!(!shard_dir.exists());

        // A refresh that already held the shard when the index went away.
        let ulid = SegmentUlid::from_bytes([2u8; 16]);
        let bytes = b"dummy-qseg-bytes-for-deleted-index-test";
        persistence
            .on_segments_replaced("logs", uuid, &[(ulid, 1, bytes.len() as u64, 0)], 0, 1)
            .expect("replace commit of a deleted index is skipped");
        persistence
            .on_segment_flushed(
                "logs",
                uuid,
                ulid,
                1,
                bytes,
                0,
                &[(ulid, 1, bytes.len() as u64, 0)],
                0,
                1,
            )
            .expect("flush of a deleted index is skipped");
        assert!(
            persistence
                .segment_file_store("logs", uuid)
                .expect("file store")
                .is_none()
        );
        persistence
            .on_wal_record(
                "logs",
                uuid,
                &WalOp {
                    seq_no: 0,
                    primary_term: 1,
                    version: 1,
                    kind: WalOpKind::Index,
                    routing: None,
                    id: "d-0",
                    source: b"{}",
                },
            )
            .expect("wal record of a deleted index is dropped");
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
        let errs = persistence.on_wal_records_batches(vec![
            ShardWalBatch {
                index: "logs".to_owned(),
                key,
                primary_term: 1,
                records: vec![entry(0, "a")],
            },
            ShardWalBatch {
                index: "logs".to_owned(),
                key,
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
                wal_floor_gen(&h.wal_gen_max_seq, 9, h.active_wal_gen),
                3,
                "a commit that covers less than seq 10 must keep generation 3"
            );
            // Once batch A is noted under its real generation and covered, it no longer pins.
            h.note_wal_append(3, 3, 10);
            assert_eq!(wal_floor_gen(&h.wal_gen_max_seq, 10, h.active_wal_gen), 4);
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
        persistence
            .on_segment_flushed(
                "logs",
                uuid,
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
            .persist_live_docs("logs", uuid, &[Arc::new(live)])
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
            .on_segments_merged("logs", uuid, &[(kept, 3, len, 0)], 1)
            .expect("merge commit");
        persistence
            .on_segments_retired("logs", uuid, &[merged_away])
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
        source
            .on_segment_flushed(
                "logs",
                uuid,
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
                second,
                10,
                &second_bytes,
                0,
                &[(second, 10, 300, 0)],
                1,
            )
            .expect("merge commit");
        source
            .on_segments_retired("logs", uuid, &[first])
            .expect("retire");
        let first_file = shard_dir.join(format!("seg_{first}.qseg"));
        assert!(first_file.is_file(), "a pinned file is not removed");
        drop(pin);
        source
            .on_segments_retired("logs", uuid, &[first])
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
                p1.on_wal_records_batch("logs", key, 1, batch)
                    .expect("wal batch");
            }
            let (ulid, qseg_bytes, xxh3) = valid_qseg(uuid_byte, seq as u32);
            let active_segs = [(ulid, seq as u32, qseg_bytes.len() as u64, xxh3)];
            p1.on_segment_flushed(
                "logs",
                key,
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
            p2.on_segments_replaced("logs", key, &active_segs, seq - 1, 1)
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
        p1.on_wal_records_batch("logs", key, 1, vec![entry(5, 1, "d5"), entry(2, 1, "d2")])
            .expect("term 1 batch");
        p1.on_wal_records_batch("logs", key, 2, vec![entry(6, 2, "d6")])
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

        let errors = p1.on_wal_records_batches(vec![
            ShardWalBatch {
                index: "logs".to_owned(),
                key: key0,
                primary_term: 1,
                records: vec![entry(1, "s0-1"), entry(2, "s0-2")],
            },
            ShardWalBatch {
                index: "logs".to_owned(),
                key: key1,
                primary_term: 1,
                records: vec![entry(1, "s1-1")],
            },
            ShardWalBatch {
                index: "logs".to_owned(),
                key: key2,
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
        let engine = quorix_http::SingleNodeEngine::with_store_and_persistence(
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
        let engine = quorix_http::SingleNodeEngine::with_store_and_persistence(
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
        let engine = quorix_http::SingleNodeEngine::with_store_and_persistence(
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
        persistence
            .on_segments_flushed(
                "logs",
                key,
                &[(s1, 10, bytes, 0), (s2, 10, bytes, 0), (s3, 10, bytes, 0)],
                &[(s1, 10, len, 0), (s2, 10, len, 0), (s3, 10, len, 0)],
                29,
                1,
            )
            .expect("flush initial segments");

        // Stage a gen-1 `.del` for s1, then fail the following manifest commit before rename.
        let gen1_a = Arc::new(live_docs_with(s1, 10, &[0], 1));
        persistence
            .persist_live_docs("logs", key, &[gen1_a])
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
            .persist_live_docs("logs", key, &[Arc::clone(&gen1_b)])
            .expect("persist s1 del gen 1 again");
        persistence
            .on_segments_replaced(
                "logs",
                key,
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
}
