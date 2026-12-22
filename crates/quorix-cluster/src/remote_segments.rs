//! Remote-Backed Storage segment upload, parallel S3 download, and cold restore.
//!
//! - [`RemoteSegmentUploader`] scans a primary shard directory for immutable `.qseg`, `.qvec`,
//!   and `.del` files, deduplicates unchanged files against the authoritative root manifest by
//!   `(file_name, XXH3-128)`, uploads new blobs in parallel to term-scoped S3 keys with
//!   `CreateOnly`, commits the updated `root_manifest.pb` through [`FencedPrimaryHandle`]
//!   (`If-Match` CAS), and optionally runs term GC.
//! - [`RemoteSegmentDownloader`] restores a shard directly from object storage (zero primary
//!   network bytes), verifies every downloaded blob's exact length and `XXH3-128` checksum before
//!   atomically writing it (`<file>.tmp` -> `fsync` -> `atomic_rename` -> `fsync_dir`), writes
//!   `commit_<gen:016x>.qmeta` through [`ShardCommitManager`], and replays tail remote translogs.
//!
//! Strictly 100% safe Rust (`#![deny(unsafe_code)]`).

use std::collections::{BTreeMap, BTreeSet};
use std::fmt;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex, MutexGuard};

use quorix_common::{
    BoxFuture, PrimaryTerm, QuorixClock, QuorixError, SegmentUlid, SeqNo, SystemClock,
};
pub use quorix_storage::{
    AlignedBufPool, ObjectStoreError, OpenFlags, PAGE_SIZE, PutCasMode, QuorixObjectStore,
    RandomReadWrite, SimObjectStore, SimStorageIo, StorageIo, SyncMode,
};
use quorix_storage::{
    CommitMeta, NoPinnedSegments, SegmentFileRef, ShardCommitManager, commit_meta_filename,
    is_segment_artifact_filename, parse_commit_meta_filename,
};
use tokio::task::JoinSet;
use xxhash_rust::xxh3::xxh3_128;

use crate::remote_manifest::{
    FencedPrimaryHandle, ManifestError, RemoteManifestManager, RemoteRootManifest,
    RemoteSegmentEntry, TermGcReport, compute_xxh3_128_halves, run_term_gc,
};
use crate::remote_translog::{
    RemoteTranslogError, RemoteTranslogReplayResult, replay_remote_translogs,
};

/// Default bounded parallelism for remote segment uploads and downloads.
pub const DEFAULT_MAX_CONCURRENT_TRANSFERS: usize = 4;
/// Chunk size used when streaming local segment files through [`StorageIo`].
const IO_CHUNK_BYTES: usize = 64 * 1024;
/// Canonical commit filename prefix used when scanning existing local commits.
const LOCAL_COMMIT_GEN_FLOOR: u64 = 1;

/// Shared thread-safe handle for aggregating [`RemoteStoreStats`] across components.
pub type SharedRemoteStoreStats = Arc<Mutex<RemoteStoreStats>>;

fn lock<T>(mutex: &Mutex<T>) -> MutexGuard<'_, T> {
    mutex
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
}

/// Telemetry counters for Remote-Backed Storage segment upload, download, restore, and GC.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct RemoteStoreStats {
    /// Number of remote segment blobs uploaded (`PUT` succeeded).
    pub segments_uploaded: u64,
    /// Number of local segment files skipped because an identical remote blob already existed.
    pub segments_dedup_skipped: u64,
    /// Total segment payload bytes uploaded.
    pub segment_upload_bytes: u64,
    /// Number of remote segment blobs downloaded and restored locally.
    pub segments_downloaded: u64,
    /// Total segment payload bytes downloaded.
    pub segment_download_bytes: u64,
    /// Number of remote segment blobs rejected by length or `XXH3-128` verification.
    pub checksum_failures: u64,
    /// Number of successful shard restores completed.
    pub restores_completed: u64,
    /// Number of superseded-term orphan objects deleted by term GC.
    pub term_gc_deleted_objects: u64,
}

impl RemoteStoreStats {
    /// Saturating-accumulates `other` into `self`.
    pub fn merge(&mut self, other: &Self) {
        self.segments_uploaded = self
            .segments_uploaded
            .saturating_add(other.segments_uploaded);
        self.segments_dedup_skipped = self
            .segments_dedup_skipped
            .saturating_add(other.segments_dedup_skipped);
        self.segment_upload_bytes = self
            .segment_upload_bytes
            .saturating_add(other.segment_upload_bytes);
        self.segments_downloaded = self
            .segments_downloaded
            .saturating_add(other.segments_downloaded);
        self.segment_download_bytes = self
            .segment_download_bytes
            .saturating_add(other.segment_download_bytes);
        self.checksum_failures = self
            .checksum_failures
            .saturating_add(other.checksum_failures);
        self.restores_completed = self
            .restores_completed
            .saturating_add(other.restores_completed);
        self.term_gc_deleted_objects = self
            .term_gc_deleted_objects
            .saturating_add(other.term_gc_deleted_objects);
    }
}

fn update_stats(stats: &SharedRemoteStoreStats, update: impl FnOnce(&mut RemoteStoreStats)) {
    let mut guard = lock(stats);
    update(&mut guard);
}

/// Error returned by remote segment upload, download, restore, and term GC operations.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum RemoteSegmentError {
    /// Root manifest CAS/decode/validation failure (including `412` primary fencing).
    Manifest(ManifestError),
    /// Underlying object store operation failed.
    Store(ObjectStoreError),
    /// Underlying [`StorageIo`] operation failed.
    Io(QuorixError),
    /// Downloaded or existing remote blob failed length/`XXH3-128` verification.
    Corruption {
        /// Object key or shard-relative filename of the corrupted blob.
        path: String,
        /// Human-readable verification failure detail.
        reason: String,
    },
    /// Remote translog replay failed.
    Translog(RemoteTranslogError),
    /// This primary handle has been fenced (`412 Precondition Failed`) and aborted uploading.
    Fenced {
        /// Fenced shard UUID.
        shard_uuid: String,
        /// Stale primary term held by the fenced primary.
        primary_term: u64,
    },
    /// Structural/format error in the supplied shard metadata or manifest.
    Format {
        /// Human-readable reason.
        reason: String,
    },
    /// Unexpected internal task/coordination failure.
    Internal {
        /// Diagnostic description.
        reason: String,
    },
}

impl RemoteSegmentError {
    /// Returns `true` when this error represents a `412` primary fence.
    #[must_use]
    pub fn is_fenced(&self) -> bool {
        match self {
            Self::Fenced { .. } => true,
            Self::Manifest(error) => error.is_fenced(),
            Self::Translog(error) => error.is_fenced(),
            Self::Store(_)
            | Self::Io(_)
            | Self::Corruption { .. }
            | Self::Format { .. }
            | Self::Internal { .. } => false,
        }
    }

    /// Returns `true` when this error represents a blob length/`XXH3-128` verification failure.
    #[must_use]
    pub fn is_checksum_failure(&self) -> bool {
        matches!(self, Self::Corruption { .. })
            || matches!(self, Self::Translog(error) if matches!(error, RemoteTranslogError::Corruption { .. }))
    }

    /// Returns the HTTP-like status code associated with this error, when defined.
    #[must_use]
    pub fn status_code(&self) -> Option<u16> {
        match self {
            Self::Fenced { .. } => Some(412),
            Self::Manifest(error) => error.status_code(),
            Self::Store(error) => Some(error.status_code()),
            Self::Translog(error) => error.status_code(),
            Self::Io(_) | Self::Corruption { .. } | Self::Format { .. } | Self::Internal { .. } => {
                None
            }
        }
    }
}

impl fmt::Display for RemoteSegmentError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Manifest(error) => error.fmt(f),
            Self::Store(error) => write!(f, "remote segment object store error: {error}"),
            Self::Io(error) => write!(f, "remote segment storage I/O error: {error}"),
            Self::Corruption { path, reason } => {
                write!(f, "remote segment corruption at '{path}': {reason}")
            }
            Self::Translog(error) => error.fmt(f),
            Self::Fenced {
                shard_uuid,
                primary_term,
            } => write!(
                f,
                "primary fenced by 412 precondition failed for shard '{shard_uuid}' at term {primary_term}; remote segment upload aborted"
            ),
            Self::Format { reason } => write!(f, "remote segment format error: {reason}"),
            Self::Internal { reason } => write!(f, "remote segment internal error: {reason}"),
        }
    }
}

impl std::error::Error for RemoteSegmentError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Manifest(error) => Some(error),
            Self::Store(error) => Some(error),
            Self::Io(error) => Some(error),
            Self::Translog(error) => Some(error),
            Self::Corruption { .. }
            | Self::Fenced { .. }
            | Self::Format { .. }
            | Self::Internal { .. } => None,
        }
    }
}

impl From<ManifestError> for RemoteSegmentError {
    fn from(error: ManifestError) -> Self {
        Self::Manifest(error)
    }
}

impl From<ObjectStoreError> for RemoteSegmentError {
    fn from(error: ObjectStoreError) -> Self {
        Self::Store(error)
    }
}

impl From<RemoteTranslogError> for RemoteSegmentError {
    fn from(error: RemoteTranslogError) -> Self {
        Self::Translog(error)
    }
}

impl From<QuorixError> for RemoteSegmentError {
    fn from(error: QuorixError) -> Self {
        Self::Io(error)
    }
}

/// Deterministic 16-byte local shard identity derived from the canonical string shard UUID.
#[must_use]
pub fn shard_uuid_bytes(shard_uuid: &str) -> [u8; 16] {
    if let Some(bytes) = parse_hyphenated_uuid(shard_uuid) {
        return bytes;
    }
    if shard_uuid.len() == 32
        && let Some(bytes) = parse_hex_16(shard_uuid)
    {
        return bytes;
    }
    xxh3_128(shard_uuid.as_bytes()).to_le_bytes()
}

fn parse_hyphenated_uuid(input: &str) -> Option<[u8; 16]> {
    let bytes = input.as_bytes();
    if bytes.len() != 36 {
        return None;
    }
    let mut hex = String::with_capacity(32);
    for (index, ch) in input.chars().enumerate() {
        if matches!(index, 8 | 13 | 18 | 23) {
            if ch != '-' {
                return None;
            }
        } else if ch.is_ascii_hexdigit() {
            hex.push(ch);
        } else {
            return None;
        }
    }
    parse_hex_16(&hex)
}

fn parse_hex_16(hex: &str) -> Option<[u8; 16]> {
    if hex.len() != 32 {
        return None;
    }
    let bytes = hex.as_bytes();
    let mut out = [0u8; 16];
    for (i, slot) in out.iter_mut().enumerate() {
        let hi = hex_nibble(bytes[i * 2])?;
        let lo = hex_nibble(bytes[i * 2 + 1])?;
        *slot = (hi << 4) | lo;
    }
    Some(out)
}

fn hex_nibble(byte: u8) -> Option<u8> {
    match byte {
        b'0'..=b'9' => Some(byte - b'0'),
        b'a'..=b'f' => Some(byte - b'a' + 10),
        b'A'..=b'F' => Some(byte - b'A' + 10),
        _ => None,
    }
}

fn checksum_halves_to_u128(lo: u64, hi: u64) -> u128 {
    (u128::from(hi) << 64) | u128::from(lo)
}

async fn read_local_file<S: StorageIo>(
    io: &S,
    buf_pool: &Arc<AlignedBufPool>,
    path: &Path,
) -> Result<Vec<u8>, RemoteSegmentError> {
    let file = io
        .open_buffered(path, OpenFlags::read_only())
        .await
        .map_err(RemoteSegmentError::Io)?;
    let len = file.len().await.map_err(RemoteSegmentError::Io)?;
    let len_usize = usize::try_from(len).map_err(|_| RemoteSegmentError::Internal {
        reason: format!(
            "local segment file '{}' exceeds addressable memory",
            path.display()
        ),
    })?;
    let mut out = vec![0u8; len_usize];
    let mut buf = buf_pool.acquire(IO_CHUNK_BYTES.max(quorix_storage::PAGE_SIZE));
    let mut offset = 0u64;
    while offset < len {
        let want = (len - offset).min(buf.cap() as u64) as usize;
        buf.clear();
        let (res, returned) = file.read_at(offset, want, buf).await;
        buf = returned;
        let got = res.map_err(RemoteSegmentError::Io)?;
        if got == 0 {
            return Err(RemoteSegmentError::Corruption {
                path: path.display().to_string(),
                reason: format!(
                    "unexpected EOF reading local segment file at offset {offset} (expected {len} bytes)"
                ),
            });
        }
        out[offset as usize..offset as usize + got].copy_from_slice(&buf.as_slice()[..got]);
        offset += got as u64;
    }
    Ok(out)
}

async fn write_local_file_atomic<S: StorageIo>(
    io: &S,
    buf_pool: &Arc<AlignedBufPool>,
    shard_dir: &Path,
    file_name: &str,
    data: &[u8],
) -> Result<(), RemoteSegmentError> {
    let tmp_path = shard_dir.join(format!("{file_name}.tmp"));
    let final_path = shard_dir.join(file_name);
    let result: Result<(), RemoteSegmentError> = async {
        let file = io
            .open_buffered(&tmp_path, OpenFlags::create_truncate())
            .await
            .map_err(RemoteSegmentError::Io)?;
        let mut buf = buf_pool.acquire(IO_CHUNK_BYTES.max(quorix_storage::PAGE_SIZE));
        let mut offset = 0usize;
        while offset < data.len() {
            let take = (data.len() - offset).min(buf.cap());
            buf.copy_from_slice(&data[offset..offset + take]);
            let (res, returned) = file.write_at(offset as u64, buf, SyncMode::None).await;
            buf = returned;
            let written = res.map_err(RemoteSegmentError::Io)?;
            if written == 0 {
                return Err(RemoteSegmentError::Io(QuorixError::Io {
                    reason: format!("zero-byte write to '{}'", tmp_path.display()),
                    caused_by: None,
                }));
            }
            offset += written;
        }
        file.fsync().await.map_err(RemoteSegmentError::Io)?;
        drop(file);
        io.atomic_rename(&tmp_path, &final_path)
            .await
            .map_err(RemoteSegmentError::Io)?;
        io.fsync_dir(shard_dir)
            .await
            .map_err(RemoteSegmentError::Io)?;
        Ok(())
    }
    .await;
    if let Err(error) = result {
        let _ = io.remove_file(&tmp_path).await;
        return Err(error);
    }
    Ok(())
}

/// Result summary returned by [`RemoteSegmentUploader::upload_pending`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RemoteSegmentUploadResult {
    /// Primary term under which the manifest was committed.
    pub primary_term: u64,
    /// Committed manifest segment generation.
    pub segment_gen: u64,
    /// Files newly uploaded to object storage.
    pub uploaded_files: Vec<String>,
    /// Files deduplicated against existing remote manifest entries.
    pub skipped_dedup_files: Vec<String>,
    /// Total bytes uploaded in this round.
    pub uploaded_bytes: u64,
    /// Optional term GC report when automatic term GC was enabled.
    pub term_gc: Option<TermGcReport>,
    /// Committed authoritative root manifest snapshot.
    pub manifest: RemoteRootManifest,
}

struct UploadOutcome {
    entry: RemoteSegmentEntry,
    uploaded: bool,
    bytes: u64,
}

async fn upload_one(
    store: Arc<dyn QuorixObjectStore>,
    entry: RemoteSegmentEntry,
    data: Vec<u8>,
) -> Result<UploadOutcome, RemoteSegmentError> {
    match store
        .put_bytes(&entry.object_key, data, PutCasMode::CreateOnly)
        .await
    {
        Ok(_) => Ok(UploadOutcome {
            bytes: entry.length_bytes,
            entry,
            uploaded: true,
        }),
        Err(ObjectStoreError::AlreadyExists { .. }) => {
            let (existing, _meta) = store.get_bytes(&entry.object_key).await?;
            if entry.verify_blob(&existing) {
                Ok(UploadOutcome {
                    entry,
                    uploaded: false,
                    bytes: 0,
                })
            } else {
                Err(RemoteSegmentError::Corruption {
                    path: entry.object_key.clone(),
                    reason: format!(
                        "existing remote segment blob '{}' failed length/XXH3-128 verification for idempotent CreateOnly dedup",
                        entry.file_name
                    ),
                })
            }
        }
        Err(error) => Err(RemoteSegmentError::Store(error)),
    }
}

/// Primary-side uploader for immutable `.qseg`/`.qvec`/`.del` shard files.
pub struct RemoteSegmentUploader<S: StorageIo> {
    store: Arc<dyn QuorixObjectStore>,
    io: Arc<S>,
    buf_pool: Arc<AlignedBufPool>,
    shard_uuid: String,
    shard_dir: PathBuf,
    handle: FencedPrimaryHandle,
    clock: Arc<dyn QuorixClock>,
    max_concurrent: usize,
    auto_term_gc: bool,
    stats: SharedRemoteStoreStats,
}

impl<S: StorageIo> fmt::Debug for RemoteSegmentUploader<S> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("RemoteSegmentUploader")
            .field("shard_uuid", &self.shard_uuid)
            .field("shard_dir", &self.shard_dir)
            .field("handle", &self.handle)
            .field("stats", &self.stats_handle())
            .finish_non_exhaustive()
    }
}

impl<S: StorageIo> RemoteSegmentUploader<S> {
    /// Creates an uploader backed by `io` and the fenced primary manifest handle.
    #[must_use]
    pub fn new(
        io: Arc<S>,
        buf_pool: Arc<AlignedBufPool>,
        shard_uuid: impl Into<String>,
        shard_dir: PathBuf,
        handle: FencedPrimaryHandle,
    ) -> Self {
        Self::with_clock(
            io,
            buf_pool,
            shard_uuid,
            shard_dir,
            handle,
            Arc::new(SystemClock::new()),
        )
    }

    /// Creates an uploader with an injected [`QuorixClock`].
    #[must_use]
    pub fn with_clock(
        io: Arc<S>,
        buf_pool: Arc<AlignedBufPool>,
        shard_uuid: impl Into<String>,
        shard_dir: PathBuf,
        handle: FencedPrimaryHandle,
        clock: Arc<dyn QuorixClock>,
    ) -> Self {
        let store = Arc::clone(handle.manager().store());
        let shard_uuid = shard_uuid.into();
        Self {
            store,
            io,
            buf_pool,
            shard_uuid,
            shard_dir,
            handle,
            clock,
            max_concurrent: DEFAULT_MAX_CONCURRENT_TRANSFERS,
            auto_term_gc: false,
            stats: Arc::new(Mutex::new(RemoteStoreStats::default())),
        }
    }

    /// Overrides bounded parallel upload concurrency (clamped to at least `1`).
    #[must_use]
    pub fn with_max_concurrent_uploads(mut self, max_concurrent: usize) -> Self {
        self.max_concurrent = max_concurrent.max(1);
        self
    }

    /// Enables automatic post-commit term GC to reclaim superseded-term orphan blobs.
    #[must_use]
    pub const fn with_term_gc(mut self, enabled: bool) -> Self {
        self.auto_term_gc = enabled;
        self
    }

    /// Shares external telemetry counters with this uploader.
    #[must_use]
    pub fn with_stats(mut self, stats: SharedRemoteStoreStats) -> Self {
        self.stats = stats;
        self
    }

    /// Returns the shared telemetry counter handle.
    #[must_use]
    pub fn stats_handle(&self) -> SharedRemoteStoreStats {
        Arc::clone(&self.stats)
    }

    /// Returns a snapshot of remote segment upload/GC telemetry.
    #[must_use]
    pub fn stats(&self) -> RemoteStoreStats {
        *lock(&self.stats)
    }

    /// Returns the shard UUID managed by this uploader.
    #[must_use]
    pub fn shard_uuid(&self) -> &str {
        &self.shard_uuid
    }

    /// Returns `true` once the backing primary handle has been fenced by a `412` CAS conflict.
    #[must_use]
    pub fn is_fenced(&self) -> bool {
        self.handle.is_fenced()
    }

    /// Scans local immutable shard artifacts and uploads new blobs to object storage.
    ///
    /// Files whose `(file_name, XXH3-128)` already exist in the authoritative root manifest are
    /// never re-uploaded (`skipped_dedup_files`). The updated manifest is committed strictly via
    /// `If-Match` CAS; a `412` fence aborts immediately.
    ///
    /// # Errors
    ///
    /// Returns [`RemoteSegmentError`] on local I/O failure, object store failure, `CreateOnly`
    /// checksum conflict, `412` fence, manifest CAS failure, or term GC failure.
    pub async fn upload_pending(
        &self,
        max_seq_no: i64,
    ) -> Result<RemoteSegmentUploadResult, RemoteSegmentError> {
        if self.handle.is_fenced() {
            return Err(RemoteSegmentError::Fenced {
                shard_uuid: self.shard_uuid.clone(),
                primary_term: self.handle.primary_term(),
            });
        }
        if self.shard_uuid != self.handle.shard_uuid() {
            return Err(RemoteSegmentError::Format {
                reason: format!(
                    "uploader shard_uuid '{}' does not match primary handle shard_uuid '{}'",
                    self.shard_uuid,
                    self.handle.shard_uuid()
                ),
            });
        }

        let mut entries = self
            .io
            .read_dir(&self.shard_dir)
            .await
            .map_err(RemoteSegmentError::Io)?;
        entries.sort();

        let mut local_files: Vec<(String, Vec<u8>, u64, u64)> = Vec::new();
        for path in entries {
            let Some(name) = path.file_name().and_then(|n| n.to_str()) else {
                continue;
            };
            if !is_segment_artifact_filename(name) {
                continue;
            }
            let data = read_local_file(&*self.io, &self.buf_pool, &path).await?;
            let (lo, hi) = compute_xxh3_128_halves(&data);
            local_files.push((name.to_owned(), data, lo, hi));
        }

        let lease = self.handle.lease();
        let primary_term = lease.manifest.primary_term;
        let next_gen = lease.manifest.segment_gen.checked_add(1).ok_or_else(|| {
            RemoteSegmentError::Format {
                reason: format!("segment_gen overflow for shard '{}'", self.shard_uuid),
            }
        })?;

        let existing_by_key: BTreeMap<(String, u64, u64), RemoteSegmentEntry> = lease
            .manifest
            .segments
            .iter()
            .map(|entry| {
                (
                    (
                        entry.file_name.clone(),
                        entry.xxh3_128_lo,
                        entry.xxh3_128_hi,
                    ),
                    entry.clone(),
                )
            })
            .collect();

        let mut next_segments: Vec<RemoteSegmentEntry> = Vec::new();
        let mut skipped_dedup_files: Vec<String> = Vec::new();
        let mut uploaded_files: Vec<String> = Vec::new();
        let mut pending: Vec<(RemoteSegmentEntry, Vec<u8>)> = Vec::new();

        for (file_name, data, lo, hi) in local_files {
            if let Some(existing) = existing_by_key.get(&(file_name.clone(), lo, hi)) {
                next_segments.push(existing.clone());
                skipped_dedup_files.push(file_name.clone());
                update_stats(&self.stats, |stats| {
                    stats.segments_dedup_skipped = stats.segments_dedup_skipped.saturating_add(1);
                });
                continue;
            }
            let entry = RemoteSegmentEntry::from_bytes(
                &self.shard_uuid,
                primary_term,
                next_gen,
                file_name,
                &data,
            );
            pending.push((entry, data));
        }

        let concurrency = self.max_concurrent.max(1);
        let mut join_set: JoinSet<Result<UploadOutcome, RemoteSegmentError>> = JoinSet::new();
        let mut pending_iter = pending.into_iter();
        let mut uploaded_bytes = 0u64;
        loop {
            while join_set.len() < concurrency {
                let Some((entry, data)) = pending_iter.next() else {
                    break;
                };
                let store = Arc::clone(&self.store);
                join_set.spawn(async move { upload_one(store, entry, data).await });
            }
            if join_set.is_empty() {
                break;
            }
            match join_set.join_next().await {
                Some(Ok(result)) => {
                    let outcome = result?;
                    if outcome.uploaded {
                        uploaded_bytes = uploaded_bytes.saturating_add(outcome.bytes);
                        uploaded_files.push(outcome.entry.file_name.clone());
                        update_stats(&self.stats, |stats| {
                            stats.segments_uploaded = stats.segments_uploaded.saturating_add(1);
                            stats.segment_upload_bytes =
                                stats.segment_upload_bytes.saturating_add(outcome.bytes);
                        });
                    } else {
                        skipped_dedup_files.push(outcome.entry.file_name.clone());
                        update_stats(&self.stats, |stats| {
                            stats.segments_dedup_skipped =
                                stats.segments_dedup_skipped.saturating_add(1);
                        });
                    }
                    next_segments.push(outcome.entry);
                }
                Some(Err(join_error)) => {
                    join_set.abort_all();
                    return Err(RemoteSegmentError::Internal {
                        reason: format!("remote segment upload task failed: {join_error}"),
                    });
                }
                None => break,
            }
        }

        next_segments.sort_by(|a, b| a.file_name.cmp(&b.file_name));
        uploaded_files.sort();
        skipped_dedup_files.sort();

        let mut next = lease.manifest.clone();
        next.segment_gen = next_gen;
        next.segments = next_segments;
        if max_seq_no > next.max_seq_no {
            next.max_seq_no = max_seq_no;
        }
        next.updated_at_ms = self.clock.now_unix_ms();

        let committed = self
            .handle
            .commit_manifest(&next)
            .await
            .map_err(RemoteSegmentError::Manifest)?;
        let committed_manifest = committed.manifest;

        let term_gc = if self.auto_term_gc {
            let report = run_term_gc(self.store.as_ref(), &self.shard_uuid)
                .await
                .map_err(RemoteSegmentError::Manifest)?;
            update_stats(&self.stats, |stats| {
                stats.term_gc_deleted_objects = stats
                    .term_gc_deleted_objects
                    .saturating_add(report.deleted_objects as u64);
            });
            Some(report)
        } else {
            None
        };

        Ok(RemoteSegmentUploadResult {
            primary_term: committed_manifest.primary_term,
            segment_gen: committed_manifest.segment_gen,
            uploaded_files,
            skipped_dedup_files,
            uploaded_bytes,
            term_gc,
            manifest: committed_manifest,
        })
    }

    /// Alias for [`Self::upload_pending`] matching refresh/merge hook naming.
    ///
    /// # Errors
    ///
    /// Returns [`RemoteSegmentError`] under the same conditions as [`Self::upload_pending`].
    pub async fn upload_segments(
        &self,
        max_seq_no: i64,
    ) -> Result<RemoteSegmentUploadResult, RemoteSegmentError> {
        self.upload_pending(max_seq_no).await
    }

    /// Runs term-based orphan blob GC and records deleted object counts in stats.
    ///
    /// # Errors
    ///
    /// Returns [`RemoteSegmentError::Manifest`] if loading the authoritative manifest or
    /// listing/deleting objects fails.
    pub async fn collect_term_gc(&self) -> Result<TermGcReport, RemoteSegmentError> {
        let report = run_term_gc(self.store.as_ref(), &self.shard_uuid)
            .await
            .map_err(RemoteSegmentError::Manifest)?;
        update_stats(&self.stats, |stats| {
            stats.term_gc_deleted_objects = stats
                .term_gc_deleted_objects
                .saturating_add(report.deleted_objects as u64);
        });
        Ok(report)
    }
}

/// Result summary returned by [`RemoteSegmentDownloader::restore_shard`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RemoteSegmentDownloadResult {
    /// Restored shard UUID.
    pub shard_uuid: String,
    /// Authoritative primary term from the root manifest.
    pub primary_term: u64,
    /// Manifest segment generation.
    pub segment_gen: u64,
    /// Local `commit_<gen>.qmeta` generation written to disk.
    pub local_commit_gen: u64,
    /// Path to the persisted local commit metadata file.
    pub commit_path: PathBuf,
    /// Newly downloaded and verified filenames.
    pub downloaded_files: Vec<String>,
    /// Filenames already present locally with matching length and `XXH3-128`.
    pub skipped_local_files: Vec<String>,
    /// Total bytes downloaded in this restore.
    pub downloaded_bytes: u64,
    /// Primary peer network bytes consumed (always `0`: restore reads directly from S3).
    pub primary_network_bytes: u64,
    /// Result of replaying tail remote translogs.
    pub translog_replay: RemoteTranslogReplayResult,
    /// Loaded authoritative root manifest snapshot.
    pub manifest: RemoteRootManifest,
}

/// Replica/new-node downloader restoring immutable shard files directly from object storage.
pub struct RemoteSegmentDownloader<S: StorageIo> {
    store: Arc<dyn QuorixObjectStore>,
    io: Arc<S>,
    buf_pool: Arc<AlignedBufPool>,
    max_concurrent: usize,
    stats: SharedRemoteStoreStats,
}

impl<S: StorageIo> fmt::Debug for RemoteSegmentDownloader<S> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("RemoteSegmentDownloader")
            .field("max_concurrent", &self.max_concurrent)
            .field("stats", &self.stats_handle())
            .finish_non_exhaustive()
    }
}

impl<S: StorageIo> RemoteSegmentDownloader<S> {
    /// Creates a downloader reading remote blobs from `store` and writing through `io`.
    #[must_use]
    pub fn new(
        store: Arc<dyn QuorixObjectStore>,
        io: Arc<S>,
        buf_pool: Arc<AlignedBufPool>,
    ) -> Self {
        Self {
            store,
            io,
            buf_pool,
            max_concurrent: DEFAULT_MAX_CONCURRENT_TRANSFERS,
            stats: Arc::new(Mutex::new(RemoteStoreStats::default())),
        }
    }

    /// Overrides bounded parallel download concurrency (clamped to at least `1`).
    #[must_use]
    pub fn with_max_concurrent_downloads(mut self, max_concurrent: usize) -> Self {
        self.max_concurrent = max_concurrent.max(1);
        self
    }

    /// Shares external telemetry counters with this downloader.
    #[must_use]
    pub fn with_stats(mut self, stats: SharedRemoteStoreStats) -> Self {
        self.stats = stats;
        self
    }

    /// Returns the shared telemetry counter handle.
    #[must_use]
    pub fn stats_handle(&self) -> SharedRemoteStoreStats {
        Arc::clone(&self.stats)
    }

    /// Returns a snapshot of remote segment download/restore telemetry.
    #[must_use]
    pub fn stats(&self) -> RemoteStoreStats {
        *lock(&self.stats)
    }

    /// Loads the authoritative manifest, downloads missing/verified segment blobs in parallel,
    /// writes local `commit_<gen>.qmeta`, and replays remote translogs with `seq_no > after_seq_no`.
    ///
    /// # Errors
    ///
    /// Returns [`RemoteSegmentError`] on manifest decode/store failure, checksum/length mismatch
    /// (`412`-style corruption aborts before writing corrupt blobs), local I/O failure, commit
    /// persistence failure, or remote translog replay failure.
    pub async fn restore_shard(
        &self,
        shard_uuid: &str,
        shard_dir: &Path,
        after_seq_no: i64,
    ) -> Result<RemoteSegmentDownloadResult, RemoteSegmentError> {
        let manager = RemoteManifestManager::new(Arc::clone(&self.store));
        let (manifest, _e_tag) = manager
            .load_manifest(shard_uuid)
            .await
            .map_err(RemoteSegmentError::Manifest)?;

        let mut pending: Vec<RemoteSegmentEntry> = Vec::new();
        let mut skipped_local_files: Vec<String> = Vec::new();
        for entry in &manifest.segments {
            let local_path = shard_dir.join(&entry.file_name);
            let matches_local = match read_local_file(&*self.io, &self.buf_pool, &local_path).await
            {
                Ok(bytes) => entry.verify_blob(&bytes),
                Err(_) => false,
            };
            if matches_local {
                skipped_local_files.push(entry.file_name.clone());
            } else {
                pending.push(entry.clone());
            }
        }

        let concurrency = self.max_concurrent.max(1);
        let pending_file_names: Vec<String> = pending
            .iter()
            .map(|entry| entry.file_name.clone())
            .collect();
        let mut join_set: JoinSet<Result<(RemoteSegmentEntry, Vec<u8>), RemoteSegmentError>> =
            JoinSet::new();
        let mut pending_iter = pending.into_iter();
        let mut downloaded_files: Vec<String> = Vec::new();
        let mut downloaded_bytes = 0u64;

        loop {
            while join_set.len() < concurrency {
                let Some(entry) = pending_iter.next() else {
                    break;
                };
                let store = Arc::clone(&self.store);
                join_set.spawn(async move { download_one(store, entry).await });
            }
            if join_set.is_empty() {
                break;
            }
            match join_set.join_next().await {
                Some(Ok(Ok((entry, data)))) => {
                    write_local_file_atomic(
                        &*self.io,
                        &self.buf_pool,
                        shard_dir,
                        &entry.file_name,
                        &data,
                    )
                    .await?;
                    downloaded_bytes = downloaded_bytes.saturating_add(entry.length_bytes);
                    downloaded_files.push(entry.file_name.clone());
                    update_stats(&self.stats, |stats| {
                        stats.segments_downloaded = stats.segments_downloaded.saturating_add(1);
                        stats.segment_download_bytes = stats
                            .segment_download_bytes
                            .saturating_add(entry.length_bytes);
                    });
                }
                Some(Ok(Err(error))) => {
                    join_set.abort_all();
                    if error.is_checksum_failure() {
                        update_stats(&self.stats, |stats| {
                            stats.checksum_failures = stats.checksum_failures.saturating_add(1);
                        });
                    }
                    for file_name in &pending_file_names {
                        let _ = self
                            .io
                            .remove_file(&shard_dir.join(format!("{file_name}.tmp")))
                            .await;
                    }
                    return Err(error);
                }
                Some(Err(join_error)) => {
                    join_set.abort_all();
                    return Err(RemoteSegmentError::Internal {
                        reason: format!("remote segment download task failed: {join_error}"),
                    });
                }
                None => break,
            }
        }

        downloaded_files.sort();
        skipped_local_files.sort();

        let replay =
            match replay_remote_translogs(self.store.as_ref(), shard_uuid, after_seq_no).await {
                Ok(replay) => replay,
                Err(RemoteTranslogError::Corruption { path, reason }) => {
                    update_stats(&self.stats, |stats| {
                        stats.checksum_failures = stats.checksum_failures.saturating_add(1);
                    });
                    return Err(RemoteSegmentError::Corruption { path, reason });
                }
                Err(error) => return Err(RemoteSegmentError::Translog(error)),
            };

        let segment_refs =
            build_commit_segment_refs(&*self.io, &self.buf_pool, shard_dir, &manifest).await?;
        let local_uuid = shard_uuid_bytes(shard_uuid);
        let max_seq_no = manifest.max_seq_no.max(replay.max_seq_no).max(-1);
        let seq_no = SeqNo::from_raw(max_seq_no).map_err(|err| RemoteSegmentError::Format {
            reason: format!("invalid restored max_seq_no {max_seq_no}: {err}"),
        })?;
        let existing_commit_gen = highest_local_commit_gen(&*self.io, shard_dir).await?;
        let manifest_gen = manifest.segment_gen.max(LOCAL_COMMIT_GEN_FLOOR);
        let local_commit_gen = match existing_commit_gen {
            Some(existing) if existing >= manifest_gen => existing.saturating_add(1),
            _ => manifest_gen,
        };
        let meta = CommitMeta::new(
            local_commit_gen,
            local_uuid,
            PrimaryTerm::new(manifest.primary_term.max(1)),
            seq_no,
            seq_no,
            0,
            segment_refs,
        );
        let commit_manager = ShardCommitManager::new(
            Arc::clone(&self.io),
            Arc::clone(&self.buf_pool),
            shard_dir.to_path_buf(),
            local_uuid,
            existing_commit_gen,
        );
        let data_file_paths: Vec<PathBuf> = manifest
            .segments
            .iter()
            .map(|entry| shard_dir.join(&entry.file_name))
            .collect();
        let report = commit_manager
            .commit_next(&meta, &data_file_paths, None, &NoPinnedSegments)
            .await
            .map_err(RemoteSegmentError::Io)?;

        update_stats(&self.stats, |stats| {
            stats.restores_completed = stats.restores_completed.saturating_add(1);
        });

        Ok(RemoteSegmentDownloadResult {
            shard_uuid: shard_uuid.to_owned(),
            primary_term: manifest.primary_term,
            segment_gen: manifest.segment_gen,
            local_commit_gen,
            commit_path: report.commit_path,
            downloaded_files,
            skipped_local_files,
            downloaded_bytes,
            primary_network_bytes: 0,
            translog_replay: replay,
            manifest,
        })
    }

    /// Alias for [`Self::restore_shard`] matching replica/download call sites.
    ///
    /// # Errors
    ///
    /// Returns [`RemoteSegmentError`] under the same conditions as [`Self::restore_shard`].
    pub async fn download_and_restore(
        &self,
        shard_uuid: &str,
        shard_dir: &Path,
        after_seq_no: i64,
    ) -> Result<RemoteSegmentDownloadResult, RemoteSegmentError> {
        self.restore_shard(shard_uuid, shard_dir, after_seq_no)
            .await
    }
}

async fn download_one(
    store: Arc<dyn QuorixObjectStore>,
    entry: RemoteSegmentEntry,
) -> Result<(RemoteSegmentEntry, Vec<u8>), RemoteSegmentError> {
    let (bytes, _meta) = store.get_bytes(&entry.object_key).await?;
    let actual_len = bytes.len() as u64;
    if actual_len != entry.length_bytes {
        return Err(RemoteSegmentError::Corruption {
            path: entry.object_key.clone(),
            reason: format!(
                "remote segment '{}' length mismatch: manifest declares {} bytes, actual {} bytes",
                entry.file_name, entry.length_bytes, actual_len
            ),
        });
    }
    if compute_xxh3_128_halves(&bytes) != entry.checksum() {
        return Err(RemoteSegmentError::Corruption {
            path: entry.object_key.clone(),
            reason: format!(
                "remote segment '{}' failed XXH3-128 checksum verification against root manifest",
                entry.file_name
            ),
        });
    }
    Ok((entry, bytes))
}

async fn highest_local_commit_gen<S: StorageIo>(
    io: &S,
    shard_dir: &Path,
) -> Result<Option<u64>, RemoteSegmentError> {
    let entries = io
        .read_dir(shard_dir)
        .await
        .map_err(RemoteSegmentError::Io)?;
    let highest = entries
        .iter()
        .filter_map(|path| path.file_name().and_then(|n| n.to_str()))
        .filter_map(parse_commit_meta_filename)
        .max();
    Ok(highest)
}

fn parse_qvec_ulid(file_name: &str) -> Option<[u8; 16]> {
    let stem = file_name.strip_prefix("seg_")?.strip_suffix(".qvec")?;
    parse_hex_16(stem)
}

async fn build_commit_segment_refs<S: StorageIo>(
    io: &S,
    buf_pool: &Arc<AlignedBufPool>,
    shard_dir: &Path,
    manifest: &RemoteRootManifest,
) -> Result<Vec<SegmentFileRef>, RemoteSegmentError> {
    let mut refs_by_ulid: BTreeMap<[u8; 16], SegmentFileRef> = BTreeMap::new();
    let mut qseg_ulid_by_stem: BTreeMap<String, [u8; 16]> = BTreeMap::new();

    for entry in manifest
        .segments
        .iter()
        .filter(|entry| entry.file_name.ends_with(".qseg"))
    {
        let bytes = read_local_file(io, buf_pool, &shard_dir.join(&entry.file_name)).await?;
        let (ulid, doc_count) = resolve_qseg_identity(&entry.file_name, &bytes);
        let ulid_bytes = ulid.to_bytes();
        let stem = entry
            .file_name
            .strip_suffix(".qseg")
            .unwrap_or(&entry.file_name)
            .to_owned();
        qseg_ulid_by_stem.insert(stem, ulid_bytes);
        let checksum = checksum_halves_to_u128(entry.xxh3_128_lo, entry.xxh3_128_hi);
        let file_ref = SegmentFileRef::new(
            ulid,
            entry.file_name.clone(),
            doc_count,
            doc_count,
            entry.length_bytes,
        )
        .with_qseg_file_xxh3_128(checksum.to_le_bytes());
        refs_by_ulid.insert(ulid_bytes, file_ref);
    }

    for entry in manifest
        .segments
        .iter()
        .filter(|entry| entry.file_name.ends_with(".qvec"))
    {
        let target = parse_qvec_ulid(&entry.file_name)
            .or_else(|| {
                let stem = entry
                    .file_name
                    .strip_suffix(".qvec")
                    .unwrap_or(&entry.file_name);
                qseg_ulid_by_stem.get(stem).copied()
            })
            .or_else(|| {
                let stem = entry
                    .file_name
                    .strip_suffix(".qvec")
                    .unwrap_or(&entry.file_name)
                    .strip_prefix("seg_")?;
                qseg_ulid_by_stem.iter().find_map(|(qseg_stem, ulid)| {
                    let qseg_id = qseg_stem.strip_prefix("seg_")?;
                    (qseg_id.eq_ignore_ascii_case(stem)).then_some(*ulid)
                })
            })
            .or_else(|| {
                if refs_by_ulid.len() == 1 {
                    refs_by_ulid.keys().next().copied()
                } else {
                    None
                }
            });
        if let Some(ulid) = target
            && let Some(file_ref) = refs_by_ulid.get_mut(&ulid)
        {
            file_ref.qvec_filename = Some(entry.file_name.clone());
        }
    }

    let mut best_del: BTreeMap<[u8; 16], (u64, String)> = BTreeMap::new();
    for entry in manifest
        .segments
        .iter()
        .filter(|entry| entry.file_name.ends_with(".del"))
    {
        let (target, del_gen) =
            resolve_del_target(&entry.file_name, &refs_by_ulid).ok_or_else(|| {
                RemoteSegmentError::Format {
                    reason: format!(
                        "cannot associate remote tombstone '{}' with any .qseg segment",
                        entry.file_name
                    ),
                }
            })?;
        let replace = best_del
            .get(&target)
            .is_none_or(|(existing_gen, _)| del_gen > *existing_gen);
        if replace {
            best_del.insert(target, (del_gen, entry.file_name.clone()));
        }
    }
    for (ulid, (del_gen, file_name)) in best_del {
        if let Some(file_ref) = refs_by_ulid.get_mut(&ulid) {
            file_ref.del_filename = Some(file_name);
            file_ref.del_gen = del_gen;
        }
    }

    Ok(refs_by_ulid.into_values().collect())
}

fn resolve_qseg_identity(file_name: &str, bytes: &[u8]) -> (SegmentUlid, u32) {
    if let Ok(reader) =
        quorix_index::qseg::QsegReader::open_bytes(Arc::<[u8]>::from(bytes.to_vec()))
    {
        return (reader.segment_ulid(), reader.doc_count());
    }
    if let Some(ulid) = quorix_index::qseg::parse_qseg_filename(file_name) {
        return (ulid, 0);
    }
    let digest = xxh3_128(file_name.as_bytes()).to_le_bytes();
    (SegmentUlid::from_bytes(digest), 0)
}

fn resolve_del_target(
    file_name: &str,
    refs_by_ulid: &BTreeMap<[u8; 16], SegmentFileRef>,
) -> Option<([u8; 16], u64)> {
    if let Some((ulid, del_gen)) = quorix_index::parse_del_filename(file_name) {
        let bytes = ulid.to_bytes();
        if refs_by_ulid.contains_key(&bytes) {
            return Some((bytes, del_gen));
        }
    }
    let stem = file_name.strip_suffix(".del")?;
    if let Some((prefix, gen_hex)) = stem.rsplit_once('_') {
        if let Some(ulid) = refs_by_ulid.iter().find_map(|(bytes, file_ref)| {
            let qseg_stem = file_ref
                .qseg_filename
                .strip_suffix(".qseg")
                .unwrap_or(&file_ref.qseg_filename);
            (qseg_stem == prefix).then_some(*bytes)
        }) {
            let del_gen = u64::from_str_radix(gen_hex, 16).unwrap_or(1);
            return Some((ulid, del_gen));
        }
        // Canonical `seg_<ULID>_<hex>.del` with prefix long enough for the ULID Crockford text.
        if prefix.len() > 30 {
            let qseg_prefix = &prefix[..prefix.len().min(30)];
            let exact = refs_by_ulid.iter().find_map(|(bytes, file_ref)| {
                let qseg_stem = file_ref
                    .qseg_filename
                    .strip_suffix(".qseg")
                    .unwrap_or(&file_ref.qseg_filename);
                (qseg_stem == qseg_prefix).then_some(*bytes)
            });
            if let Some(ulid) = exact {
                let del_gen = u64::from_str_radix(gen_hex, 16).unwrap_or(1);
                return Some((ulid, del_gen));
            }
        }
    }
    if refs_by_ulid.len() == 1 {
        let ulid = *refs_by_ulid.keys().next()?;
        return Some((ulid, 1));
    }
    None
}

/// Request passed to [`RemoteStoreRestoreCoordinator::restore`].
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct RemoteStoreRestoreRequest {
    /// Explicit index names/patterns to restore from remote storage.
    pub indices: Vec<String>,
    /// Restore every registered shard when no explicit index filter is supplied.
    pub restore_all_shards: bool,
    /// Whether the caller requested synchronous completion semantics.
    pub wait_for_completion: bool,
}

/// Per-shard restore result captured by [`RemoteStoreRestoreReport`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RemoteStoreRestoreShardResult {
    /// Index owning the shard.
    pub index: String,
    /// Shard ordinal within the index.
    pub shard_id: u32,
    /// Canonical shard UUID restored.
    pub shard_uuid: String,
    /// Whether restore succeeded.
    pub success: bool,
    /// Human-readable failure reason when `success` is `false`.
    pub error: Option<String>,
    /// Downloaded segment filenames on success.
    pub downloaded_files: Vec<String>,
    /// Number of remote translog operations replayed on success.
    pub translog_ops_replayed: usize,
}

/// Aggregate result returned by [`RemoteStoreRestoreCoordinator::restore`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RemoteStoreRestoreReport {
    /// Total shards selected for restore.
    pub total_shards: usize,
    /// Shards restored successfully.
    pub successful_shards: usize,
    /// Shards that failed restore.
    pub failed_shards: usize,
    /// Unique index names selected for restore.
    pub indices: Vec<String>,
    /// Per-shard restore outcomes.
    pub shards: Vec<RemoteStoreRestoreShardResult>,
    /// Remote-store telemetry snapshot after restore.
    pub stats: RemoteStoreStats,
}

/// Object-safe hook registered on the HTTP engine to trigger remote-store shard restores.
pub trait RemoteStoreRestoreCoordinator: Send + Sync + fmt::Debug {
    /// Executes remote-store restore for the requested indices/shards.
    fn restore<'a>(
        &'a self,
        request: RemoteStoreRestoreRequest,
    ) -> BoxFuture<'a, Result<RemoteStoreRestoreReport, RemoteSegmentError>>;

    /// Returns the current remote-store upload/download/restore telemetry snapshot.
    fn stats(&self) -> RemoteStoreStats;
}

/// Registration entry mapping an index shard to its remote object-store shard UUID and local dir.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RemoteRestoreShardRegistration {
    /// Owning index name.
    pub index: String,
    /// Shard ordinal within the index.
    pub shard_id: u32,
    /// Canonical shard UUID used in object-store keys.
    pub shard_uuid: String,
    /// Local target shard directory.
    pub shard_dir: PathBuf,
    /// Replay remote translog records with `seq_no > after_seq_no`.
    pub after_seq_no: i64,
}

/// Default registered coordinator restoring mapped index shards via [`RemoteSegmentDownloader`].
pub struct RegisteredRemoteStoreRestoreCoordinator<S: StorageIo> {
    store: Arc<dyn QuorixObjectStore>,
    io: Arc<S>,
    buf_pool: Arc<AlignedBufPool>,
    stats: SharedRemoteStoreStats,
    registrations: Mutex<Vec<RemoteRestoreShardRegistration>>,
}

impl<S: StorageIo> fmt::Debug for RegisteredRemoteStoreRestoreCoordinator<S> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("RegisteredRemoteStoreRestoreCoordinator")
            .field("registrations", &self.registrations_len())
            .field("stats", &self.stats_handle())
            .finish_non_exhaustive()
    }
}

impl<S: StorageIo> RegisteredRemoteStoreRestoreCoordinator<S> {
    /// Creates a coordinator backed by `store`, target `io`, and `buf_pool`.
    #[must_use]
    pub fn new(
        store: Arc<dyn QuorixObjectStore>,
        io: Arc<S>,
        buf_pool: Arc<AlignedBufPool>,
    ) -> Self {
        Self {
            store,
            io,
            buf_pool,
            stats: Arc::new(Mutex::new(RemoteStoreStats::default())),
            registrations: Mutex::new(Vec::new()),
        }
    }

    /// Shares external telemetry counters with this coordinator and all restores it runs.
    #[must_use]
    pub fn with_stats(mut self, stats: SharedRemoteStoreStats) -> Self {
        self.stats = stats;
        self
    }

    /// Returns the shared telemetry counter handle.
    #[must_use]
    pub fn stats_handle(&self) -> SharedRemoteStoreStats {
        Arc::clone(&self.stats)
    }

    /// Returns the current telemetry snapshot.
    #[must_use]
    pub fn stats(&self) -> RemoteStoreStats {
        *lock(&self.stats)
    }

    /// Registers an index shard for future remote-store restore requests.
    pub fn register_shard(
        &self,
        index: impl Into<String>,
        shard_id: u32,
        shard_uuid: impl Into<String>,
        shard_dir: PathBuf,
        after_seq_no: i64,
    ) {
        let mut guard = lock(&self.registrations);
        let registration = RemoteRestoreShardRegistration {
            index: index.into(),
            shard_id,
            shard_uuid: shard_uuid.into(),
            shard_dir,
            after_seq_no,
        };
        if let Some(existing) = guard.iter_mut().find(|existing| {
            existing.index == registration.index
                && existing.shard_id == registration.shard_id
                && existing.shard_uuid == registration.shard_uuid
        }) {
            *existing = registration;
        } else {
            guard.push(registration);
        }
    }

    /// Returns the number of registered shards.
    #[must_use]
    pub fn registrations_len(&self) -> usize {
        lock(&self.registrations).len()
    }

    /// Executes restore for selected registered shards.
    ///
    /// # Errors
    ///
    /// Returns [`RemoteSegmentError`] only for internal coordination failures; individual shard
    /// failures are captured in [`RemoteStoreRestoreReport::failed_shards`].
    pub async fn restore_shards(
        &self,
        request: RemoteStoreRestoreRequest,
    ) -> Result<RemoteStoreRestoreReport, RemoteSegmentError> {
        let snapshot = lock(&self.registrations).clone();
        let selected: Vec<RemoteRestoreShardRegistration> = snapshot
            .into_iter()
            .filter(|registration| registration_selected(registration, &request))
            .collect();
        let mut indices: BTreeSet<String> = BTreeSet::new();
        for registration in &selected {
            indices.insert(registration.index.clone());
        }

        let mut shards = Vec::with_capacity(selected.len());
        let mut successful_shards = 0usize;
        let mut failed_shards = 0usize;
        for registration in selected {
            let downloader = RemoteSegmentDownloader::new(
                Arc::clone(&self.store),
                Arc::clone(&self.io),
                Arc::clone(&self.buf_pool),
            )
            .with_stats(Arc::clone(&self.stats));
            match downloader
                .restore_shard(
                    &registration.shard_uuid,
                    &registration.shard_dir,
                    registration.after_seq_no,
                )
                .await
            {
                Ok(result) => {
                    successful_shards += 1;
                    shards.push(RemoteStoreRestoreShardResult {
                        index: registration.index,
                        shard_id: registration.shard_id,
                        shard_uuid: registration.shard_uuid,
                        success: true,
                        error: None,
                        downloaded_files: result.downloaded_files,
                        translog_ops_replayed: result.translog_replay.replayed_ops.len(),
                    });
                }
                Err(error) => {
                    failed_shards += 1;
                    shards.push(RemoteStoreRestoreShardResult {
                        index: registration.index,
                        shard_id: registration.shard_id,
                        shard_uuid: registration.shard_uuid,
                        success: false,
                        error: Some(error.to_string()),
                        downloaded_files: Vec::new(),
                        translog_ops_replayed: 0,
                    });
                }
            }
        }

        Ok(RemoteStoreRestoreReport {
            total_shards: shards.len(),
            successful_shards,
            failed_shards,
            indices: indices.into_iter().collect(),
            shards,
            stats: self.stats(),
        })
    }
}

fn registration_selected(
    registration: &RemoteRestoreShardRegistration,
    request: &RemoteStoreRestoreRequest,
) -> bool {
    if request.indices.is_empty() {
        return request.restore_all_shards;
    }
    request
        .indices
        .iter()
        .any(|pattern| quorix_common::wildcard_match(pattern, &registration.index))
}

impl<S: StorageIo> RemoteStoreRestoreCoordinator for RegisteredRemoteStoreRestoreCoordinator<S> {
    fn restore<'a>(
        &'a self,
        request: RemoteStoreRestoreRequest,
    ) -> BoxFuture<'a, Result<RemoteStoreRestoreReport, RemoteSegmentError>> {
        Box::pin(self.restore_shards(request))
    }

    fn stats(&self) -> RemoteStoreStats {
        RegisteredRemoteStoreRestoreCoordinator::stats(self)
    }
}

/// Helper returning the canonical local commit metadata filename for diagnostics/tests.
#[must_use]
pub fn remote_commit_meta_filename(commit_gen: u64) -> String {
    commit_meta_filename(commit_gen)
}
