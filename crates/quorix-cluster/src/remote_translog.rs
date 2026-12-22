//! RPO=0 remote translog durability matrix and cold replay.
//!
//! Resolves the effective S3 durability path from `(durability, number_of_replicas)`:
//! 1. [`LocalQuorumAndAsyncArchive`](EffectiveRemoteDurabilityPath::LocalQuorumAndAsyncArchive):
//!    `durability == Request && number_of_replicas >= 1` — local WAL + Plane 2 replica WAL
//!    quorum ACK returns immediately while remote translog blobs are archived in background
//!    batches (`50ms..=1000ms` or `4 MiB`).
//! 2. [`SyncGroupCommitS3`](EffectiveRemoteDurabilityPath::SyncGroupCommitS3):
//!    `durability == Request && number_of_replicas == 0` — coalesces concurrent writes into a
//!    synchronous group-commit S3 translog PUT plus `If-Match` CAS `root_manifest.pb` update
//!    before acknowledging (`RPO = 0`).
//! 3. [`AsyncBatchUpload`](EffectiveRemoteDurabilityPath::AsyncBatchUpload):
//!    `durability == Async` — returns after the local write and uploads periodic batches.
//!
//! Remote blobs use the `QRT1` binary frame with a trailing `XXH3-128` integrity checksum and
//! are addressed through canonical manifest pointers. Cold replay verifies every pointer's
//! length and `XXH3-128` checksum before decoding, deduplicating, and ordering records by
//! `seq_no`.
//!
//! Strictly 100% safe Rust (`#![deny(unsafe_code)]`).

use std::collections::{BTreeMap, VecDeque};
use std::fmt;
use std::sync::atomic::{AtomicI64, AtomicU64, Ordering};
use std::sync::{Arc, Mutex, MutexGuard};
use std::time::{Duration, Instant};

use quorix_common::{QuorixClock, SystemClock};
use quorix_storage::{ObjectStoreError, PutCasMode, QuorixObjectStore};
use quorix_transport::BulkWalOpKind;
use tokio::sync::{Mutex as AsyncMutex, Notify, oneshot};
use tokio::task::AbortHandle;

use crate::remote_manifest::{
    FencedPrimaryHandle, ManifestError, RemoteRootManifest, RemoteTranslogPointer,
    compute_xxh3_128_halves, root_manifest_key,
};
use crate::wal_repl::BulkWalOpInput;

/// Binary frame magic prefix for remote translog blobs (`QRT1`).
pub const REMOTE_TRANSLOG_MAGIC: [u8; 4] = *b"QRT1";
/// Current binary frame format version for remote translog blobs.
pub const REMOTE_TRANSLOG_FORMAT_VERSION: u16 = 1;
/// Default synchronous group-commit coalescing window (milliseconds).
pub const DEFAULT_SYNC_GROUP_COMMIT_WINDOW_MS: u64 = 10;
/// Default synchronous group-commit coalescing window for S3 Express One Zone (milliseconds).
pub const EXPRESS_SYNC_GROUP_COMMIT_WINDOW_MS: u64 = 3;
/// Default asynchronous batch archive interval (milliseconds).
pub const DEFAULT_ASYNC_BATCH_INTERVAL_MS: u64 = 200;
/// Default asynchronous batch archive threshold (4 MiB).
pub const DEFAULT_ASYNC_BATCH_MAX_BYTES: usize = 4 * 1024 * 1024;
/// Maximum records coalesced into a single synchronous group-commit batch before an early
/// flush is triggered.
pub const SYNC_GROUP_COMMIT_MAX_RECORDS: usize = 64;

const MIN_RECORD_WIRE_BYTES: usize = 8 + 8 + 8 + 1 + 8 + 8;
const HEADER_LEN: usize = 4 + 2 + 8 + 8 + 8;
const TRAILER_LEN: usize = 16;

fn lock<T>(mutex: &Mutex<T>) -> MutexGuard<'_, T> {
    mutex
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
}

/// OpenSearch `index.translog.durability` mode.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum TranslogDurabilityMode {
    /// Acknowledge only after the configured durable path (local replica quorum or synchronous
    /// S3 group commit) has completed.
    Request,
    /// Acknowledge after the local write and upload remote translog batches asynchronously.
    Async,
}

/// Effective remote translog durability path resolved from `(durability, number_of_replicas)`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum EffectiveRemoteDurabilityPath {
    /// `durability == Request && number_of_replicas >= 1`: local WAL + Plane 2 replica WAL
    /// quorum ACK returns immediately; remote archival runs in background batches.
    LocalQuorumAndAsyncArchive,
    /// `durability == Request && number_of_replicas == 0`: synchronous S3 group commit plus
    /// `root_manifest.pb` `If-Match` CAS before ACK (`RPO = 0`).
    SyncGroupCommitS3,
    /// `durability == Async`: local write ACK with periodic / size-threshold S3 uploads.
    AsyncBatchUpload,
}

/// Remote translog durability configuration.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RemoteTranslogConfig {
    /// `index.translog.durability` (`Request` or `Async`).
    pub durability: TranslogDurabilityMode,
    /// `index.number_of_replicas`.
    pub number_of_replicas: u32,
    /// Synchronous group-commit coalescing window in milliseconds
    /// (`5..=20 ms`; `2..=5 ms` when `express_one_zone` is `true`).
    pub sync_group_commit_window_ms: u64,
    /// Asynchronous batch archive interval in milliseconds (`50..=1000 ms`).
    pub async_batch_interval_ms: u64,
    /// Asynchronous batch archive byte threshold (default `4 MiB`).
    pub async_batch_max_bytes: usize,
    /// Whether the backing bucket uses S3 Express One Zone latency characteristics.
    pub express_one_zone: bool,
}

impl Default for RemoteTranslogConfig {
    fn default() -> Self {
        Self {
            durability: TranslogDurabilityMode::Request,
            number_of_replicas: 0,
            sync_group_commit_window_ms: DEFAULT_SYNC_GROUP_COMMIT_WINDOW_MS,
            async_batch_interval_ms: DEFAULT_ASYNC_BATCH_INTERVAL_MS,
            async_batch_max_bytes: DEFAULT_ASYNC_BATCH_MAX_BYTES,
            express_one_zone: false,
        }
    }
}

impl RemoteTranslogConfig {
    /// Creates a configuration with the requested durability mode and replica count and
    /// otherwise default values.
    #[must_use]
    pub fn new(durability: TranslogDurabilityMode, number_of_replicas: u32) -> Self {
        Self {
            durability,
            number_of_replicas,
            ..Self::default()
        }
    }

    /// Sets `durability`.
    #[must_use]
    pub const fn with_durability(mut self, durability: TranslogDurabilityMode) -> Self {
        self.durability = durability;
        self
    }

    /// Sets `number_of_replicas`.
    #[must_use]
    pub const fn with_number_of_replicas(mut self, number_of_replicas: u32) -> Self {
        self.number_of_replicas = number_of_replicas;
        self
    }

    /// Sets `sync_group_commit_window_ms`.
    #[must_use]
    pub const fn with_sync_group_commit_window_ms(mut self, window_ms: u64) -> Self {
        self.sync_group_commit_window_ms = window_ms;
        self
    }

    /// Sets `async_batch_interval_ms`.
    #[must_use]
    pub const fn with_async_batch_interval_ms(mut self, interval_ms: u64) -> Self {
        self.async_batch_interval_ms = interval_ms;
        self
    }

    /// Sets `async_batch_max_bytes`.
    #[must_use]
    pub const fn with_async_batch_max_bytes(mut self, max_bytes: usize) -> Self {
        self.async_batch_max_bytes = max_bytes;
        self
    }

    /// Sets `express_one_zone`, adjusting the default group-commit window when moving to the
    /// Express One Zone range (`2..=5 ms`).
    #[must_use]
    pub const fn with_express_one_zone(mut self, express_one_zone: bool) -> Self {
        self.express_one_zone = express_one_zone;
        if express_one_zone && self.sync_group_commit_window_ms > 5 {
            self.sync_group_commit_window_ms = EXPRESS_SYNC_GROUP_COMMIT_WINDOW_MS;
        }
        if !express_one_zone && self.sync_group_commit_window_ms < 5 {
            self.sync_group_commit_window_ms = DEFAULT_SYNC_GROUP_COMMIT_WINDOW_MS;
        }
        self
    }

    /// Resolves the effective durability path from `(durability, number_of_replicas)`.
    #[must_use]
    pub const fn effective_path(&self) -> EffectiveRemoteDurabilityPath {
        match (self.durability, self.number_of_replicas) {
            (TranslogDurabilityMode::Request, 0) => {
                EffectiveRemoteDurabilityPath::SyncGroupCommitS3
            }
            (TranslogDurabilityMode::Request, _) => {
                EffectiveRemoteDurabilityPath::LocalQuorumAndAsyncArchive
            }
            (TranslogDurabilityMode::Async, _) => EffectiveRemoteDurabilityPath::AsyncBatchUpload,
        }
    }

    /// Validates configured ranges.
    ///
    /// # Errors
    ///
    /// Returns [`RemoteTranslogError::Config`] when any timing or byte threshold is outside the
    /// supported range.
    pub fn validate(&self) -> Result<(), RemoteTranslogError> {
        let sync_range = if self.express_one_zone { 2..=5 } else { 5..=20 };
        if !sync_range.contains(&self.sync_group_commit_window_ms) {
            return Err(RemoteTranslogError::Config {
                reason: format!(
                    "sync_group_commit_window_ms {} is outside supported range {}..={} (express_one_zone={})",
                    self.sync_group_commit_window_ms,
                    sync_range.start(),
                    sync_range.end(),
                    self.express_one_zone
                ),
            });
        }
        if !(50..=1000).contains(&self.async_batch_interval_ms) {
            return Err(RemoteTranslogError::Config {
                reason: format!(
                    "async_batch_interval_ms {} is outside supported range 50..=1000",
                    self.async_batch_interval_ms
                ),
            });
        }
        if self.async_batch_max_bytes == 0 {
            return Err(RemoteTranslogError::Config {
                reason: "async_batch_max_bytes must be greater than 0".to_owned(),
            });
        }
        Ok(())
    }
}

/// Translog operation kind stored inside a `QRT1` remote translog frame.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum RemoteTranslogOpKind {
    /// Index a new or existing document.
    Index,
    /// Create a document only if absent.
    Create,
    /// Partially update an existing document.
    Update,
    /// Delete an existing document.
    Delete,
}

impl RemoteTranslogOpKind {
    const fn to_wire(self) -> u8 {
        match self {
            Self::Index => 0,
            Self::Create => 1,
            Self::Update => 2,
            Self::Delete => 3,
        }
    }

    fn from_wire(tag: u8) -> Option<Self> {
        match tag {
            0 => Some(Self::Index),
            1 => Some(Self::Create),
            2 => Some(Self::Update),
            3 => Some(Self::Delete),
            _ => None,
        }
    }
}

impl From<BulkWalOpKind> for RemoteTranslogOpKind {
    fn from(kind: BulkWalOpKind) -> Self {
        match kind {
            BulkWalOpKind::Index => Self::Index,
            BulkWalOpKind::Create => Self::Create,
            BulkWalOpKind::Update => Self::Update,
            BulkWalOpKind::Delete => Self::Delete,
        }
    }
}

impl From<RemoteTranslogOpKind> for BulkWalOpKind {
    fn from(kind: RemoteTranslogOpKind) -> Self {
        match kind {
            RemoteTranslogOpKind::Index => Self::Index,
            RemoteTranslogOpKind::Create => Self::Create,
            RemoteTranslogOpKind::Update => Self::Update,
            RemoteTranslogOpKind::Delete => Self::Delete,
        }
    }
}

/// Single framed translog record persisted in a remote `QRT1` blob.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RemoteTranslogRecord {
    /// Assigned shard-local sequence number.
    pub seq_no: i64,
    /// Primary term under which the record was assigned.
    pub primary_term: u64,
    /// Applied cluster mapping version.
    pub mapping_version: u64,
    /// Logical operation kind.
    pub op_kind: RemoteTranslogOpKind,
    /// Document identifier (`_id`).
    pub doc_id: String,
    /// Raw source payload bytes (empty for deletes).
    pub payload: Vec<u8>,
}

/// Decoded `QRT1` remote translog blob.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RemoteTranslogBlob {
    /// Primary term that created this blob.
    pub primary_term: u64,
    /// Shard-local WAL generation number.
    pub generation: u64,
    /// Records contained in this blob.
    pub records: Vec<RemoteTranslogRecord>,
}

impl RemoteTranslogBlob {
    /// Encodes this blob into the framed `QRT1` binary format with a trailing `XXH3-128`
    /// integrity checksum.
    #[must_use]
    pub fn encode(&self) -> Vec<u8> {
        let record_count = u64::try_from(self.records.len()).unwrap_or(u64::MAX);
        let estimate =
            HEADER_LEN + self.records.iter().map(record_wire_size).sum::<usize>() + TRAILER_LEN;
        let mut buf = Vec::with_capacity(estimate);
        buf.extend_from_slice(&REMOTE_TRANSLOG_MAGIC);
        buf.extend_from_slice(&REMOTE_TRANSLOG_FORMAT_VERSION.to_le_bytes());
        buf.extend_from_slice(&self.primary_term.to_le_bytes());
        buf.extend_from_slice(&self.generation.to_le_bytes());
        buf.extend_from_slice(&record_count.to_le_bytes());
        for record in &self.records {
            buf.extend_from_slice(&record.seq_no.to_le_bytes());
            buf.extend_from_slice(&record.primary_term.to_le_bytes());
            buf.extend_from_slice(&record.mapping_version.to_le_bytes());
            buf.push(record.op_kind.to_wire());
            let doc_id_len = u64::try_from(record.doc_id.len()).unwrap_or(u64::MAX);
            buf.extend_from_slice(&doc_id_len.to_le_bytes());
            buf.extend_from_slice(record.doc_id.as_bytes());
            let payload_len = u64::try_from(record.payload.len()).unwrap_or(u64::MAX);
            buf.extend_from_slice(&payload_len.to_le_bytes());
            buf.extend_from_slice(&record.payload);
        }
        let (lo, hi) = compute_xxh3_128_halves(&buf);
        buf.extend_from_slice(&lo.to_le_bytes());
        buf.extend_from_slice(&hi.to_le_bytes());
        buf
    }

    /// Decodes and verifies a framed `QRT1` remote translog blob.
    ///
    /// # Errors
    ///
    /// Returns [`RemoteTranslogError::Format`] when the magic, version, length, `XXH3-128`
    /// checksum, record framing, UTF-8 document identifier, or operation kind is invalid.
    pub fn decode(bytes: &[u8]) -> Result<Self, RemoteTranslogError> {
        let min_len = HEADER_LEN + TRAILER_LEN;
        if bytes.len() < min_len {
            return Err(RemoteTranslogError::Format {
                reason: format!(
                    "truncated remote translog blob: expected at least {min_len} bytes, got {}",
                    bytes.len()
                ),
            });
        }
        if bytes[0..4] != REMOTE_TRANSLOG_MAGIC {
            return Err(RemoteTranslogError::Format {
                reason: "invalid remote translog blob magic (expected QRT1)".to_owned(),
            });
        }
        let version = u16::from_le_bytes([bytes[4], bytes[5]]);
        if version != REMOTE_TRANSLOG_FORMAT_VERSION {
            return Err(RemoteTranslogError::Format {
                reason: format!(
                    "unsupported remote translog blob version {version}, expected {REMOTE_TRANSLOG_FORMAT_VERSION}"
                ),
            });
        }

        let body_end = bytes.len() - TRAILER_LEN;
        let body = &bytes[..body_end];
        let trailer = &bytes[body_end..];
        let expected_lo = u64::from_le_bytes([
            trailer[0], trailer[1], trailer[2], trailer[3], trailer[4], trailer[5], trailer[6],
            trailer[7],
        ]);
        let expected_hi = u64::from_le_bytes([
            trailer[8],
            trailer[9],
            trailer[10],
            trailer[11],
            trailer[12],
            trailer[13],
            trailer[14],
            trailer[15],
        ]);
        let (actual_lo, actual_hi) = compute_xxh3_128_halves(body);
        if (expected_lo, expected_hi) != (actual_lo, actual_hi) {
            return Err(RemoteTranslogError::Format {
                reason: "remote translog blob XXH3-128 checksum mismatch".to_owned(),
            });
        }

        let mut cursor = Cursor::new(&body[6..]);
        let primary_term = cursor.read_u64()?;
        let generation = cursor.read_u64()?;
        let record_count = cursor.read_u64()?;
        let remaining = cursor.remaining_len();
        let min_record_count = u64::try_from(remaining / MIN_RECORD_WIRE_BYTES).unwrap_or(0);
        if record_count > min_record_count {
            return Err(RemoteTranslogError::Format {
                reason: format!(
                    "remote translog blob declares {record_count} records but body only has {remaining} bytes"
                ),
            });
        }
        let count = usize::try_from(record_count).map_err(|_| RemoteTranslogError::Format {
            reason: format!("remote translog record count {record_count} overflows usize"),
        })?;
        let mut records = Vec::with_capacity(count);
        for _ in 0..count {
            let seq_no = cursor.read_i64()?;
            let record_term = cursor.read_u64()?;
            let mapping_version = cursor.read_u64()?;
            let op_tag = cursor.read_u8()?;
            let op_kind = RemoteTranslogOpKind::from_wire(op_tag).ok_or_else(|| {
                RemoteTranslogError::Format {
                    reason: format!("invalid remote translog op_kind tag {op_tag}"),
                }
            })?;
            let doc_id_len = cursor.read_u64()?;
            let doc_id_bytes = cursor.read_len_bytes(doc_id_len, "doc_id")?;
            let doc_id = std::str::from_utf8(doc_id_bytes)
                .map_err(|err| RemoteTranslogError::Format {
                    reason: format!("invalid UTF-8 doc_id in remote translog record: {err}"),
                })?
                .to_owned();
            let payload_len = cursor.read_u64()?;
            let payload = cursor.read_len_bytes(payload_len, "payload")?.to_vec();
            records.push(RemoteTranslogRecord {
                seq_no,
                primary_term: record_term,
                mapping_version,
                op_kind,
                doc_id,
                payload,
            });
        }
        if cursor.remaining_len() != 0 {
            return Err(RemoteTranslogError::Format {
                reason: format!(
                    "remote translog blob has {} trailing bytes after {record_count} records",
                    cursor.remaining_len()
                ),
            });
        }
        Ok(Self {
            primary_term,
            generation,
            records,
        })
    }
}

/// Encodes a remote translog blob into the framed `QRT1` format.
#[must_use]
pub fn encode_remote_translog_blob(
    primary_term: u64,
    generation: u64,
    records: Vec<RemoteTranslogRecord>,
) -> Vec<u8> {
    RemoteTranslogBlob {
        primary_term,
        generation,
        records,
    }
    .encode()
}

/// Decodes and verifies a framed `QRT1` remote translog blob.
///
/// # Errors
///
/// Returns [`RemoteTranslogError::Format`] when the blob is malformed or fails checksum
/// verification.
pub fn decode_remote_translog_blob(
    bytes: &[u8],
) -> Result<RemoteTranslogBlob, RemoteTranslogError> {
    RemoteTranslogBlob::decode(bytes)
}

fn record_wire_size(record: &RemoteTranslogRecord) -> usize {
    MIN_RECORD_WIRE_BYTES
        .saturating_add(record.doc_id.len())
        .saturating_add(record.payload.len())
}

struct Cursor<'a> {
    bytes: &'a [u8],
    pos: usize,
}

impl<'a> Cursor<'a> {
    const fn new(bytes: &'a [u8]) -> Self {
        Self { bytes, pos: 0 }
    }

    const fn remaining_len(&self) -> usize {
        self.bytes.len().saturating_sub(self.pos)
    }

    fn read_exact(&mut self, len: usize) -> Result<&'a [u8], RemoteTranslogError> {
        let end = self
            .pos
            .checked_add(len)
            .ok_or_else(|| RemoteTranslogError::Format {
                reason: "remote translog cursor overflow".to_owned(),
            })?;
        if end > self.bytes.len() {
            return Err(RemoteTranslogError::Format {
                reason: format!(
                    "truncated remote translog blob: needed {len} bytes at offset {}, only {} remaining",
                    self.pos,
                    self.remaining_len()
                ),
            });
        }
        let slice = &self.bytes[self.pos..end];
        self.pos = end;
        Ok(slice)
    }

    fn read_u8(&mut self) -> Result<u8, RemoteTranslogError> {
        Ok(self.read_exact(1)?[0])
    }

    fn read_u64(&mut self) -> Result<u64, RemoteTranslogError> {
        let raw = self.read_exact(8)?;
        let mut arr = [0u8; 8];
        arr.copy_from_slice(raw);
        Ok(u64::from_le_bytes(arr))
    }

    fn read_i64(&mut self) -> Result<i64, RemoteTranslogError> {
        let raw = self.read_exact(8)?;
        let mut arr = [0u8; 8];
        arr.copy_from_slice(raw);
        Ok(i64::from_le_bytes(arr))
    }

    fn read_len_bytes(&mut self, len: u64, field: &str) -> Result<&'a [u8], RemoteTranslogError> {
        let len = usize::try_from(len).map_err(|_| RemoteTranslogError::Format {
            reason: format!("remote translog {field} length {len} overflows usize"),
        })?;
        self.read_exact(len)
    }
}

/// Telemetry counters for remote translog uploads.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct RemoteTranslogStats {
    /// Number of remote translog blob `PUT` requests completed.
    pub s3_put_count: u64,
    /// Total remote translog blob bytes uploaded.
    pub total_uploaded_bytes: u64,
    /// Total remote translog operations committed to `root_manifest.pb`.
    pub total_ops_uploaded: u64,
    /// Most recent upload+manifest-commit latency in microseconds.
    pub last_upload_latency_us: u64,
    /// Maximum observed upload+manifest-commit latency in microseconds.
    pub max_upload_latency_us: u64,
    /// Number of synchronous group-commit batches committed (`SyncGroupCommitS3`).
    pub sync_group_commits: u64,
    /// Number of asynchronous archival batches uploaded.
    pub async_batches: u64,
}

/// Acknowledgment returned for each ingested remote translog write.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RemoteTranslogAck {
    /// Assigned shard-local sequence number.
    pub seq_no: i64,
    /// Primary term under which the sequence number was assigned.
    pub primary_term: u64,
    /// Effective durability path used by the uploader.
    pub path: EffectiveRemoteDurabilityPath,
    /// Whether this write was durably committed to S3 + `root_manifest.pb` before returning.
    pub durable: bool,
}

/// Summary of a single remote translog batch flush.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RemoteTranslogFlushResult {
    /// Shard-local WAL generation assigned to this batch.
    pub generation: u64,
    /// Number of operations uploaded and committed.
    pub ops_uploaded: usize,
    /// Encoded blob byte length uploaded.
    pub bytes_uploaded: u64,
    /// Minimum sequence number contained in this batch.
    pub min_seq_no: i64,
    /// Maximum sequence number contained in this batch.
    pub max_seq_no: i64,
}

/// Cold replay output recovered solely from the authoritative root manifest and remote blobs.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct RemoteTranslogReplayResult {
    /// Authoritative primary term from `root_manifest.pb`.
    pub primary_term: u64,
    /// Deduplicated, sequence-number-ordered records with `seq_no > after_seq_no`.
    pub replayed_ops: Vec<RemoteTranslogRecord>,
    /// Minimum replayed sequence number (`-1` when empty).
    pub min_seq_no: i64,
    /// Maximum replayed sequence number (`-1` when empty).
    pub max_seq_no: i64,
    /// Number of remote translog blobs fetched and verified during replay.
    pub blobs_read: usize,
}

/// Error returned by remote translog upload, framing, and replay operations.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum RemoteTranslogError {
    /// Configuration validation failed.
    Config {
        /// Human-readable validation reason.
        reason: String,
    },
    /// Root manifest CAS or decode error.
    Manifest(ManifestError),
    /// Underlying object store operation failed.
    Store(ObjectStoreError),
    /// Framed blob encoding/decoding error.
    Format {
        /// Human-readable format or checksum failure reason.
        reason: String,
    },
    /// Remote blob failed integrity verification against its manifest pointer.
    Corruption {
        /// Object key of the corrupted blob.
        path: String,
        /// Human-readable corruption reason.
        reason: String,
    },
    /// This primary handle has been fenced (`412 Precondition Failed`) and stopped uploading.
    Fenced {
        /// Fenced shard UUID.
        shard_uuid: String,
        /// Stale primary term held by the fenced primary.
        primary_term: u64,
    },
    /// Unexpected internal coordination failure.
    Internal {
        /// Diagnostic description.
        reason: String,
    },
}

impl RemoteTranslogError {
    /// Returns `true` when this error represents a `412` primary fence.
    #[must_use]
    pub fn is_fenced(&self) -> bool {
        match self {
            Self::Fenced { .. } => true,
            Self::Manifest(error) => error.is_fenced(),
            Self::Config { .. }
            | Self::Store(_)
            | Self::Format { .. }
            | Self::Corruption { .. }
            | Self::Internal { .. } => false,
        }
    }

    /// Returns the HTTP-like status code associated with this error, when defined.
    #[must_use]
    pub fn status_code(&self) -> Option<u16> {
        match self {
            Self::Fenced { .. } => Some(412),
            Self::Manifest(error) => error.status_code(),
            Self::Store(error) => Some(error.status_code()),
            Self::Config { .. }
            | Self::Format { .. }
            | Self::Corruption { .. }
            | Self::Internal { .. } => None,
        }
    }
}

impl fmt::Display for RemoteTranslogError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Config { reason } => write!(f, "invalid remote translog config: {reason}"),
            Self::Manifest(error) => error.fmt(f),
            Self::Store(error) => write!(f, "remote translog object store error: {error}"),
            Self::Format { reason } => write!(f, "remote translog format error: {reason}"),
            Self::Corruption { path, reason } => {
                write!(f, "remote translog corruption at '{path}': {reason}")
            }
            Self::Fenced {
                shard_uuid,
                primary_term,
            } => write!(
                f,
                "primary fenced by 412 precondition failed for shard '{shard_uuid}' at term {primary_term}; remote translog upload stopped"
            ),
            Self::Internal { reason } => {
                write!(f, "remote translog internal error: {reason}")
            }
        }
    }
}

impl std::error::Error for RemoteTranslogError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Manifest(error) => Some(error),
            Self::Store(error) => Some(error),
            Self::Config { .. }
            | Self::Format { .. }
            | Self::Corruption { .. }
            | Self::Fenced { .. }
            | Self::Internal { .. } => None,
        }
    }
}

impl From<ManifestError> for RemoteTranslogError {
    fn from(error: ManifestError) -> Self {
        Self::Manifest(error)
    }
}

impl From<ObjectStoreError> for RemoteTranslogError {
    fn from(error: ObjectStoreError) -> Self {
        Self::Store(error)
    }
}

struct PendingBuffered {
    records: Vec<RemoteTranslogRecord>,
    bytes: usize,
}

struct PendingSyncEntry {
    record: RemoteTranslogRecord,
    waiter: oneshot::Sender<Result<(), RemoteTranslogError>>,
}

struct SyncGroupState {
    entries: VecDeque<PendingSyncEntry>,
    bytes: usize,
    leader_active: bool,
}

struct Inner {
    store: Arc<dyn QuorixObjectStore>,
    handle: FencedPrimaryHandle,
    shard_uuid: String,
    config: RemoteTranslogConfig,
    path: EffectiveRemoteDurabilityPath,
    clock: Arc<dyn QuorixClock>,
    next_seq_no: AtomicI64,
    next_generation: AtomicU64,
    stats: Mutex<RemoteTranslogStats>,
    pending: Mutex<PendingBuffered>,
    flush_lock: AsyncMutex<()>,
    sync_state: Mutex<SyncGroupState>,
    group_notify: Notify,
}

impl Inner {
    fn is_fenced(&self) -> bool {
        self.handle.is_fenced()
    }

    fn fenced_error(&self) -> RemoteTranslogError {
        RemoteTranslogError::Fenced {
            shard_uuid: self.shard_uuid.clone(),
            primary_term: self.handle.primary_term(),
        }
    }

    fn ensure_not_fenced(&self) -> Result<(), RemoteTranslogError> {
        if self.is_fenced() {
            Err(self.fenced_error())
        } else {
            Ok(())
        }
    }

    fn allocate_seq_no(&self) -> i64 {
        self.next_seq_no
            .fetch_add(1, Ordering::AcqRel)
            .saturating_add(1)
    }

    fn allocate_generation(&self) -> u64 {
        self.next_generation
            .fetch_add(1, Ordering::AcqRel)
            .saturating_add(1)
    }

    fn update_stats(&self, update: impl FnOnce(&mut RemoteTranslogStats)) {
        let mut guard = lock(&self.stats);
        update(&mut guard);
    }

    fn has_pending(&self) -> bool {
        !lock(&self.pending).records.is_empty()
    }

    async fn flush_buffered(
        &self,
    ) -> Result<Option<RemoteTranslogFlushResult>, RemoteTranslogError> {
        let _flush_guard = self.flush_lock.lock().await;
        self.ensure_not_fenced()?;
        let records = {
            let mut guard = lock(&self.pending);
            let records = std::mem::take(&mut guard.records);
            guard.bytes = 0;
            records
        };
        if records.is_empty() {
            return Ok(None);
        }
        let backup = records.clone();
        match self.upload_batch_locked(records).await {
            Ok(result) => Ok(result),
            Err(error) => {
                if !error.is_fenced() {
                    let mut guard = lock(&self.pending);
                    let mut restored = backup;
                    restored.extend(std::mem::take(&mut guard.records));
                    guard.bytes = restored.iter().map(record_wire_size).sum();
                    guard.records = restored;
                }
                Err(error)
            }
        }
    }

    async fn upload_batch_locked(
        &self,
        records: Vec<RemoteTranslogRecord>,
    ) -> Result<Option<RemoteTranslogFlushResult>, RemoteTranslogError> {
        if records.is_empty() {
            return Ok(None);
        }
        self.ensure_not_fenced()?;
        let primary_term = self.handle.primary_term();
        let generation = self.allocate_generation();
        let min_seq_no = records
            .iter()
            .map(|record| record.seq_no)
            .min()
            .unwrap_or(-1);
        let max_seq_no = records
            .iter()
            .map(|record| record.seq_no)
            .max()
            .unwrap_or(-1);
        let ops_uploaded = records.len();
        let blob = RemoteTranslogBlob {
            primary_term,
            generation,
            records,
        };
        let encoded = blob.encode();
        let pointer = RemoteTranslogPointer::from_bytes(
            &self.shard_uuid,
            primary_term,
            generation,
            min_seq_no,
            max_seq_no,
            &encoded,
        );
        let object_key = pointer.object_key.clone();
        let started = Instant::now();
        self.store
            .put_bytes(&object_key, encoded, PutCasMode::CreateOnly)
            .await?;
        let bytes_uploaded = pointer.length_bytes;
        self.update_stats(|stats| {
            stats.s3_put_count = stats.s3_put_count.saturating_add(1);
            stats.total_uploaded_bytes = stats.total_uploaded_bytes.saturating_add(bytes_uploaded);
        });

        let lease = self.handle.lease();
        let mut next = lease.manifest.clone();
        next.translogs.push(pointer);
        if max_seq_no > next.max_seq_no {
            next.max_seq_no = max_seq_no;
        }
        next.updated_at_ms = self.clock.now_unix_ms();
        self.handle.commit_manifest(&next).await?;

        let latency_us = u64::try_from(started.elapsed().as_micros()).unwrap_or(u64::MAX);
        let ops_uploaded_u64 = u64::try_from(ops_uploaded).unwrap_or(u64::MAX);
        self.update_stats(|stats| {
            stats.total_ops_uploaded = stats.total_ops_uploaded.saturating_add(ops_uploaded_u64);
            stats.last_upload_latency_us = latency_us;
            if latency_us > stats.max_upload_latency_us {
                stats.max_upload_latency_us = latency_us;
            }
            match self.path {
                EffectiveRemoteDurabilityPath::SyncGroupCommitS3 => {
                    stats.sync_group_commits = stats.sync_group_commits.saturating_add(1);
                }
                EffectiveRemoteDurabilityPath::LocalQuorumAndAsyncArchive
                | EffectiveRemoteDurabilityPath::AsyncBatchUpload => {
                    stats.async_batches = stats.async_batches.saturating_add(1);
                }
            }
        });

        Ok(Some(RemoteTranslogFlushResult {
            generation,
            ops_uploaded,
            bytes_uploaded,
            min_seq_no,
            max_seq_no,
        }))
    }

    async fn wait_for_sync_group_window(&self) {
        let deadline = tokio::time::Instant::now()
            + Duration::from_millis(self.config.sync_group_commit_window_ms);
        loop {
            let threshold_reached = {
                let guard = lock(&self.sync_state);
                guard.entries.len() >= SYNC_GROUP_COMMIT_MAX_RECORDS
                    || guard.bytes >= self.config.async_batch_max_bytes
            };
            if threshold_reached {
                return;
            }
            if tokio::time::Instant::now() >= deadline {
                return;
            }
            tokio::select! {
                () = tokio::time::sleep_until(deadline) => return,
                () = self.group_notify.notified() => {}
            }
        }
    }

    async fn run_group_leader(&self) {
        loop {
            if self.is_fenced() {
                let error = self.fenced_error();
                let drained = {
                    let mut guard = lock(&self.sync_state);
                    guard.leader_active = false;
                    guard.bytes = 0;
                    std::mem::take(&mut guard.entries)
                };
                for entry in drained {
                    let _ = entry.waiter.send(Err(error.clone()));
                }
                return;
            }
            self.wait_for_sync_group_window().await;
            let entries: Vec<PendingSyncEntry> = {
                let mut guard = lock(&self.sync_state);
                guard.bytes = 0;
                guard.entries.drain(..).collect()
            };
            if entries.is_empty() {
                let mut guard = lock(&self.sync_state);
                if guard.entries.is_empty() {
                    guard.leader_active = false;
                    return;
                }
                continue;
            }
            let records: Vec<RemoteTranslogRecord> =
                entries.iter().map(|entry| entry.record.clone()).collect();
            let outcome = {
                let _flush_guard = self.flush_lock.lock().await;
                self.upload_batch_locked(records).await
            };
            let result = match outcome {
                Ok(_) => Ok(()),
                Err(error) => Err(error),
            };
            for entry in entries {
                let _ = entry.waiter.send(result.clone());
            }
            if let Err(error) = &result
                && error.is_fenced()
            {
                let remaining = {
                    let mut guard = lock(&self.sync_state);
                    guard.bytes = 0;
                    guard.leader_active = false;
                    guard.entries.drain(..).collect::<Vec<_>>()
                };
                for entry in remaining {
                    let _ = entry.waiter.send(Err(error.clone()));
                }
                return;
            }
            let done = {
                let mut guard = lock(&self.sync_state);
                if guard.entries.is_empty() {
                    guard.leader_active = false;
                    true
                } else {
                    false
                }
            };
            if done {
                return;
            }
        }
    }

    async fn append_sync_records(
        &self,
        records: Vec<RemoteTranslogRecord>,
    ) -> Vec<Result<(), RemoteTranslogError>> {
        let mut receivers = Vec::with_capacity(records.len());
        let mut is_leader = false;
        let threshold_reached;
        {
            let mut guard = lock(&self.sync_state);
            for record in records {
                let bytes = record_wire_size(&record);
                let (waiter_tx, waiter_rx) = oneshot::channel();
                guard.entries.push_back(PendingSyncEntry {
                    record,
                    waiter: waiter_tx,
                });
                guard.bytes = guard.bytes.saturating_add(bytes);
                receivers.push(waiter_rx);
            }
            threshold_reached = guard.entries.len() >= SYNC_GROUP_COMMIT_MAX_RECORDS
                || guard.bytes >= self.config.async_batch_max_bytes;
            if !guard.leader_active {
                guard.leader_active = true;
                is_leader = true;
            }
        }
        if threshold_reached {
            self.group_notify.notify_one();
        }
        if is_leader {
            self.run_group_leader().await;
        }
        let mut results = Vec::with_capacity(receivers.len());
        for receiver in receivers {
            match receiver.await {
                Ok(result) => results.push(result),
                Err(_) => results.push(Err(RemoteTranslogError::Internal {
                    reason: "group-commit waiter channel closed before commit".to_owned(),
                })),
            }
        }
        results
    }
}

/// Remote translog uploader managing framed S3 blob uploads, manifest pointer CAS commits,
/// group-commit coalescing, background batching, and upload telemetry.
pub struct RemoteTranslogUploader {
    inner: Arc<Inner>,
    background: Option<AbortHandle>,
}

impl fmt::Debug for RemoteTranslogUploader {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("RemoteTranslogUploader")
            .field("shard_uuid", &self.inner.shard_uuid)
            .field("path", &self.inner.path)
            .field("config", &self.inner.config)
            .field("stats", &self.stats())
            .finish_non_exhaustive()
    }
}

impl RemoteTranslogUploader {
    /// Creates an uploader using `store`, `handle`, and a validated `config` with the system
    /// clock.
    ///
    /// # Errors
    ///
    /// Returns [`RemoteTranslogError::Config`] when `config` is outside supported ranges.
    pub fn new(
        store: Arc<dyn QuorixObjectStore>,
        handle: FencedPrimaryHandle,
        config: RemoteTranslogConfig,
    ) -> Result<Self, RemoteTranslogError> {
        Self::with_clock(store, handle, config, Arc::new(SystemClock::new()))
    }

    /// Creates an uploader deriving the object store from the handle's manifest manager.
    ///
    /// # Errors
    ///
    /// Returns [`RemoteTranslogError::Config`] when `config` is outside supported ranges.
    pub fn from_handle(
        handle: FencedPrimaryHandle,
        config: RemoteTranslogConfig,
    ) -> Result<Self, RemoteTranslogError> {
        let store = Arc::clone(handle.manager().store());
        Self::new(store, handle, config)
    }

    /// Creates an uploader with an injected [`QuorixClock`].
    ///
    /// # Errors
    ///
    /// Returns [`RemoteTranslogError::Config`] when `config` is outside supported ranges.
    pub fn with_clock(
        store: Arc<dyn QuorixObjectStore>,
        handle: FencedPrimaryHandle,
        config: RemoteTranslogConfig,
        clock: Arc<dyn QuorixClock>,
    ) -> Result<Self, RemoteTranslogError> {
        config.validate()?;
        let path = config.effective_path();
        let shard_uuid = handle.shard_uuid();
        let lease = handle.lease();
        let initial_seq_no = lease.manifest.max_seq_no;
        let max_generation = lease
            .manifest
            .translogs
            .iter()
            .map(|pointer| pointer.generation)
            .max()
            .unwrap_or(0);
        let inner = Arc::new(Inner {
            store,
            handle,
            shard_uuid,
            config,
            path,
            clock,
            next_seq_no: AtomicI64::new(initial_seq_no),
            next_generation: AtomicU64::new(max_generation),
            stats: Mutex::new(RemoteTranslogStats::default()),
            pending: Mutex::new(PendingBuffered {
                records: Vec::new(),
                bytes: 0,
            }),
            flush_lock: AsyncMutex::new(()),
            sync_state: Mutex::new(SyncGroupState {
                entries: VecDeque::new(),
                bytes: 0,
                leader_active: false,
            }),
            group_notify: Notify::new(),
        });
        let background = if path == EffectiveRemoteDurabilityPath::SyncGroupCommitS3 {
            None
        } else {
            spawn_background_flusher(&inner)
        };
        Ok(Self { inner, background })
    }

    /// Returns the effective remote durability path.
    #[must_use]
    pub fn effective_path(&self) -> EffectiveRemoteDurabilityPath {
        self.inner.path
    }

    /// Returns the uploader's configuration.
    #[must_use]
    pub fn config(&self) -> &RemoteTranslogConfig {
        &self.inner.config
    }

    /// Returns the shard UUID owned by this uploader.
    #[must_use]
    pub fn shard_uuid(&self) -> &str {
        &self.inner.shard_uuid
    }

    /// Returns `true` once the backing primary handle has been fenced by a `412` CAS conflict.
    #[must_use]
    pub fn is_fenced(&self) -> bool {
        self.inner.is_fenced()
    }

    /// Returns a snapshot of remote translog upload telemetry.
    #[must_use]
    pub fn stats(&self) -> RemoteTranslogStats {
        *lock(&self.inner.stats)
    }

    /// Appends a single operation to the remote translog.
    ///
    /// On [`SyncGroupCommitS3`](EffectiveRemoteDurabilityPath::SyncGroupCommitS3), this awaits
    /// the synchronous group-commit S3 PUT and `root_manifest.pb` CAS commit before returning.
    /// On buffered paths, it returns immediately after local buffering unless the batch byte
    /// threshold is reached.
    ///
    /// # Errors
    ///
    /// Returns [`RemoteTranslogError`] on validation failure, fence (`412`), object store
    /// failure, or manifest CAS failure.
    pub async fn append(
        &self,
        op: BulkWalOpInput,
        mapping_version: u64,
    ) -> Result<RemoteTranslogAck, RemoteTranslogError> {
        let mut acks = self.append_ops(vec![op], mapping_version).await?;
        acks.pop().ok_or_else(|| RemoteTranslogError::Internal {
            reason: "append_ops returned no acknowledgment for a single operation".to_owned(),
        })
    }

    /// Appends a batch of operations to the remote translog.
    ///
    /// # Errors
    ///
    /// Returns [`RemoteTranslogError`] on validation failure, fence (`412`), object store
    /// failure, or manifest CAS failure.
    pub async fn append_ops(
        &self,
        ops: Vec<BulkWalOpInput>,
        mapping_version: u64,
    ) -> Result<Vec<RemoteTranslogAck>, RemoteTranslogError> {
        self.inner.ensure_not_fenced()?;
        if ops.is_empty() {
            return Ok(Vec::new());
        }
        let primary_term = self.inner.handle.primary_term();
        let path = self.inner.path;
        let mut records = Vec::with_capacity(ops.len());
        let mut acks = Vec::with_capacity(ops.len());
        for op in ops {
            let seq_no = self.inner.allocate_seq_no();
            records.push(RemoteTranslogRecord {
                seq_no,
                primary_term,
                mapping_version,
                op_kind: RemoteTranslogOpKind::from(op.kind),
                doc_id: op.doc_id,
                payload: op.source,
            });
            acks.push(RemoteTranslogAck {
                seq_no,
                primary_term,
                path,
                durable: false,
            });
        }

        match path {
            EffectiveRemoteDurabilityPath::SyncGroupCommitS3 => {
                let results = self.inner.append_sync_records(records).await;
                let mut first_error = None;
                for (ack, result) in acks.iter_mut().zip(results) {
                    match result {
                        Ok(()) => ack.durable = true,
                        Err(error) => {
                            if first_error.is_none() {
                                first_error = Some(error);
                            }
                        }
                    }
                }
                if let Some(error) = first_error {
                    return Err(error);
                }
                Ok(acks)
            }
            EffectiveRemoteDurabilityPath::LocalQuorumAndAsyncArchive
            | EffectiveRemoteDurabilityPath::AsyncBatchUpload => {
                let added_bytes: usize = records.iter().map(record_wire_size).sum();
                let threshold_reached = {
                    let mut guard = lock(&self.inner.pending);
                    guard.records.extend(records);
                    guard.bytes = guard.bytes.saturating_add(added_bytes);
                    guard.bytes >= self.inner.config.async_batch_max_bytes
                };
                if threshold_reached {
                    self.inner.flush_buffered().await?;
                    for ack in &mut acks {
                        ack.durable = true;
                    }
                }
                Ok(acks)
            }
        }
    }

    /// Flushes all buffered remote translog records into a single framed blob, uploading it with
    /// `CreateOnly` and committing the new pointer to `root_manifest.pb` via `If-Match` CAS.
    ///
    /// Returns `Ok(None)` when no records are pending.
    ///
    /// # Errors
    ///
    /// Returns [`RemoteTranslogError`] on fence (`412`), object store failure, or manifest CAS
    /// failure.
    pub async fn flush(&self) -> Result<Option<RemoteTranslogFlushResult>, RemoteTranslogError> {
        self.inner.flush_buffered().await
    }

    /// Returns `true` once the background archiver has stopped because this primary is fenced.
    #[must_use]
    pub fn background_archiver_active(&self) -> bool {
        self.background
            .as_ref()
            .is_some_and(|handle| !handle.is_finished())
    }
}

impl Drop for RemoteTranslogUploader {
    fn drop(&mut self) {
        if let Some(handle) = self.background.take() {
            handle.abort();
        }
    }
}

fn spawn_background_flusher(inner: &Arc<Inner>) -> Option<AbortHandle> {
    let runtime = tokio::runtime::Handle::try_current().ok()?;
    let period = Duration::from_millis(inner.config.async_batch_interval_ms);
    let inner = Arc::clone(inner);
    let join_handle = runtime.spawn(async move {
        let start = tokio::time::Instant::now() + period;
        let mut interval = tokio::time::interval_at(start, period);
        interval.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Delay);
        loop {
            interval.tick().await;
            if inner.is_fenced() {
                return;
            }
            if inner.has_pending() {
                let _ = inner.flush_buffered().await;
                if inner.is_fenced() {
                    return;
                }
            }
        }
    });
    Some(join_handle.abort_handle())
}

/// Cold-replays remote translogs from the authoritative `root_manifest.pb` and remote blobs.
///
/// Loads `root_manifest.pb`, fetches every [`RemoteTranslogPointer`] with
/// `max_seq_no > after_seq_no` in generation order, verifies its byte length and `XXH3-128`
/// checksum against the manifest pointer (failing loudly on corruption), decodes the framed
/// blobs, and deduplicates/orders records by `seq_no`.
///
/// # Errors
///
/// Returns [`RemoteTranslogError::Corruption`] when a fetched blob fails length/`XXH3-128`
/// verification or cannot be decoded, plus manifest/store errors.
pub async fn replay_remote_translogs(
    store: &dyn QuorixObjectStore,
    shard_uuid: &str,
    after_seq_no: i64,
) -> Result<RemoteTranslogReplayResult, RemoteTranslogError> {
    let root_key = root_manifest_key(shard_uuid);
    let (manifest_bytes, _meta) = store.get_bytes(&root_key).await?;
    let manifest = RemoteRootManifest::decode_pb(&manifest_bytes)
        .map_err(|error| RemoteTranslogError::Manifest(ManifestError::Decode(error)))?;
    if manifest.shard_uuid != shard_uuid {
        return Err(RemoteTranslogError::Format {
            reason: format!(
                "root manifest at '{root_key}' belongs to shard '{}' instead of '{shard_uuid}'",
                manifest.shard_uuid
            ),
        });
    }

    let mut pointers: Vec<&RemoteTranslogPointer> = manifest
        .translogs
        .iter()
        .filter(|pointer| pointer.max_seq_no > after_seq_no)
        .collect();
    pointers.sort_by_key(|pointer| (pointer.generation, pointer.primary_term));
    let blobs_read = pointers.len();
    let mut records_by_seq: BTreeMap<i64, RemoteTranslogRecord> = BTreeMap::new();

    for pointer in pointers {
        let (blob_bytes, _) = store.get_bytes(&pointer.object_key).await?;
        let actual_len = u64::try_from(blob_bytes.len()).unwrap_or(u64::MAX);
        if actual_len != pointer.length_bytes {
            return Err(RemoteTranslogError::Corruption {
                path: pointer.object_key.clone(),
                reason: format!(
                    "remote translog blob length mismatch: manifest pointer declares {} bytes, actual {} bytes",
                    pointer.length_bytes,
                    blob_bytes.len()
                ),
            });
        }
        if compute_xxh3_128_halves(&blob_bytes) != pointer.checksum() {
            return Err(RemoteTranslogError::Corruption {
                path: pointer.object_key.clone(),
                reason: "remote translog blob failed XXH3-128 checksum verification against manifest pointer".to_owned(),
            });
        }
        let blob = RemoteTranslogBlob::decode(&blob_bytes).map_err(|error| match error {
            RemoteTranslogError::Format { reason } => RemoteTranslogError::Corruption {
                path: pointer.object_key.clone(),
                reason: format!(
                    "failed to decode remote translog blob '{}': {reason}",
                    pointer.object_key
                ),
            },
            other => other,
        })?;
        if blob.primary_term != pointer.primary_term || blob.generation != pointer.generation {
            return Err(RemoteTranslogError::Corruption {
                path: pointer.object_key.clone(),
                reason: format!(
                    "remote translog blob header (term {}, generation {}) does not match manifest pointer (term {}, generation {})",
                    blob.primary_term, blob.generation, pointer.primary_term, pointer.generation
                ),
            });
        }
        for record in blob.records {
            if record.seq_no > after_seq_no {
                records_by_seq.insert(record.seq_no, record);
            }
        }
    }

    let replayed_ops: Vec<RemoteTranslogRecord> = records_by_seq.into_values().collect();
    let min_seq_no = replayed_ops.first().map_or(-1, |record| record.seq_no);
    let max_seq_no = replayed_ops.last().map_or(-1, |record| record.seq_no);
    Ok(RemoteTranslogReplayResult {
        primary_term: manifest.primary_term,
        replayed_ops,
        min_seq_no,
        max_seq_no,
        blobs_read,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn durability_matrix_resolves_all_three_cells_and_validates_ranges() {
        let sync = RemoteTranslogConfig::new(TranslogDurabilityMode::Request, 0);
        assert_eq!(
            sync.effective_path(),
            EffectiveRemoteDurabilityPath::SyncGroupCommitS3
        );
        assert!(sync.validate().is_ok());

        let local_quorum = RemoteTranslogConfig::new(TranslogDurabilityMode::Request, 1);
        assert_eq!(
            local_quorum.effective_path(),
            EffectiveRemoteDurabilityPath::LocalQuorumAndAsyncArchive
        );
        assert!(local_quorum.validate().is_ok());

        let async_path = RemoteTranslogConfig::new(TranslogDurabilityMode::Async, 0);
        assert_eq!(
            async_path.effective_path(),
            EffectiveRemoteDurabilityPath::AsyncBatchUpload
        );
        assert!(async_path.validate().is_ok());

        let express = sync.clone().with_express_one_zone(true);
        assert_eq!(express.sync_group_commit_window_ms, 3);
        assert!(express.validate().is_ok());
        let express_invalid = express.clone().with_sync_group_commit_window_ms(6);
        assert!(express_invalid.validate().is_err());
        let standard_invalid = sync.with_sync_group_commit_window_ms(4);
        assert!(standard_invalid.validate().is_err());
        let interval_invalid = RemoteTranslogConfig::default().with_async_batch_interval_ms(49);
        assert!(interval_invalid.validate().is_err());
    }

    #[test]
    fn framed_blob_round_trips_and_embedded_checksum_rejects_corruption() {
        let records = vec![
            RemoteTranslogRecord {
                seq_no: 5,
                primary_term: 2,
                mapping_version: 3,
                op_kind: RemoteTranslogOpKind::Index,
                doc_id: "doc-a".to_owned(),
                payload: b"{\"a\":1}".to_vec(),
            },
            RemoteTranslogRecord {
                seq_no: 6,
                primary_term: 2,
                mapping_version: 3,
                op_kind: RemoteTranslogOpKind::Delete,
                doc_id: "doc-b".to_owned(),
                payload: Vec::new(),
            },
        ];
        let blob = RemoteTranslogBlob {
            primary_term: 2,
            generation: 4,
            records,
        };
        let encoded = blob.encode();
        assert_eq!(&encoded[0..4], &REMOTE_TRANSLOG_MAGIC);
        let decoded = RemoteTranslogBlob::decode(&encoded).expect("decode framed blob");
        assert_eq!(decoded, blob);

        let mut corrupted = encoded.clone();
        let middle = corrupted.len() / 2;
        corrupted[middle] ^= 0xff;
        let error = RemoteTranslogBlob::decode(&corrupted).expect_err("checksum must reject");
        assert!(matches!(error, RemoteTranslogError::Format { .. }));
        assert!(error.to_string().contains("XXH3-128"));

        let mut truncated = encoded;
        truncated.pop();
        assert!(RemoteTranslogBlob::decode(&truncated).is_err());
    }
}
