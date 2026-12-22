//! Remote root manifest CAS fencing and term-scoped blob GC.
//!
//! Stores the authoritative shard root manifest at `shards/<shard_uuid>/root_manifest.pb` and
//! fences zombie primaries with `If-Match` CAS (`412 Precondition Failed`). Term-scoped segment
//! and translog blobs live under `shards/<shard_uuid>/terms/<primary_term:016x>/...` and are
//! garbage collected only for superseded terms while respecting active manifest references.
//!
//! Strictly 100% safe Rust (`#![deny(unsafe_code)]`).

use std::borrow::Borrow;
use std::collections::{BTreeSet, VecDeque};
use std::error::Error;
use std::fmt;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, MutexGuard};

use prost::Message;
use quorix_storage::{ObjectStoreError, PutCasMode, QuorixObjectStore};
use xxhash_rust::xxh3::xxh3_128;

/// Canonical filename of the authoritative shard root manifest object.
pub const ROOT_MANIFEST_FILE_NAME: &str = "root_manifest.pb";
/// Root key prefix holding one directory per shard.
pub const SHARDS_KEY_PREFIX: &str = "shards";
/// Term-scoped directory holding immutable segment blobs.
pub const SEGMENTS_DIR_NAME: &str = "segments";
/// Term-scoped directory holding translog WAL blobs.
pub const TRANSLOG_DIR_NAME: &str = "translog";
/// Upper bound on accepted `root_manifest.pb` encoded byte length (16 MiB).
pub const MAX_REMOTE_MANIFEST_BYTES: usize = 16 * 1024 * 1024;

const TERM_HEX_LEN: usize = 16;

fn lock<T>(mutex: &Mutex<T>) -> MutexGuard<'_, T> {
    mutex
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
}

/// Formats the canonical root manifest object key `shards/<shard_uuid>/root_manifest.pb`.
#[must_use]
pub fn root_manifest_key(shard_uuid: &str) -> String {
    format!("{SHARDS_KEY_PREFIX}/{shard_uuid}/{ROOT_MANIFEST_FILE_NAME}")
}

/// Formats the canonical term-scoped prefix `shards/<shard_uuid>/terms/`.
#[must_use]
pub fn terms_prefix(shard_uuid: &str) -> String {
    format!("{SHARDS_KEY_PREFIX}/{shard_uuid}/terms/")
}

/// Formats the canonical term-scoped segment blob key.
#[must_use]
pub fn segment_object_key(shard_uuid: &str, primary_term: u64, file_name: &str) -> String {
    format!(
        "{SHARDS_KEY_PREFIX}/{shard_uuid}/terms/{primary_term:016x}/{SEGMENTS_DIR_NAME}/{file_name}"
    )
}

/// Formats the canonical term-scoped translog WAL blob key.
#[must_use]
pub fn translog_object_key(shard_uuid: &str, primary_term: u64, generation: u64) -> String {
    format!(
        "{SHARDS_KEY_PREFIX}/{shard_uuid}/terms/{primary_term:016x}/{TRANSLOG_DIR_NAME}/{generation:016x}.qwal"
    )
}

/// Computes `XXH3-128` over `data` and returns its `(low64, high64)` halves.
#[must_use]
pub fn compute_xxh3_128_halves(data: &[u8]) -> (u64, u64) {
    let digest = xxh3_128(data);
    (digest as u64, (digest >> 64) as u64)
}

fn validate_shard_uuid_str(shard_uuid: &str) -> Result<(), ManifestValidationError> {
    if shard_uuid.is_empty() {
        return Err(ManifestValidationError::new("shard_uuid must not be empty"));
    }
    if shard_uuid == "."
        || shard_uuid == ".."
        || !shard_uuid
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || b == b'-' || b == b'_')
    {
        return Err(ManifestValidationError::new(format!(
            "shard_uuid '{shard_uuid}' is not a safe single path segment"
        )));
    }
    Ok(())
}

fn validate_single_file_name(file_name: &str) -> Result<(), ManifestValidationError> {
    if file_name.is_empty()
        || file_name == "."
        || file_name == ".."
        || file_name.contains('/')
        || file_name.contains('\\')
        || file_name.bytes().any(|b| b == 0 || b.is_ascii_control())
    {
        return Err(ManifestValidationError::new(format!(
            "file_name '{file_name}' is not a safe single filename"
        )));
    }
    Ok(())
}

/// Structural validation error for a [`RemoteRootManifest`] or shard object key.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ManifestValidationError {
    /// Human-readable validation failure reason.
    pub reason: String,
}

impl ManifestValidationError {
    /// Creates a validation error with the supplied reason.
    #[must_use]
    pub fn new(reason: impl Into<String>) -> Self {
        Self {
            reason: reason.into(),
        }
    }
}

impl fmt::Display for ManifestValidationError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.reason)
    }
}

impl Error for ManifestValidationError {}

/// Error returned when decoding or validating `root_manifest.pb` Protobuf bytes.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ManifestDecodeError {
    /// Encoded payload exceeded [`MAX_REMOTE_MANIFEST_BYTES`].
    TooLarge {
        /// Actual encoded byte length.
        len: usize,
        /// Configured maximum byte length.
        max: usize,
    },
    /// Protobuf wire decoding failed.
    Protobuf(String),
    /// Decoded manifest failed structural validation.
    Validation(ManifestValidationError),
}

impl fmt::Display for ManifestDecodeError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::TooLarge { len, max } => {
                write!(
                    f,
                    "root manifest payload too large: {len} bytes > {max} bytes"
                )
            }
            Self::Protobuf(message) => write!(f, "invalid root manifest protobuf: {message}"),
            Self::Validation(error) => write!(f, "invalid root manifest: {error}"),
        }
    }
}

impl Error for ManifestDecodeError {
    fn source(&self) -> Option<&(dyn Error + 'static)> {
        match self {
            Self::Validation(error) => Some(error),
            Self::TooLarge { .. } | Self::Protobuf(_) => None,
        }
    }
}

/// Error returned by remote manifest CAS operations and term GC.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ManifestError {
    /// The supplied `If-Match` entity tag was stale (`412 Precondition Failed`).
    FencedByPreconditionFailed {
        /// Shard whose root manifest rejected the stale write.
        shard_uuid: String,
        /// Stale entity tag used by the fenced primary.
        stale_etag: String,
        /// Primary term held by the fenced primary.
        primary_term: u64,
    },
    /// Root manifest Protobuf decoding or validation failed.
    Decode(ManifestDecodeError),
    /// Root manifest semantic validation failed.
    Validation(ManifestValidationError),
    /// Stored root manifest object did not expose an entity tag.
    MissingEtag {
        /// Object key lacking an entity tag.
        path: String,
    },
    /// Incrementing `primary_term` would overflow `u64`.
    TermOverflow {
        /// Shard whose term could not be incremented.
        shard_uuid: String,
        /// Current primary term before overflow.
        primary_term: u64,
    },
    /// Underlying object store operation failed.
    Store(ObjectStoreError),
}

/// Alias exposing fence-specific naming for [`ManifestError::FencedByPreconditionFailed`].
pub type ManifestFenceError = ManifestError;

impl ManifestError {
    /// Returns `true` when this error represents a `412` CAS fence.
    #[must_use]
    pub fn is_fenced(&self) -> bool {
        matches!(self, Self::FencedByPreconditionFailed { .. })
    }

    /// Returns the HTTP-like status code associated with this error, when defined.
    #[must_use]
    pub fn status_code(&self) -> Option<u16> {
        match self {
            Self::FencedByPreconditionFailed { .. } => Some(412),
            Self::Store(error) => Some(error.status_code()),
            Self::Decode(_)
            | Self::Validation(_)
            | Self::MissingEtag { .. }
            | Self::TermOverflow { .. } => None,
        }
    }
}

impl fmt::Display for ManifestError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::FencedByPreconditionFailed {
                shard_uuid,
                stale_etag,
                primary_term,
            } => write!(
                f,
                "primary fenced by 412 precondition failed for shard '{shard_uuid}' at term {primary_term} with stale e_tag '{stale_etag}'"
            ),
            Self::Decode(error) => error.fmt(f),
            Self::Validation(error) => error.fmt(f),
            Self::MissingEtag { path } => {
                write!(f, "root manifest object '{path}' has no entity tag")
            }
            Self::TermOverflow {
                shard_uuid,
                primary_term,
            } => write!(
                f,
                "primary_term overflow for shard '{shard_uuid}' at term {primary_term}"
            ),
            Self::Store(error) => write!(f, "object store error: {error}"),
        }
    }
}

impl Error for ManifestError {
    fn source(&self) -> Option<&(dyn Error + 'static)> {
        match self {
            Self::Decode(error) => Some(error),
            Self::Validation(error) => Some(error),
            Self::Store(error) => Some(error),
            Self::FencedByPreconditionFailed { .. }
            | Self::MissingEtag { .. }
            | Self::TermOverflow { .. } => None,
        }
    }
}

impl From<ManifestValidationError> for ManifestError {
    fn from(error: ManifestValidationError) -> Self {
        Self::Validation(error)
    }
}

impl From<ManifestDecodeError> for ManifestError {
    fn from(error: ManifestDecodeError) -> Self {
        Self::Decode(error)
    }
}

impl From<ObjectStoreError> for ManifestError {
    fn from(error: ObjectStoreError) -> Self {
        Self::Store(error)
    }
}

/// Protobuf reference to a term-scoped immutable remote segment blob.
#[derive(Clone, PartialEq, Eq, Message)]
pub struct RemoteSegmentEntry {
    /// Canonical object key `shards/<shard_uuid>/terms/<term:016x>/segments/<file_name>`.
    #[prost(string, tag = "1")]
    pub object_key: String,
    /// Immutable segment filename.
    #[prost(string, tag = "2")]
    pub file_name: String,
    /// Blob payload length in bytes.
    #[prost(uint64, tag = "3")]
    pub length_bytes: u64,
    /// Low 64 bits of the blob's `XXH3-128` checksum.
    #[prost(uint64, tag = "4")]
    pub xxh3_128_lo: u64,
    /// High 64 bits of the blob's `XXH3-128` checksum.
    #[prost(uint64, tag = "5")]
    pub xxh3_128_hi: u64,
    /// Primary term that created this segment blob.
    #[prost(uint64, tag = "6")]
    pub primary_term: u64,
    /// Shard-local segment generation number.
    #[prost(uint64, tag = "7")]
    pub segment_gen: u64,
}

impl RemoteSegmentEntry {
    /// Builds a canonical segment entry and computes its length and `XXH3-128` halves.
    #[must_use]
    pub fn from_bytes(
        shard_uuid: &str,
        primary_term: u64,
        segment_gen: u64,
        file_name: impl Into<String>,
        data: &[u8],
    ) -> Self {
        let file_name = file_name.into();
        let object_key = segment_object_key(shard_uuid, primary_term, &file_name);
        let (xxh3_128_lo, xxh3_128_hi) = compute_xxh3_128_halves(data);
        Self {
            object_key,
            file_name,
            length_bytes: data.len() as u64,
            xxh3_128_lo,
            xxh3_128_hi,
            primary_term,
            segment_gen,
        }
    }

    /// Returns the recorded `(low64, high64)` `XXH3-128` checksum halves.
    #[must_use]
    pub fn checksum(&self) -> (u64, u64) {
        (self.xxh3_128_lo, self.xxh3_128_hi)
    }

    /// Verifies a fetched blob's byte length and `XXH3-128` checksum against this entry.
    #[must_use]
    pub fn verify_blob(&self, data: &[u8]) -> bool {
        data.len() as u64 == self.length_bytes && compute_xxh3_128_halves(data) == self.checksum()
    }
}

/// Protobuf pointer to a term-scoped remote translog WAL blob.
#[derive(Clone, PartialEq, Eq, Message)]
pub struct RemoteTranslogPointer {
    /// Canonical object key `shards/<shard_uuid>/terms/<term:016x>/translog/<gen:016x>.qwal`.
    #[prost(string, tag = "1")]
    pub object_key: String,
    /// Shard-local WAL generation number.
    #[prost(uint64, tag = "2")]
    pub generation: u64,
    /// Minimum sequence number contained in this translog blob (`-1` if empty).
    #[prost(int64, tag = "3")]
    pub min_seq_no: i64,
    /// Maximum sequence number contained in this translog blob (`-1` if empty).
    #[prost(int64, tag = "4")]
    pub max_seq_no: i64,
    /// Primary term that created this translog blob.
    #[prost(uint64, tag = "5")]
    pub primary_term: u64,
    /// Blob payload length in bytes.
    #[prost(uint64, tag = "6")]
    pub length_bytes: u64,
    /// Low 64 bits of the blob's `XXH3-128` checksum.
    #[prost(uint64, tag = "7")]
    pub xxh3_128_lo: u64,
    /// High 64 bits of the blob's `XXH3-128` checksum.
    #[prost(uint64, tag = "8")]
    pub xxh3_128_hi: u64,
}

impl RemoteTranslogPointer {
    /// Builds a canonical translog pointer and computes its length and `XXH3-128` halves.
    #[must_use]
    pub fn from_bytes(
        shard_uuid: &str,
        primary_term: u64,
        generation: u64,
        min_seq_no: i64,
        max_seq_no: i64,
        data: &[u8],
    ) -> Self {
        let object_key = translog_object_key(shard_uuid, primary_term, generation);
        let (xxh3_128_lo, xxh3_128_hi) = compute_xxh3_128_halves(data);
        Self {
            object_key,
            generation,
            min_seq_no,
            max_seq_no,
            primary_term,
            length_bytes: data.len() as u64,
            xxh3_128_lo,
            xxh3_128_hi,
        }
    }

    /// Returns the recorded `(low64, high64)` `XXH3-128` checksum halves.
    #[must_use]
    pub fn checksum(&self) -> (u64, u64) {
        (self.xxh3_128_lo, self.xxh3_128_hi)
    }

    /// Verifies a fetched blob's byte length and `XXH3-128` checksum against this pointer.
    #[must_use]
    pub fn verify_blob(&self, data: &[u8]) -> bool {
        data.len() as u64 == self.length_bytes && compute_xxh3_128_halves(data) == self.checksum()
    }
}

/// Protobuf root manifest stored at `shards/<shard_uuid>/root_manifest.pb`.
#[derive(Clone, PartialEq, Eq, Message)]
pub struct RemoteRootManifest {
    /// Shard UUID owning this manifest.
    #[prost(string, tag = "1")]
    pub shard_uuid: String,
    /// Authoritative primary term (`If-Match` fencing generation).
    #[prost(uint64, tag = "2")]
    pub primary_term: u64,
    /// Latest committed shard-local segment generation.
    #[prost(uint64, tag = "3")]
    pub segment_gen: u64,
    /// Highest durable sequence number (`-1` before any writes).
    #[prost(int64, tag = "4")]
    pub max_seq_no: i64,
    /// Applied cluster mapping version.
    #[prost(uint64, tag = "5")]
    pub mapping_version: u64,
    /// Node identifier currently holding the primary writer role.
    #[prost(string, tag = "6")]
    pub writer_node_id: String,
    /// Active term-scoped segment blobs referenced by this manifest.
    #[prost(message, repeated, tag = "7")]
    pub segments: Vec<RemoteSegmentEntry>,
    /// Active term-scoped translog WAL blobs referenced by this manifest.
    #[prost(message, repeated, tag = "8")]
    pub translogs: Vec<RemoteTranslogPointer>,
    /// Last manifest update wall-clock timestamp in Unix milliseconds.
    #[prost(uint64, tag = "9")]
    pub updated_at_ms: u64,
}

impl RemoteRootManifest {
    /// Encodes this manifest to canonical Protobuf bytes.
    #[must_use]
    pub fn encode_pb(&self) -> Vec<u8> {
        self.encode_to_vec()
    }

    /// Decodes and structurally validates `root_manifest.pb` Protobuf bytes.
    ///
    /// Rejects oversized payloads, malformed wire bytes, canonical key mismatches, duplicate
    /// active keys, and invalid sequence bounds without panicking.
    ///
    /// # Errors
    ///
    /// Returns [`ManifestDecodeError`] when decoding or validation fails.
    pub fn decode_pb(bytes: &[u8]) -> Result<Self, ManifestDecodeError> {
        if bytes.len() > MAX_REMOTE_MANIFEST_BYTES {
            return Err(ManifestDecodeError::TooLarge {
                len: bytes.len(),
                max: MAX_REMOTE_MANIFEST_BYTES,
            });
        }
        let manifest = <Self as Message>::decode(bytes)
            .map_err(|err| ManifestDecodeError::Protobuf(err.to_string()))?;
        manifest
            .validate()
            .map_err(ManifestDecodeError::Validation)?;
        Ok(manifest)
    }

    /// Validates shard UUID safety, canonical object keys, uniqueness, and sequence bounds.
    ///
    /// # Errors
    ///
    /// Returns [`ManifestValidationError`] on the first violated invariant.
    pub fn validate(&self) -> Result<(), ManifestValidationError> {
        validate_shard_uuid_str(&self.shard_uuid)?;
        if self.max_seq_no < -1 {
            return Err(ManifestValidationError::new(format!(
                "max_seq_no {} is below -1",
                self.max_seq_no
            )));
        }
        let mut seen_keys = BTreeSet::new();
        for (index, segment) in self.segments.iter().enumerate() {
            validate_single_file_name(&segment.file_name).map_err(|error| {
                ManifestValidationError::new(format!("segments[{index}]: {}", error.reason))
            })?;
            let expected =
                segment_object_key(&self.shard_uuid, segment.primary_term, &segment.file_name);
            if segment.object_key != expected {
                return Err(ManifestValidationError::new(format!(
                    "segments[{index}] object_key '{}' does not match canonical key '{expected}'",
                    segment.object_key
                )));
            }
            if !seen_keys.insert(segment.object_key.clone()) {
                return Err(ManifestValidationError::new(format!(
                    "duplicate active object_key '{}'",
                    segment.object_key
                )));
            }
        }
        for (index, translog) in self.translogs.iter().enumerate() {
            let expected =
                translog_object_key(&self.shard_uuid, translog.primary_term, translog.generation);
            if translog.object_key != expected {
                return Err(ManifestValidationError::new(format!(
                    "translogs[{index}] object_key '{}' does not match canonical key '{expected}'",
                    translog.object_key
                )));
            }
            if translog.max_seq_no < -1 {
                return Err(ManifestValidationError::new(format!(
                    "translogs[{index}] max_seq_no {} is below -1",
                    translog.max_seq_no
                )));
            }
            if translog.min_seq_no > translog.max_seq_no {
                return Err(ManifestValidationError::new(format!(
                    "translogs[{index}] min_seq_no {} exceeds max_seq_no {}",
                    translog.min_seq_no, translog.max_seq_no
                )));
            }
            if !seen_keys.insert(translog.object_key.clone()) {
                return Err(ManifestValidationError::new(format!(
                    "duplicate active object_key '{}'",
                    translog.object_key
                )));
            }
        }
        Ok(())
    }

    /// Collects all object keys actively referenced by segments and translogs.
    #[must_use]
    pub fn active_object_keys(&self) -> BTreeSet<String> {
        self.segments
            .iter()
            .map(|segment| segment.object_key.clone())
            .chain(
                self.translogs
                    .iter()
                    .map(|translog| translog.object_key.clone()),
            )
            .collect()
    }
}

/// Conditional manifest lease pairing the known state with its backend entity tag.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ManifestLease {
    /// Manifest state known to the lease holder.
    pub manifest: RemoteRootManifest,
    /// Entity tag required for the next `If-Match` CAS write.
    pub e_tag: String,
}

impl ManifestLease {
    /// Returns the shard UUID owned by this lease.
    #[must_use]
    pub fn shard_uuid(&self) -> &str {
        &self.manifest.shard_uuid
    }

    /// Returns the primary term known to this lease.
    #[must_use]
    pub const fn primary_term(&self) -> u64 {
        self.manifest.primary_term
    }
}

/// Cleanup task emitted when a primary is fenced by a stale-term `412` CAS conflict.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TermGcTask {
    /// Shard whose superseded term blobs should be reclaimed.
    pub shard_uuid: String,
    /// Stale primary term held by the fenced primary.
    pub superseded_term: u64,
    /// Structured reason describing why term GC was emitted.
    pub reason: String,
}

impl TermGcTask {
    /// Creates a term GC task for `shard_uuid` and `superseded_term`.
    #[must_use]
    pub fn new(
        shard_uuid: impl Into<String>,
        superseded_term: u64,
        reason: impl Into<String>,
    ) -> Self {
        Self {
            shard_uuid: shard_uuid.into(),
            superseded_term,
            reason: reason.into(),
        }
    }
}

/// Result counters reported by [`run_term_gc`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct TermGcReport {
    /// Term-scoped objects listed under `shards/<shard_uuid>/terms/`.
    pub scanned_objects: usize,
    /// Superseded unreferenced objects deleted from storage.
    pub deleted_objects: usize,
    /// Listed objects preserved because the authoritative manifest references them.
    pub preserved_active_objects: usize,
    /// Total payload bytes deleted.
    pub deleted_bytes: u64,
}

/// Remote root manifest manager providing `CreateOnly` bootstrap, `If-Match` CAS commits,
/// failover term bumps, and term-based orphan garbage collection.
#[derive(Debug, Clone)]
pub struct RemoteManifestManager {
    store: Arc<dyn QuorixObjectStore>,
}

impl RemoteManifestManager {
    /// Creates a manager backed by `store`.
    #[must_use]
    pub fn new(store: Arc<dyn QuorixObjectStore>) -> Self {
        Self { store }
    }

    /// Returns the underlying object store handle.
    #[must_use]
    pub fn store(&self) -> &Arc<dyn QuorixObjectStore> {
        &self.store
    }

    /// Creates `shards/<shard_uuid>/root_manifest.pb` with `PutCasMode::CreateOnly`.
    ///
    /// # Errors
    ///
    /// Returns [`ManifestError::Store`] when the object already exists or the backend fails,
    /// or [`ManifestError::Validation`] for an invalid manifest.
    pub async fn bootstrap_manifest(
        &self,
        manifest: impl Borrow<RemoteRootManifest>,
    ) -> Result<ManifestLease, ManifestError> {
        let manifest = manifest.borrow();
        manifest.validate()?;
        let path = root_manifest_key(&manifest.shard_uuid);
        let result = self
            .store
            .put_bytes(&path, manifest.encode_pb(), PutCasMode::CreateOnly)
            .await
            .map_err(ManifestError::Store)?;
        Ok(ManifestLease {
            manifest: manifest.clone(),
            e_tag: result.e_tag,
        })
    }

    /// Loads `shards/<shard_uuid>/root_manifest.pb` and its current entity tag.
    ///
    /// # Errors
    ///
    /// Returns [`ManifestError`] on store failure, missing entity tag, decode failure, or
    /// shard UUID mismatch.
    pub async fn load_manifest(
        &self,
        shard_uuid: &str,
    ) -> Result<(RemoteRootManifest, String), ManifestError> {
        load_manifest_from_store(self.store.as_ref(), shard_uuid).await
    }

    /// Commits `next` exclusively through `PutCasMode::IfMatch { e_tag: lease.e_tag }`.
    ///
    /// Never performs an unconditional overwrite. A stale entity tag yields
    /// [`ManifestError::FencedByPreconditionFailed`] (`412`).
    ///
    /// # Errors
    ///
    /// Returns [`ManifestError::FencedByPreconditionFailed`] on CAS conflict or another
    /// [`ManifestError`] on validation/store failure.
    pub async fn commit_manifest(
        &self,
        lease: &ManifestLease,
        next: impl Borrow<RemoteRootManifest>,
    ) -> Result<ManifestLease, ManifestError> {
        commit_manifest_to_store(self.store.as_ref(), lease, next.borrow()).await
    }

    /// Atomically bumps `primary_term` and assigns a new primary writer via `If-Match` CAS.
    ///
    /// # Errors
    ///
    /// Returns [`ManifestError`] on load/CAS/validation failure.
    pub async fn failover_takeover(
        &self,
        shard_uuid: &str,
        new_primary_node_id: impl AsRef<str>,
        now_ms: u64,
    ) -> Result<ManifestLease, ManifestError> {
        let (current, e_tag) = self.load_manifest(shard_uuid).await?;
        let new_term =
            current
                .primary_term
                .checked_add(1)
                .ok_or_else(|| ManifestError::TermOverflow {
                    shard_uuid: current.shard_uuid.clone(),
                    primary_term: current.primary_term,
                })?;
        let writer = new_primary_node_id.as_ref();
        if writer.trim().is_empty() {
            return Err(
                ManifestValidationError::new("new primary node id must not be empty").into(),
            );
        }
        let mut next = current.clone();
        next.primary_term = new_term;
        next.writer_node_id = writer.to_owned();
        next.updated_at_ms = now_ms;
        let lease = ManifestLease {
            manifest: current,
            e_tag,
        };
        self.commit_manifest(&lease, &next).await
    }

    /// Runs term-based orphan blob GC for `shard_uuid` against the authoritative root manifest.
    ///
    /// # Errors
    ///
    /// Returns [`ManifestError`] if loading the authoritative manifest or listing/deleting
    /// objects fails.
    pub async fn run_term_gc(&self, shard_uuid: &str) -> Result<TermGcReport, ManifestError> {
        run_term_gc(self.store.as_ref(), shard_uuid).await
    }

    /// Executes a previously emitted [`TermGcTask`] by reloading authoritative state.
    ///
    /// # Errors
    ///
    /// Returns [`ManifestError`] if term GC fails.
    pub async fn run_gc_task(&self, task: &TermGcTask) -> Result<TermGcReport, ManifestError> {
        self.run_term_gc(&task.shard_uuid).await
    }

    /// Wraps `lease` in a [`FencedPrimaryHandle`] for local zombie-primary fencing.
    #[must_use]
    pub fn fenced_handle(self: &Arc<Self>, lease: ManifestLease) -> FencedPrimaryHandle {
        FencedPrimaryHandle::new(Arc::clone(self), lease)
    }
}

async fn load_manifest_from_store(
    store: &dyn QuorixObjectStore,
    shard_uuid: &str,
) -> Result<(RemoteRootManifest, String), ManifestError> {
    validate_shard_uuid_str(shard_uuid)?;
    let path = root_manifest_key(shard_uuid);
    let (bytes, meta) = store.get_bytes(&path).await.map_err(ManifestError::Store)?;
    let e_tag = meta
        .e_tag
        .ok_or_else(|| ManifestError::MissingEtag { path: path.clone() })?;
    let manifest = RemoteRootManifest::decode_pb(&bytes)?;
    if manifest.shard_uuid != shard_uuid {
        return Err(ManifestValidationError::new(format!(
            "root manifest at '{path}' belongs to shard '{}' instead of '{shard_uuid}'",
            manifest.shard_uuid
        ))
        .into());
    }
    Ok((manifest, e_tag))
}

async fn commit_manifest_to_store(
    store: &dyn QuorixObjectStore,
    lease: &ManifestLease,
    next: &RemoteRootManifest,
) -> Result<ManifestLease, ManifestError> {
    validate_shard_uuid_str(&lease.manifest.shard_uuid)?;
    next.validate()?;
    if next.shard_uuid != lease.manifest.shard_uuid {
        return Err(ManifestValidationError::new(format!(
            "cannot commit manifest for shard '{}' using lease for shard '{}'",
            next.shard_uuid, lease.manifest.shard_uuid
        ))
        .into());
    }
    if next.primary_term < lease.manifest.primary_term {
        return Err(ManifestValidationError::new(format!(
            "cannot regress primary_term from {} to {}",
            lease.manifest.primary_term, next.primary_term
        ))
        .into());
    }
    let path = root_manifest_key(&lease.manifest.shard_uuid);
    let mode = PutCasMode::IfMatch {
        e_tag: lease.e_tag.clone(),
    };
    match store.put_bytes(&path, next.encode_pb(), mode).await {
        Ok(result) => Ok(ManifestLease {
            manifest: next.clone(),
            e_tag: result.e_tag,
        }),
        Err(ObjectStoreError::PreconditionFailed { .. }) => {
            Err(ManifestError::FencedByPreconditionFailed {
                shard_uuid: lease.manifest.shard_uuid.clone(),
                stale_etag: lease.e_tag.clone(),
                primary_term: lease.manifest.primary_term,
            })
        }
        Err(error) => Err(ManifestError::Store(error)),
    }
}

/// Tracks whether a primary handle has been fenced by a stale CAS conflict.
#[derive(Debug, Default)]
pub struct PrimaryFenceState {
    is_fenced: AtomicBool,
    fenced_reason: Mutex<Option<String>>,
}

impl PrimaryFenceState {
    /// Creates an unfenced state.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Returns `true` once a stale `412` fence has been observed.
    #[must_use]
    pub fn is_fenced(&self) -> bool {
        self.is_fenced.load(Ordering::Acquire)
    }

    /// Returns the recorded fence reason, if fenced.
    #[must_use]
    pub fn fenced_reason(&self) -> Option<String> {
        lock(&self.fenced_reason).clone()
    }

    /// Marks the state fenced, recording the first reason. Returns `true` if newly fenced.
    pub fn mark_fenced(&self, reason: impl Into<String>) -> bool {
        let reason = reason.into();
        let mut guard = lock(&self.fenced_reason);
        if self.is_fenced.load(Ordering::SeqCst) {
            return false;
        }
        *guard = Some(reason);
        self.is_fenced.store(true, Ordering::SeqCst);
        true
    }
}

/// Primary-local CAS commit handle that self-fences on the first `412` and stops issuing writes.
#[derive(Debug)]
pub struct FencedPrimaryHandle {
    manager: Arc<RemoteManifestManager>,
    lease: Mutex<ManifestLease>,
    fence: PrimaryFenceState,
    pending_term_gc: Mutex<VecDeque<TermGcTask>>,
    commit_lock: tokio::sync::Mutex<()>,
}

impl FencedPrimaryHandle {
    /// Creates a fenced-primary handle for `lease`.
    #[must_use]
    pub fn new(manager: Arc<RemoteManifestManager>, lease: ManifestLease) -> Self {
        Self {
            manager,
            lease: Mutex::new(lease),
            fence: PrimaryFenceState::new(),
            pending_term_gc: Mutex::new(VecDeque::new()),
            commit_lock: tokio::sync::Mutex::new(()),
        }
    }

    /// Returns the backing manifest manager.
    #[must_use]
    pub fn manager(&self) -> &Arc<RemoteManifestManager> {
        &self.manager
    }

    /// Returns `true` once this handle has observed a `412` and stepped down.
    #[must_use]
    pub fn is_fenced(&self) -> bool {
        self.fence.is_fenced()
    }

    /// Returns the shared fence state.
    #[must_use]
    pub fn fence_state(&self) -> &PrimaryFenceState {
        &self.fence
    }

    /// Returns the recorded fence reason, if fenced.
    #[must_use]
    pub fn fenced_reason(&self) -> Option<String> {
        self.fence.fenced_reason()
    }

    /// Returns a clone of the currently held manifest lease.
    #[must_use]
    pub fn lease(&self) -> ManifestLease {
        lock(&self.lease).clone()
    }

    /// Returns the shard UUID held by this handle.
    #[must_use]
    pub fn shard_uuid(&self) -> String {
        lock(&self.lease).manifest.shard_uuid.clone()
    }

    /// Returns the primary term held by this handle.
    #[must_use]
    pub fn primary_term(&self) -> u64 {
        lock(&self.lease).manifest.primary_term
    }

    /// Returns the number of pending emitted term GC tasks.
    #[must_use]
    pub fn pending_term_gc_tasks(&self) -> usize {
        lock(&self.pending_term_gc).len()
    }

    /// Pops the oldest emitted [`TermGcTask`], if any.
    pub fn take_term_gc_task(&self) -> Option<TermGcTask> {
        lock(&self.pending_term_gc).pop_front()
    }

    /// Drains all emitted [`TermGcTask`]s in emission order.
    pub fn drain_term_gc_tasks(&self) -> Vec<TermGcTask> {
        lock(&self.pending_term_gc).drain(..).collect()
    }

    /// Commits `next` through `If-Match` CAS, self-fencing immediately on `412`.
    ///
    /// Once fenced, subsequent local commits are refused with the structured `412` fence error
    /// without touching the object store.
    ///
    /// # Errors
    ///
    /// Returns [`ManifestError::FencedByPreconditionFailed`] on CAS conflict (or any later local
    /// commit attempt after fencing), plus validation/store errors from the manager.
    pub async fn commit_manifest(
        &self,
        next: impl Borrow<RemoteRootManifest>,
    ) -> Result<ManifestLease, ManifestError> {
        let _guard = self.commit_lock.lock().await;
        let next = next.borrow();
        let current_lease = self.lease();
        if self.fence.is_fenced() {
            return Err(ManifestError::FencedByPreconditionFailed {
                shard_uuid: current_lease.manifest.shard_uuid,
                stale_etag: current_lease.e_tag,
                primary_term: current_lease.manifest.primary_term,
            });
        }
        match self.manager.commit_manifest(&current_lease, next).await {
            Ok(updated) => {
                *lock(&self.lease) = updated.clone();
                Ok(updated)
            }
            Err(error @ ManifestError::FencedByPreconditionFailed { .. }) => {
                if let ManifestError::FencedByPreconditionFailed {
                    shard_uuid,
                    stale_etag,
                    primary_term,
                } = &error
                {
                    let reason = format!(
                        "primary fenced by 412 precondition failed for shard '{shard_uuid}' at term {primary_term} with stale e_tag '{stale_etag}'"
                    );
                    self.fence.mark_fenced(reason.clone());
                    lock(&self.pending_term_gc).push_back(TermGcTask::new(
                        shard_uuid.clone(),
                        *primary_term,
                        reason,
                    ));
                }
                Err(error)
            }
            Err(error) => Err(error),
        }
    }

    /// Drains emitted term GC tasks and executes each against the authoritative manifest.
    ///
    /// # Errors
    ///
    /// Returns the first [`ManifestError`] encountered by term GC.
    pub async fn run_pending_term_gc(&self) -> Result<Vec<TermGcReport>, ManifestError> {
        let tasks = self.drain_term_gc_tasks();
        let mut reports = Vec::with_capacity(tasks.len());
        for task in tasks {
            reports.push(self.manager.run_gc_task(&task).await?);
        }
        Ok(reports)
    }
}

/// Runs term-based orphan blob GC for `shard_uuid` against its authoritative root manifest.
///
/// Lists `shards/<shard_uuid>/terms/`, parses each `<primary_term:016x>`, and deletes only
/// objects whose term is strictly less than the authoritative manifest `primary_term` and
/// whose key is not referenced by `segments` or `translogs`. Never deletes `root_manifest.pb`
/// or objects belonging to active/current/future terms.
///
/// # Errors
///
/// Returns [`ManifestError`] if loading the authoritative manifest or listing/deleting objects
/// fails.
pub async fn run_term_gc(
    store: &dyn QuorixObjectStore,
    shard_uuid: &str,
) -> Result<TermGcReport, ManifestError> {
    validate_shard_uuid_str(shard_uuid)?;
    let (authoritative, _e_tag) = load_manifest_from_store(store, shard_uuid).await?;
    let active_keys = authoritative.active_object_keys();
    let prefix = terms_prefix(shard_uuid);
    let root_key = root_manifest_key(shard_uuid);
    let objects = store
        .list_prefix(&prefix)
        .await
        .map_err(ManifestError::Store)?;
    let mut report = TermGcReport::default();
    for meta in objects {
        report.scanned_objects = report.scanned_objects.saturating_add(1);
        let key = meta.path.as_str();
        if key == root_key || !key.starts_with(&prefix) {
            continue;
        }
        if active_keys.contains(key) {
            report.preserved_active_objects = report.preserved_active_objects.saturating_add(1);
            continue;
        }
        let Some(term) = parse_term_from_blob_key(shard_uuid, key) else {
            continue;
        };
        if term >= authoritative.primary_term {
            continue;
        }
        store.delete(key).await.map_err(ManifestError::Store)?;
        report.deleted_objects = report.deleted_objects.saturating_add(1);
        report.deleted_bytes = report.deleted_bytes.saturating_add(meta.size);
    }
    Ok(report)
}

fn parse_term_from_blob_key(shard_uuid: &str, key: &str) -> Option<u64> {
    let prefix = terms_prefix(shard_uuid);
    let rest = key.strip_prefix(&prefix)?;
    let mut parts = rest.split('/');
    let term_hex = parts.next()?;
    let kind = parts.next()?;
    let blob_name = parts.next()?;
    if parts.next().is_some() || blob_name.is_empty() {
        return None;
    }
    if kind != SEGMENTS_DIR_NAME && kind != TRANSLOG_DIR_NAME {
        return None;
    }
    if term_hex.len() != TERM_HEX_LEN
        || !term_hex
            .bytes()
            .all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b))
    {
        return None;
    }
    u64::from_str_radix(term_hex, 16).ok()
}
