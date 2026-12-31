//! Content-addressed incremental Snapshot/Restore engine.
//!
//! The committed files of an index are cut into chunks stored at `blobs/<hash>`; a chunk the
//! repository holds already is not written again. The manifest at `manifests/<name>.json` is
//! written last, in one step, and lists the files of each index, never documents.
//!
//! Strictly 100% safe Rust (`#![deny(unsafe_code)]`).

#![deny(unsafe_code)]

use std::collections::{BTreeMap, BTreeSet};
use std::fmt;
use std::path::PathBuf;
use std::sync::{Arc, Mutex, RwLock};

use quorix_common::{BoxFuture, QuorixClock, QuorixError, SystemClock};
use quorix_storage::{ObjectStoreError, PutCasMode, WAL_FRAME_HEADER_LEN, frame_xxh3_64};

use crate::router::PluginRegistry;
use crate::snapshot::data::{
    RestoreSink, ShardFile, SnapshotFileRef, SnapshotShardSource, UploadedIndex, restore_files,
    upload_shard, verify_blobs_present,
};
use crate::snapshot::json::{SnapJson, escape_json, glob_match, parse_snap_json};
use crate::snapshot::manifest::{
    SnapshotDataStream, SnapshotFailure, SnapshotIndexRecord, SnapshotManifest, SnapshotUnitRecord,
};
use crate::snapshot::repo::{
    RepositoryCleanupResult, RepositoryError, RepositoryRegistry, RepositoryVerifyResult,
    SnapshotRepository,
};

const BLOB_HASH_DOMAIN_LO: [u8; 16] = *b"quorix-snap-lo01";
const BLOB_HASH_DOMAIN_HI: [u8; 16] = *b"quorix-snap-hi02";

/// Computes a deterministic 128-bit content hash for `data` using dual-domain
/// [`quorix_storage::frame_xxh3_64`].
#[must_use]
pub fn xxh3_128_digest(data: &[u8]) -> u128 {
    let lo_hdr = [0u8; WAL_FRAME_HEADER_LEN];
    let mut hi_hdr = [0u8; WAL_FRAME_HEADER_LEN];
    hi_hdr[0] = 0xA5;
    hi_hdr[1..9].copy_from_slice(&(data.len() as u64).to_be_bytes());
    let lo = frame_xxh3_64(BLOB_HASH_DOMAIN_LO, data.len() as u64, 0, &lo_hdr, data);
    let hi = frame_xxh3_64(BLOB_HASH_DOMAIN_HI, data.len() as u64, 1, &hi_hdr, data);
    (u128::from(hi) << 64) | u128::from(lo)
}

/// Formats [`xxh3_128_digest`] as a 32-character lowercase hexadecimal string.
#[must_use]
pub fn xxh3_128_hex(data: &[u8]) -> String {
    format!("{:032x}", xxh3_128_digest(data))
}

/// Snapshot lifecycle state matching OpenSearch 3.10.1.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum SnapshotState {
    /// Snapshot creation is currently running.
    InProgress,
    /// All requested indices and shards completed successfully.
    Success,
    /// Some shards succeeded and some failed.
    Partial,
    /// Snapshot failed.
    Failed,
}

impl SnapshotState {
    /// Returns the uppercase OpenSearch state string.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::InProgress => "IN_PROGRESS",
            Self::Success => "SUCCESS",
            Self::Partial => "PARTIAL",
            Self::Failed => "FAILED",
        }
    }

    /// Parses a state string from a persisted manifest.
    #[must_use]
    pub fn parse(raw: &str) -> Self {
        match raw {
            "IN_PROGRESS" => Self::InProgress,
            "SUCCESS" => Self::Success,
            "PARTIAL" => Self::Partial,
            _ => Self::Failed,
        }
    }
}

impl fmt::Display for SnapshotState {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}
/// Request options for `POST /_snapshot/{repository}/{snapshot}/_restore`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RestoreRequest {
    /// Comma-separated or glob index filter (`None` or empty restores all indices in snapshot).
    pub indices: Vec<String>,
    /// Optional prefix/regex-lite pattern to match index names during rename.
    pub rename_pattern: Option<String>,
    /// Replacement string used when `rename_pattern` matches.
    pub rename_replacement: Option<String>,
    /// Whether to restore global cluster state (metadata flag).
    pub include_global_state: bool,
    /// If `true`, missing indices in `indices` do not fail the restore.
    pub ignore_unavailable: bool,
    /// Whether the aliases of the snapshot are restored (default `true`).
    pub include_aliases: bool,
    /// Whether the restore waits for completion.
    pub wait_for_completion: bool,
    /// Index settings that replace those of the snapshot, as a JSON object.
    pub index_settings_json: Option<String>,
    /// Index settings of the snapshot that are not restored.
    pub ignore_index_settings: Vec<String>,
    /// Whether indices that were not fully snapshotted are skipped instead of refused.
    pub partial: bool,
}

impl Default for RestoreRequest {
    fn default() -> Self {
        Self {
            indices: Vec::new(),
            rename_pattern: None,
            rename_replacement: None,
            include_global_state: false,
            ignore_unavailable: false,
            include_aliases: true,
            wait_for_completion: false,
            index_settings_json: None,
            ignore_index_settings: Vec::new(),
            partial: false,
        }
    }
}

impl RestoreRequest {
    /// Parses a restore request JSON body (empty body uses defaults).
    ///
    /// # Errors
    ///
    /// Returns [`SnapshotError::Invalid`] if the body is invalid JSON.
    pub fn from_json(body: &[u8]) -> Result<Self, SnapshotError> {
        let trimmed = body.trim_ascii();
        if trimmed.is_empty() {
            return Ok(Self::default());
        }
        let val = parse_snap_json(trimmed).map_err(SnapshotError::Invalid)?;
        let indices = match val.get("indices") {
            Some(SnapJson::String(s)) => s
                .split(',')
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .map(str::to_owned)
                .collect(),
            Some(SnapJson::Array(arr)) => arr
                .iter()
                .filter_map(SnapJson::as_str)
                .map(str::to_owned)
                .collect(),
            _ => Vec::new(),
        };
        let rename_pattern = val
            .get("rename_pattern")
            .and_then(SnapJson::as_str)
            .filter(|s| !s.is_empty())
            .map(str::to_owned);
        let rename_replacement = val
            .get("rename_replacement")
            .and_then(SnapJson::as_str)
            .map(str::to_owned);
        if let Some(pattern) = &rename_pattern
            && let Err(e) = regex::Regex::new(pattern)
        {
            return Err(SnapshotError::Invalid(format!(
                "invalid rename_pattern [{pattern}]: {e}"
            )));
        }
        let include_global_state = val
            .get("include_global_state")
            .and_then(SnapJson::as_bool)
            .unwrap_or(false);
        let ignore_unavailable = val
            .get("ignore_unavailable")
            .and_then(SnapJson::as_bool)
            .unwrap_or(false);
        let include_aliases = val
            .get("include_aliases")
            .and_then(SnapJson::as_bool)
            .unwrap_or(true);
        let index_settings_json = match serde_json::from_slice::<serde_json::Value>(trimmed) {
            Ok(serde_json::Value::Object(o)) => match o.get("index_settings") {
                Some(m @ serde_json::Value::Object(_)) => Some(m.to_string()),
                _ => None,
            },
            _ => None,
        };
        let ignore_index_settings = match val.get("ignore_index_settings") {
            Some(SnapJson::String(s)) => s
                .split(',')
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .map(str::to_owned)
                .collect(),
            Some(SnapJson::Array(arr)) => arr
                .iter()
                .filter_map(SnapJson::as_str)
                .map(str::to_owned)
                .collect(),
            _ => Vec::new(),
        };
        let partial = val
            .get("partial")
            .and_then(SnapJson::as_bool)
            .unwrap_or(false);
        Ok(Self {
            indices,
            rename_pattern,
            rename_replacement,
            include_global_state,
            ignore_unavailable,
            include_aliases,
            wait_for_completion: false,
            index_settings_json,
            ignore_index_settings,
            partial,
        })
    }

    /// Applies `rename_pattern` / `rename_replacement` to `original`.
    /// Supports exact substring replacement and OpenSearch-style `(.+)` / `$1` capture syntax.
    #[must_use]
    pub fn apply_rename(&self, original: &str) -> String {
        let (Some(pattern), Some(replacement)) = (&self.rename_pattern, &self.rename_replacement)
        else {
            return original.to_owned();
        };
        match regex::Regex::new(pattern) {
            Ok(re) => re
                .replace_all(original, java_replacement(replacement).as_str())
                .into_owned(),
            Err(_) => original.replace(pattern, replacement),
        }
    }
}

/// Result returned by `POST /_snapshot/{repository}/{snapshot}/_restore`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RestoreResult {
    /// Snapshot name that was restored.
    pub snapshot: String,
    /// Final target index names restored.
    pub indices: Vec<String>,
    /// Total shards restored.
    pub total_shards: usize,
    /// Successful shards restored.
    pub successful_shards: usize,
    /// Failed shards.
    pub failed_shards: usize,
}

impl RestoreResult {
    /// Serializes this restore result into the OpenSearch JSON shape.
    #[must_use]
    pub fn to_json(&self) -> String {
        let mut out = String::new();
        out.push_str("{\"snapshot\":{\"snapshot\":\"");
        out.push_str(&escape_json(&self.snapshot));
        out.push_str("\",\"indices\":[");
        for (i, idx) in self.indices.iter().enumerate() {
            if i > 0 {
                out.push(',');
            }
            out.push('"');
            out.push_str(&escape_json(idx));
            out.push('"');
        }
        out.push_str("],\"shards\":{\"total\":");
        out.push_str(&self.total_shards.to_string());
        out.push_str(",\"failed\":");
        out.push_str(&self.failed_shards.to_string());
        out.push_str(",\"successful\":");
        out.push_str(&self.successful_shards.to_string());
        out.push_str("}}}");
        out
    }
}

/// Turns a Java replacement string (`$1`, `\$`) into the syntax of the `regex` crate.
fn java_replacement(replacement: &str) -> String {
    let mut out = String::with_capacity(replacement.len() + 4);
    let mut chars = replacement.chars().peekable();
    while let Some(c) = chars.next() {
        match c {
            '\\' => match chars.next() {
                Some('$') => out.push_str("$$"),
                Some(other) => out.push(other),
                None => {}
            },
            '$' if chars.peek().is_some_and(char::is_ascii_digit) => {
                out.push_str("${");
                while let Some(d) = chars.next_if(char::is_ascii_digit) {
                    out.push(d);
                }
                out.push('}');
            }
            other => out.push(other),
        }
    }
    out
}

/// Applies the settings options of a restore request to the stored index definition
/// (`{"settings":{...},"aliases":{...}}`).
fn adjust_restored_settings(stored: &str, req: &RestoreRequest) -> String {
    let Ok(serde_json::Value::Object(mut def)) = serde_json::from_str::<serde_json::Value>(stored)
    else {
        return stored.to_owned();
    };
    if !req.include_aliases {
        def.remove("aliases");
    }
    let mut settings = match def.remove("settings") {
        Some(serde_json::Value::Object(o)) => o,
        _ => serde_json::Map::new(),
    };
    // Flat keys (`index.number_of_replicas`) and nested objects both address the same setting.
    fn flatten(prefix: &str, v: &serde_json::Value, out: &mut Vec<(String, serde_json::Value)>) {
        match v {
            serde_json::Value::Object(o) => {
                for (k, v) in o {
                    let key = if prefix.is_empty() {
                        k.clone()
                    } else {
                        format!("{prefix}.{k}")
                    };
                    flatten(&key, v, out);
                }
            }
            other => out.push((prefix.to_owned(), other.clone())),
        }
    }
    let mut flat = Vec::new();
    flatten(
        "",
        &serde_json::Value::Object(std::mem::take(&mut settings)),
        &mut flat,
    );
    let normalize = |k: &str| -> String {
        if k.starts_with("index.") {
            k.to_owned()
        } else {
            format!("index.{k}")
        }
    };
    let mut merged: std::collections::BTreeMap<String, serde_json::Value> =
        flat.into_iter().map(|(k, v)| (normalize(&k), v)).collect();
    if let Some(over) = &req.index_settings_json
        && let Ok(v) = serde_json::from_str::<serde_json::Value>(over)
    {
        let mut over_flat = Vec::new();
        flatten("", &v, &mut over_flat);
        for (k, v) in over_flat {
            merged.insert(normalize(&k), v);
        }
    }
    for pat in &req.ignore_index_settings {
        let pat = normalize(pat);
        if let Some(prefix) = pat.strip_suffix('*') {
            merged.retain(|k, _| !k.starts_with(prefix));
        } else {
            merged.remove(&pat);
        }
    }
    // Never carry an internal resize marker into a restored index.
    merged.remove("index.__quorix_resize_in_progress");
    let mut obj = serde_json::Map::new();
    for (k, v) in merged {
        obj.insert(k, v);
    }
    def.insert("settings".to_owned(), serde_json::Value::Object(obj));
    serde_json::Value::Object(def).to_string()
}

/// Errors returned by [`SnapshotEngine`] operations.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum SnapshotError {
    /// Repository error (`404` / `400` / `500`).
    Repository(RepositoryError),
    /// Requested snapshot does not exist (`404 snapshot_missing_exception`).
    SnapshotMissing {
        /// Repository name.
        repository: String,
        /// Snapshot name.
        snapshot: String,
    },
    /// Snapshot already exists (`400 invalid_snapshot_name_exception`).
    AlreadyExists {
        /// Repository name.
        repository: String,
        /// Snapshot name.
        snapshot: String,
    },
    /// Requested index missing during restore (`404 snapshot_restore_exception`).
    IndexMissing(String),
    /// A named index of a create request does not exist (`404 index_not_found_exception`).
    IndexNotFound(String),
    /// Validation / JSON error (`400 illegal_argument_exception`).
    Invalid(String),
    /// Integrity checksum mismatch on restored blob (`500 snapshot_exception`).
    IntegrityMismatch {
        /// Blob hash expected.
        expected: String,
        /// Blob hash computed.
        actual: String,
    },
    /// Backing object store error (`500 snapshot_exception`).
    Store(String),
    /// Post-restore plugin hook error (`500`).
    Hook(String),
    /// The name of a snapshot is not valid (`400 invalid_snapshot_name_exception`).
    InvalidName(String),
    /// Another snapshot operation runs in the repository (`503`).
    Concurrent(String),
    /// A restore cannot be done as asked (`500 snapshot_restore_exception`).
    Restore(String),
    /// The index has no copy that can be read; holds the index name (`500`).
    NoPrimary(String),
}

impl SnapshotError {
    /// Maps this error to an HTTP status code.
    #[must_use]
    pub const fn status_code(&self) -> u16 {
        match self {
            Self::Repository(e) => e.status_code(),
            Self::SnapshotMissing { .. } | Self::IndexMissing(_) | Self::IndexNotFound(_) => 404,
            Self::AlreadyExists { .. } | Self::Invalid(_) | Self::InvalidName(_) => 400,
            Self::Concurrent(_) => 503,
            Self::IntegrityMismatch { .. }
            | Self::Store(_)
            | Self::Hook(_)
            | Self::Restore(_)
            | Self::NoPrimary(_) => 500,
        }
    }

    /// Maps this error to an OpenSearch exception type.
    #[must_use]
    pub const fn error_type(&self) -> &'static str {
        match self {
            Self::Repository(e) => e.error_type(),
            Self::SnapshotMissing { .. } => "snapshot_missing_exception",
            Self::AlreadyExists { .. } | Self::InvalidName(_) => "invalid_snapshot_name_exception",
            Self::Concurrent(_) => "concurrent_snapshot_execution_exception",
            Self::Restore(_) => "snapshot_restore_exception",
            Self::IndexMissing(_) => "snapshot_restore_exception",
            Self::IndexNotFound(_) => "index_not_found_exception",
            Self::Invalid(_) => "illegal_argument_exception",
            Self::IntegrityMismatch { .. }
            | Self::Store(_)
            | Self::Hook(_)
            | Self::NoPrimary(_) => "snapshot_exception",
        }
    }
}

impl fmt::Display for SnapshotError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Repository(e) => fmt::Display::fmt(e, f),
            Self::SnapshotMissing {
                repository,
                snapshot,
            } => write!(f, "[{repository}:{snapshot}] is missing"),
            Self::AlreadyExists {
                repository,
                snapshot,
            } => write!(
                f,
                "snapshot with the same name [{repository}:{snapshot}] already exists"
            ),
            Self::IndexMissing(name) => write!(f, "index [{name}] not found in snapshot"),
            Self::IndexNotFound(name) => write!(f, "no such index [{name}]"),
            Self::Invalid(msg)
            | Self::Store(msg)
            | Self::Hook(msg)
            | Self::InvalidName(msg)
            | Self::Concurrent(msg)
            | Self::Restore(msg) => f.write_str(msg),
            Self::NoPrimary(_) => f.write_str("primary shard is not allocated"),
            Self::IntegrityMismatch { expected, actual } => {
                write!(
                    f,
                    "blob XXH3-128 mismatch: expected {expected}, got {actual}"
                )
            }
        }
    }
}

impl std::error::Error for SnapshotError {}

impl From<RepositoryError> for SnapshotError {
    fn from(err: RepositoryError) -> Self {
        Self::Repository(err)
    }
}

impl From<ObjectStoreError> for SnapshotError {
    fn from(err: ObjectStoreError) -> Self {
        Self::Store(err.to_string())
    }
}

impl From<QuorixError> for SnapshotError {
    fn from(err: QuorixError) -> Self {
        Self::Hook(err.to_string())
    }
}
/// What a backend knows of an index it can snapshot, without reading any file.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SnapshotIndexMeta {
    /// Index name.
    pub name: String,
    /// Index uuid.
    pub uuid: String,
    /// Serialized index mappings JSON (e.g. `{"properties":{...}}`).
    pub mappings_json: String,
    /// Stored definition JSON: settings, blocks, aliases.
    pub settings_json: String,
    /// Number of primary shards.
    pub shard_count: usize,
    /// Whether the index uses separate physical shard units (`shard_count` units).
    pub split: bool,
}

/// Files and commit of one restored physical shard unit.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RestoredUnitData {
    /// Physical shard unit number (`0..shard_count`).
    pub shard: u32,
    /// Content of the unit's commit file.
    pub commit: Vec<u8>,
    /// Files of the unit's commit; the backend reads them with [`restore_files`].
    pub files: Vec<SnapshotFileRef>,
}

/// The data stream a restored index is a backing index of.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RestoredDataStream {
    /// Name of the stream after the optional rename.
    pub name: String,
    /// Timestamp field.
    pub timestamp_field: String,
    /// Template of the stream.
    pub template: String,
    /// Whether the stream is hidden.
    pub hidden: bool,
    /// Whether custom routing is allowed.
    pub allow_custom_routing: bool,
    /// Creation time, Unix epoch milliseconds.
    pub created_at_ms: i64,
}

/// Reads the primary term recorded in a raw `commit_<gen>.qmeta` payload.
/// Returns `1` when the commit is empty or cannot be decoded.
fn commit_primary_term(commit: &[u8]) -> u64 {
    if commit.is_empty() {
        return 1;
    }
    quorix_storage::decode_commit_meta(commit).map_or(1, |meta| meta.primary_term.as_u64().max(1))
}

/// Everything a backend needs to restore one index.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RestoredIndexData {
    /// Repository of the snapshot.
    pub repository: String,
    /// Snapshot name.
    pub snapshot: String,
    /// Target index name (after optional rename).
    pub target_name: String,
    /// Original index name inside the snapshot manifest.
    pub source_name: String,
    /// Restored mappings JSON.
    pub mappings_json: String,
    /// Restored definition JSON (settings, blocks, aliases) after the request options.
    pub settings_json: String,
    /// Number of primary shards recorded in the snapshot.
    pub shard_count: usize,
    /// Whether the snapshot stored separate physical shard units.
    pub is_split: bool,
    /// Content of the commit file for an unsplit index; empty for a split index.
    pub commit: Vec<u8>,
    /// Files of the commit for an unsplit index; empty for a split index.
    pub files: Vec<SnapshotFileRef>,
    /// Per-unit commit and files for a split index (succeeded units only on partial restore).
    pub units: Vec<RestoredUnitData>,
    /// Primary term per allocation unit extracted from the snapshot commit files.
    pub primary_terms: Vec<u64>,
    /// The stream the index belongs to; the first index of it creates the stream, the next
    /// ones (oldest first) are added to it.
    pub data_stream: Option<RestoredDataStream>,
}

/// Source and sink of the data of the indices of a snapshot.
pub trait SnapshotClusterBackend: Send + Sync {
    /// The live indices matching `patterns` (empty = all indices).
    fn select_indices(&self, patterns: &[String]) -> Vec<SnapshotIndexMeta>;

    /// The data streams matching `patterns` (empty = all); their backing indices are among
    /// the ones [`Self::select_indices`] returns.
    fn select_data_streams(&self, _patterns: &[String]) -> Vec<SnapshotDataStream> {
        Vec::new()
    }

    /// Copies the files of the committed state of `index` into `repo` (see [`upload_shard`]).
    /// The copy runs on a node that holds a good copy of the index.
    fn snapshot_index<'a>(
        &'a self,
        repo: &'a SnapshotRepository,
        index: &'a SnapshotIndexMeta,
    ) -> BoxFuture<'a, Result<UploadedIndex, SnapshotError>>;

    /// Copies the files of the committed state of physical shard `unit` of `index` into `repo`.
    /// Called only for split indices (`index.split == true`).
    fn snapshot_unit<'a>(
        &'a self,
        repo: &'a SnapshotRepository,
        index: &'a SnapshotIndexMeta,
        unit: u32,
    ) -> BoxFuture<'a, Result<UploadedIndex, SnapshotError>> {
        if unit == 0 {
            self.snapshot_index(repo, index)
        } else {
            Box::pin(async move {
                Err(SnapshotError::Store(format!(
                    "backend cannot snapshot unit [{unit}] of [{}]",
                    index.name
                )))
            })
        }
    }

    /// Creates the index `data.target_name` from the files of a snapshot. A failure leaves no
    /// partly restored index behind.
    fn restore_index<'a>(
        &'a self,
        repo: &'a SnapshotRepository,
        data: RestoredIndexData,
    ) -> BoxFuture<'a, Result<(), SnapshotError>>;

    /// Removes an index that a restore created, when a later step of the restore failed. Never
    /// called for an index that this restore did not create.
    fn discard_restored(&self, _target: &str) {}

    /// Checks that the data stream `name` with the backing indices `backing` can be restored.
    ///
    /// # Errors
    ///
    /// Returns the reason the restore of the stream would fail.
    fn check_restore_stream(&self, _name: &str, _backing: &[String]) -> Result<(), String> {
        Ok(())
    }

    /// Checks that `target` can be restored before any index is touched.
    ///
    /// # Errors
    ///
    /// Returns the reason the restore of `target` would fail.
    fn check_restore_target(&self, _target: &str) -> Result<(), String> {
        Ok(())
    }
}

/// Reasons a restore target name is not a valid index name.
fn invalid_target_name(name: &str) -> Option<String> {
    let bad = |why: &str| Some(format!("Invalid index name [{name}], {why}"));
    if name.is_empty() || name == "." || name == ".." {
        return bad("must not be empty or a dot name");
    }
    if name.len() > 255 {
        return bad("index name is too long, (255 bytes max)");
    }
    if name.starts_with(['_', '-', '+']) {
        return bad("must not start with '_', '-', or '+'");
    }
    if name.chars().any(|c| c.is_uppercase()) {
        return bad("must be lowercase");
    }
    if let Some(c) = name.chars().find(|c| {
        matches!(
            c,
            ' ' | '"' | '*' | '\\' | '<' | '|' | ',' | '>' | '/' | '?' | '#' | ':'
        )
    }) {
        return bad(&format!("must not contain the following characters [{c}]"));
    }
    None
}

/// `(commit, files)` stored for one physical shard unit in [`InMemoryIndex`].
pub type InMemoryUnitData = (Vec<u8>, BTreeMap<String, Vec<u8>>);

/// An index of an [`InMemorySnapshotCluster`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct InMemoryIndex {
    /// What a snapshot records of the index.
    pub meta: SnapshotIndexMeta,
    /// Content of the commit file for an unsplit index.
    pub commit: Vec<u8>,
    /// Files of the commit by name for an unsplit index.
    pub files: BTreeMap<String, Vec<u8>>,
    /// Per-unit `(commit, files)` for a split index (`meta.split == true`).
    pub unit_data: Vec<InMemoryUnitData>,
}

struct MemorySource {
    commit: Vec<u8>,
    files: Vec<ShardFile>,
    data: BTreeMap<String, Vec<u8>>,
}

impl SnapshotShardSource for MemorySource {
    fn commit(&self) -> &[u8] {
        &self.commit
    }

    fn files(&self) -> &[ShardFile] {
        &self.files
    }

    fn read(&self, name: &str, offset: u64, len: usize) -> Result<Vec<u8>, String> {
        let data = self.data.get(name).ok_or("no such file")?;
        let start = usize::try_from(offset)
            .map_err(|e| e.to_string())?
            .min(data.len());
        let end = start.saturating_add(len).min(data.len());
        Ok(data[start..end].to_vec())
    }
}

struct MemorySink<'a> {
    cluster: &'a InMemorySnapshotCluster,
    data: &'a RestoredIndexData,
    files: BTreeMap<String, Vec<u8>>,
}

impl RestoreSink for MemorySink<'_> {
    fn write(&mut self, name: &str, offset: u64, data: &[u8]) -> Result<(), String> {
        let file = self.files.entry(name.to_owned()).or_default();
        if file.len() as u64 != offset {
            return Err(format!("[{name}] was written out of order"));
        }
        file.extend_from_slice(data);
        Ok(())
    }

    fn finish(&mut self, commit: &[u8], files: &[ShardFile]) -> Result<(), String> {
        for f in files {
            let got = self.files.get(&f.name).map_or(0, Vec::len) as u64;
            if got != f.len {
                return Err(format!("[{}] has {got} of {} bytes", f.name, f.len));
            }
        }
        self.cluster.put_index(InMemoryIndex {
            meta: SnapshotIndexMeta {
                name: self.data.target_name.clone(),
                uuid: format!("restored-{}", self.data.target_name),
                mappings_json: self.data.mappings_json.clone(),
                settings_json: self.data.settings_json.clone(),
                shard_count: self.data.shard_count,
                split: false,
            },
            commit: commit.to_vec(),
            files: std::mem::take(&mut self.files),
            unit_data: Vec::new(),
        });
        Ok(())
    }
}

struct MemoryUnitSink {
    files: BTreeMap<String, Vec<u8>>,
    commit: Vec<u8>,
}

impl RestoreSink for MemoryUnitSink {
    fn write(&mut self, name: &str, offset: u64, data: &[u8]) -> Result<(), String> {
        let file = self.files.entry(name.to_owned()).or_default();
        if file.len() as u64 != offset {
            return Err(format!("[{name}] was written out of order"));
        }
        file.extend_from_slice(data);
        Ok(())
    }

    fn finish(&mut self, commit: &[u8], files: &[ShardFile]) -> Result<(), String> {
        for f in files {
            let got = self.files.get(&f.name).map_or(0, Vec::len) as u64;
            if got != f.len {
                return Err(format!("[{}] has {got} of {} bytes", f.name, f.len));
            }
        }
        self.commit = commit.to_vec();
        Ok(())
    }
}

/// Default in-memory [`SnapshotClusterBackend`] for standalone engines and tests.
#[derive(Debug, Default)]
pub struct InMemorySnapshotCluster {
    indices: RwLock<BTreeMap<String, InMemoryIndex>>,
    unreadable: RwLock<BTreeSet<String>>,
}

impl InMemorySnapshotCluster {
    /// Creates an empty in-memory cluster backend.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Inserts or replaces an index.
    pub fn put_index(&self, input: InMemoryIndex) {
        self.indices
            .write()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .insert(input.meta.name.clone(), input);
    }

    /// Returns a cloned copy of an index if present.
    #[must_use]
    pub fn get_index(&self, name: &str) -> Option<InMemoryIndex> {
        self.indices
            .read()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .get(name)
            .cloned()
    }

    /// Returns sorted list of all index names.
    #[must_use]
    pub fn list_index_names(&self) -> Vec<String> {
        self.indices
            .read()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .keys()
            .cloned()
            .collect()
    }

    /// Makes the files of `name` unreadable (or readable again).
    pub fn set_unreadable(&self, name: &str, unreadable: bool) {
        let mut set = self
            .unreadable
            .write()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if unreadable {
            set.insert(name.to_owned());
        } else {
            set.remove(name);
        }
    }
}

impl SnapshotClusterBackend for InMemorySnapshotCluster {
    fn select_indices(&self, patterns: &[String]) -> Vec<SnapshotIndexMeta> {
        let guard = self
            .indices
            .read()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        guard
            .values()
            .filter(|idx| {
                patterns.is_empty() || patterns.iter().any(|p| glob_match(p, &idx.meta.name))
            })
            .map(|idx| idx.meta.clone())
            .collect()
    }

    fn snapshot_index<'a>(
        &'a self,
        repo: &'a SnapshotRepository,
        index: &'a SnapshotIndexMeta,
    ) -> BoxFuture<'a, Result<UploadedIndex, SnapshotError>> {
        Box::pin(async move {
            if self
                .unreadable
                .read()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .contains(&index.name)
            {
                return Err(SnapshotError::NoPrimary(index.name.clone()));
            }
            let stored = self
                .get_index(&index.name)
                .ok_or_else(|| SnapshotError::NoPrimary(index.name.clone()))?;
            let files = stored
                .files
                .iter()
                .map(|(name, bytes)| ShardFile {
                    name: name.clone(),
                    len: bytes.len() as u64,
                    xxh3: xxh3_128_digest(bytes),
                })
                .collect();
            let source = MemorySource {
                commit: stored.commit,
                files,
                data: stored.files,
            };
            upload_shard(repo, &source).await
        })
    }

    fn snapshot_unit<'a>(
        &'a self,
        repo: &'a SnapshotRepository,
        index: &'a SnapshotIndexMeta,
        unit: u32,
    ) -> BoxFuture<'a, Result<UploadedIndex, SnapshotError>> {
        Box::pin(async move {
            let unit_key = format!("{}#{unit}", index.name);
            {
                let unreadable = self
                    .unreadable
                    .read()
                    .unwrap_or_else(std::sync::PoisonError::into_inner);
                if unreadable.contains(&index.name) || unreadable.contains(&unit_key) {
                    return Err(SnapshotError::NoPrimary(unit_key));
                }
            }
            let stored = self
                .get_index(&index.name)
                .ok_or_else(|| SnapshotError::NoPrimary(index.name.clone()))?;
            let (commit, unit_files) = stored
                .unit_data
                .get(unit as usize)
                .cloned()
                .ok_or(SnapshotError::NoPrimary(unit_key))?;
            let files = unit_files
                .iter()
                .map(|(name, bytes)| ShardFile {
                    name: name.clone(),
                    len: bytes.len() as u64,
                    xxh3: xxh3_128_digest(bytes),
                })
                .collect();
            let source = MemorySource {
                commit,
                files,
                data: unit_files,
            };
            upload_shard(repo, &source).await
        })
    }

    fn restore_index<'a>(
        &'a self,
        repo: &'a SnapshotRepository,
        data: RestoredIndexData,
    ) -> BoxFuture<'a, Result<(), SnapshotError>> {
        Box::pin(async move {
            if !data.is_split {
                let mut sink = MemorySink {
                    cluster: self,
                    data: &data,
                    files: BTreeMap::new(),
                };
                return restore_files(repo, &data.commit, &data.files, &mut sink).await;
            }
            let mut unit_data = vec![(Vec::new(), BTreeMap::new()); data.shard_count];
            for unit in &data.units {
                let idx = usize::try_from(unit.shard).map_err(|_| {
                    SnapshotError::Invalid(format!("invalid shard unit [{}]", unit.shard))
                })?;
                if idx >= unit_data.len() {
                    return Err(SnapshotError::Invalid(format!(
                        "shard unit [{}] out of range for [{}] ({})",
                        unit.shard, data.target_name, data.shard_count
                    )));
                }
                let mut sink = MemoryUnitSink {
                    files: BTreeMap::new(),
                    commit: Vec::new(),
                };
                restore_files(repo, &unit.commit, &unit.files, &mut sink).await?;
                unit_data[idx] = (sink.commit, sink.files);
            }
            self.put_index(InMemoryIndex {
                meta: SnapshotIndexMeta {
                    name: data.target_name.clone(),
                    uuid: format!("restored-{}", data.target_name),
                    mappings_json: data.mappings_json,
                    settings_json: data.settings_json,
                    shard_count: data.shard_count,
                    split: true,
                },
                commit: Vec::new(),
                files: BTreeMap::new(),
                unit_data,
            });
            Ok(())
        })
    }

    fn discard_restored(&self, target: &str) {
        self.indices
            .write()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .remove(target);
    }
}

/// Request options for `PUT/POST /_snapshot/{repository}/{snapshot}`.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct CreateSnapshotRequest {
    /// Index filter patterns (empty = all indices).
    pub indices: Vec<String>,
    /// Whether to include global cluster state.
    pub include_global_state: bool,
    /// Whether the API should wait until snapshot finishes.
    pub wait_for_completion: bool,
    /// User metadata object, as JSON text.
    pub metadata_json: Option<String>,
    /// Skip indices named in the request that do not exist.
    pub ignore_unavailable: bool,
    /// Whether an index that cannot be taken leaves a `PARTIAL` snapshot instead of a failed one.
    pub partial: bool,
}

impl CreateSnapshotRequest {
    /// Parses a create-snapshot request JSON body.
    ///
    /// # Errors
    ///
    /// Returns [`SnapshotError::Invalid`] if the JSON is malformed.
    pub fn from_json(body: &[u8], wait_for_completion_query: bool) -> Result<Self, SnapshotError> {
        let trimmed = body.trim_ascii();
        if trimmed.is_empty() {
            return Ok(Self {
                indices: Vec::new(),
                include_global_state: true,
                wait_for_completion: wait_for_completion_query,
                metadata_json: None,
                ignore_unavailable: false,
                partial: false,
            });
        }
        let val = parse_snap_json(trimmed).map_err(SnapshotError::Invalid)?;
        let indices = match val.get("indices") {
            Some(SnapJson::String(s)) => s
                .split(',')
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .map(str::to_owned)
                .collect(),
            Some(SnapJson::Array(arr)) => arr
                .iter()
                .filter_map(SnapJson::as_str)
                .map(str::to_owned)
                .collect(),
            _ => Vec::new(),
        };
        let include_global_state = val
            .get("include_global_state")
            .and_then(SnapJson::as_bool)
            .unwrap_or(true);
        let metadata_json = match serde_json::from_slice::<serde_json::Value>(trimmed) {
            Ok(serde_json::Value::Object(o)) => match o.get("metadata") {
                Some(m @ serde_json::Value::Object(_)) => Some(m.to_string()),
                Some(serde_json::Value::Null) | None => None,
                Some(_) => {
                    return Err(SnapshotError::Invalid(
                        "Failed to parse snapshot metadata: expected an object".to_owned(),
                    ));
                }
            },
            _ => None,
        };
        let ignore_unavailable = val
            .get("ignore_unavailable")
            .and_then(SnapJson::as_bool)
            .unwrap_or(false);
        let partial = val
            .get("partial")
            .and_then(SnapJson::as_bool)
            .unwrap_or(false);
        Ok(Self {
            indices,
            include_global_state,
            wait_for_completion: wait_for_completion_query,
            metadata_json,
            ignore_unavailable,
            partial,
        })
    }
}

#[derive(Debug, Default)]
struct Busy {
    creates: usize,
    exclusive: bool,
}

/// Holds the repository for the length of one operation.
struct RepoGuard<'a> {
    engine: &'a SnapshotEngine,
    repo: String,
    exclusive: bool,
}

impl Drop for RepoGuard<'_> {
    fn drop(&mut self) {
        let mut busy = self
            .engine
            .busy
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if let Some(entry) = busy.get_mut(&self.repo) {
            if self.exclusive {
                entry.exclusive = false;
            } else {
                entry.creates = entry.creates.saturating_sub(1);
            }
            if entry.creates == 0 && !entry.exclusive {
                busy.remove(&self.repo);
            }
        }
    }
}

/// Removes the marker of a snapshot that did not finish (an error, or a dropped future).
struct Marker<'a> {
    engine: &'a SnapshotEngine,
    key: (String, String),
    uuid: String,
}

impl Drop for Marker<'_> {
    fn drop(&mut self) {
        let mut map = self
            .engine
            .manifests
            .write()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if map
            .get(&self.key)
            .is_some_and(|m| m.state == SnapshotState::InProgress && m.uuid == self.uuid)
        {
            map.remove(&self.key);
        }
    }
}

/// Reasons a snapshot name is not valid.
fn validate_snapshot_name(repo: &str, name: &str) -> Result<(), SnapshotError> {
    let bad = |why: &str| {
        Err(SnapshotError::InvalidName(format!(
            "[{repo}:{name}] Invalid snapshot name [{name}], {why}"
        )))
    };
    if name.is_empty() {
        return bad("cannot be empty");
    }
    if name.contains(' ') {
        return bad("must not contain whitespace");
    }
    if name.contains(',') {
        return bad("must not contain ','");
    }
    if name.contains('#') {
        return bad("must not contain '#'");
    }
    if name.starts_with('_') {
        return bad("must not start with '_'");
    }
    if name.chars().any(char::is_uppercase) {
        return bad("must be lowercase");
    }
    if let Some(c) = name
        .chars()
        .find(|c| matches!(c, '\\' | '/' | '*' | '?' | '"' | '<' | '>' | '|') || c.is_control())
    {
        return bad(&format!("must not contain the following characters [{c}]"));
    }
    if name == "." || name == ".." || name.len() > 255 {
        return bad("is not a usable name");
    }
    Ok(())
}

fn manifest_object_key(repo: &SnapshotRepository, snap: &str) -> String {
    repo.object_key(&format!("manifests/{snap}.json"))
}

/// Thread-safe XXH3-128 content-addressed incremental Snapshot/Restore engine.
pub struct SnapshotEngine {
    clock: Arc<dyn QuorixClock>,
    repos: RepositoryRegistry,
    manifests: RwLock<BTreeMap<(String, String), SnapshotManifest>>,
    busy: Mutex<BTreeMap<String, Busy>>,
    restored: RwLock<BTreeMap<String, RestoreNote>>,
    seq: std::sync::atomic::AtomicU64,
}

/// Where the files of a restored index came from, as `_recovery` reports them.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RestoreNote {
    /// Repository of the snapshot.
    pub repository: String,
    /// Snapshot name.
    pub snapshot: String,
    /// Index name inside the snapshot.
    pub source_index: String,
    /// Files restored (the commit counts as one).
    pub files: usize,
    /// Bytes restored.
    pub bytes: u64,
    /// Start of the restore, Unix epoch milliseconds.
    pub start_time_in_millis: u64,
    /// End of the restore, Unix epoch milliseconds.
    pub stop_time_in_millis: u64,
}

impl fmt::Debug for SnapshotEngine {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let count = self
            .manifests
            .read()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .len();
        f.debug_struct("SnapshotEngine")
            .field("repos", &self.repos)
            .field("manifests", &count)
            .finish()
    }
}

impl Default for SnapshotEngine {
    fn default() -> Self {
        Self::new(Arc::new(SystemClock::new()))
    }
}

impl SnapshotEngine {
    /// Creates a new [`SnapshotEngine`] driven by `clock`.
    #[must_use]
    pub fn new(clock: Arc<dyn QuorixClock>) -> Self {
        let repos = RepositoryRegistry::new(Arc::clone(&clock), "quorix-node-1", "quorix-node-1");
        Self {
            clock,
            repos,
            manifests: RwLock::new(BTreeMap::new()),
            busy: Mutex::new(BTreeMap::new()),
            restored: RwLock::new(BTreeMap::new()),
            seq: std::sync::atomic::AtomicU64::new(1),
        }
    }

    /// Returns the underlying [`RepositoryRegistry`].
    #[must_use]
    pub fn repositories(&self) -> &RepositoryRegistry {
        &self.repos
    }

    /// Configures the `path.repo` allowlist for `fs` snapshot repositories.
    pub fn set_allowed_repo_paths(&self, paths: impl IntoIterator<Item = PathBuf>) {
        self.repos.set_allowed_repo_paths(paths);
    }

    /// Sets the `repositories.url.allowed_urls` patterns for `url` repositories.
    pub fn set_allowed_urls(&self, patterns: impl IntoIterator<Item = String>) {
        self.repos.set_allowed_urls(patterns);
    }

    /// Starts repository verification by writing `tests-<seed>/master.dat` (or checking
    /// readability for read-only repositories).
    ///
    /// # Errors
    ///
    /// Returns [`SnapshotError::Repository`] if the repository is missing or inaccessible.
    pub async fn start_verify_repository(&self, repo_name: &str) -> Result<String, SnapshotError> {
        Ok(self.repos.start_verification(repo_name).await?)
    }

    /// Verifies a repository on one node against `seed`.
    ///
    /// # Errors
    ///
    /// Returns [`SnapshotError::Repository`] if verification fails.
    pub async fn verify_repository_node(
        &self,
        repo_name: &str,
        seed: &str,
        node_id: &str,
        node_name: &str,
    ) -> Result<(), SnapshotError> {
        Ok(self
            .repos
            .verify_node(repo_name, seed, node_id, node_name)
            .await?)
    }

    /// Verifies temporary repository settings from JSON on one node against `seed`.
    ///
    /// # Errors
    ///
    /// Returns [`SnapshotError::Repository`] if the settings are invalid or verification fails.
    pub async fn verify_repository_settings_node(
        &self,
        repo_name: &str,
        settings_json: &[u8],
        seed: &str,
        node_id: &str,
        node_name: &str,
    ) -> Result<(), SnapshotError> {
        let repo = self.repos.build_temp_from_json(repo_name, settings_json)?;
        Ok(self
            .repos
            .verify_repo_on_node(&repo, seed, node_id, node_name)
            .await?)
    }

    /// Removes the test data and directory created by [`Self::start_verify_repository`].
    ///
    /// # Errors
    ///
    /// Returns [`SnapshotError::Repository`] if cleanup fails.
    pub async fn end_verify_repository(
        &self,
        repo_name: &str,
        seed: &str,
    ) -> Result<(), SnapshotError> {
        Ok(self.repos.end_verification(repo_name, seed).await?)
    }

    /// Performs repository verification (`POST /_snapshot/{repository}/_verify`).
    ///
    /// # Errors
    ///
    /// Returns [`SnapshotError::Repository`] if verification fails.
    pub async fn verify_repository(
        &self,
        repo_name: &str,
    ) -> Result<RepositoryVerifyResult, SnapshotError> {
        Ok(self.repos.verify(repo_name).await?)
    }

    /// Takes the repository for one operation. Snapshots may run side by side (the blobs they
    /// write only ever add); a delete or a cleanup runs alone, because it removes blobs.
    fn enter(&self, repo: &str, exclusive: bool) -> Result<RepoGuard<'_>, SnapshotError> {
        let mut busy = self
            .busy
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let entry = busy.entry(repo.to_owned()).or_default();
        if entry.exclusive || (exclusive && entry.creates > 0) {
            if entry.creates == 0 && !entry.exclusive {
                busy.remove(repo);
            }
            return Err(SnapshotError::Concurrent(format!(
                "[{repo}] cannot start the operation: another snapshot operation is running in the repository"
            )));
        }
        if exclusive {
            entry.exclusive = true;
        } else {
            entry.creates += 1;
        }
        Ok(RepoGuard {
            engine: self,
            repo: repo.to_owned(),
            exclusive,
        })
    }

    /// Makes the manifests held in memory equal to the ones in the repository (another node
    /// may have written or deleted some); markers of running snapshots are kept.
    ///
    /// With `strict` a manifest that cannot be read is an error: an operation that removes
    /// blobs must know every snapshot that uses them.
    async fn sync_repo(
        &self,
        repo: &SnapshotRepository,
        strict: bool,
    ) -> Result<(), SnapshotError> {
        let listed = repo
            .store
            .list_prefix(&repo.object_key("manifests"))
            .await?;
        let mut names = BTreeSet::new();
        for obj in &listed {
            let file = obj.path.rsplit('/').next().unwrap_or(&obj.path);
            if let Some(name) = file.strip_suffix(".json") {
                names.insert(name.to_owned());
            }
        }
        let known: BTreeSet<String> = self
            .manifests
            .read()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .iter()
            .filter(|((r, _), _)| *r == repo.name)
            .map(|((_, s), _)| s.clone())
            .collect();
        for name in names.difference(&known) {
            let read = match repo.store.get_bytes(&manifest_object_key(repo, name)).await {
                Ok((bytes, _)) => SnapshotManifest::from_manifest_json(&bytes),
                Err(ObjectStoreError::NotFound { .. }) => continue,
                Err(err) => Err(SnapshotError::Store(err.to_string())),
            };
            match read {
                Ok(manifest) => {
                    self.manifests
                        .write()
                        .unwrap_or_else(std::sync::PoisonError::into_inner)
                        .entry((repo.name.clone(), name.clone()))
                        .or_insert(manifest);
                }
                // A manifest that cannot be read does not hide the others, but it stops
                // everything that removes blobs.
                Err(err) if strict => {
                    return Err(SnapshotError::Store(format!(
                        "snapshot [{}:{name}] cannot be read: {err}",
                        repo.name
                    )));
                }
                Err(_) => {}
            }
        }
        self.manifests
            .write()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .retain(|(r, s), m| {
                *r != repo.name || m.state == SnapshotState::InProgress || names.contains(s)
            });
        Ok(())
    }

    fn referenced_hashes_for_repo(&self, repo_name: &str) -> BTreeSet<String> {
        let mut set = BTreeSet::new();
        let guard = self
            .manifests
            .read()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        for ((r, _), manifest) in guard.iter() {
            if r == repo_name {
                set.extend(manifest.referenced_blob_hashes());
            }
        }
        set
    }

    /// Removes the blobs that no snapshot of `repo_name` refers to (left by an interrupted
    /// create or delete).
    ///
    /// # Errors
    ///
    /// Returns [`SnapshotError`] if repository lookup or object store deletion fails, or a
    /// snapshot operation is running.
    pub async fn cleanup_repository(
        &self,
        repo_name: &str,
    ) -> Result<RepositoryCleanupResult, SnapshotError> {
        let repo = self.repos.get(repo_name)?;
        let _guard = self.enter(repo_name, true)?;
        self.sync_repo(&repo, true).await?;
        // An interrupted delete may have left a removed manifest that is not yet on the disk.
        repo.store
            .persist_deletes(&repo.object_key("manifests"))
            .await?;
        let referenced = self.referenced_hashes_for_repo(repo_name);
        Ok(self
            .repos
            .cleanup_unreferenced_blobs(repo_name, &referenced)
            .await?)
    }

    /// What is known of the snapshot that the index with this uuid was restored from.
    #[must_use]
    pub fn restore_note(&self, index_uuid: &str) -> Option<RestoreNote> {
        self.restored
            .read()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .get(index_uuid)
            .cloned()
    }

    /// Records that the index with this uuid was restored from a snapshot.
    pub fn note_restored(&self, index_uuid: &str, note: RestoreNote) {
        self.restored
            .write()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .insert(index_uuid.to_owned(), note);
    }

    fn next_uuid(&self, now_ms: u64) -> String {
        let seq = self.seq.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        format!("snap-{now_ms:x}-{seq:04x}")
    }

    /// Creates a snapshot of the indices of `backend`: the committed files of each index are
    /// copied into the repository as content-addressed chunks, those it holds already are not
    /// copied again. An index that cannot be taken is reported in the failures; the snapshot is
    /// `PARTIAL` with `req.partial`, otherwise `FAILED`.
    ///
    /// # Errors
    ///
    /// Returns [`SnapshotError`] if the repository is missing, the snapshot name already exists,
    /// another snapshot operation excludes this one, or the repository cannot be written.
    pub async fn create_snapshot(
        &self,
        repo_name: &str,
        snap_name: &str,
        req: &CreateSnapshotRequest,
        backend: &dyn SnapshotClusterBackend,
    ) -> Result<SnapshotManifest, SnapshotError> {
        validate_snapshot_name(repo_name, snap_name)?;
        let repo = self.repos.get(repo_name)?;
        if repo.read_only() {
            return Err(SnapshotError::Invalid(format!(
                "[{repo_name}] cannot create snapshot in a readonly repository"
            )));
        }
        let _guard = self.enter(repo_name, false)?;
        self.sync_repo(&repo, false).await?;

        let start_ms = self.clock.now_unix_ms();
        let uuid = self.next_uuid(start_ms);
        let key = (repo_name.to_owned(), snap_name.to_owned());
        let marker = {
            let mut map = self
                .manifests
                .write()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            if map.contains_key(&key) {
                return Err(SnapshotError::AlreadyExists {
                    repository: repo_name.to_owned(),
                    snapshot: snap_name.to_owned(),
                });
            }
            map.insert(
                key.clone(),
                SnapshotManifest {
                    repository: repo_name.to_owned(),
                    snapshot: snap_name.to_owned(),
                    uuid: uuid.clone(),
                    state: SnapshotState::InProgress,
                    reason: None,
                    start_time_in_millis: start_ms,
                    end_time_in_millis: 0,
                    include_global_state: req.include_global_state,
                    indices: Vec::new(),
                    data_streams: Vec::new(),
                    total_shards: 0,
                    successful_shards: 0,
                    failed_shards: 0,
                    failures: Vec::new(),
                    metadata_json: req.metadata_json.clone(),
                },
            );
            Marker {
                engine: self,
                key: key.clone(),
                uuid: uuid.clone(),
            }
        };

        let metas = backend.select_indices(&req.indices);
        let data_streams: Vec<SnapshotDataStream> = backend
            .select_data_streams(&req.indices)
            .into_iter()
            .filter(|d| {
                d.backing_indices
                    .iter()
                    .all(|b| metas.iter().any(|m| &m.name == b))
            })
            .collect();
        if !req.ignore_unavailable {
            for pat in &req.indices {
                let p = pat.trim();
                if p.is_empty()
                    || p == "_all"
                    || p.starts_with('-')
                    || p.contains('*')
                    || p.contains('?')
                {
                    continue;
                }
                if !metas.iter().any(|i| i.name == p) && !data_streams.iter().any(|d| d.name == p) {
                    return Err(SnapshotError::IndexNotFound(p.to_owned()));
                }
            }
        }
        let shard_total: usize = metas.iter().map(|m| m.shard_count).sum();
        if let Some(m) = self
            .manifests
            .write()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .get_mut(&key)
        {
            m.total_shards = shard_total;
        }

        let mut records = Vec::with_capacity(metas.len());
        let mut failures = Vec::new();
        let mut without_primary = Vec::new();
        let mut non_primary_failure = false;
        for meta in &metas {
            let began = self.clock.now_unix_ms();
            let mut record = SnapshotIndexRecord {
                name: meta.name.clone(),
                uuid: meta.uuid.clone(),
                mappings_json: meta.mappings_json.clone(),
                settings_json: meta.settings_json.clone(),
                shard_count: meta.shard_count,
                commit: Vec::new(),
                commit_new: true,
                files: Vec::new(),
                units: Vec::new(),
                failure: None,
                start_time_in_millis: began,
                time_in_millis: 0,
            };
            if meta.split {
                let mut units = Vec::with_capacity(meta.shard_count);
                let mut unit_failures = 0usize;
                let mut unit_no_primary = 0usize;
                let mut first_unit_reason: Option<String> = None;
                for unit in 0..meta.shard_count {
                    let unit_u32 = u32::try_from(unit).map_err(|_| {
                        SnapshotError::Invalid(format!("shard count overflow for [{}]", meta.name))
                    })?;
                    let unit_began = self.clock.now_unix_ms();
                    let unit_outcome = backend.snapshot_unit(&repo, meta, unit_u32).await;
                    let unit_took = self.clock.now_unix_ms().saturating_sub(unit_began);
                    let mut urec = SnapshotUnitRecord {
                        shard: unit_u32,
                        commit: Vec::new(),
                        commit_new: true,
                        files: Vec::new(),
                        failure: None,
                        start_time_in_millis: unit_began,
                        time_in_millis: unit_took,
                    };
                    match unit_outcome {
                        Ok(up) => {
                            urec.commit = up.commit;
                            urec.files = up.files;
                        }
                        Err(err) => {
                            if matches!(err, SnapshotError::NoPrimary(_)) {
                                unit_no_primary += 1;
                            } else {
                                non_primary_failure = true;
                            }
                            let reason = err.to_string();
                            unit_failures += 1;
                            if first_unit_reason.is_none() {
                                first_unit_reason = Some(reason.clone());
                            }
                            failures.push(SnapshotFailure {
                                index: meta.name.clone(),
                                index_uuid: meta.uuid.clone(),
                                shard_id: unit,
                                reason: reason.clone(),
                                node_id: None,
                            });
                            urec.failure = Some(reason);
                        }
                    }
                    units.push(urec);
                }
                if unit_failures > 0 {
                    if unit_no_primary == unit_failures {
                        without_primary.push(meta.name.clone());
                    }
                    record.failure = Some(format!(
                        "{unit_failures} of {} shards failed: {}",
                        meta.shard_count,
                        first_unit_reason.unwrap_or_default()
                    ));
                }
                record.commit_new = false;
                record.units = units;
                record.time_in_millis = self.clock.now_unix_ms().saturating_sub(began);
            } else {
                let outcome = backend.snapshot_index(&repo, meta).await;
                record.time_in_millis = self.clock.now_unix_ms().saturating_sub(began);
                match outcome {
                    Ok(up) => {
                        record.commit = up.commit;
                        record.files = up.files;
                    }
                    Err(err) => {
                        if matches!(err, SnapshotError::NoPrimary(_)) {
                            without_primary.push(meta.name.clone());
                        } else {
                            non_primary_failure = true;
                        }
                        let reason = err.to_string();
                        failures.push(SnapshotFailure {
                            index: meta.name.clone(),
                            index_uuid: meta.uuid.clone(),
                            shard_id: 0,
                            reason: reason.clone(),
                            node_id: None,
                        });
                        record.failure = Some(reason);
                    }
                }
            }
            records.push(record);
        }

        let failed_shards: usize = records
            .iter()
            .map(|r| {
                if r.is_split() {
                    r.units.iter().filter(|u| u.failure.is_some()).count()
                } else if r.failure.is_some() {
                    r.shard_count
                } else {
                    0
                }
            })
            .sum();
        let (state, reason) = if failures.is_empty() {
            (SnapshotState::Success, None)
        } else if req.partial {
            (SnapshotState::Partial, None)
        } else if !non_primary_failure {
            (
                SnapshotState::Failed,
                Some(format!(
                    "Indices don't have primary shards [{}]",
                    without_primary.join(", ")
                )),
            )
        } else {
            (
                SnapshotState::Failed,
                failures.first().map(|f| f.reason.clone()),
            )
        };
        let manifest = SnapshotManifest {
            repository: repo_name.to_owned(),
            snapshot: snap_name.to_owned(),
            uuid,
            state,
            reason,
            start_time_in_millis: start_ms,
            end_time_in_millis: self.clock.now_unix_ms(),
            include_global_state: req.include_global_state,
            indices: records,
            data_streams,
            total_shards: shard_total,
            successful_shards: shard_total.saturating_sub(failed_shards),
            failed_shards,
            failures,
            metadata_json: req.metadata_json.clone(),
        };

        // The blobs are in place; the manifest makes the snapshot exist, in one step.
        match repo
            .store
            .put_bytes(
                &manifest_object_key(&repo, snap_name),
                manifest.to_manifest_json().into_bytes(),
                PutCasMode::CreateOnly,
            )
            .await
        {
            Ok(_) => {}
            Err(ObjectStoreError::AlreadyExists { .. }) => {
                return Err(SnapshotError::AlreadyExists {
                    repository: repo_name.to_owned(),
                    snapshot: snap_name.to_owned(),
                });
            }
            Err(err) => return Err(SnapshotError::Store(err.to_string())),
        }
        self.manifests
            .write()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .insert(key, manifest.clone());
        drop(marker);
        Ok(manifest)
    }

    /// Loads a snapshot manifest from memory or directly from the repository object store
    /// (enabling fresh-cluster restores!).
    ///
    /// # Errors
    ///
    /// Returns [`SnapshotError::SnapshotMissing`] if not found in memory or object storage.
    pub async fn load_manifest(
        &self,
        repo_name: &str,
        snap_name: &str,
    ) -> Result<SnapshotManifest, SnapshotError> {
        let missing = || SnapshotError::SnapshotMissing {
            repository: repo_name.to_owned(),
            snapshot: snap_name.to_owned(),
        };
        if validate_snapshot_name(repo_name, snap_name).is_err() {
            // Cannot name a manifest, so it is not there; and the name never reaches a path.
            return Err(missing());
        }
        let repo = self.repos.get(repo_name)?;
        let key = (repo_name.to_owned(), snap_name.to_owned());
        if let Some(m) = self
            .manifests
            .read()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .get(&key)
            .cloned()
            && m.state == SnapshotState::InProgress
        {
            return Ok(m);
        }
        let (bytes, _meta) = repo
            .store
            .get_bytes(&manifest_object_key(&repo, snap_name))
            .await
            .map_err(|e| match e {
                ObjectStoreError::NotFound { .. } => {
                    self.manifests
                        .write()
                        .unwrap_or_else(std::sync::PoisonError::into_inner)
                        .remove(&key);
                    missing()
                }
                other => SnapshotError::Store(other.to_string()),
            })?;
        let manifest = SnapshotManifest::from_manifest_json(&bytes)?;
        self.manifests
            .write()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .insert(key, manifest.clone());
        Ok(manifest)
    }

    /// Lists snapshots using a strict repository sync so any unreadable manifest returns an error.
    ///
    /// # Errors
    ///
    /// Returns [`SnapshotError`] if the repository or any manifest cannot be read.
    pub async fn get_snapshots_strict(
        &self,
        repo_name: &str,
    ) -> Result<Vec<SnapshotManifest>, SnapshotError> {
        let repo = self.repos.get(repo_name)?;
        self.sync_repo(&repo, true).await?;
        Ok(self
            .manifests
            .read()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .iter()
            .filter(|((r, _), _)| r == repo_name)
            .map(|((_, _), m)| m.clone())
            .collect())
    }

    /// Retrieves snapshots matching `pattern` (`_all`, comma-separated, or glob).
    ///
    /// # Errors
    ///
    /// Returns [`SnapshotError::Repository`] if the repository does not exist, or
    /// [`SnapshotError::SnapshotMissing`] when an exact snapshot name is missing.
    pub async fn get_snapshots(
        &self,
        repo_name: &str,
        pattern: &str,
    ) -> Result<Vec<SnapshotManifest>, SnapshotError> {
        let repo = self.repos.get(repo_name)?;
        let all_requested = pattern.is_empty() || pattern == "_all" || pattern == "*";
        let patterns: Vec<&str> = pattern
            .split(',')
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .collect();

        if !all_requested
            && patterns.len() == 1
            && !patterns[0].contains('*')
            && !patterns[0].contains('?')
        {
            let m = self.load_manifest(repo_name, patterns[0]).await?;
            return Ok(vec![m]);
        }

        self.sync_repo(&repo, false).await?;
        let guard = self
            .manifests
            .read()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let mut results = Vec::new();
        for ((r, s), manifest) in guard.iter() {
            if r != repo_name {
                continue;
            }
            if all_requested || patterns.iter().any(|p| glob_match(p, s)) {
                results.push(manifest.clone());
            }
        }
        Ok(results)
    }

    /// Deletes a snapshot: its manifest first, then the blobs that no other snapshot uses.
    /// A crash in between leaves unused blobs, which [`Self::cleanup_repository`] removes.
    ///
    /// # Errors
    ///
    /// Returns [`SnapshotError`] if the repository or snapshot does not exist, or a snapshot
    /// operation is running in the repository.
    pub async fn delete_snapshot(
        &self,
        repo_name: &str,
        snap_name: &str,
    ) -> Result<(), SnapshotError> {
        let repo = self.repos.get(repo_name)?;
        if repo.read_only() {
            return Err(SnapshotError::Invalid(format!(
                "[{repo_name}] cannot delete snapshot from a readonly repository"
            )));
        }
        let _guard = self.enter(repo_name, true)?;
        // A snapshot whose manifest cannot be read can still be removed, or it would block every
        // delete. Its blobs stay until a cleanup, which knows again what the others use.
        if validate_snapshot_name(repo_name, snap_name).is_ok() {
            let key = manifest_object_key(&repo, snap_name);
            match repo.store.get_bytes(&key).await {
                Ok((bytes, _)) if SnapshotManifest::from_manifest_json(&bytes).is_err() => {
                    repo.store.delete(&key).await?;
                    repo.store
                        .persist_deletes(&repo.object_key("manifests"))
                        .await?;
                    return Ok(());
                }
                Ok(_) | Err(ObjectStoreError::NotFound { .. }) => {}
                Err(err) => return Err(err.into()),
            }
        }
        self.sync_repo(&repo, true).await?;
        let manifest = self.load_manifest(repo_name, snap_name).await?;
        match repo
            .store
            .delete(&manifest_object_key(&repo, snap_name))
            .await
        {
            Ok(()) | Err(ObjectStoreError::NotFound { .. }) => {}
            Err(err) => return Err(err.into()),
        }
        // A manifest that came back after a loss of power must still find its blobs.
        repo.store
            .persist_deletes(&repo.object_key("manifests"))
            .await?;
        self.manifests
            .write()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .remove(&(repo_name.to_owned(), snap_name.to_owned()));
        let still_used = self.referenced_hashes_for_repo(repo_name);
        for hash in manifest.referenced_blob_hashes() {
            if !still_used.contains(&hash) {
                match repo
                    .store
                    .delete(&repo.object_key(&format!("blobs/{hash}")))
                    .await
                {
                    Ok(()) | Err(ObjectStoreError::NotFound { .. }) => {}
                    Err(err) => return Err(err.into()),
                }
            }
        }
        Ok(())
    }

    /// Server-side manifest clone (`PUT /_snapshot/{repo}/{source}/_clone/{target}`) without
    /// copying any data: the new snapshot refers to the same blobs.
    ///
    /// # Errors
    ///
    /// Returns [`SnapshotError`] if the source is missing or target already exists.
    pub async fn clone_snapshot(
        &self,
        repo_name: &str,
        source_snap: &str,
        target_snap: &str,
        indices_filter: &[String],
    ) -> Result<SnapshotManifest, SnapshotError> {
        validate_snapshot_name(repo_name, target_snap)?;
        let repo = self.repos.get(repo_name)?;
        if repo.read_only() {
            return Err(SnapshotError::Invalid(format!(
                "[{repo_name}] cannot create snapshot in a readonly repository"
            )));
        }
        let _guard = self.enter(repo_name, false)?;
        self.sync_repo(&repo, false).await?;
        let key = (repo_name.to_owned(), target_snap.to_owned());
        if self
            .manifests
            .read()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .contains_key(&key)
        {
            return Err(SnapshotError::AlreadyExists {
                repository: repo_name.to_owned(),
                snapshot: target_snap.to_owned(),
            });
        }
        let source = self.load_manifest(repo_name, source_snap).await?;
        let mut indices: Vec<SnapshotIndexRecord> = if indices_filter.is_empty() {
            source.indices.clone()
        } else {
            source
                .indices
                .iter()
                .filter(|idx| indices_filter.iter().any(|p| glob_match(p, &idx.name)))
                .cloned()
                .collect()
        };
        for idx in &mut indices {
            idx.commit_new = false;
            for file in &mut idx.files {
                file.new_bytes = 0;
            }
            for unit in &mut idx.units {
                unit.commit_new = false;
                for file in &mut unit.files {
                    file.new_bytes = 0;
                }
            }
        }
        let now = self.clock.now_unix_ms();
        let failed: usize = indices
            .iter()
            .map(|i| {
                if i.is_split() {
                    i.units.iter().filter(|u| u.failure.is_some()).count()
                } else if i.failure.is_some() {
                    i.shard_count
                } else {
                    0
                }
            })
            .sum();
        let total: usize = indices.iter().map(|i| i.shard_count).sum();
        let cloned = SnapshotManifest {
            repository: repo_name.to_owned(),
            snapshot: target_snap.to_owned(),
            uuid: self.next_uuid(now),
            state: if failed == 0 {
                SnapshotState::Success
            } else {
                SnapshotState::Partial
            },
            reason: None,
            start_time_in_millis: now,
            end_time_in_millis: now,
            include_global_state: false,
            failures: source
                .failures
                .iter()
                .filter(|f| indices.iter().any(|i| i.name == f.index))
                .cloned()
                .collect(),
            total_shards: total,
            successful_shards: total - failed,
            failed_shards: failed,
            metadata_json: None,
            data_streams: source
                .data_streams
                .iter()
                .filter(|d| {
                    d.backing_indices
                        .iter()
                        .all(|b| indices.iter().any(|i| &i.name == b))
                })
                .cloned()
                .collect(),
            indices,
        };
        match repo
            .store
            .put_bytes(
                &manifest_object_key(&repo, target_snap),
                cloned.to_manifest_json().into_bytes(),
                PutCasMode::CreateOnly,
            )
            .await
        {
            Ok(_) => {}
            Err(ObjectStoreError::AlreadyExists { .. }) => {
                return Err(SnapshotError::AlreadyExists {
                    repository: repo_name.to_owned(),
                    snapshot: target_snap.to_owned(),
                });
            }
            Err(err) => return Err(SnapshotError::Store(err.to_string())),
        }
        self.manifests
            .write()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .insert(key, cloned.clone());
        Ok(cloned)
    }

    /// Restores a snapshot from `repo_name` into `backend`: every index is rebuilt from its
    /// files, which are checked chunk by chunk and as a whole. A failure removes the indices
    /// that this restore created. Invokes [`PluginRegistry::run_post_restore_hooks`] for each
    /// restored index.
    ///
    /// # Errors
    ///
    /// Returns [`SnapshotError`] on missing repository/snapshot, checksum mismatch, restore
    /// failure, or post-restore hook failure.
    pub async fn restore_snapshot(
        &self,
        repo_name: &str,
        snap_name: &str,
        req: &RestoreRequest,
        backend: &dyn SnapshotClusterBackend,
        plugin_registry: Option<&PluginRegistry>,
    ) -> Result<RestoreResult, SnapshotError> {
        let repo = self.repos.get(repo_name)?;
        // Blobs stay while the restore reads them.
        let _guard = self.enter(repo_name, false)?;
        let manifest = self.load_manifest(repo_name, snap_name).await?;
        if manifest.state == SnapshotState::Failed || manifest.state == SnapshotState::InProgress {
            return Err(SnapshotError::Restore(format!(
                "[{repo_name}:{snap_name}] unsupported snapshot state [{}]",
                manifest.state
            )));
        }

        // Follow OpenSearch 3.10.1 RestoreService + IndexUtils.filterIndices:
        // match data streams first (ignoring unavailable), replace matched stream names with
        // their backing index names, then filter snapshot indices.
        let mut selected: Vec<&SnapshotIndexRecord> = Vec::new();
        let mut chosen: Vec<&SnapshotDataStream> = Vec::new();
        if req.indices.is_empty() {
            selected.extend(manifest.indices.iter());
            chosen.extend(manifest.data_streams.iter());
        } else {
            let ds_names: Vec<&str> = manifest
                .data_streams
                .iter()
                .map(|d| d.name.as_str())
                .collect();
            let requested_ds = filter_snapshot_names(&ds_names, &req.indices, true)?;
            let mut ds_backing: BTreeSet<&str> = BTreeSet::new();
            for ds_name in &requested_ds {
                if let Some(ds) = manifest.data_streams.iter().find(|d| &d.name == ds_name) {
                    chosen.push(ds);
                    for backing in &ds.backing_indices {
                        ds_backing.insert(backing.as_str());
                    }
                }
            }
            let mut request_indices: Vec<String> = req
                .indices
                .iter()
                .filter(|pat| {
                    let clean = pat.trim().strip_prefix('+').unwrap_or(pat.trim());
                    !chosen.iter().any(|ds| ds.name == clean)
                })
                .cloned()
                .collect();
            for backing in &ds_backing {
                request_indices.push((*backing).to_owned());
            }
            let index_names: Vec<&str> = manifest.indices.iter().map(|i| i.name.as_str()).collect();
            let matched_indices =
                filter_snapshot_names(&index_names, &request_indices, req.ignore_unavailable)?;
            for idx in &manifest.indices {
                if matched_indices.iter().any(|name| name == &idx.name) {
                    selected.push(idx);
                }
            }
        }
        if !req.partial
            && let Some(bad) = selected
                .iter()
                .find(|i| i.failure.is_some() || i.units.iter().any(|u| u.failure.is_some()))
        {
            return Err(SnapshotError::Restore(format!(
                "[{repo_name}:{snap_name}] index [{}] wasn't fully snapshotted - cannot restore",
                bad.name
            )));
        }
        selected.retain(|i| {
            if i.is_split() {
                i.units.iter().any(|u| u.failure.is_none())
            } else {
                i.failure.is_none()
            }
        });

        // The restore plan: the indices on their own first, then every stream with its backing
        // indices, oldest first.
        let mut plan: Vec<(&SnapshotIndexRecord, Option<&SnapshotDataStream>)> = Vec::new();
        let in_stream = |name: &str| {
            chosen
                .iter()
                .any(|d| d.backing_indices.iter().any(|b| b == name))
        };
        for idx in &selected {
            if !in_stream(&idx.name) {
                plan.push((idx, None));
            }
        }
        for ds in &chosen {
            for backing in &ds.backing_indices {
                if let Some(idx) = selected.iter().find(|i| &i.name == backing) {
                    plan.push((idx, Some(ds)));
                }
            }
        }

        let mut targets: Vec<String> = Vec::with_capacity(plan.len());
        let mut stream_backing: BTreeMap<String, Vec<String>> = BTreeMap::new();
        for (idx, stream) in &plan {
            let (target, stream_target) = match stream {
                Some(ds) => {
                    let stream_target = req.apply_rename(&ds.name);
                    let target = match idx.name.strip_prefix(".ds-") {
                        Some(rest) => format!(".ds-{}", req.apply_rename(rest)),
                        None => req.apply_rename(&idx.name),
                    };
                    (target, Some(stream_target))
                }
                None => (req.apply_rename(&idx.name), None),
            };
            if let Some(why) = invalid_target_name(&target) {
                return Err(SnapshotError::Invalid(why));
            }
            if targets.contains(&target) {
                return Err(SnapshotError::Invalid(format!(
                    "indices {:?} are renamed to the same index [{target}]",
                    plan.iter()
                        .map(|(i, _)| i.name.as_str())
                        .collect::<Vec<_>>()
                )));
            }
            match stream_target {
                Some(name) => stream_backing.entry(name).or_default().push(target.clone()),
                None => backend
                    .check_restore_target(&target)
                    .map_err(SnapshotError::Store)?,
            }
            targets.push(target);
        }
        for (name, backing) in &stream_backing {
            if let Some(why) = invalid_target_name(name) {
                return Err(SnapshotError::Invalid(why));
            }
            backend
                .check_restore_stream(name, backing)
                .map_err(SnapshotError::Store)?;
        }

        // Nothing is removed or created before every blob is known to be there.
        for (idx, _) in &plan {
            if idx.is_split() {
                for unit in &idx.units {
                    if unit.failure.is_none() {
                        verify_blobs_present(&repo, &unit.files).await?;
                    }
                }
            } else {
                verify_blobs_present(&repo, &idx.files).await?;
            }
        }

        let mut restored_names: Vec<String> = Vec::with_capacity(plan.len());
        let mut restored_shards = 0usize;
        let mut failed_restore_shards = 0usize;
        for ((idx, stream), target_name) in plan.iter().zip(targets) {
            let is_split = idx.is_split();
            let units: Vec<RestoredUnitData> = if is_split {
                idx.units
                    .iter()
                    .filter(|u| u.failure.is_none())
                    .map(|u| RestoredUnitData {
                        shard: u.shard,
                        commit: u.commit.clone(),
                        files: u.files.clone(),
                    })
                    .collect()
            } else {
                Vec::new()
            };
            let ok_units = if is_split {
                units.len()
            } else {
                idx.shard_count
            };
            let bad_units = if is_split {
                idx.shard_count.saturating_sub(ok_units)
            } else {
                0
            };
            let primary_terms: Vec<u64> = if is_split {
                let mut terms = vec![1u64; idx.shard_count.max(1)];
                for unit in &units {
                    if let Some(slot) = terms.get_mut(unit.shard as usize) {
                        *slot = commit_primary_term(&unit.commit);
                    }
                }
                terms
            } else {
                vec![commit_primary_term(&idx.commit)]
            };
            let data = RestoredIndexData {
                repository: repo_name.to_owned(),
                snapshot: snap_name.to_owned(),
                target_name: target_name.clone(),
                source_name: idx.name.clone(),
                mappings_json: idx.mappings_json.clone(),
                settings_json: adjust_restored_settings(&idx.settings_json, req),
                shard_count: idx.shard_count,
                is_split,
                commit: idx.commit.clone(),
                files: idx.files.clone(),
                units,
                primary_terms,
                data_stream: stream.map(|ds| RestoredDataStream {
                    name: req.apply_rename(&ds.name),
                    timestamp_field: ds.timestamp_field.clone(),
                    template: ds.template.clone(),
                    hidden: ds.hidden,
                    allow_custom_routing: ds.allow_custom_routing,
                    created_at_ms: ds.created_at_ms,
                }),
            };
            // A failed restore of one index removes that index itself; the ones that this
            // restore finished before are removed here.
            let mut failure = backend.restore_index(&repo, data).await.err();
            if failure.is_none()
                && let Some(registry) = plugin_registry
                && let Err(err) = registry.run_post_restore_hooks(&target_name).await
            {
                backend.discard_restored(&target_name);
                failure = Some(SnapshotError::from(err));
            }
            if let Some(err) = failure {
                for done in &restored_names {
                    backend.discard_restored(done);
                }
                return Err(err);
            }
            restored_shards += ok_units;
            failed_restore_shards += bad_units;
            restored_names.push(target_name);
        }

        Ok(RestoreResult {
            snapshot: manifest.snapshot,
            indices: restored_names,
            total_shards: restored_shards + failed_restore_shards,
            successful_shards: restored_shards,
            failed_shards: failed_restore_shards,
        })
    }

    /// Returns the manifests that `_status` reports: the running snapshots, or the ones named
    /// by `snap_filter`, optionally of one repository.
    ///
    /// # Errors
    ///
    /// Returns [`SnapshotError`] if a named repository is missing or cannot be read.
    pub async fn list_status(
        &self,
        repo_filter: Option<&str>,
        snap_filter: Option<&str>,
    ) -> Result<Vec<SnapshotManifest>, SnapshotError> {
        let repos: Vec<SnapshotRepository> = match repo_filter {
            Some(name) => vec![self.repos.get(name)?],
            None => self.repos.list(),
        };
        for repo in &repos {
            self.sync_repo(repo, false).await?;
        }
        let named = snap_filter.filter(|f| !f.is_empty() && *f != "_all");
        let guard = self
            .manifests
            .read()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        Ok(guard
            .iter()
            .filter(|((r, s), m)| {
                if let Some(rf) = repo_filter
                    && rf != r
                {
                    return false;
                }
                match named {
                    Some(sf) => sf.split(',').any(|p| glob_match(p.trim(), s)),
                    None => m.state == SnapshotState::InProgress,
                }
            })
            .map(|(_, m)| m.clone())
            .collect())
    }
}

/// Filters `available` names against `patterns` matching OpenSearch 3.10.1
/// `IndexUtils.filterIndices` (with `allowNoIndices = true`).
fn filter_snapshot_names(
    available: &[&str],
    patterns: &[String],
    ignore_unavailable: bool,
) -> Result<Vec<String>, SnapshotError> {
    if patterns.is_empty() || patterns.iter().all(|p| matches!(p.trim(), "_all" | "*")) {
        return Ok(available.iter().map(|s| (*s).to_owned()).collect());
    }
    let trimmed: Vec<&str> = patterns
        .iter()
        .map(|s| s.trim())
        .filter(|s| !s.is_empty())
        .collect();
    if trimmed.is_empty() {
        return Ok(available.iter().map(|s| (*s).to_owned()).collect());
    }
    // Move exclusions to the end so they apply after inclusions, matching IndexUtils.filterIndices.
    let mut ordered: Vec<&str> = Vec::with_capacity(trimmed.len());
    ordered.extend(trimmed.iter().copied().filter(|s| !s.starts_with('-')));
    ordered.extend(trimmed.iter().copied().filter(|s| s.starts_with('-')));

    let mut result: Option<BTreeSet<String>> = None;
    for (i, &raw) in ordered.iter().enumerate() {
        if matches!(raw, "_all" | "*") {
            let set = result.get_or_insert_with(BTreeSet::new);
            for &candidate in available {
                set.insert(candidate.to_owned());
            }
            continue;
        }
        if available.contains(&raw) {
            result
                .get_or_insert_with(BTreeSet::new)
                .insert(raw.to_owned());
            continue;
        }
        let (add, pat) = if let Some(rest) = raw.strip_prefix('+') {
            if i == 0 {
                result = Some(BTreeSet::new());
            }
            (true, rest)
        } else if let Some(rest) = raw.strip_prefix('-') {
            if i == 0 {
                result = Some(available.iter().map(|s| (*s).to_owned()).collect());
            }
            (false, rest)
        } else {
            (true, raw)
        };
        if pat.is_empty() || (!pat.contains('*') && !pat.contains('?')) {
            if !available.contains(&pat) {
                if !ignore_unavailable {
                    return Err(SnapshotError::IndexMissing(pat.to_owned()));
                }
                if result.is_none() {
                    result = Some(BTreeSet::new());
                }
            } else if let Some(set) = &mut result {
                if add {
                    set.insert(pat.to_owned());
                } else {
                    set.remove(pat);
                }
            }
            continue;
        }
        let set = result.get_or_insert_with(BTreeSet::new);
        for &candidate in available {
            if glob_match(pat, candidate) {
                if add {
                    set.insert(candidate.to_owned());
                } else {
                    set.remove(candidate);
                }
            }
        }
    }
    match result {
        Some(set) => Ok(set.into_iter().collect()),
        None => Ok(ordered.into_iter().map(str::to_owned).collect()),
    }
}

#[cfg(test)]
mod restore_option_tests {
    use super::*;

    #[test]
    fn rename_uses_regex_groups_like_java() {
        let req = RestoreRequest {
            rename_pattern: Some("index_(.+)".to_owned()),
            rename_replacement: Some("restored_$1".to_owned()),
            ..RestoreRequest::default()
        };
        assert_eq!(req.apply_rename("index_1"), "restored_1");
        assert_eq!(req.apply_rename("other"), "other");
    }

    #[test]
    fn settings_options_override_and_drop_settings() {
        let req = RestoreRequest {
            include_aliases: false,
            index_settings_json: Some(r#"{"index.number_of_replicas":2}"#.to_owned()),
            ignore_index_settings: vec!["index.refresh_interval".to_owned()],
            ..RestoreRequest::default()
        };
        let stored = r#"{"settings":{"index":{"number_of_replicas":0,"refresh_interval":"1s"}},"aliases":{"a":{}}}"#;
        let out: serde_json::Value =
            serde_json::from_str(&adjust_restored_settings(stored, &req)).unwrap();
        assert_eq!(out["settings"]["index.number_of_replicas"], 2);
        assert!(out["settings"].get("index.refresh_interval").is_none());
        assert!(out.get("aliases").is_none());
    }
}

#[cfg(test)]
mod restore_name_tests {
    use super::*;

    #[test]
    fn restore_targets_follow_the_index_name_rules() {
        assert!(invalid_target_name("copy_1").is_none());
        assert!(invalid_target_name("UPPER").is_some());
        assert!(invalid_target_name("_hidden").is_some());
        assert!(invalid_target_name("a/b").is_some());
        assert!(invalid_target_name("").is_some());
    }

    #[test]
    fn an_invalid_rename_pattern_is_refused() {
        let err = RestoreRequest::from_json(br#"{"rename_pattern":"(","rename_replacement":"x"}"#)
            .expect_err("bad pattern");
        assert!(err.to_string().contains("rename_pattern"));
    }

    #[test]
    fn filter_snapshot_names_follows_index_utils_rules() {
        let avail = ["idx1", "idx2", ".ds-logs-000001"];
        assert_eq!(
            filter_snapshot_names(&avail, &["_all".to_owned()], false).unwrap(),
            vec!["idx1", "idx2", ".ds-logs-000001"]
        );
        assert_eq!(
            filter_snapshot_names(&avail, &["-idx2".to_owned()], false).unwrap(),
            vec![".ds-logs-000001", "idx1"]
        );
        assert_eq!(
            filter_snapshot_names(&avail, &["-idx2".to_owned(), "idx*".to_owned()], false).unwrap(),
            vec!["idx1"]
        );
        assert_eq!(
            filter_snapshot_names(&avail, &["_all".to_owned(), "-idx2".to_owned()], false).unwrap(),
            vec![".ds-logs-000001", "idx1"]
        );
        assert_eq!(
            filter_snapshot_names(&avail, &["+idx1".to_owned()], false).unwrap(),
            vec!["idx1"]
        );
        assert!(matches!(
            filter_snapshot_names(&avail, &["missing".to_owned()], false),
            Err(SnapshotError::IndexMissing(name)) if name == "missing"
        ));
        assert!(
            filter_snapshot_names(&avail, &["missing".to_owned()], true)
                .unwrap()
                .is_empty()
        );
    }

    #[test]
    fn adjust_restored_settings_drops_resize_in_progress_marker() {
        let stored = r#"{"settings":{"__quorix_resize_in_progress":"true","index.__quorix_resize_in_progress":"true","number_of_replicas":1}}"#;
        let req = RestoreRequest {
            index_settings_json: Some(
                r#"{"__quorix_resize_in_progress":"true","index.__quorix_resize_in_progress":"true"}"#
                    .to_owned(),
            ),
            ..RestoreRequest::default()
        };
        let out: serde_json::Value =
            serde_json::from_str(&adjust_restored_settings(stored, &req)).expect("json");
        let settings = out["settings"].as_object().expect("settings");
        assert!(
            !settings.contains_key("__quorix_resize_in_progress"),
            "stored/override must drop raw marker: {settings:?}"
        );
        assert!(
            !settings.contains_key("index.__quorix_resize_in_progress"),
            "stored/override must drop prefixed marker: {settings:?}"
        );
    }
}
