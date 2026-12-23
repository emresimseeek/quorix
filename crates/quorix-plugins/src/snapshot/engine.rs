//! XXH3-128 content-addressed incremental Snapshot/Restore engine.
//!
//! Stores immutable `.qseg`, `.qvec`, and `.del` segment blobs at `blobs/<xxh3_128_hex>` using
//! `PutCasMode::CreateOnly` so incremental snapshots upload only new/changed segment blobs and
//! reuse all previously stored blobs with zero redundant uploads.
//!
//! Strictly 100% safe Rust (`#![deny(unsafe_code)]`).

#![deny(unsafe_code)]

use std::collections::{BTreeMap, BTreeSet};
use std::fmt;
use std::path::PathBuf;
use std::sync::{Arc, RwLock};

use quorix_common::{QuorixClock, QuorixError, SystemClock};
use quorix_storage::{ObjectStoreError, PutCasMode, WAL_FRAME_HEADER_LEN, frame_xxh3_64};

use crate::router::PluginRegistry;
use crate::snapshot::json::{SnapJson, escape_json, glob_match, parse_snap_json};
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

/// Immutable segment file payload supplied when taking a snapshot.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SnapshotSegmentInput {
    /// Segment file name (e.g., `"_0.qseg"`, `"_0.qvec"`, `"_0_1.del"`).
    pub name: String,
    /// Raw immutable bytes of the segment file.
    pub bytes: Vec<u8>,
}

/// Full index snapshot payload supplied by a cluster/shard source.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SnapshotIndexInput {
    /// Index name.
    pub name: String,
    /// Serialized index mappings JSON (e.g. `{"properties":{...}}`).
    pub mappings_json: String,
    /// Serialized index settings JSON (e.g. `{"number_of_shards":1}`).
    pub settings_json: String,
    /// Serialized documents JSON array (e.g. `[{"_id":"1","_source":{...}}]`).
    pub documents_json: String,
    /// Immutable segment files (`.qseg`, `.qvec`, `.del`).
    pub segments: Vec<SnapshotSegmentInput>,
    /// Optional raw vector index payload stored as a content-addressed blob.
    pub vectors: Vec<u8>,
}

/// Content-addressed blob reference stored in a snapshot manifest.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SnapshotBlobRef {
    /// Original logical file name (e.g., `"_0.qseg"` or `"_vectors.qvec"`).
    pub name: String,
    /// 32-character lowercase XXH3-128 hex hash identifying `blobs/<hash>`.
    pub xxh3_128: String,
    /// Uncompressed blob length in bytes.
    pub size_bytes: u64,
}

/// Per-index metadata recorded inside a [`SnapshotManifest`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SnapshotIndexRecord {
    /// Index name at snapshot time.
    pub name: String,
    /// Index mappings JSON.
    pub mappings_json: String,
    /// Index settings JSON.
    pub settings_json: String,
    /// Index documents JSON array (also stored inline for lightweight restore).
    pub documents_json: String,
    /// Content-addressed segment blob references.
    pub segments: Vec<SnapshotBlobRef>,
    /// Optional content-addressed vector blob reference.
    pub vector_blob: Option<SnapshotBlobRef>,
}

/// Upload & deduplication telemetry captured during snapshot creation or cloning.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct SnapshotStats {
    /// Number of new content-addressed blobs uploaded to object storage.
    pub uploaded_blobs: usize,
    /// Number of segment/vector blobs reused without re-uploading.
    pub deduplicated_blobs: usize,
    /// Total bytes uploaded.
    pub uploaded_bytes: u64,
    /// Total bytes avoided via deduplication.
    pub deduplicated_bytes: u64,
    /// Total blob references in the snapshot manifest.
    pub total_blobs: usize,
    /// Total logical bytes represented by the snapshot manifest.
    pub total_bytes: u64,
}

/// Persisted snapshot manifest stored at `manifests/<snapshot_name>.json`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SnapshotManifest {
    /// Repository name.
    pub repository: String,
    /// Snapshot name.
    pub snapshot: String,
    /// Unique snapshot identifier.
    pub uuid: String,
    /// Lifecycle state.
    pub state: SnapshotState,
    /// Start timestamp in Unix epoch milliseconds.
    pub start_time_in_millis: u64,
    /// Completion timestamp in Unix epoch milliseconds.
    pub end_time_in_millis: u64,
    /// Whether global cluster state was captured.
    pub include_global_state: bool,
    /// Captured indices.
    pub indices: Vec<SnapshotIndexRecord>,
    /// Deduplication & upload stats.
    pub stats: SnapshotStats,
    /// Total shard count.
    pub total_shards: usize,
    /// Successful shard count.
    pub successful_shards: usize,
    /// Failed shard count.
    pub failed_shards: usize,
    /// Failure reasons (empty on `SUCCESS`).
    pub failures: Vec<String>,
    /// User metadata of the create request, as a JSON object.
    pub metadata_json: Option<String>,
}

impl SnapshotManifest {
    /// Returns the set of all XXH3-128 blob hashes referenced by this manifest.
    #[must_use]
    pub fn referenced_blob_hashes(&self) -> BTreeSet<String> {
        let mut set = BTreeSet::new();
        for idx in &self.indices {
            for seg in &idx.segments {
                set.insert(seg.xxh3_128.clone());
            }
            if let Some(vb) = &idx.vector_blob {
                set.insert(vb.xxh3_128.clone());
            }
        }
        set
    }

    /// Serializes this manifest to JSON for object storage persistence and REST responses.
    #[must_use]
    pub fn to_manifest_json(&self) -> String {
        let mut out = String::new();
        out.push_str("{\"repository\":\"");
        out.push_str(&escape_json(&self.repository));
        out.push_str("\",\"snapshot\":\"");
        out.push_str(&escape_json(&self.snapshot));
        out.push_str("\",\"uuid\":\"");
        out.push_str(&escape_json(&self.uuid));
        out.push_str("\",\"state\":\"");
        out.push_str(self.state.as_str());
        out.push_str("\",\"start_time_in_millis\":");
        out.push_str(&self.start_time_in_millis.to_string());
        out.push_str(",\"end_time_in_millis\":");
        out.push_str(&self.end_time_in_millis.to_string());
        out.push_str(",\"include_global_state\":");
        out.push_str(if self.include_global_state {
            "true"
        } else {
            "false"
        });
        out.push_str(",\"stats\":{\"uploaded_blobs\":");
        out.push_str(&self.stats.uploaded_blobs.to_string());
        out.push_str(",\"deduplicated_blobs\":");
        out.push_str(&self.stats.deduplicated_blobs.to_string());
        out.push_str(",\"uploaded_bytes\":");
        out.push_str(&self.stats.uploaded_bytes.to_string());
        out.push_str(",\"deduplicated_bytes\":");
        out.push_str(&self.stats.deduplicated_bytes.to_string());
        out.push_str(",\"total_blobs\":");
        out.push_str(&self.stats.total_blobs.to_string());
        out.push_str(",\"total_bytes\":");
        out.push_str(&self.stats.total_bytes.to_string());
        out.push_str("},\"shards\":{\"total\":");
        out.push_str(&self.total_shards.to_string());
        out.push_str(",\"successful\":");
        out.push_str(&self.successful_shards.to_string());
        out.push_str(",\"failed\":");
        out.push_str(&self.failed_shards.to_string());
        out.push_str("},\"failures\":[");
        for (i, f) in self.failures.iter().enumerate() {
            if i > 0 {
                out.push(',');
            }
            out.push('"');
            out.push_str(&escape_json(f));
            out.push('"');
        }
        out.push_str("],");
        if let Some(meta) = &self.metadata_json {
            out.push_str("\"metadata_json\":\"");
            out.push_str(&escape_json(meta));
            out.push_str("\",");
        }
        out.push_str("\"indices\":[");
        for (i, idx) in self.indices.iter().enumerate() {
            if i > 0 {
                out.push(',');
            }
            out.push_str("{\"name\":\"");
            out.push_str(&escape_json(&idx.name));
            out.push_str("\",\"mappings_json\":\"");
            out.push_str(&escape_json(&idx.mappings_json));
            out.push_str("\",\"settings_json\":\"");
            out.push_str(&escape_json(&idx.settings_json));
            out.push_str("\",\"documents_json\":\"");
            out.push_str(&escape_json(&idx.documents_json));
            out.push_str("\",\"segments\":[");
            for (j, seg) in idx.segments.iter().enumerate() {
                if j > 0 {
                    out.push(',');
                }
                out.push_str("{\"name\":\"");
                out.push_str(&escape_json(&seg.name));
                out.push_str("\",\"xxh3_128\":\"");
                out.push_str(&escape_json(&seg.xxh3_128));
                out.push_str("\",\"size_bytes\":");
                out.push_str(&seg.size_bytes.to_string());
                out.push('}');
            }
            out.push_str("],\"vector_blob\":");
            if let Some(vb) = &idx.vector_blob {
                out.push_str("{\"name\":\"");
                out.push_str(&escape_json(&vb.name));
                out.push_str("\",\"xxh3_128\":\"");
                out.push_str(&escape_json(&vb.xxh3_128));
                out.push_str("\",\"size_bytes\":");
                out.push_str(&vb.size_bytes.to_string());
                out.push('}');
            } else {
                out.push_str("null");
            }
            out.push('}');
        }
        out.push_str("]}");
        out
    }

    /// The short form of a snapshot, as returned by `GET /_snapshot/{repo}/{snap}?verbose=false`.
    #[must_use]
    pub fn to_opensearch_json_lite(&self) -> String {
        let names: Vec<String> = self
            .indices
            .iter()
            .map(|i| format!("\"{}\"", escape_json(&i.name)))
            .collect();
        format!(
            "{{\"snapshot\":\"{}\",\"uuid\":\"{}\",\"indices\":[{}],\"state\":\"{}\"}}",
            escape_json(&self.snapshot),
            escape_json(&self.uuid),
            names.join(","),
            self.state.as_str()
        )
    }

    /// The `_status` shape of a snapshot.
    #[must_use]
    pub fn to_status_json(&self) -> String {
        let done = self.state != SnapshotState::InProgress;
        let (done_shards, started) = if done {
            (self.successful_shards, 0)
        } else {
            (0, self.total_shards)
        };
        let time = self
            .end_time_in_millis
            .saturating_sub(self.start_time_in_millis);
        let incr_files = self.stats.uploaded_blobs;
        let incr_bytes = self.stats.uploaded_bytes;
        format!(
            "{{\"snapshot\":\"{}\",\"repository\":\"{}\",\"uuid\":\"{}\",\"state\":\"{}\",\"include_global_state\":{},\"shards_stats\":{{\"initializing\":0,\"started\":{started},\"finalizing\":0,\"done\":{done_shards},\"failed\":{},\"total\":{}}},\"stats\":{{\"incremental\":{{\"file_count\":{incr_files},\"size_in_bytes\":{incr_bytes}}},\"total\":{{\"file_count\":{},\"size_in_bytes\":{}}},\"start_time_in_millis\":{},\"time_in_millis\":{time}}},\"indices\":{{}}}}",
            escape_json(&self.snapshot),
            escape_json(&self.repository),
            escape_json(&self.uuid),
            self.state.as_str(),
            self.include_global_state,
            self.failed_shards,
            self.total_shards,
            self.stats.total_blobs,
            self.stats.total_bytes,
            self.start_time_in_millis,
        )
    }

    /// Serializes this manifest into the OpenSearch `GET /_snapshot/{repo}/{snap}` item shape.
    #[must_use]
    pub fn to_opensearch_json(&self) -> String {
        let mut out = String::new();
        let duration_ms = self
            .end_time_in_millis
            .saturating_sub(self.start_time_in_millis);
        out.push_str("{\"snapshot\":\"");
        out.push_str(&escape_json(&self.snapshot));
        out.push_str("\",\"uuid\":\"");
        out.push_str(&escape_json(&self.uuid));
        out.push_str("\",\"repository\":\"");
        out.push_str(&escape_json(&self.repository));
        out.push_str("\",\"version_id\":137317927,\"version\":\"3.10.1\",\"indices\":[");
        for (i, idx) in self.indices.iter().enumerate() {
            if i > 0 {
                out.push(',');
            }
            out.push('"');
            out.push_str(&escape_json(&idx.name));
            out.push('"');
        }
        out.push_str("],\"include_global_state\":");
        out.push_str(if self.include_global_state {
            "true"
        } else {
            "false"
        });
        if let Some(meta) = &self.metadata_json {
            out.push_str(",\"metadata\":");
            out.push_str(meta);
        }
        out.push_str(",\"state\":\"");
        out.push_str(self.state.as_str());
        out.push_str("\",\"start_time_in_millis\":");
        out.push_str(&self.start_time_in_millis.to_string());
        out.push_str(",\"end_time_in_millis\":");
        out.push_str(&self.end_time_in_millis.to_string());
        out.push_str(",\"duration_in_millis\":");
        out.push_str(&duration_ms.to_string());
        out.push_str(",\"failures\":[");
        for (i, f) in self.failures.iter().enumerate() {
            if i > 0 {
                out.push(',');
            }
            out.push('"');
            out.push_str(&escape_json(f));
            out.push('"');
        }
        out.push_str("],\"shards\":{\"total\":");
        out.push_str(&self.total_shards.to_string());
        out.push_str(",\"failed\":");
        out.push_str(&self.failed_shards.to_string());
        out.push_str(",\"successful\":");
        out.push_str(&self.successful_shards.to_string());
        out.push_str("},\"stats\":{\"uploaded_blobs\":");
        out.push_str(&self.stats.uploaded_blobs.to_string());
        out.push_str(",\"deduplicated_blobs\":");
        out.push_str(&self.stats.deduplicated_blobs.to_string());
        out.push_str(",\"uploaded_bytes\":");
        out.push_str(&self.stats.uploaded_bytes.to_string());
        out.push_str(",\"deduplicated_bytes\":");
        out.push_str(&self.stats.deduplicated_bytes.to_string());
        out.push_str(",\"total_blobs\":");
        out.push_str(&self.stats.total_blobs.to_string());
        out.push_str(",\"total_bytes\":");
        out.push_str(&self.stats.total_bytes.to_string());
        out.push_str("}}");
        out
    }

    /// Parses a persisted manifest JSON document.
    ///
    /// # Errors
    ///
    /// Returns [`SnapshotError::Invalid`] if the JSON is malformed.
    pub fn from_manifest_json(bytes: &[u8]) -> Result<Self, SnapshotError> {
        let val = parse_snap_json(bytes).map_err(SnapshotError::Invalid)?;
        let repository = val
            .get("repository")
            .and_then(SnapJson::as_str)
            .ok_or_else(|| SnapshotError::Invalid("manifest missing repository".to_owned()))?
            .to_owned();
        let snapshot = val
            .get("snapshot")
            .and_then(SnapJson::as_str)
            .ok_or_else(|| SnapshotError::Invalid("manifest missing snapshot".to_owned()))?
            .to_owned();
        let uuid = val
            .get("uuid")
            .and_then(SnapJson::as_str)
            .unwrap_or_default()
            .to_owned();
        let state = val
            .get("state")
            .and_then(SnapJson::as_str)
            .map(SnapshotState::parse)
            .unwrap_or(SnapshotState::Success);
        let start_time_in_millis = val
            .get("start_time_in_millis")
            .and_then(SnapJson::as_u64)
            .unwrap_or(0);
        let end_time_in_millis = val
            .get("end_time_in_millis")
            .and_then(SnapJson::as_u64)
            .unwrap_or(0);
        let include_global_state = val
            .get("include_global_state")
            .and_then(SnapJson::as_bool)
            .unwrap_or(true);

        let stats_obj = val.get("stats");
        let stats = SnapshotStats {
            uploaded_blobs: stats_obj
                .and_then(|s| s.get("uploaded_blobs"))
                .and_then(SnapJson::as_u64)
                .unwrap_or(0) as usize,
            deduplicated_blobs: stats_obj
                .and_then(|s| s.get("deduplicated_blobs"))
                .and_then(SnapJson::as_u64)
                .unwrap_or(0) as usize,
            uploaded_bytes: stats_obj
                .and_then(|s| s.get("uploaded_bytes"))
                .and_then(SnapJson::as_u64)
                .unwrap_or(0),
            deduplicated_bytes: stats_obj
                .and_then(|s| s.get("deduplicated_bytes"))
                .and_then(SnapJson::as_u64)
                .unwrap_or(0),
            total_blobs: stats_obj
                .and_then(|s| s.get("total_blobs"))
                .and_then(SnapJson::as_u64)
                .unwrap_or(0) as usize,
            total_bytes: stats_obj
                .and_then(|s| s.get("total_bytes"))
                .and_then(SnapJson::as_u64)
                .unwrap_or(0),
        };

        let shards_obj = val.get("shards");
        let total_shards = shards_obj
            .and_then(|s| s.get("total"))
            .and_then(SnapJson::as_u64)
            .unwrap_or(0) as usize;
        let successful_shards = shards_obj
            .and_then(|s| s.get("successful"))
            .and_then(SnapJson::as_u64)
            .unwrap_or(0) as usize;
        let failed_shards = shards_obj
            .and_then(|s| s.get("failed"))
            .and_then(SnapJson::as_u64)
            .unwrap_or(0) as usize;

        let failures = val
            .get("failures")
            .and_then(SnapJson::as_array)
            .map(|arr| {
                arr.iter()
                    .filter_map(SnapJson::as_str)
                    .map(str::to_owned)
                    .collect()
            })
            .unwrap_or_default();

        let mut indices = Vec::new();
        if let Some(arr) = val.get("indices").and_then(SnapJson::as_array) {
            for item in arr {
                let name = item
                    .get("name")
                    .and_then(SnapJson::as_str)
                    .unwrap_or_default()
                    .to_owned();
                let mappings_json = item
                    .get("mappings_json")
                    .and_then(SnapJson::as_str)
                    .unwrap_or("{}")
                    .to_owned();
                let settings_json = item
                    .get("settings_json")
                    .and_then(SnapJson::as_str)
                    .unwrap_or("{}")
                    .to_owned();
                let documents_json = item
                    .get("documents_json")
                    .and_then(SnapJson::as_str)
                    .unwrap_or("[]")
                    .to_owned();
                let mut segments = Vec::new();
                if let Some(segs) = item.get("segments").and_then(SnapJson::as_array) {
                    for s in segs {
                        segments.push(SnapshotBlobRef {
                            name: s
                                .get("name")
                                .and_then(SnapJson::as_str)
                                .unwrap_or_default()
                                .to_owned(),
                            xxh3_128: s
                                .get("xxh3_128")
                                .and_then(SnapJson::as_str)
                                .unwrap_or_default()
                                .to_owned(),
                            size_bytes: s.get("size_bytes").and_then(SnapJson::as_u64).unwrap_or(0),
                        });
                    }
                }
                let vector_blob = item.get("vector_blob").and_then(|vb| {
                    let name = vb.get("name")?.as_str()?.to_owned();
                    let xxh3_128 = vb.get("xxh3_128")?.as_str()?.to_owned();
                    let size_bytes = vb.get("size_bytes").and_then(SnapJson::as_u64).unwrap_or(0);
                    Some(SnapshotBlobRef {
                        name,
                        xxh3_128,
                        size_bytes,
                    })
                });
                indices.push(SnapshotIndexRecord {
                    name,
                    mappings_json,
                    settings_json,
                    documents_json,
                    segments,
                    vector_blob,
                });
            }
        }

        Ok(Self {
            repository,
            snapshot,
            uuid,
            state,
            start_time_in_millis,
            end_time_in_millis,
            include_global_state,
            indices,
            stats,
            total_shards,
            successful_shards,
            failed_shards,
            failures,
            metadata_json: val
                .get("metadata_json")
                .and_then(SnapJson::as_str)
                .map(str::to_owned),
        })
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

/// Restored index data materialized from content-addressed blobs during `_restore`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RestoredIndexData {
    /// Target index name (after optional rename).
    pub target_name: String,
    /// Original index name inside the snapshot manifest.
    pub source_name: String,
    /// Restored mappings JSON.
    pub mappings_json: String,
    /// Restored settings JSON.
    pub settings_json: String,
    /// Restored documents JSON array.
    pub documents_json: String,
    /// Restored segment files verified against their XXH3-128 hashes.
    pub segments: Vec<SnapshotSegmentInput>,
    /// Restored vector payload verified against its XXH3-128 hash.
    pub vectors: Vec<u8>,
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
    let mut obj = serde_json::Map::new();
    for (k, v) in merged {
        obj.insert(k, v);
    }
    def.insert("settings".to_owned(), serde_json::Value::Object(obj));
    serde_json::Value::Object(def).to_string()
}

/// Number of primary shards in an index settings document (default 1).
fn shard_count_of(settings_json: &str) -> usize {
    fn find(v: &serde_json::Value) -> Option<usize> {
        let serde_json::Value::Object(o) = v else {
            return None;
        };
        if let Some(n) = o.get("number_of_shards") {
            return match n {
                serde_json::Value::String(t) => t.parse().ok(),
                other => other.as_u64().and_then(|n| usize::try_from(n).ok()),
            };
        }
        o.values().find_map(find)
    }
    serde_json::from_str::<serde_json::Value>(settings_json)
        .ok()
        .and_then(|v| find(&v))
        .unwrap_or(1)
        .max(1)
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
}

impl SnapshotError {
    /// Maps this error to an HTTP status code.
    #[must_use]
    pub const fn status_code(&self) -> u16 {
        match self {
            Self::Repository(e) => e.status_code(),
            Self::SnapshotMissing { .. } | Self::IndexMissing(_) | Self::IndexNotFound(_) => 404,
            Self::AlreadyExists { .. } | Self::Invalid(_) => 400,
            Self::IntegrityMismatch { .. } | Self::Store(_) | Self::Hook(_) => 500,
        }
    }

    /// Maps this error to an OpenSearch exception type.
    #[must_use]
    pub const fn error_type(&self) -> &'static str {
        match self {
            Self::Repository(e) => e.error_type(),
            Self::SnapshotMissing { .. } => "snapshot_missing_exception",
            Self::AlreadyExists { .. } => "invalid_snapshot_name_exception",
            Self::IndexMissing(_) => "snapshot_restore_exception",
            Self::IndexNotFound(_) => "index_not_found_exception",
            Self::Invalid(_) => "illegal_argument_exception",
            Self::IntegrityMismatch { .. } | Self::Store(_) | Self::Hook(_) => "snapshot_exception",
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
            Self::Invalid(msg) | Self::Store(msg) | Self::Hook(msg) => f.write_str(msg),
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

/// Optional source/sink abstraction for reading live indices during snapshot and applying
/// restored indices during `_restore`.
pub trait SnapshotClusterBackend: Send + Sync {
    /// Captures the live indices matching `patterns` (empty = all indices).
    fn capture_indices(&self, patterns: &[String]) -> Vec<SnapshotIndexInput>;

    /// Applies a single restored index into the target cluster/node.
    ///
    /// # Errors
    ///
    /// Returns an error message if restoring the index fails.
    fn restore_index(&self, data: RestoredIndexData) -> Result<(), String>;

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

/// Default in-memory [`SnapshotClusterBackend`] for standalone engines and tests.
#[derive(Debug, Default)]
pub struct InMemorySnapshotCluster {
    indices: RwLock<BTreeMap<String, SnapshotIndexInput>>,
}

impl InMemorySnapshotCluster {
    /// Creates an empty in-memory cluster backend.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Inserts or replaces an index with its segments, mappings, settings, docs, and vectors.
    pub fn put_index(&self, input: SnapshotIndexInput) {
        self.indices
            .write()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .insert(input.name.clone(), input);
    }

    /// Returns a cloned copy of an index if present.
    #[must_use]
    pub fn get_index(&self, name: &str) -> Option<SnapshotIndexInput> {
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
}

impl SnapshotClusterBackend for InMemorySnapshotCluster {
    fn capture_indices(&self, patterns: &[String]) -> Vec<SnapshotIndexInput> {
        let guard = self
            .indices
            .read()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if patterns.is_empty() {
            return guard.values().cloned().collect();
        }
        guard
            .values()
            .filter(|idx| patterns.iter().any(|p| glob_match(p, &idx.name)))
            .cloned()
            .collect()
    }

    fn restore_index(&self, data: RestoredIndexData) -> Result<(), String> {
        let input = SnapshotIndexInput {
            name: data.target_name,
            mappings_json: data.mappings_json,
            settings_json: data.settings_json,
            documents_json: data.documents_json,
            segments: data.segments,
            vectors: data.vectors,
        };
        self.put_index(input);
        Ok(())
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
        Ok(Self {
            indices,
            include_global_state,
            wait_for_completion: wait_for_completion_query,
            metadata_json,
            ignore_unavailable,
        })
    }
}

/// Thread-safe XXH3-128 content-addressed incremental Snapshot/Restore engine.
pub struct SnapshotEngine {
    clock: Arc<dyn QuorixClock>,
    repos: RepositoryRegistry,
    manifests: RwLock<BTreeMap<(String, String), SnapshotManifest>>,
    seq: std::sync::atomic::AtomicU64,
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

    /// Garbage-collects unreferenced content-addressed blobs for `repo_name`.
    ///
    /// # Errors
    ///
    /// Returns [`SnapshotError`] if repository lookup or object store deletion fails.
    pub async fn cleanup_repository(
        &self,
        repo_name: &str,
    ) -> Result<RepositoryCleanupResult, SnapshotError> {
        let referenced = self.referenced_hashes_for_repo(repo_name);
        Ok(self
            .repos
            .cleanup_unreferenced_blobs(repo_name, &referenced)
            .await?)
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

    async fn upload_blob_dedup(
        repo: &SnapshotRepository,
        bytes: &[u8],
    ) -> Result<(String, bool), SnapshotError> {
        let hash = xxh3_128_hex(bytes);
        let key = repo.object_key(&format!("blobs/{hash}"));
        match repo
            .store
            .put_bytes(&key, bytes.to_vec(), PutCasMode::CreateOnly)
            .await
        {
            Ok(_) => Ok((hash, true)),
            Err(ObjectStoreError::AlreadyExists { .. }) => Ok((hash, false)),
            Err(err) => Err(SnapshotError::Store(err.to_string())),
        }
    }

    /// Creates a snapshot of the indices returned by `backend`, deduplicating segment and vector
    /// blobs by their XXH3-128 content hash.
    ///
    /// # Errors
    ///
    /// Returns [`SnapshotError`] if the repository is missing, the snapshot name already exists,
    /// or the backing object store fails.
    pub async fn create_snapshot(
        &self,
        repo_name: &str,
        snap_name: &str,
        req: &CreateSnapshotRequest,
        backend: &dyn SnapshotClusterBackend,
    ) -> Result<SnapshotManifest, SnapshotError> {
        if snap_name.trim().is_empty() {
            return Err(SnapshotError::Invalid(
                "snapshot name must not be empty".to_owned(),
            ));
        }
        let repo = self.repos.get(repo_name)?;
        if repo.read_only() {
            return Err(SnapshotError::Invalid(format!(
                "[{repo_name}] cannot create snapshot in a readonly repository"
            )));
        }
        {
            let guard = self
                .manifests
                .read()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            if guard.contains_key(&(repo_name.to_owned(), snap_name.to_owned())) {
                return Err(SnapshotError::AlreadyExists {
                    repository: repo_name.to_owned(),
                    snapshot: snap_name.to_owned(),
                });
            }
        }

        let start_ms = self.clock.now_unix_ms();
        let seq = self.seq.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        let uuid = format!("snap-{start_ms:x}-{seq:04x}");
        let indices_input = backend.capture_indices(&req.indices);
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
                if !indices_input.iter().any(|i| i.name == p) {
                    return Err(SnapshotError::IndexNotFound(p.to_owned()));
                }
            }
        }
        let shard_total: usize = indices_input
            .iter()
            .map(|i| shard_count_of(&i.settings_json))
            .sum();

        // Insert IN_PROGRESS marker so concurrent _status sees it.
        let in_progress = SnapshotManifest {
            repository: repo_name.to_owned(),
            snapshot: snap_name.to_owned(),
            uuid: uuid.clone(),
            state: SnapshotState::InProgress,
            start_time_in_millis: start_ms,
            end_time_in_millis: 0,
            include_global_state: req.include_global_state,
            indices: Vec::new(),
            stats: SnapshotStats::default(),
            total_shards: shard_total,
            successful_shards: 0,
            failed_shards: 0,
            failures: Vec::new(),
            metadata_json: req.metadata_json.clone(),
        };
        self.manifests
            .write()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .insert((repo_name.to_owned(), snap_name.to_owned()), in_progress);

        let mut stats = SnapshotStats::default();
        let mut recorded_indices = Vec::with_capacity(indices_input.len());

        for idx in indices_input {
            let mut seg_refs = Vec::with_capacity(idx.segments.len());
            for seg in idx.segments {
                let size_bytes = seg.bytes.len() as u64;
                let (hash, uploaded) = Self::upload_blob_dedup(&repo, &seg.bytes).await?;
                if uploaded {
                    stats.uploaded_blobs += 1;
                    stats.uploaded_bytes = stats.uploaded_bytes.saturating_add(size_bytes);
                } else {
                    stats.deduplicated_blobs += 1;
                    stats.deduplicated_bytes = stats.deduplicated_bytes.saturating_add(size_bytes);
                }
                stats.total_blobs += 1;
                stats.total_bytes = stats.total_bytes.saturating_add(size_bytes);
                seg_refs.push(SnapshotBlobRef {
                    name: seg.name,
                    xxh3_128: hash,
                    size_bytes,
                });
            }

            let vector_blob = if idx.vectors.is_empty() {
                None
            } else {
                let size_bytes = idx.vectors.len() as u64;
                let (hash, uploaded) = Self::upload_blob_dedup(&repo, &idx.vectors).await?;
                if uploaded {
                    stats.uploaded_blobs += 1;
                    stats.uploaded_bytes = stats.uploaded_bytes.saturating_add(size_bytes);
                } else {
                    stats.deduplicated_blobs += 1;
                    stats.deduplicated_bytes = stats.deduplicated_bytes.saturating_add(size_bytes);
                }
                stats.total_blobs += 1;
                stats.total_bytes = stats.total_bytes.saturating_add(size_bytes);
                Some(SnapshotBlobRef {
                    name: "_vectors.qvec".to_owned(),
                    xxh3_128: hash,
                    size_bytes,
                })
            };

            recorded_indices.push(SnapshotIndexRecord {
                name: idx.name,
                mappings_json: idx.mappings_json,
                settings_json: idx.settings_json,
                documents_json: idx.documents_json,
                segments: seg_refs,
                vector_blob,
            });
        }

        let end_ms = self.clock.now_unix_ms();
        let shard_count = recorded_indices
            .iter()
            .map(|i| shard_count_of(&i.settings_json))
            .sum();
        let manifest = SnapshotManifest {
            repository: repo_name.to_owned(),
            snapshot: snap_name.to_owned(),
            uuid,
            state: SnapshotState::Success,
            start_time_in_millis: start_ms,
            end_time_in_millis: end_ms,
            include_global_state: req.include_global_state,
            indices: recorded_indices,
            stats,
            total_shards: shard_count,
            successful_shards: shard_count,
            failed_shards: 0,
            failures: Vec::new(),
            metadata_json: req.metadata_json.clone(),
        };

        let manifest_key = repo.object_key(&format!("manifests/{snap_name}.json"));
        repo.store
            .put_bytes(
                &manifest_key,
                manifest.to_manifest_json().into_bytes(),
                PutCasMode::Overwrite,
            )
            .await?;

        self.manifests
            .write()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .insert(
                (repo_name.to_owned(), snap_name.to_owned()),
                manifest.clone(),
            );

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
        if let Some(m) = self
            .manifests
            .read()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .get(&(repo_name.to_owned(), snap_name.to_owned()))
            .cloned()
        {
            return Ok(m);
        }
        let repo = self.repos.get(repo_name)?;
        let manifest_key = repo.object_key(&format!("manifests/{snap_name}.json"));
        let (bytes, _meta) = repo
            .store
            .get_bytes(&manifest_key)
            .await
            .map_err(|e| match e {
                ObjectStoreError::NotFound { .. } => SnapshotError::SnapshotMissing {
                    repository: repo_name.to_owned(),
                    snapshot: snap_name.to_owned(),
                },
                other => SnapshotError::Store(other.to_string()),
            })?;
        let manifest = SnapshotManifest::from_manifest_json(&bytes)?;
        self.manifests
            .write()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .insert(
                (repo_name.to_owned(), snap_name.to_owned()),
                manifest.clone(),
            );
        Ok(manifest)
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
        let _repo = self.repos.get(repo_name)?;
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

    /// Deletes a snapshot manifest (leaving referenced segment blobs intact for other snapshots).
    /// Unreferenced blobs are reclaimed via [`Self::cleanup_repository`].
    ///
    /// # Errors
    ///
    /// Returns [`SnapshotError`] if the repository or snapshot does not exist.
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
        let removed = self
            .manifests
            .write()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .remove(&(repo_name.to_owned(), snap_name.to_owned()));
        let manifest_key = repo.object_key(&format!("manifests/{snap_name}.json"));
        let exists_in_store = repo.store.head(&manifest_key).await.is_ok();
        if removed.is_none() && !exists_in_store {
            return Err(SnapshotError::SnapshotMissing {
                repository: repo_name.to_owned(),
                snapshot: snap_name.to_owned(),
            });
        }
        if exists_in_store {
            repo.store.delete(&manifest_key).await?;
        }
        Ok(())
    }

    /// Server-side manifest clone (`PUT /_snapshot/{repo}/{source}/_clone/{target}`) without
    /// re-uploading any segment blobs.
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
        let repo = self.repos.get(repo_name)?;
        if repo.read_only() {
            return Err(SnapshotError::Invalid(format!(
                "[{repo_name}] cannot create snapshot in a readonly repository"
            )));
        }
        {
            let guard = self
                .manifests
                .read()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            if guard.contains_key(&(repo_name.to_owned(), target_snap.to_owned())) {
                return Err(SnapshotError::AlreadyExists {
                    repository: repo_name.to_owned(),
                    snapshot: target_snap.to_owned(),
                });
            }
        }
        let source = self.load_manifest(repo_name, source_snap).await?;
        let indices: Vec<SnapshotIndexRecord> = if indices_filter.is_empty() {
            source.indices.clone()
        } else {
            source
                .indices
                .iter()
                .filter(|idx| indices_filter.iter().any(|p| glob_match(p, &idx.name)))
                .cloned()
                .collect()
        };
        let mut total_blobs = 0usize;
        let mut total_bytes = 0u64;
        for idx in &indices {
            for seg in &idx.segments {
                total_blobs += 1;
                total_bytes = total_bytes.saturating_add(seg.size_bytes);
            }
            if let Some(vb) = &idx.vector_blob {
                total_blobs += 1;
                total_bytes = total_bytes.saturating_add(vb.size_bytes);
            }
        }
        let now = self.clock.now_unix_ms();
        let seq = self.seq.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        let cloned = SnapshotManifest {
            repository: repo_name.to_owned(),
            snapshot: target_snap.to_owned(),
            uuid: format!("snap-{now:x}-{seq:04x}"),
            state: SnapshotState::Success,
            start_time_in_millis: now,
            end_time_in_millis: now,
            include_global_state: false,
            stats: SnapshotStats {
                uploaded_blobs: 0,
                deduplicated_blobs: total_blobs,
                uploaded_bytes: 0,
                deduplicated_bytes: total_bytes,
                total_blobs,
                total_bytes,
            },
            total_shards: indices
                .iter()
                .map(|i| shard_count_of(&i.settings_json))
                .sum(),
            successful_shards: indices
                .iter()
                .map(|i| shard_count_of(&i.settings_json))
                .sum(),
            failed_shards: 0,
            failures: Vec::new(),
            metadata_json: None,
            indices,
        };
        let manifest_key = repo.object_key(&format!("manifests/{target_snap}.json"));
        repo.store
            .put_bytes(
                &manifest_key,
                cloned.to_manifest_json().into_bytes(),
                PutCasMode::Overwrite,
            )
            .await?;
        self.manifests
            .write()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .insert(
                (repo_name.to_owned(), target_snap.to_owned()),
                cloned.clone(),
            );
        Ok(cloned)
    }

    /// Restores a snapshot from `repo_name` into `backend`, verifying every segment/vector blob
    /// against its XXH3-128 content hash, and invokes
    /// [`PluginRegistry::run_post_restore_hooks`] for each restored index.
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
        let manifest = self.load_manifest(repo_name, snap_name).await?;

        let selected: Vec<&SnapshotIndexRecord> = if req.indices.is_empty() {
            manifest.indices.iter().collect()
        } else {
            let mut matched = Vec::new();
            for pat in &req.indices {
                let mut found = false;
                for idx in &manifest.indices {
                    if glob_match(pat, &idx.name) {
                        if !matched
                            .iter()
                            .any(|m: &&SnapshotIndexRecord| m.name == idx.name)
                        {
                            matched.push(idx);
                        }
                        found = true;
                    }
                }
                if !found && !req.ignore_unavailable {
                    return Err(SnapshotError::IndexMissing(pat.clone()));
                }
            }
            matched
        };

        let mut targets: Vec<String> = Vec::with_capacity(selected.len());
        for idx in &selected {
            let target = req.apply_rename(&idx.name);
            if let Some(why) = invalid_target_name(&target) {
                return Err(SnapshotError::Invalid(why));
            }
            if targets.contains(&target) {
                return Err(SnapshotError::Invalid(format!(
                    "indices {:?} are renamed to the same index [{target}]",
                    selected.iter().map(|i| i.name.as_str()).collect::<Vec<_>>()
                )));
            }
            backend
                .check_restore_target(&target)
                .map_err(SnapshotError::Store)?;
            targets.push(target);
        }

        let mut restored_names = Vec::with_capacity(selected.len());
        let mut restored_shards = 0usize;
        for idx in selected {
            restored_shards += shard_count_of(&idx.settings_json);
            let mut segments = Vec::with_capacity(idx.segments.len());
            for seg_ref in &idx.segments {
                let key = repo.object_key(&format!("blobs/{}", seg_ref.xxh3_128));
                let (bytes, _meta) = repo.store.get_bytes(&key).await?;
                let actual = xxh3_128_hex(&bytes);
                if actual != seg_ref.xxh3_128 {
                    return Err(SnapshotError::IntegrityMismatch {
                        expected: seg_ref.xxh3_128.clone(),
                        actual,
                    });
                }
                segments.push(SnapshotSegmentInput {
                    name: seg_ref.name.clone(),
                    bytes,
                });
            }

            let vectors = if let Some(vb) = &idx.vector_blob {
                let key = repo.object_key(&format!("blobs/{}", vb.xxh3_128));
                let (bytes, _meta) = repo.store.get_bytes(&key).await?;
                let actual = xxh3_128_hex(&bytes);
                if actual != vb.xxh3_128 {
                    return Err(SnapshotError::IntegrityMismatch {
                        expected: vb.xxh3_128.clone(),
                        actual,
                    });
                }
                bytes
            } else {
                Vec::new()
            };

            let target_name = req.apply_rename(&idx.name);
            backend
                .restore_index(RestoredIndexData {
                    target_name: target_name.clone(),
                    source_name: idx.name.clone(),
                    mappings_json: idx.mappings_json.clone(),
                    settings_json: adjust_restored_settings(&idx.settings_json, req),
                    documents_json: idx.documents_json.clone(),
                    segments,
                    vectors,
                })
                .map_err(SnapshotError::Store)?;

            if let Some(registry) = plugin_registry {
                registry.run_post_restore_hooks(&target_name).await?;
            }
            restored_names.push(target_name);
        }

        let count = restored_shards;
        Ok(RestoreResult {
            snapshot: manifest.snapshot,
            indices: restored_names,
            total_shards: count,
            successful_shards: count,
            failed_shards: 0,
        })
    }

    /// Returns status manifests filtered by optional repository and snapshot pattern.
    #[must_use]
    pub fn list_status(
        &self,
        repo_filter: Option<&str>,
        snap_filter: Option<&str>,
    ) -> Vec<SnapshotManifest> {
        let guard = self
            .manifests
            .read()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        guard
            .iter()
            .filter(|((r, s), _)| {
                if let Some(rf) = repo_filter
                    && rf != r
                {
                    return false;
                }
                if let Some(sf) = snap_filter
                    && sf != "_all"
                    && !glob_match(sf, s)
                {
                    return false;
                }
                true
            })
            .map(|(_, m)| m.clone())
            .collect()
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

    #[test]
    fn shard_count_reads_nested_and_string_values() {
        assert_eq!(
            shard_count_of(r#"{"settings":{"index":{"number_of_shards":"3"}}}"#),
            3
        );
        assert_eq!(shard_count_of("{}"), 1);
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
}
