//! The manifest of a snapshot: what it holds of each index (definition and file list, never
//! documents), how it ended, and the OpenSearch shapes it is reported in.

#![deny(unsafe_code)]

use std::collections::BTreeSet;

use serde_json::{Map, Value, json};

use crate::snapshot::data::{SnapshotFileRef, UploadedIndex, chunk_hashes, count_files};
use crate::snapshot::engine::{SnapshotError, SnapshotState};

/// File and byte counts of a snapshot, as `_status` reports them.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct SnapshotStats {
    /// Files that this snapshot had to write (at least one chunk was new).
    pub incremental_file_count: usize,
    /// Bytes that this snapshot wrote.
    pub incremental_size: u64,
    /// Files the snapshot consists of.
    pub total_file_count: usize,
    /// Bytes the snapshot consists of.
    pub total_size: u64,
}

impl SnapshotStats {
    pub(crate) fn add(&mut self, other: Self) {
        self.incremental_file_count += other.incremental_file_count;
        self.incremental_size = self.incremental_size.saturating_add(other.incremental_size);
        self.total_file_count += other.total_file_count;
        self.total_size = self.total_size.saturating_add(other.total_size);
    }

    fn of(files: &[SnapshotFileRef]) -> Self {
        let (total_file_count, total_size, incremental_file_count, incremental_size) =
            count_files(files);
        Self {
            incremental_file_count,
            incremental_size,
            total_file_count,
            total_size,
        }
    }

    fn to_status(self) -> Value {
        json!({
            "incremental": {
                "file_count": self.incremental_file_count,
                "size_in_bytes": self.incremental_size,
            },
            "total": {
                "file_count": self.total_file_count,
                "size_in_bytes": self.total_size,
            },
        })
    }
}

/// An index that a snapshot could not take.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SnapshotFailure {
    /// Index name.
    pub index: String,
    /// Index uuid.
    pub index_uuid: String,
    /// Shard number.
    pub shard_id: usize,
    /// Why it failed.
    pub reason: String,
    /// Node that tried, when known.
    pub node_id: Option<String>,
}

impl SnapshotFailure {
    fn to_value(&self) -> Value {
        json!({
            "index": self.index,
            "index_uuid": self.index_uuid,
            "shard_id": self.shard_id,
            "reason": self.reason,
            "node_id": self.node_id,
            "status": "INTERNAL_SERVER_ERROR",
        })
    }

    fn from_value(v: &Value) -> Self {
        let text = |k: &str| {
            v.get(k)
                .and_then(Value::as_str)
                .unwrap_or_default()
                .to_owned()
        };
        Self {
            index: text("index"),
            index_uuid: text("index_uuid"),
            shard_id: v
                .get("shard_id")
                .and_then(Value::as_u64)
                .and_then(|n| usize::try_from(n).ok())
                .unwrap_or(0),
            reason: text("reason"),
            node_id: v.get("node_id").and_then(Value::as_str).map(str::to_owned),
        }
    }
}

/// A data stream of a snapshot: its definition; its backing indices are indices of the snapshot.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SnapshotDataStream {
    /// Data stream name.
    pub name: String,
    /// Timestamp field.
    pub timestamp_field: String,
    /// Generation of the last backing index.
    pub generation: u64,
    /// Backing indices, oldest first (the last one takes the writes).
    pub backing_indices: Vec<String>,
    /// Template the stream was created from.
    pub template: String,
    /// Whether the stream is hidden.
    pub hidden: bool,
    /// Whether custom routing is allowed.
    pub allow_custom_routing: bool,
    /// Creation time, Unix epoch milliseconds.
    pub created_at_ms: i64,
}

impl SnapshotDataStream {
    fn to_value(&self) -> Value {
        json!({
            "name": self.name,
            "timestamp_field": self.timestamp_field,
            "generation": self.generation,
            "backing_indices": self.backing_indices,
            "template": self.template,
            "hidden": self.hidden,
            "allow_custom_routing": self.allow_custom_routing,
            "created_at_ms": self.created_at_ms,
        })
    }

    fn from_value(v: &Value) -> Option<Self> {
        let text = |k: &str| v.get(k).and_then(Value::as_str).map(str::to_owned);
        Some(Self {
            name: text("name")?,
            timestamp_field: text("timestamp_field")?,
            generation: v.get("generation").and_then(Value::as_u64).unwrap_or(1),
            backing_indices: v
                .get("backing_indices")?
                .as_array()?
                .iter()
                .filter_map(|b| b.as_str().map(str::to_owned))
                .collect(),
            template: text("template").unwrap_or_default(),
            hidden: v.get("hidden").and_then(Value::as_bool).unwrap_or(false),
            allow_custom_routing: v
                .get("allow_custom_routing")
                .and_then(Value::as_bool)
                .unwrap_or(false),
            created_at_ms: v.get("created_at_ms").and_then(Value::as_i64).unwrap_or(0),
        })
    }
}

/// Per-index part of a manifest.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SnapshotIndexRecord {
    /// Index name at snapshot time.
    pub name: String,
    /// Uuid of the index at snapshot time.
    pub uuid: String,
    /// Index mappings JSON.
    pub mappings_json: String,
    /// Stored definition JSON: settings, blocks, aliases.
    pub settings_json: String,
    /// Number of primary shards.
    pub shard_count: usize,
    /// Content of the commit file; it is kept in the manifest and counts as a file.
    pub commit: Vec<u8>,
    /// Whether this snapshot wrote the commit (a clone refers to the one of its source).
    pub commit_new: bool,
    /// The files of the commit.
    pub files: Vec<SnapshotFileRef>,
    /// Why the index could not be taken; it has no files then.
    pub failure: Option<String>,
    /// Start of the copy of this index, Unix epoch milliseconds.
    pub start_time_in_millis: u64,
    /// Duration of the copy of this index.
    pub time_in_millis: u64,
}

impl SnapshotIndexRecord {
    /// Counts of the files of this index.
    #[must_use]
    pub fn stats(&self) -> SnapshotStats {
        let mut stats = SnapshotStats::of(&self.files);
        if !self.commit.is_empty() {
            let len = self.commit.len() as u64;
            stats.total_file_count += 1;
            stats.total_size += len;
            if self.commit_new {
                stats.incremental_file_count += 1;
                stats.incremental_size += len;
            }
        }
        stats
    }

    pub(crate) fn uploaded(&self) -> UploadedIndex {
        UploadedIndex {
            commit: self.commit.clone(),
            files: self.files.clone(),
        }
    }

    fn to_value(&self) -> Value {
        let up = self.uploaded().to_value();
        json!({
            "name": self.name,
            "uuid": self.uuid,
            "mappings": self.mappings_json,
            "settings": self.settings_json,
            "shard_count": self.shard_count,
            "commit": up["commit"],
            "commit_new": self.commit_new,
            "files": up["files"],
            "failure": self.failure,
            "start_time_in_millis": self.start_time_in_millis,
            "time_in_millis": self.time_in_millis,
        })
    }

    fn from_value(v: &Value) -> Result<Self, SnapshotError> {
        let text = |k: &str| {
            v.get(k)
                .and_then(Value::as_str)
                .unwrap_or_default()
                .to_owned()
        };
        let up = UploadedIndex::from_value(&json!({
            "commit": v.get("commit").cloned().unwrap_or_else(|| json!("")),
            "files": v.get("files").cloned().unwrap_or_else(|| json!([])),
        }))?;
        Ok(Self {
            name: text("name"),
            uuid: text("uuid"),
            mappings_json: text("mappings"),
            settings_json: text("settings"),
            shard_count: v
                .get("shard_count")
                .and_then(Value::as_u64)
                .and_then(|n| usize::try_from(n).ok())
                .unwrap_or(1)
                .max(1),
            commit: up.commit,
            commit_new: v.get("commit_new").and_then(Value::as_bool).unwrap_or(true),
            files: up.files,
            failure: v.get("failure").and_then(Value::as_str).map(str::to_owned),
            start_time_in_millis: v
                .get("start_time_in_millis")
                .and_then(Value::as_u64)
                .unwrap_or(0),
            time_in_millis: v.get("time_in_millis").and_then(Value::as_u64).unwrap_or(0),
        })
    }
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
    /// Why the snapshot failed, for `FAILED`.
    pub reason: Option<String>,
    /// Start timestamp in Unix epoch milliseconds.
    pub start_time_in_millis: u64,
    /// Completion timestamp in Unix epoch milliseconds.
    pub end_time_in_millis: u64,
    /// Whether global cluster state was captured.
    pub include_global_state: bool,
    /// Captured indices.
    pub indices: Vec<SnapshotIndexRecord>,
    /// Captured data streams; their backing indices are among `indices`.
    pub data_streams: Vec<SnapshotDataStream>,
    /// Total shard count.
    pub total_shards: usize,
    /// Successful shard count.
    pub successful_shards: usize,
    /// Failed shard count.
    pub failed_shards: usize,
    /// The indices that failed (empty on `SUCCESS`).
    pub failures: Vec<SnapshotFailure>,
    /// User metadata of the create request, as a JSON object.
    pub metadata_json: Option<String>,
}

/// `2026-01-02T03:04:05.678Z` for a Unix time in milliseconds.
fn iso(ms: u64) -> String {
    let secs = ms / 1000;
    let days = i64::try_from(secs / 86_400).unwrap_or(0);
    let rem = secs % 86_400;
    // Civil date from days since 1970-01-01.
    let z = days + 719_468;
    let era = z.div_euclid(146_097);
    let doe = z.rem_euclid(146_097);
    let yoe = (doe - doe / 1460 + doe / 36_524 - doe / 146_096) / 365;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let day = doy - (153 * mp + 2) / 5 + 1;
    let month = if mp < 10 { mp + 3 } else { mp - 9 };
    let year = yoe + era * 400 + i64::from(month <= 2);
    format!(
        "{year:04}-{month:02}-{day:02}T{:02}:{:02}:{:02}.{:03}Z",
        rem / 3600,
        rem % 3600 / 60,
        rem % 60,
        ms % 1000
    )
}

impl SnapshotManifest {
    /// Every blob hash that this manifest refers to.
    #[must_use]
    pub fn referenced_blob_hashes(&self) -> BTreeSet<String> {
        self.indices
            .iter()
            .flat_map(|i| chunk_hashes(&i.files))
            .map(str::to_owned)
            .collect()
    }

    /// The counts of all files of the snapshot.
    #[must_use]
    pub fn stats(&self) -> SnapshotStats {
        let mut stats = SnapshotStats::default();
        for idx in &self.indices {
            stats.add(idx.stats());
        }
        stats
    }

    /// Serializes this manifest to JSON for object storage persistence.
    #[must_use]
    pub fn to_manifest_json(&self) -> String {
        let indices: Vec<Value> = self
            .indices
            .iter()
            .map(SnapshotIndexRecord::to_value)
            .collect();
        json!({
            "format": 2,
            "repository": self.repository,
            "snapshot": self.snapshot,
            "uuid": self.uuid,
            "state": self.state.as_str(),
            "reason": self.reason,
            "start_time_in_millis": self.start_time_in_millis,
            "end_time_in_millis": self.end_time_in_millis,
            "include_global_state": self.include_global_state,
            "total_shards": self.total_shards,
            "successful_shards": self.successful_shards,
            "failed_shards": self.failed_shards,
            "failures": self.failures.iter().map(SnapshotFailure::to_value).collect::<Vec<_>>(),
            "metadata": self
                .metadata_json
                .as_deref()
                .and_then(|m| serde_json::from_str::<Value>(m).ok()),
            "indices": indices,
            "data_streams": self
                .data_streams
                .iter()
                .map(SnapshotDataStream::to_value)
                .collect::<Vec<_>>(),
        })
        .to_string()
    }

    /// Parses a persisted manifest document.
    ///
    /// # Errors
    ///
    /// Returns [`SnapshotError::Invalid`] if the document is malformed.
    pub fn from_manifest_json(bytes: &[u8]) -> Result<Self, SnapshotError> {
        let v: Value = serde_json::from_slice(bytes)
            .map_err(|e| SnapshotError::Invalid(format!("invalid snapshot manifest: {e}")))?;
        let text = |k: &str| -> Result<String, SnapshotError> {
            v.get(k)
                .and_then(Value::as_str)
                .map(str::to_owned)
                .ok_or_else(|| SnapshotError::Invalid(format!("manifest missing {k}")))
        };
        let count = |k: &str| {
            v.get(k)
                .and_then(Value::as_u64)
                .and_then(|n| usize::try_from(n).ok())
                .unwrap_or(0)
        };
        let mut indices = Vec::new();
        if let Some(arr) = v.get("indices").and_then(Value::as_array) {
            for item in arr {
                indices.push(SnapshotIndexRecord::from_value(item)?);
            }
        }
        Ok(Self {
            repository: text("repository")?,
            snapshot: text("snapshot")?,
            uuid: v
                .get("uuid")
                .and_then(Value::as_str)
                .unwrap_or_default()
                .to_owned(),
            state: SnapshotState::parse(v.get("state").and_then(Value::as_str).unwrap_or("")),
            reason: v.get("reason").and_then(Value::as_str).map(str::to_owned),
            start_time_in_millis: v
                .get("start_time_in_millis")
                .and_then(Value::as_u64)
                .unwrap_or(0),
            end_time_in_millis: v
                .get("end_time_in_millis")
                .and_then(Value::as_u64)
                .unwrap_or(0),
            include_global_state: v
                .get("include_global_state")
                .and_then(Value::as_bool)
                .unwrap_or(true),
            indices,
            data_streams: v
                .get("data_streams")
                .and_then(Value::as_array)
                .map(|a| {
                    a.iter()
                        .filter_map(SnapshotDataStream::from_value)
                        .collect()
                })
                .unwrap_or_default(),
            total_shards: count("total_shards"),
            successful_shards: count("successful_shards"),
            failed_shards: count("failed_shards"),
            failures: v
                .get("failures")
                .and_then(Value::as_array)
                .map(|a| a.iter().map(SnapshotFailure::from_value).collect())
                .unwrap_or_default(),
            metadata_json: v
                .get("metadata")
                .filter(|m| m.is_object())
                .map(Value::to_string),
        })
    }

    fn data_stream_names(&self) -> Vec<&str> {
        self.data_streams.iter().map(|d| d.name.as_str()).collect()
    }

    fn index_names(&self) -> Vec<&str> {
        self.indices.iter().map(|i| i.name.as_str()).collect()
    }

    /// The short form of a snapshot, as returned by `GET /_snapshot/{repo}/{snap}?verbose=false`.
    #[must_use]
    pub fn to_opensearch_json_lite(&self) -> String {
        json!({
            "snapshot": self.snapshot,
            "uuid": self.uuid,
            "indices": self.index_names(),
            "data_streams": self.data_stream_names(),
            "state": self.state.as_str(),
        })
        .to_string()
    }

    /// Serializes this manifest into the OpenSearch `GET /_snapshot/{repo}/{snap}` item shape.
    #[must_use]
    pub fn to_opensearch_json(&self) -> String {
        let mut o = Map::new();
        o.insert("snapshot".into(), json!(self.snapshot));
        o.insert("uuid".into(), json!(self.uuid));
        o.insert("repository".into(), json!(self.repository));
        o.insert("version_id".into(), json!(137_317_927));
        o.insert("version".into(), json!("3.10.1"));
        o.insert("indices".into(), json!(self.index_names()));
        o.insert("data_streams".into(), json!(self.data_stream_names()));
        o.insert(
            "include_global_state".into(),
            json!(self.include_global_state),
        );
        if let Some(meta) = self
            .metadata_json
            .as_deref()
            .and_then(|m| serde_json::from_str::<Value>(m).ok())
        {
            o.insert("metadata".into(), meta);
        }
        o.insert("state".into(), json!(self.state.as_str()));
        if let Some(reason) = &self.reason {
            o.insert("reason".into(), json!(reason));
        }
        o.insert("start_time".into(), json!(iso(self.start_time_in_millis)));
        o.insert(
            "start_time_in_millis".into(),
            json!(self.start_time_in_millis),
        );
        if self.state != SnapshotState::InProgress {
            o.insert("end_time".into(), json!(iso(self.end_time_in_millis)));
            o.insert("end_time_in_millis".into(), json!(self.end_time_in_millis));
            o.insert(
                "duration_in_millis".into(),
                json!(
                    self.end_time_in_millis
                        .saturating_sub(self.start_time_in_millis)
                ),
            );
        }
        o.insert(
            "failures".into(),
            Value::Array(
                self.failures
                    .iter()
                    .map(SnapshotFailure::to_value)
                    .collect(),
            ),
        );
        o.insert(
            "shards".into(),
            json!({
                "total": self.total_shards,
                "failed": self.failed_shards,
                "successful": self.successful_shards,
            }),
        );
        Value::Object(o).to_string()
    }

    /// The `_status` shape of a snapshot, with the counts of its files per index.
    #[must_use]
    pub fn to_status_json(&self) -> String {
        let running = self.state == SnapshotState::InProgress;
        let end = if running {
            self.start_time_in_millis
        } else {
            self.end_time_in_millis
        };
        let time = end.saturating_sub(self.start_time_in_millis);
        let done = self.successful_shards;
        let started = if running { self.total_shards } else { 0 };
        let mut indices = Map::new();
        for idx in &self.indices {
            let failed = idx.failure.is_some();
            let stats = idx.stats();
            let shards_stats = json!({
                "initializing": 0,
                "started": 0,
                "finalizing": 0,
                "done": if failed { 0 } else { idx.shard_count },
                "failed": if failed { idx.shard_count } else { 0 },
                "total": idx.shard_count,
            });
            let mut shard = json!({
                "stage": if failed { "FAILURE" } else { "DONE" },
                "stats": {
                    "incremental": {
                        "file_count": stats.incremental_file_count,
                        "size_in_bytes": stats.incremental_size,
                    },
                    "total": {
                        "file_count": stats.total_file_count,
                        "size_in_bytes": stats.total_size,
                    },
                    "start_time_in_millis": idx.start_time_in_millis,
                    "time_in_millis": idx.time_in_millis,
                },
            });
            if let (Some(reason), Some(obj)) = (&idx.failure, shard.as_object_mut()) {
                obj.insert("reason".into(), json!(reason));
            }
            let mut istats = stats.to_status();
            if let Some(obj) = istats.as_object_mut() {
                obj.insert(
                    "start_time_in_millis".into(),
                    json!(idx.start_time_in_millis),
                );
                obj.insert("time_in_millis".into(), json!(idx.time_in_millis));
            }
            indices.insert(
                idx.name.clone(),
                json!({
                    "shards_stats": shards_stats,
                    "stats": istats,
                    "shards": { "0": shard },
                }),
            );
        }
        let mut stats = self.stats().to_status();
        if let Some(obj) = stats.as_object_mut() {
            obj.insert(
                "start_time_in_millis".into(),
                json!(self.start_time_in_millis),
            );
            obj.insert("time_in_millis".into(), json!(time));
        }
        json!({
            "snapshot": self.snapshot,
            "repository": self.repository,
            "uuid": self.uuid,
            "state": self.state.as_str(),
            "include_global_state": self.include_global_state,
            "shards_stats": {
                "initializing": 0,
                "started": started,
                "finalizing": 0,
                "done": done,
                "failed": self.failed_shards,
                "total": self.total_shards,
            },
            "stats": stats,
            "indices": indices,
        })
        .to_string()
    }

    /// One row of `_cat/snapshots`.
    #[must_use]
    pub fn cat_row(&self) -> [String; 12] {
        let end = if self.state == SnapshotState::InProgress {
            self.start_time_in_millis
        } else {
            self.end_time_in_millis
        };
        let status = match self.state {
            SnapshotState::InProgress => "IN_PROGRESS",
            SnapshotState::Success => "SUCCESS",
            SnapshotState::Partial => "PARTIAL",
            SnapshotState::Failed => "FAILED",
        };
        let clock = |ms: u64| iso(ms)[11..19].to_owned();
        [
            self.snapshot.clone(),
            status.to_owned(),
            (self.start_time_in_millis / 1000).to_string(),
            clock(self.start_time_in_millis),
            (end / 1000).to_string(),
            clock(end),
            format!("{}ms", end.saturating_sub(self.start_time_in_millis)),
            self.indices.len().to_string(),
            self.successful_shards.to_string(),
            self.failed_shards.to_string(),
            self.total_shards.to_string(),
            self.reason.clone().unwrap_or_default(),
        ]
    }
}
