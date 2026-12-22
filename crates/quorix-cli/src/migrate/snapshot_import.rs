//! Offline OpenSearch snapshot import (`quorix migrate snapshot-import`).
//!
//! Bridges an OpenSearch 2.x/3.x snapshot repository (`fs://` / local path or `s3://bucket/prefix`)
//! directly into a live Quorix cluster without contacting the source OpenSearch cluster. The
//! importer understands repository metadata (`index-N`), snapshot metadata (`snap-*.dat` /
//! `meta-*.dat`), per-index mappings/settings/aliases, and shard stored-`_source` blobs encoded as
//! NDJSON, JSON arrays, gzip, or chunked payloads. Blob integrity is verified with XXH3-64 and
//! documents are streamed into native `.qseg` shards through `_bulk` + `_refresh`.
//!
//! ## Zero-downtime cutover runbook
//!
//! 1. **Dual-write** — enable application dual-write (or mirror ingestion) so new writes land in
//!    both OpenSearch and Quorix while historical data is still in OpenSearch.
//! 2. **Snapshot backfill** — run `quorix migrate snapshot-import --repo <fs|s3://...>
//!    --snapshot <name> --target <quorix-url>` to replay the historical snapshot into native
//!    Quorix shards without touching the live source cluster.
//! 3. **Shadow-diff** — run `quorix migrate shadow-diff --source <os-url> --target <quorix-url>
//!    --queries <ndjson-path> --sample-rate 0.1` to replay 1%–100% of production search traffic
//!    concurrently. Gate cutover on 100% hit-count parity, Top-10 match, Kendall tau ≈ 1.0, and
//!    zero errors.
//! 4. **Cutover** — run `quorix migrate verify --source <os-url> --target <quorix-url> --json`,
//!    switch clients to Quorix, and retire dual-write.

use std::collections::{BTreeMap, BTreeSet};
use std::path::PathBuf;
use std::sync::Arc;
use std::time::Instant;

use quorix_common::{CircuitBreakerRegistry, MemoryBudget, MemoryProfile};
use quorix_http::{ContentEncoding, FullBytesBody, decompress_request_body};
use quorix_storage::{
    CloudObjectStore, ObjectStoreBackendConfig, ObjectStoreError, QuorixObjectStore,
};
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value, json};
use xxhash_rust::xxh3::{Xxh3, xxh3_64};

use super::clone_meta::strip_readonly_settings;
use super::http_client::{HttpClientConfig, MigrateHttpClient, MigrateHttpError};

/// Default `_bulk` batch size for `snapshot-import`.
pub const DEFAULT_SNAPSHOT_IMPORT_BATCH_SIZE: usize = 500;
/// Maximum retry attempts for a failed snapshot `_bulk` batch.
const MAX_BULK_RETRIES: usize = 4;
/// Maximum decompressed source-blob size (`256 MiB`).
const MAX_DECOMPRESSED_BLOB_BYTES: u64 = 256 * 1024 * 1024;

/// Parsed CLI flags for `quorix migrate snapshot-import`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SnapshotImportArgs {
    /// Repository location (`--repo <fs-path|fs://path|s3://bucket/prefix>`).
    pub repo: String,
    /// Snapshot name to import (`--snapshot <name>`).
    pub snapshot: String,
    /// Target Quorix URL (`--target <url>`).
    pub target: String,
    /// Optional Basic Auth for the target cluster (`--user <user:pass>`).
    pub user: Option<String>,
    /// Optional PEM CA certificate path (`--ca-cert <path>`).
    pub ca_cert: Option<PathBuf>,
    /// Skip TLS certificate verification (`--insecure`).
    pub insecure: bool,
    /// Optional explicit index allowlist (`--indices <csv>`); supports wildcard patterns.
    pub indices: Option<Vec<String>>,
    /// Documents per `_bulk` batch (`--batch-size <N>`).
    pub batch_size: usize,
    /// Parse and plan without mutating the target cluster (`--dry-run`).
    pub dry_run: bool,
    /// Emit structured JSON output (`--json`).
    pub json: bool,
}

/// Per-blob integrity result.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SnapshotBlobCheck {
    pub path: String,
    pub bytes: u64,
    pub xxh3: String,
    pub expected_xxh3: Option<String>,
    pub matched: bool,
}

/// Per-index import result.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SnapshotIndexResult {
    pub index: String,
    pub uuid: Option<String>,
    pub docs_planned: u64,
    pub docs_imported: u64,
    pub docs_copied: u64,
    pub batches: u64,
    pub blobs: usize,
    pub bytes_read: u64,
    pub source_xxh3: String,
    pub aliases: Vec<String>,
    pub blob_checks: Vec<SnapshotBlobCheck>,
    pub elapsed_ms: u64,
    pub planned: bool,
    pub failed: u64,
    pub errors: Vec<String>,
}

/// Full report produced by [`run_snapshot_import`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SnapshotImportReport {
    pub repo: String,
    pub snapshot: String,
    pub target: String,
    pub dry_run: bool,
    pub indices: Vec<SnapshotIndexResult>,
    pub total_indices: usize,
    pub docs_planned: u64,
    pub docs_imported: u64,
    pub docs_copied: u64,
    pub batches: u64,
    pub bytes_read: u64,
    pub elapsed_ms: u64,
    pub docs_per_sec: f64,
    pub failed: u64,
    pub errors: Vec<String>,
}

impl SnapshotImportReport {
    /// Returns exit code `0` when all metadata/docs succeeded, `2` otherwise.
    #[must_use]
    pub fn exit_code(&self) -> u8 {
        if self.failed > 0 || !self.errors.is_empty() {
            2
        } else {
            0
        }
    }
}

#[derive(Debug, Clone)]
struct RepoReader {
    store: Arc<dyn QuorixObjectStore>,
    prefix: String,
}

impl RepoReader {
    fn prefixed(&self, rel: &str) -> String {
        let rel = rel.trim_start_matches('/');
        if self.prefix.is_empty() {
            rel.to_owned()
        } else {
            format!("{}/{}", self.prefix.trim_end_matches('/'), rel)
        }
    }

    async fn list_all(&self) -> Result<Vec<String>, MigrateHttpError> {
        let metas = self
            .store
            .list_prefix(&self.prefix)
            .await
            .map_err(map_object_store_err)?;
        let prefix_slash = if self.prefix.is_empty() {
            String::new()
        } else {
            format!("{}/", self.prefix.trim_end_matches('/'))
        };
        let mut paths = Vec::with_capacity(metas.len());
        for meta in metas {
            let full = meta.path.trim_start_matches('/');
            let rel = if prefix_slash.is_empty() {
                full.to_owned()
            } else {
                full.strip_prefix(&prefix_slash).unwrap_or(full).to_owned()
            };
            if !rel.is_empty() {
                paths.push(rel);
            }
        }
        paths.sort();
        paths.dedup();
        Ok(paths)
    }

    async fn get_bytes(&self, rel: &str) -> Result<Vec<u8>, MigrateHttpError> {
        let key = self.prefixed(rel);
        let (bytes, _meta) = self
            .store
            .get_bytes(&key)
            .await
            .map_err(map_object_store_err)?;
        Ok(bytes)
    }
}

fn map_object_store_err(err: ObjectStoreError) -> MigrateHttpError {
    MigrateHttpError::Io(format!("snapshot repository: {err}"))
}

/// Runs `snapshot-import` from the repository encoded in `args.repo` into `args.target`.
pub async fn run_snapshot_import(
    args: &SnapshotImportArgs,
) -> Result<SnapshotImportReport, MigrateHttpError> {
    let target = MigrateHttpClient::new(
        HttpClientConfig::new(&args.target)
            .with_basic_auth(args.user.clone())
            .with_ca_cert(args.ca_cert.clone())
            .with_insecure(args.insecure),
    )?;
    let reader = build_repo_reader(&args.repo)?;
    run_snapshot_import_with_reader(&reader, &target, args).await
}

/// Runs `snapshot-import` using a pre-built object store (local, S3, or `SimObjectStore`).
pub async fn run_snapshot_import_with_store(
    store: Arc<dyn QuorixObjectStore>,
    target: &MigrateHttpClient,
    args: &SnapshotImportArgs,
) -> Result<SnapshotImportReport, MigrateHttpError> {
    let reader = RepoReader {
        store,
        prefix: String::new(),
    };
    run_snapshot_import_with_reader(&reader, target, args).await
}

fn build_repo_reader(repo: &str) -> Result<RepoReader, MigrateHttpError> {
    if let Some(rest) = repo.strip_prefix("s3://") {
        let (bucket, prefix) = match rest.split_once('/') {
            Some((bucket, prefix)) => (bucket, prefix.trim_matches('/')),
            None => (rest, ""),
        };
        if bucket.is_empty() {
            return Err(MigrateHttpError::InvalidUrl(format!(
                "s3 repository URL [{repo}] is missing a bucket name"
            )));
        }
        let region = std::env::var("AWS_REGION")
            .or_else(|_| std::env::var("AWS_DEFAULT_REGION"))
            .unwrap_or_else(|_| "us-east-1".to_owned());
        let endpoint = std::env::var("AWS_ENDPOINT_URL_S3")
            .or_else(|_| std::env::var("AWS_ENDPOINT_URL"))
            .ok();
        let allow_http = endpoint
            .as_deref()
            .is_some_and(|e| e.starts_with("http://"));
        let config = ObjectStoreBackendConfig::S3 {
            bucket: bucket.to_owned(),
            region,
            endpoint,
            access_key_id: std::env::var("AWS_ACCESS_KEY_ID").ok(),
            secret_access_key: std::env::var("AWS_SECRET_ACCESS_KEY").ok(),
            allow_http,
            express_one_zone: false,
        };
        let store = CloudObjectStore::from_config(&config).map_err(map_object_store_err)?;
        return Ok(RepoReader {
            store: Arc::new(store),
            prefix: prefix.to_owned(),
        });
    }

    let raw = repo
        .strip_prefix("fs://")
        .or_else(|| repo.strip_prefix("file://"))
        .unwrap_or(repo);
    let root = PathBuf::from(raw);
    if !root.exists() {
        return Err(MigrateHttpError::Io(format!(
            "snapshot repository path [{}] does not exist",
            root.display()
        )));
    }
    if !root.is_dir() {
        return Err(MigrateHttpError::Io(format!(
            "snapshot repository path [{}] is not a directory",
            root.display()
        )));
    }
    let root = std::fs::canonicalize(&root).unwrap_or(root);
    let store = CloudObjectStore::from_config(&ObjectStoreBackendConfig::Local { root })
        .map_err(map_object_store_err)?;
    Ok(RepoReader {
        store: Arc::new(store),
        prefix: String::new(),
    })
}

async fn run_snapshot_import_with_reader(
    repo: &RepoReader,
    target: &MigrateHttpClient,
    args: &SnapshotImportArgs,
) -> Result<SnapshotImportReport, MigrateHttpError> {
    let started = Instant::now();
    let batch_size = args.batch_size.clamp(1, 10_000);
    let entries = load_snapshot_entries(repo, &args.snapshot).await?;
    let selected: Vec<IndexEntry> = entries
        .into_iter()
        .filter(|entry| index_selected(&entry.name, args.indices.as_deref()))
        .collect();

    let all_paths = repo.list_all().await?;
    let path_set: BTreeSet<&str> = all_paths.iter().map(String::as_str).collect();

    let mut index_results = Vec::with_capacity(selected.len());
    let mut report_errors = Vec::new();
    let mut total_docs_planned = 0u64;
    let mut total_docs_imported = 0u64;
    let mut total_batches = 0u64;
    let mut total_bytes = 0u64;
    let mut total_failed = 0u64;

    for entry in selected {
        let result = import_one_index(
            repo,
            target,
            &entry,
            &all_paths,
            &path_set,
            batch_size,
            args.dry_run,
            started,
        )
        .await?;
        total_docs_planned = total_docs_planned.saturating_add(result.docs_planned);
        total_docs_imported = total_docs_imported.saturating_add(result.docs_imported);
        total_batches = total_batches.saturating_add(result.batches);
        total_bytes = total_bytes.saturating_add(result.bytes_read);
        total_failed = total_failed.saturating_add(result.failed);
        for err in &result.errors {
            report_errors.push(format!("{}: {err}", result.index));
        }
        index_results.push(result);
    }

    let elapsed = started.elapsed();
    let elapsed_ms = u64::try_from(elapsed.as_millis()).unwrap_or(u64::MAX);
    let elapsed_secs = elapsed.as_secs_f64().max(0.001);
    Ok(SnapshotImportReport {
        repo: args.repo.clone(),
        snapshot: args.snapshot.clone(),
        target: target.base_url().to_owned(),
        dry_run: args.dry_run,
        total_indices: index_results.len(),
        indices: index_results,
        docs_planned: total_docs_planned,
        docs_imported: total_docs_imported,
        docs_copied: total_docs_imported,
        batches: total_batches,
        bytes_read: total_bytes,
        elapsed_ms,
        docs_per_sec: total_docs_imported as f64 / elapsed_secs,
        failed: total_failed,
        errors: report_errors,
    })
}

fn index_selected(name: &str, filter: Option<&[String]>) -> bool {
    let Some(list) = filter else {
        return true;
    };
    list.iter().any(|pattern| {
        if pattern.contains('*') || pattern.contains('?') {
            quorix_common::wildcard_match(pattern, name)
        } else {
            pattern == name
        }
    })
}

#[derive(Debug, Clone, Default)]
struct IndexEntry {
    name: String,
    uuid: Option<String>,
    settings: Option<Value>,
    mappings: Option<Value>,
    aliases: Map<String, Value>,
    blobs: Vec<BlobRef>,
    checksums: BTreeMap<String, String>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct BlobRef {
    path: String,
    xxh3: Option<String>,
}

async fn load_snapshot_entries(
    repo: &RepoReader,
    snapshot: &str,
) -> Result<Vec<IndexEntry>, MigrateHttpError> {
    let paths = repo.list_all().await?;
    let snapshot_uuid = resolve_snapshot_uuid(repo, &paths, snapshot).await?;

    let snapshot_info =
        find_snapshot_info(repo, &paths, snapshot, snapshot_uuid.as_deref()).await?;
    let Some(info) = snapshot_info else {
        return Err(MigrateHttpError::Protocol(format!(
            "snapshot [{snapshot}] was not found in repository"
        )));
    };

    let mut entries: Vec<IndexEntry> = Vec::new();
    let mut global_checksums = BTreeMap::new();
    extract_checksums(&info, &mut global_checksums);
    collect_snapshot_entries(&info, &mut entries);

    // Parse per-index metadata files (`indices/<uuid>/meta-<id>.dat`, root `meta-*.dat`)
    // and shard-level snapshot manifests under `indices/.../snap-*.dat`.
    for path in &paths {
        let base = path.rsplit('/').next().unwrap_or(path);
        let is_meta = base.starts_with("meta-") || base.starts_with("meta_");
        let is_shard_snap = path.contains('/') && base.starts_with("snap-");
        if !is_meta && !is_shard_snap {
            continue;
        }
        let Ok(bytes) = repo.get_bytes(path).await else {
            continue;
        };
        let Some(value) = parse_json_lenient(&bytes) else {
            continue;
        };
        if is_meta && let Some(parsed) = parse_index_metadata(&value, path) {
            merge_index_entry(&mut entries, parsed);
            continue;
        }
        if is_shard_snap {
            let mut refs = Vec::new();
            for key in [
                "blobs",
                "files",
                "sources",
                "source_blobs",
                "chunks",
                "shards",
                "data",
                "source",
                "source_files",
                "shard_files",
                "blob_paths",
            ] {
                if let Some(val) = value.get(key) {
                    refs.extend(extract_blob_refs(val));
                }
            }
            let mut checksums = BTreeMap::new();
            extract_checksums(&value, &mut checksums);
            let index_key = path
                .strip_prefix("indices/")
                .and_then(|rest| rest.split('/').next())
                .unwrap_or("");
            if let Some(entry) = entries
                .iter_mut()
                .find(|e| e.uuid.as_deref() == Some(index_key) || e.name == index_key)
            {
                for blob in refs {
                    if !entry.blobs.iter().any(|b| b.path == blob.path) {
                        entry.blobs.push(blob);
                    }
                }
                entry.checksums.extend(checksums);
            } else if let Some(parsed) = parse_index_metadata(&value, path) {
                merge_index_entry(&mut entries, parsed);
            }
        }
    }

    for entry in &mut entries {
        for (path, checksum) in &global_checksums {
            entry
                .checksums
                .entry(path.clone())
                .or_insert_with(|| checksum.clone());
        }
        for blob in &mut entry.blobs {
            if blob.xxh3.is_none() {
                blob.xxh3 = global_checksums
                    .get(&blob.path)
                    .or_else(|| entry.checksums.get(&blob.path))
                    .cloned();
            }
        }
    }

    entries.retain(|entry| !entry.name.is_empty());
    entries.sort_by(|a, b| a.name.cmp(&b.name));
    // Deduplicate by name, merging duplicate metadata entries.
    let mut deduped: Vec<IndexEntry> = Vec::new();
    for entry in entries {
        if let Some(existing) = deduped.iter_mut().find(|e| e.name == entry.name) {
            merge_index_entry_data(existing, entry);
        } else {
            deduped.push(entry);
        }
    }
    Ok(deduped)
}

async fn resolve_snapshot_uuid(
    repo: &RepoReader,
    paths: &[String],
    snapshot: &str,
) -> Result<Option<String>, MigrateHttpError> {
    let mut generations: Vec<(u64, String)> = Vec::new();
    for path in paths {
        if path.contains('/') {
            continue;
        }
        if let Some(rest) = path.strip_prefix("index-")
            && let Ok(generation) = rest.parse::<u64>()
        {
            generations.push((generation, path.clone()));
        }
    }
    generations.sort_by_key(|(generation, _)| *generation);
    let Some((_, latest_path)) = generations.last() else {
        return Ok(None);
    };
    let Ok(bytes) = repo.get_bytes(latest_path).await else {
        return Ok(None);
    };
    let Some(value) = parse_json_lenient(&bytes) else {
        return Ok(None);
    };
    Ok(find_uuid_in_repo_metadata(&value, snapshot))
}

fn find_uuid_in_repo_metadata(value: &Value, snapshot: &str) -> Option<String> {
    let snapshots = value.get("snapshots")?;
    match snapshots {
        Value::Array(items) => {
            for item in items {
                let name = item
                    .get("name")
                    .or_else(|| item.get("snapshot"))
                    .and_then(Value::as_str);
                if name == Some(snapshot) {
                    return item
                        .get("uuid")
                        .or_else(|| item.get("id"))
                        .or_else(|| item.get("snapshot_uuid"))
                        .and_then(Value::as_str)
                        .map(str::to_owned);
                }
            }
            None
        }
        Value::Object(map) => match map.get(snapshot) {
            Some(Value::String(uuid)) => Some(uuid.clone()),
            Some(Value::Object(obj)) => obj
                .get("uuid")
                .or_else(|| obj.get("id"))
                .and_then(Value::as_str)
                .map(str::to_owned),
            _ => None,
        },
        _ => None,
    }
}

async fn find_snapshot_info(
    repo: &RepoReader,
    paths: &[String],
    snapshot: &str,
    snapshot_uuid: Option<&str>,
) -> Result<Option<Value>, MigrateHttpError> {
    let mut candidates: Vec<(i32, Value)> = Vec::new();
    let mut raw_snap_count = 0usize;
    let mut last_snap_value: Option<Value> = None;

    for path in paths {
        if path.contains('/') {
            continue;
        }
        let base = path.as_str();
        let stem = base
            .strip_suffix(".dat")
            .or_else(|| base.strip_suffix(".json"))
            .unwrap_or(base);
        let is_snap = stem.starts_with("snap-");
        let is_meta = stem.starts_with("meta-") || stem.starts_with("meta_");
        if !is_snap && !is_meta {
            continue;
        }
        let Ok(bytes) = repo.get_bytes(path).await else {
            continue;
        };
        let parsed = parse_json_lenient(&bytes);
        let mut score = 0i32;
        let stem_key = stem
            .strip_prefix("snap-")
            .or_else(|| stem.strip_prefix("meta-"))
            .unwrap_or(stem);
        if stem_key == snapshot {
            score += 100;
        }
        if snapshot_uuid.is_some_and(|uuid| stem_key == uuid) {
            score += 90;
        }
        if let Some(value) = &parsed {
            let names = [
                value.get("name").and_then(Value::as_str),
                value.get("snapshot_name").and_then(Value::as_str),
                value.get("snapshot").and_then(Value::as_str),
                value.pointer("/snapshot/name").and_then(Value::as_str),
                value.pointer("/info/name").and_then(Value::as_str),
            ];
            if names.iter().flatten().any(|name| *name == snapshot) {
                score += 80;
            }
            if let Some(uuid) = value
                .get("uuid")
                .or_else(|| value.get("snapshot_uuid"))
                .and_then(Value::as_str)
                && snapshot_uuid.is_some_and(|expected| expected == uuid)
            {
                score += 70;
            }
            if value.get("indices").is_some() || value.get("index_metadata").is_some() {
                score += 10;
            }
            if is_snap {
                raw_snap_count += 1;
                last_snap_value = Some(value.clone());
            }
        }
        if score > 0
            && let Some(value) = parsed
        {
            candidates.push((score, value));
        }
    }

    if let Some((_, value)) = candidates.into_iter().max_by_key(|(score, _)| *score) {
        return Ok(Some(value));
    }
    if raw_snap_count == 1 {
        return Ok(last_snap_value);
    }
    // Fallback: a snapshot metadata file named directly `snap-<name>.dat` with non-JSON payload.
    for path in paths {
        if path.contains('/') {
            continue;
        }
        let stem = path
            .strip_suffix(".dat")
            .or_else(|| path.strip_suffix(".json"))
            .unwrap_or(path);
        if stem == format!("snap-{snapshot}")
            && let Ok(bytes) = repo.get_bytes(path).await
            && let Some(value) = parse_json_lenient(&bytes)
        {
            return Ok(Some(value));
        }
    }
    Ok(None)
}

fn parse_json_lenient(bytes: &[u8]) -> Option<Value> {
    let lossy = String::from_utf8_lossy(bytes);
    let text = lossy.trim_start_matches('\u{feff}').trim();
    if text.is_empty() {
        return None;
    }
    if let Ok(value) = serde_json::from_str::<Value>(text) {
        return Some(value);
    }
    let start = text.find(['{', '['])?;
    let end = text.rfind(['}', ']'])?;
    if end > start {
        serde_json::from_str::<Value>(&text[start..=end]).ok()
    } else {
        None
    }
}

fn collect_snapshot_entries(info: &Value, out: &mut Vec<IndexEntry>) {
    let roots: Vec<&Value> = [
        Some(info),
        info.get("snapshot"),
        info.get("metadata"),
        info.get("info"),
    ]
    .into_iter()
    .flatten()
    .collect();
    for root in roots {
        for key in [
            "indices",
            "index_metadata",
            "indices_metadata",
            "index_metadata_map",
            "metadata",
        ] {
            if let Some(value) = root.get(key) {
                parse_indices_field(value, out);
            }
        }
        if let Some(blobs) = root.get("blobs").or_else(|| root.get("files")) {
            if let Some(obj) = blobs.as_object()
                && !obj.contains_key("path")
                && !obj.contains_key("blob")
                && !obj.contains_key("file")
                && !obj.contains_key("key")
                && !obj.contains_key("location")
            {
                for (key, val) in obj {
                    let refs = extract_blob_refs(val);
                    let mut matched = false;
                    for entry in out.iter_mut() {
                        if entry.name == *key || entry.uuid.as_deref() == Some(key.as_str()) {
                            entry.blobs.extend(refs.clone());
                            matched = true;
                        }
                    }
                    if !matched && !refs.is_empty() && out.len() == 1 {
                        out[0].blobs.extend(refs);
                    }
                }
            } else {
                let refs = extract_blob_refs(blobs);
                for entry in out.iter_mut() {
                    entry.blobs.extend(refs.clone());
                }
            }
        }
    }
    // Inline index entries at root with `index_name` / `mappings` / `settings`.
    if (info.get("index_name").is_some() || info.get("mappings").is_some())
        && let Some(entry) = parse_index_metadata(info, "")
    {
        merge_index_entry(out, entry);
    }
}

fn parse_indices_field(value: &Value, out: &mut Vec<IndexEntry>) {
    match value {
        Value::Array(items) => {
            for item in items {
                match item {
                    Value::String(name) => out.push(IndexEntry {
                        name: name.clone(),
                        ..IndexEntry::default()
                    }),
                    Value::Object(_) => parse_index_entry_object(item, None, out),
                    _ => {}
                }
            }
        }
        Value::Object(map) => {
            for (key, val) in map {
                match val {
                    Value::String(text) => {
                        if looks_like_uuid(text) {
                            out.push(IndexEntry {
                                name: key.clone(),
                                uuid: Some(text.clone()),
                                ..IndexEntry::default()
                            });
                        } else if looks_like_uuid(key) {
                            out.push(IndexEntry {
                                name: text.clone(),
                                uuid: Some(key.clone()),
                                ..IndexEntry::default()
                            });
                        } else {
                            out.push(IndexEntry {
                                name: key.clone(),
                                uuid: Some(text.clone()),
                                ..IndexEntry::default()
                            });
                        }
                    }
                    Value::Object(_) => parse_index_entry_object(val, Some(key), out),
                    Value::Array(_) if key == "indices" => parse_indices_field(val, out),
                    _ => {}
                }
            }
        }
        _ => {}
    }
}

fn parse_index_entry_object(value: &Value, key_hint: Option<&str>, out: &mut Vec<IndexEntry>) {
    let Some(obj) = value.as_object() else {
        return;
    };
    let nested = obj
        .get("index_metadata")
        .or_else(|| obj.get("metadata"))
        .and_then(Value::as_object);
    let pick_str = |key: &str| -> Option<String> {
        obj.get(key)
            .or_else(|| nested.and_then(|m| m.get(key)))
            .and_then(Value::as_str)
            .map(str::to_owned)
    };
    let mut name = pick_str("index_name")
        .or_else(|| pick_str("name"))
        .or_else(|| pick_str("index"))
        .or_else(|| {
            key_hint
                .filter(|hint| !looks_like_uuid(hint))
                .map(str::to_owned)
        })
        .unwrap_or_default();
    let mut uuid = pick_str("uuid")
        .or_else(|| pick_str("index_uuid"))
        .or_else(|| pick_str("id"))
        .or_else(|| {
            key_hint
                .filter(|hint| looks_like_uuid(hint))
                .map(str::to_owned)
        });
    if name.is_empty()
        && let Some(settings) = obj
            .get("settings")
            .or_else(|| nested.and_then(|m| m.get("settings")))
    {
        name = extract_name_from_settings(settings).unwrap_or_default();
    }
    if uuid.is_none()
        && let Some(settings) = obj.get("settings")
    {
        uuid = extract_uuid_from_settings(settings);
    }
    let mut entry = IndexEntry {
        name,
        uuid,
        settings: obj
            .get("settings")
            .or_else(|| nested.and_then(|m| m.get("settings")))
            .cloned(),
        mappings: obj
            .get("mappings")
            .or_else(|| nested.and_then(|m| m.get("mappings")))
            .cloned()
            .map(normalize_mappings),
        aliases: obj
            .get("aliases")
            .or_else(|| nested.and_then(|m| m.get("aliases")))
            .map(extract_aliases)
            .unwrap_or_default(),
        ..IndexEntry::default()
    };
    for key in [
        "blobs",
        "files",
        "sources",
        "source_blobs",
        "chunks",
        "shards",
        "data",
        "source",
        "source_files",
        "shard_files",
        "blob_paths",
    ] {
        if let Some(val) = obj.get(key).or_else(|| nested.and_then(|m| m.get(key))) {
            entry.blobs.extend(extract_blob_refs(val));
        }
    }
    extract_checksums(value, &mut entry.checksums);
    if entry.name.is_empty() {
        return;
    }
    merge_index_entry(out, entry);
}

fn parse_index_metadata(value: &Value, path: &str) -> Option<IndexEntry> {
    let root = value
        .get("index_metadata")
        .or_else(|| value.get("metadata"))
        .unwrap_or(value);
    let obj = root.as_object()?;
    let has_meta_keys = [
        "mappings",
        "settings",
        "aliases",
        "index_name",
        "index_uuid",
    ]
    .iter()
    .any(|key| obj.contains_key(*key));
    if !has_meta_keys {
        return None;
    }
    let mut settings = obj.get("settings").cloned();
    let mut mappings = obj.get("mappings").cloned();
    let mut aliases = obj.get("aliases").map(extract_aliases).unwrap_or_default();
    if let Some(index_obj) = obj.get("index").and_then(Value::as_object) {
        if settings.is_none() {
            settings = index_obj.get("settings").cloned();
        }
        if mappings.is_none() {
            mappings = index_obj.get("mappings").cloned();
        }
        if aliases.is_empty() {
            aliases = index_obj
                .get("aliases")
                .map(extract_aliases)
                .unwrap_or_default();
        }
    }
    let parent = path
        .rsplit_once('/')
        .map(|(parent, _)| parent.rsplit('/').next().unwrap_or(parent))
        .unwrap_or("");
    let base = path.rsplit('/').next().unwrap_or(path);
    let stem = base
        .strip_suffix(".dat")
        .or_else(|| base.strip_suffix(".json"))
        .unwrap_or(base);
    let stem_id = stem
        .strip_prefix("meta-")
        .or_else(|| stem.strip_prefix("meta_"))
        .unwrap_or(stem);

    let uuid = obj
        .get("index_uuid")
        .or_else(|| obj.get("uuid"))
        .and_then(Value::as_str)
        .map(str::to_owned)
        .or_else(|| {
            obj.get("index")
                .and_then(Value::as_object)
                .and_then(|idx| idx.get("uuid").or_else(|| idx.get("index_uuid")))
                .and_then(Value::as_str)
                .map(str::to_owned)
        })
        .or_else(|| settings.as_ref().and_then(extract_uuid_from_settings))
        .or_else(|| {
            if path.starts_with("indices/") && looks_like_uuid(parent) {
                Some(parent.to_owned())
            } else {
                None
            }
        });
    let mut name = obj
        .get("index_name")
        .or_else(|| obj.get("name"))
        .or_else(|| obj.get("index").filter(|v| v.is_string()))
        .and_then(Value::as_str)
        .map(str::to_owned)
        .or_else(|| {
            obj.get("index")
                .and_then(Value::as_object)
                .and_then(|idx| {
                    idx.get("index_name")
                        .or_else(|| idx.get("name"))
                        .or_else(|| idx.get("provided_name"))
                        .and_then(Value::as_str)
                })
                .map(str::to_owned)
        })
        .or_else(|| settings.as_ref().and_then(extract_name_from_settings))
        .unwrap_or_default();
    if name.is_empty()
        && path.starts_with("indices/")
        && !looks_like_uuid(parent)
        && !parent.is_empty()
    {
        name = parent.to_owned();
    }
    if name.is_empty() && !looks_like_uuid(stem_id) && !stem_id.is_empty() {
        name = stem_id.to_owned();
    }

    let mut entry = IndexEntry {
        name,
        uuid,
        settings,
        mappings: mappings.map(normalize_mappings),
        aliases,
        ..IndexEntry::default()
    };
    for key in [
        "blobs",
        "files",
        "sources",
        "source_blobs",
        "chunks",
        "shards",
        "data",
        "source",
        "source_files",
        "shard_files",
        "blob_paths",
    ] {
        if let Some(val) = obj.get(key) {
            entry.blobs.extend(extract_blob_refs(val));
        }
    }
    extract_checksums(value, &mut entry.checksums);
    Some(entry)
}

fn extract_name_from_settings(settings: &Value) -> Option<String> {
    let obj = settings.as_object()?;
    let index_obj = obj.get("index").and_then(Value::as_object);
    for container in [Some(obj), index_obj].into_iter().flatten() {
        for key in ["provided_name", "index.provided_name", "name", "index.name"] {
            if let Some(name) = container.get(key).and_then(Value::as_str)
                && !name.is_empty()
            {
                return Some(name.to_owned());
            }
        }
    }
    None
}

fn extract_uuid_from_settings(settings: &Value) -> Option<String> {
    let obj = settings.as_object()?;
    let index_obj = obj.get("index").and_then(Value::as_object);
    for container in [Some(obj), index_obj].into_iter().flatten() {
        for key in ["uuid", "index.uuid"] {
            if let Some(uuid) = container.get(key).and_then(Value::as_str)
                && !uuid.is_empty()
            {
                return Some(uuid.to_owned());
            }
        }
    }
    None
}

fn normalize_mappings(mappings: Value) -> Value {
    if let Some(obj) = mappings.as_object() {
        if let Some(inner) = obj.get("_doc")
            && inner.is_object()
            && obj.len() == 1
        {
            return inner.clone();
        }
        if let Some(inner) = obj.get("mappings")
            && inner.is_object()
            && obj.len() == 1
        {
            return inner.clone();
        }
    }
    mappings
}

fn extract_aliases(value: &Value) -> Map<String, Value> {
    let mut out = Map::new();
    match value {
        Value::Object(map) => {
            for (alias, cfg) in map {
                if cfg.is_null() {
                    out.insert(alias.clone(), json!({}));
                } else if cfg.is_object() {
                    out.insert(alias.clone(), cfg.clone());
                }
            }
        }
        Value::Array(items) => {
            for item in items {
                if let Some(alias) = item.as_str() {
                    out.insert(alias.to_owned(), json!({}));
                }
            }
        }
        _ => {}
    }
    out
}

fn extract_checksums(value: &Value, out: &mut BTreeMap<String, String>) {
    let Some(obj) = value.as_object() else {
        return;
    };
    for key in ["checksums", "blob_checksums", "xxh3_checksums"] {
        if let Some(Value::Object(map)) = obj.get(key) {
            for (path, checksum) in map {
                if let Some(hex) = checksum.as_str() {
                    out.insert(path.clone(), hex.to_owned());
                }
            }
        }
    }
}

fn extract_blob_refs(value: &Value) -> Vec<BlobRef> {
    let mut out = Vec::new();
    collect_blob_refs(value, &mut out);
    out
}

fn collect_blob_refs(value: &Value, out: &mut Vec<BlobRef>) {
    match value {
        Value::String(path) => {
            if !path.trim().is_empty() {
                out.push(BlobRef {
                    path: path.clone(),
                    xxh3: None,
                });
            }
        }
        Value::Array(items) => {
            for item in items {
                collect_blob_refs(item, out);
            }
        }
        Value::Object(map) => {
            if let Some(path) = map
                .get("path")
                .or_else(|| map.get("blob"))
                .or_else(|| map.get("file"))
                .or_else(|| map.get("key"))
                .or_else(|| map.get("location"))
                .and_then(Value::as_str)
            {
                let checksum = map
                    .get("xxh3")
                    .or_else(|| map.get("xxh3_64"))
                    .or_else(|| map.get("checksum"))
                    .or_else(|| map.get("digest"))
                    .and_then(Value::as_str)
                    .map(str::to_owned);
                out.push(BlobRef {
                    path: path.to_owned(),
                    xxh3: checksum,
                });
                if let Some(chunks) = map.get("chunks") {
                    collect_blob_refs(chunks, out);
                }
                return;
            }
            for (key, val) in map {
                if matches!(
                    key.as_str(),
                    "xxh3"
                        | "xxh3_64"
                        | "checksum"
                        | "checksums"
                        | "size"
                        | "bytes"
                        | "length"
                        | "compression"
                        | "encoding"
                        | "format"
                        | "type"
                ) {
                    continue;
                }
                match val {
                    Value::String(path) => {
                        if looks_like_checksum_value(path)
                            && (key.contains('/') || key.contains('.'))
                        {
                            out.push(BlobRef {
                                path: key.clone(),
                                xxh3: Some(path.clone()),
                            });
                        } else if !path.trim().is_empty() {
                            out.push(BlobRef {
                                path: path.clone(),
                                xxh3: None,
                            });
                        }
                    }
                    Value::Object(_) | Value::Array(_) => collect_blob_refs(val, out),
                    _ => {}
                }
            }
        }
        _ => {}
    }
}

fn looks_like_checksum_value(text: &str) -> bool {
    text.len() >= 8 && text.bytes().all(|b| b.is_ascii_hexdigit())
}

fn merge_index_entry(entries: &mut Vec<IndexEntry>, entry: IndexEntry) {
    if let Some(existing) = entries.iter_mut().find(|e| {
        e.name == entry.name || (entry.uuid.is_some() && e.uuid.is_some() && e.uuid == entry.uuid)
    }) {
        merge_index_entry_data(existing, entry);
    } else {
        entries.push(entry);
    }
}

fn merge_index_entry_data(existing: &mut IndexEntry, incoming: IndexEntry) {
    if existing.name.is_empty() && !incoming.name.is_empty() {
        existing.name = incoming.name;
    }
    if existing.uuid.is_none() {
        existing.uuid = incoming.uuid;
    }
    if incoming.settings.is_some() {
        existing.settings = incoming.settings;
    }
    if incoming.mappings.is_some() {
        existing.mappings = incoming.mappings;
    }
    for (alias, cfg) in incoming.aliases {
        existing.aliases.entry(alias).or_insert(cfg);
    }
    for blob in incoming.blobs {
        if !existing.blobs.iter().any(|b| b.path == blob.path) {
            existing.blobs.push(blob);
        }
    }
    existing.checksums.extend(incoming.checksums);
}

fn looks_like_uuid(text: &str) -> bool {
    let compact: String = text.chars().filter(|c| *c != '-').collect();
    compact.len() == 32 && compact.bytes().all(|b| b.is_ascii_hexdigit())
}

fn resolve_blob_path(entry: &IndexEntry, raw_path: &str, path_set: &BTreeSet<&str>) -> String {
    let trimmed = raw_path.trim_start_matches('/');
    if path_set.contains(trimmed) {
        return trimmed.to_owned();
    }
    let mut candidates = Vec::new();
    if let Some(uuid) = &entry.uuid {
        candidates.push(format!("indices/{uuid}/{trimmed}"));
        candidates.push(format!("{uuid}/{trimmed}"));
    }
    candidates.push(format!("indices/{}/{trimmed}", entry.name));
    candidates.push(format!("{}/{trimmed}", entry.name));
    for candidate in candidates {
        if path_set.contains(candidate.as_str()) {
            return candidate;
        }
    }
    trimmed.to_owned()
}

fn discover_index_blobs(all_paths: &[String], entry: &IndexEntry) -> Vec<String> {
    let mut out = Vec::new();
    let uuid = entry.uuid.as_deref();
    let name = entry.name.as_str();
    for path in all_paths {
        let base = path.rsplit('/').next().unwrap_or(path);
        if base.starts_with("meta-")
            || base.starts_with("meta_")
            || base.starts_with("snap-")
            || base.starts_with("index-")
        {
            continue;
        }
        let lower = path.to_ascii_lowercase();
        if lower.ends_with(".dat")
            && !(base.contains("source")
                || base.contains("data")
                || base.contains("doc")
                || base.contains("shard"))
        {
            continue;
        }
        let uuid_match = uuid.is_some_and(|uuid| {
            path.starts_with(&format!("indices/{uuid}/"))
                || path.contains(&format!("/{uuid}/"))
                || path.starts_with(&format!("{uuid}/"))
        });
        let name_match = path.starts_with(&format!("indices/{name}/"))
            || path.starts_with(&format!("{name}/"))
            || path.contains(&format!("/{name}/"));
        if uuid_match || name_match {
            out.push(path.clone());
        }
    }
    out.sort();
    out.dedup();
    out
}

#[allow(clippy::too_many_arguments)]
async fn import_one_index(
    repo: &RepoReader,
    target: &MigrateHttpClient,
    entry: &IndexEntry,
    all_paths: &[String],
    path_set: &BTreeSet<&str>,
    batch_size: usize,
    dry_run: bool,
    progress_start: Instant,
) -> Result<SnapshotIndexResult, MigrateHttpError> {
    let started = Instant::now();
    let mut errors = Vec::new();
    let mut failed = 0u64;
    let mut docs_planned = 0u64;
    let mut docs_imported = 0u64;
    let mut batches = 0u64;
    let mut bytes_read = 0u64;
    let mut blob_checks = Vec::new();
    let mut hasher = Xxh3::new();

    let mut blob_paths: Vec<(String, Option<String>)> = Vec::new();
    if entry.blobs.is_empty() {
        for path in discover_index_blobs(all_paths, entry) {
            let expected = entry.checksums.get(&path).cloned();
            blob_paths.push((path, expected));
        }
    } else {
        for blob in &entry.blobs {
            let resolved = resolve_blob_path(entry, &blob.path, path_set);
            let expected = blob.xxh3.clone().or_else(|| {
                entry
                    .checksums
                    .get(&blob.path)
                    .or_else(|| entry.checksums.get(&resolved))
                    .cloned()
            });
            blob_paths.push((resolved, expected));
        }
    }
    // Deduplicate blob paths while preserving deterministic order.
    let mut seen = BTreeSet::new();
    blob_paths.retain(|(path, _)| seen.insert(path.clone()));

    let mut metadata_ok = true;
    if !dry_run {
        let ensure_errors = ensure_target_index(target, entry).await?;
        if !ensure_errors.is_empty() {
            failed = failed.saturating_add(ensure_errors.len() as u64);
            errors.extend(ensure_errors);
            metadata_ok = false;
        }
    }

    let mut pending: Vec<BulkDoc> = Vec::new();
    let mut auto_id = 0u64;

    if metadata_ok {
        for (blob_path, expected_xxh3) in &blob_paths {
            let bytes = match repo.get_bytes(blob_path).await {
                Ok(bytes) => bytes,
                Err(err) => {
                    failed = failed.saturating_add(1);
                    errors.push(format!("failed to read source blob [{blob_path}]: {err}"));
                    continue;
                }
            };
            bytes_read = bytes_read.saturating_add(bytes.len() as u64);
            let actual_xxh3 = xxh3_hex(&bytes);
            let matched = expected_xxh3
                .as_deref()
                .is_none_or(|expected| expected.eq_ignore_ascii_case(&actual_xxh3));
            blob_checks.push(SnapshotBlobCheck {
                path: blob_path.clone(),
                bytes: bytes.len() as u64,
                xxh3: actual_xxh3.clone(),
                expected_xxh3: expected_xxh3.clone(),
                matched,
            });
            if !matched {
                failed = failed.saturating_add(1);
                errors.push(format!(
                    "XXH3 integrity mismatch for source blob [{blob_path}]: expected={} actual={}",
                    expected_xxh3.as_deref().unwrap_or(""),
                    actual_xxh3
                ));
                continue;
            }

            let force_chunked = blob_path.to_ascii_lowercase().ends_with(".chunked");
            let force_gzip = blob_path.to_ascii_lowercase().ends_with(".gz")
                || blob_path.to_ascii_lowercase().ends_with(".gzip");
            let decoded = match decode_blob_payload(&bytes, force_gzip, force_chunked) {
                Ok(decoded) => decoded,
                Err(err) => {
                    failed = failed.saturating_add(1);
                    errors.push(format!("failed to decode source blob [{blob_path}]: {err}"));
                    continue;
                }
            };
            let parsed = match parse_document_stream(&decoded) {
                Ok(parsed) => parsed,
                Err(err) => {
                    failed = failed.saturating_add(1);
                    errors.push(format!("failed to parse source blob [{blob_path}]: {err}"));
                    continue;
                }
            };
            for (maybe_id, source) in parsed {
                let id = maybe_id.unwrap_or_else(|| {
                    let id = format!("doc-{auto_id}");
                    auto_id = auto_id.saturating_add(1);
                    id
                });
                hasher.update(id.as_bytes());
                hasher.update(&[0u8]);
                if let Ok(source_bytes) = serde_json::to_vec(&source) {
                    hasher.update(&source_bytes);
                }
                hasher.update(b"\n");
                docs_planned = docs_planned.saturating_add(1);
                if dry_run {
                    continue;
                }
                pending.push(BulkDoc { id, source });
                if pending.len() >= batch_size {
                    flush_bulk_batch(
                        target,
                        &entry.name,
                        &mut pending,
                        &mut docs_imported,
                        &mut batches,
                        &mut failed,
                        &mut errors,
                    )
                    .await?;
                    emit_progress(&entry.name, docs_planned, docs_imported, progress_start);
                }
            }
        }

        if !dry_run && !pending.is_empty() {
            flush_bulk_batch(
                target,
                &entry.name,
                &mut pending,
                &mut docs_imported,
                &mut batches,
                &mut failed,
                &mut errors,
            )
            .await?;
        }
    }

    if !dry_run
        && docs_imported > 0
        && let Ok((status, resp)) = target
            .post_json(&format!("/{}/_refresh", entry.name), &json!({}))
            .await
        && !status.is_success()
    {
        failed = failed.saturating_add(1);
        errors.push(format!(
            "POST /{}/_refresh returned HTTP {status}: {resp}",
            entry.name
        ));
    }

    if !dry_run {
        emit_progress(&entry.name, docs_planned, docs_imported, progress_start);
    }

    let mut aliases: Vec<String> = entry.aliases.keys().cloned().collect();
    aliases.sort();
    let elapsed_ms = u64::try_from(started.elapsed().as_millis()).unwrap_or(u64::MAX);
    Ok(SnapshotIndexResult {
        index: entry.name.clone(),
        uuid: entry.uuid.clone(),
        docs_planned,
        docs_imported,
        docs_copied: docs_imported,
        batches,
        blobs: blob_paths.len(),
        bytes_read,
        source_xxh3: format!("{:016x}", hasher.digest()),
        aliases,
        blob_checks,
        elapsed_ms,
        planned: dry_run,
        failed,
        errors,
    })
}

fn emit_progress(index: &str, planned: u64, imported: u64, started: Instant) {
    let elapsed = started.elapsed();
    let elapsed_ms = u64::try_from(elapsed.as_millis()).unwrap_or(u64::MAX);
    let rate = imported as f64 / elapsed.as_secs_f64().max(0.001);
    eprintln!(
        "[snapshot-import] index={index} docs_imported={imported} docs_planned={planned} rate={rate:.1}/s elapsed_ms={elapsed_ms}"
    );
}

async fn ensure_target_index(
    target: &MigrateHttpClient,
    entry: &IndexEntry,
) -> Result<Vec<String>, MigrateHttpError> {
    let mut errors = Vec::new();
    let mut create_body = Map::new();
    if let Some(settings) = &entry.settings {
        let cleaned = strip_readonly_settings(settings);
        if cleaned.as_object().is_some_and(|m| !m.is_empty()) {
            create_body.insert("settings".to_owned(), cleaned);
        }
    }
    let mappings = entry
        .mappings
        .as_ref()
        .map(|mappings| normalize_mappings(mappings.clone()))
        .filter(Value::is_object);
    if let Some(mappings) = &mappings {
        create_body.insert("mappings".to_owned(), mappings.clone());
    }
    let payload = Value::Object(create_body);

    let exists = target
        .head_exists(&format!("/{}", entry.name))
        .await
        .unwrap_or(false);
    if !exists {
        let (status, resp) = target
            .put_json(&format!("/{}", entry.name), &payload)
            .await?;
        if !status.is_success() {
            errors.push(format!(
                "PUT /{} failed with HTTP {status}: {}",
                entry.name,
                error_detail(&resp)
            ));
            return Ok(errors);
        }
    } else if let Some(mappings) = &mappings {
        let (status, resp) = target
            .put_json(&format!("/{}/_mapping", entry.name), mappings)
            .await?;
        if !status.is_success() {
            errors.push(format!(
                "PUT /{}/_mapping failed with HTTP {status}: {}",
                entry.name,
                error_detail(&resp)
            ));
        }
    }

    if !entry.aliases.is_empty() {
        let mut actions = Vec::new();
        for (alias, cfg) in &entry.aliases {
            let mut add = Map::new();
            add.insert("index".to_owned(), Value::String(entry.name.clone()));
            add.insert("alias".to_owned(), Value::String(alias.clone()));
            if let Some(cfg_obj) = cfg.as_object() {
                for (key, val) in cfg_obj {
                    add.insert(key.clone(), val.clone());
                }
            }
            actions.push(json!({ "add": Value::Object(add) }));
        }
        let (status, resp) = target
            .post_json("/_aliases", &json!({ "actions": actions }))
            .await?;
        if !status.is_success() {
            errors.push(format!(
                "POST /_aliases for index [{}] failed with HTTP {status}: {}",
                entry.name,
                error_detail(&resp)
            ));
        }
    }
    Ok(errors)
}

fn error_detail(resp: &Value) -> String {
    resp.pointer("/error/reason")
        .and_then(Value::as_str)
        .or_else(|| resp.get("message").and_then(Value::as_str))
        .map_or_else(|| resp.to_string(), str::to_owned)
}

struct BulkDoc {
    id: String,
    source: Value,
}

#[allow(clippy::too_many_arguments)]
async fn flush_bulk_batch(
    target: &MigrateHttpClient,
    index: &str,
    pending: &mut Vec<BulkDoc>,
    docs_imported: &mut u64,
    batches: &mut u64,
    failed: &mut u64,
    errors: &mut Vec<String>,
) -> Result<(), MigrateHttpError> {
    if pending.is_empty() {
        return Ok(());
    }
    *batches = batches.saturating_add(1);
    let docs = std::mem::take(pending);
    let mut remaining: Vec<BulkDoc> = docs;
    let mut last_error = String::new();
    for attempt in 0..=MAX_BULK_RETRIES {
        if remaining.is_empty() {
            break;
        }
        let payload = build_bulk_payload(index, &remaining)?;
        let (status, resp) = target.post_ndjson("/_bulk", &payload).await?;
        if !status.is_success() {
            last_error = format!("HTTP {status}: {}", error_detail(&resp));
            if attempt < MAX_BULK_RETRIES {
                tokio::time::sleep(std::time::Duration::from_millis(25 * (attempt as u64 + 1)))
                    .await;
                continue;
            }
            break;
        }
        let items = resp
            .get("items")
            .and_then(Value::as_array)
            .cloned()
            .unwrap_or_default();
        if items.len() != remaining.len() {
            last_error = format!(
                "bulk response item count mismatch: expected {}, got {}",
                remaining.len(),
                items.len()
            );
            if attempt < MAX_BULK_RETRIES {
                tokio::time::sleep(std::time::Duration::from_millis(25 * (attempt as u64 + 1)))
                    .await;
                continue;
            }
            break;
        }
        let mut next_remaining = Vec::new();
        for (doc, item) in remaining.into_iter().zip(items.iter()) {
            let op = item.as_object().and_then(|obj| obj.values().next());
            let status_code = op
                .and_then(|v| v.get("status"))
                .and_then(Value::as_u64)
                .unwrap_or(0);
            if (200..300).contains(&status_code) {
                *docs_imported = docs_imported.saturating_add(1);
            } else {
                let reason = op
                    .and_then(|v| v.get("error"))
                    .map(|err| {
                        err.get("reason")
                            .and_then(Value::as_str)
                            .map_or_else(|| err.to_string(), str::to_owned)
                    })
                    .unwrap_or_else(|| format!("bulk item status {status_code}"));
                last_error = reason.clone();
                errors.push(format!(
                    "bulk write failed for document [{}] in index [{index}]: {reason}",
                    doc.id
                ));
                next_remaining.push(doc);
            }
        }
        if next_remaining.is_empty() {
            remaining = Vec::new();
            break;
        }
        if attempt == MAX_BULK_RETRIES {
            remaining = next_remaining;
            break;
        }
        remaining = next_remaining;
        tokio::time::sleep(std::time::Duration::from_millis(25 * (attempt as u64 + 1))).await;
    }
    if !remaining.is_empty() {
        *failed = failed.saturating_add(remaining.len() as u64);
        if last_error.is_empty() {
            last_error = "bulk write did not complete".to_owned();
        }
        if errors.is_empty() || !errors.iter().any(|e| e.contains(&last_error)) {
            errors.push(format!(
                "bulk batch for index [{index}] left {} document(s) unwritten: {last_error}",
                remaining.len()
            ));
        }
    }
    Ok(())
}

fn build_bulk_payload(index: &str, docs: &[BulkDoc]) -> Result<Vec<u8>, MigrateHttpError> {
    let mut out = Vec::with_capacity(docs.len() * 128);
    for doc in docs {
        let action = json!({ "index": { "_index": index, "_id": doc.id } });
        serde_json::to_writer(&mut out, &action)
            .map_err(|e| MigrateHttpError::Json(format!("serialize bulk action: {e}")))?;
        out.push(b'\n');
        serde_json::to_writer(&mut out, &doc.source)
            .map_err(|e| MigrateHttpError::Json(format!("serialize bulk source: {e}")))?;
        out.push(b'\n');
    }
    Ok(out)
}

fn xxh3_hex(bytes: &[u8]) -> String {
    format!("{:016x}", xxh3_64(bytes))
}

fn decode_blob_payload(
    bytes: &[u8],
    force_gzip: bool,
    force_chunked: bool,
) -> Result<Vec<u8>, String> {
    let mut current = bytes.to_vec();
    let mut need_chunk = force_chunked || looks_chunked(&current);
    let mut need_gzip = force_gzip || current.starts_with(&[0x1f, 0x8b]);
    for _ in 0..3 {
        if need_chunk {
            current = decode_chunked_body(&current)?;
            need_chunk = false;
            need_gzip = current.starts_with(&[0x1f, 0x8b]);
            continue;
        }
        if need_gzip {
            current = decompress_gzip(current)?;
            need_gzip = false;
            need_chunk = looks_chunked(&current);
            continue;
        }
        break;
    }
    Ok(current)
}

fn looks_chunked(bytes: &[u8]) -> bool {
    let Some(pos) = bytes.iter().position(|b| *b == b'\n') else {
        return false;
    };
    let line = &bytes[..pos];
    let line = line.strip_suffix(b"\r").unwrap_or(line);
    if line.is_empty() || line.len() > 16 {
        return false;
    }
    if !line.iter().all(u8::is_ascii_hexdigit) {
        return false;
    }
    // Require a terminating zero-size chunk marker to avoid false positives.
    find_subslice(bytes, b"\r\n0\r\n").is_some() || find_subslice(bytes, b"\n0\n").is_some()
}

fn find_subslice(haystack: &[u8], needle: &[u8]) -> Option<usize> {
    haystack.windows(needle.len()).position(|w| w == needle)
}

fn decode_chunked_body(input: &[u8]) -> Result<Vec<u8>, String> {
    let mut out = Vec::new();
    let mut pos = 0usize;
    while pos < input.len() {
        let Some(rel) = input[pos..].iter().position(|b| *b == b'\n') else {
            return Err("unterminated chunk size line".to_owned());
        };
        let mut size_line = &input[pos..pos + rel];
        if size_line.ends_with(b"\r") {
            size_line = &size_line[..size_line.len() - 1];
        }
        let size_text =
            std::str::from_utf8(size_line).map_err(|e| format!("invalid chunk size UTF-8: {e}"))?;
        let hex_part = size_text.split(';').next().unwrap_or("").trim();
        let chunk_len = usize::from_str_radix(hex_part, 16)
            .map_err(|_| format!("invalid chunk size [{hex_part}]"))?;
        pos += rel + 1;
        if chunk_len == 0 {
            return Ok(out);
        }
        let end = pos
            .checked_add(chunk_len)
            .ok_or_else(|| "chunk length overflow".to_owned())?;
        if end > input.len() {
            return Err("truncated chunk payload".to_owned());
        }
        out.extend_from_slice(&input[pos..end]);
        pos = end;
        if input.get(pos) == Some(&b'\r') {
            pos += 1;
        }
        if input.get(pos) == Some(&b'\n') {
            pos += 1;
        }
    }
    Err("chunked payload missing terminating zero chunk".to_owned())
}

fn decompress_gzip(data: Vec<u8>) -> Result<Vec<u8>, String> {
    let budget = MemoryBudget::from_total_bytes(8 * 1024 * 1024 * 1024, MemoryProfile::Balanced);
    let breakers = CircuitBreakerRegistry::from_budget(&budget);
    let (decoded, _reservation) = decompress_request_body(
        ContentEncoding::Gzip,
        FullBytesBody::from(data).into_bytes(),
        MAX_DECOMPRESSED_BLOB_BYTES,
        &breakers,
        None,
    )
    .map_err(|e| e.to_string())?;
    Ok(decoded.to_vec())
}

fn parse_document_stream(bytes: &[u8]) -> Result<Vec<(Option<String>, Value)>, String> {
    let text = std::str::from_utf8(bytes).map_err(|e| format!("non-UTF-8 payload: {e}"))?;
    let trimmed = text.trim_start_matches('\u{feff}').trim();
    if trimmed.is_empty() {
        return Ok(Vec::new());
    }
    if let Ok(value) = serde_json::from_str::<Value>(trimmed) {
        let mut out = Vec::new();
        collect_document_value(&value, &mut out)?;
        return Ok(out);
    }
    let mut out = Vec::new();
    let mut pending_bulk_id: Option<String> = None;
    for (line_idx, line) in trimmed.lines().enumerate() {
        let line = line.trim();
        if line.is_empty() {
            continue;
        }
        let value: Value =
            serde_json::from_str(line).map_err(|e| format!("line {}: {e}", line_idx + 1))?;
        if let Some(id) = extract_bulk_action_id(&value) {
            pending_bulk_id = Some(id);
            continue;
        }
        if let Some(id) = pending_bulk_id.take() {
            let source = unwrap_source_object(value)?;
            out.push((Some(id), source));
            continue;
        }
        collect_document_value(&value, &mut out)?;
    }
    if let Some(id) = pending_bulk_id {
        return Err(format!(
            "bulk action for document [{id}] is missing its source line"
        ));
    }
    Ok(out)
}

fn extract_bulk_action_id(value: &Value) -> Option<String> {
    let obj = value.as_object()?;
    if obj.len() != 1 {
        return None;
    }
    let (key, inner) = obj.iter().next()?;
    if !matches!(key.as_str(), "index" | "create" | "update" | "delete") {
        return None;
    }
    inner
        .as_object()?
        .get("_id")
        .and_then(Value::as_str)
        .map(str::to_owned)
}

fn unwrap_source_object(value: Value) -> Result<Value, String> {
    match value {
        Value::Object(mut map) => {
            if let Some(source) = map.remove("_source") {
                return Ok(source);
            }
            if let Some(doc) = map.remove("doc") {
                return Ok(doc);
            }
            Ok(Value::Object(map))
        }
        other => Ok(other),
    }
}

fn collect_document_value(
    value: &Value,
    out: &mut Vec<(Option<String>, Value)>,
) -> Result<(), String> {
    match value {
        Value::Array(items) => {
            for item in items {
                collect_document_value(item, out)?;
            }
            Ok(())
        }
        Value::Object(map) => {
            if let Some(source) = map.get("_source")
                && !source.is_null()
            {
                let id = map
                    .get("_id")
                    .or_else(|| map.get("id"))
                    .and_then(Value::as_str)
                    .map(str::to_owned);
                out.push((id, source.clone()));
                return Ok(());
            }
            if let Some(source) = map.get("source")
                && source.is_object()
            {
                let id = map
                    .get("_id")
                    .or_else(|| map.get("id"))
                    .and_then(Value::as_str)
                    .map(str::to_owned);
                out.push((id, source.clone()));
                return Ok(());
            }
            if let Some(doc) = map.get("doc")
                && doc.is_object()
            {
                let id = map
                    .get("_id")
                    .or_else(|| map.get("id"))
                    .and_then(Value::as_str)
                    .map(str::to_owned);
                out.push((id, doc.clone()));
                return Ok(());
            }
            for key in ["docs", "documents"] {
                if let Some(Value::Array(items)) = map.get(key) {
                    for item in items {
                        collect_document_value(item, out)?;
                    }
                    return Ok(());
                }
            }
            if let Some(hits) = map.get("hits") {
                match hits {
                    Value::Array(items) => {
                        for item in items {
                            collect_document_value(item, out)?;
                        }
                        return Ok(());
                    }
                    Value::Object(hit_obj) => {
                        if let Some(Value::Array(items)) = hit_obj.get("hits") {
                            for item in items {
                                collect_document_value(item, out)?;
                            }
                            return Ok(());
                        }
                    }
                    _ => {}
                }
            }
            if let Some(Value::Array(items)) = map.get("items") {
                for item in items {
                    collect_document_value(item, out)?;
                }
                return Ok(());
            }
            let mut source = map.clone();
            let id = source
                .remove("_id")
                .and_then(|v| v.as_str().map(str::to_owned))
                .or_else(|| source.get("id").and_then(Value::as_str).map(str::to_owned));
            out.push((id, Value::Object(source)));
            Ok(())
        }
        _ => Err("document payload must be a JSON object or array".to_owned()),
    }
}

/// Renders a concise human-readable report for [`SnapshotImportReport`].
#[must_use]
pub fn format_snapshot_import_report(report: &SnapshotImportReport) -> String {
    let mode = if report.dry_run { "DRY-RUN" } else { "APPLY" };
    let mut out = format!(
        "Quorix Migrate snapshot-import ({mode})\n\
         Repo: {}\n\
         Snapshot: {}\n\
         Target: {}\n\
         Indices: {} | docs planned: {} | docs imported: {} | batches: {} | bytes read: {} | elapsed: {} ms\n\n",
        report.repo,
        report.snapshot,
        report.target,
        report.total_indices,
        report.docs_planned,
        report.docs_imported,
        report.batches,
        report.bytes_read,
        report.elapsed_ms
    );
    for idx in &report.indices {
        let status = if idx.failed == 0 && idx.errors.is_empty() {
            if idx.planned { "PLAN" } else { "OK" }
        } else {
            "FAIL"
        };
        out.push_str(&format!(
            "  [{status}] {}: docs={} planned={} blobs={} batches={} xxh3={} elapsed={}ms\n",
            idx.index,
            idx.docs_imported,
            idx.docs_planned,
            idx.blobs,
            idx.batches,
            idx.source_xxh3,
            idx.elapsed_ms
        ));
        if !idx.aliases.is_empty() {
            out.push_str(&format!("         aliases: {}\n", idx.aliases.join(", ")));
        }
        for check in &idx.blob_checks {
            out.push_str(&format!(
                "         blob {}: {} bytes xxh3={} {}\n",
                check.path,
                check.bytes,
                check.xxh3,
                if check.matched { "OK" } else { "MISMATCH" }
            ));
        }
        for err in &idx.errors {
            out.push_str(&format!("         detail: {err}\n"));
        }
    }
    for err in &report.errors {
        out.push_str(&format!("error: {err}\n"));
    }
    if report.exit_code() == 0 {
        out.push_str("\nResult: PASS\n");
    } else {
        out.push_str("\nResult: FAIL\n");
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_ndjson_json_gzip_and_chunked_payloads() {
        let ndjson = br#"{"_id":"a","_source":{"title":"one"}}
{"_id":"b","_source":{"title":"two"}}
"#;
        let docs = parse_document_stream(ndjson).expect("parse ndjson");
        assert_eq!(docs.len(), 2);
        assert_eq!(docs[0].0.as_deref(), Some("a"));

        let json_array = br#"[{"_id":"c","_source":{"n":1}}]"#;
        let docs = parse_document_stream(json_array).expect("parse json array");
        assert_eq!(docs.len(), 1);
        assert_eq!(docs[0].0.as_deref(), Some("c"));

        let chunked = b"18\r\n{\"_id\":\"d\",\"_source\":{}}\r\n0\r\n\r\n";
        let decoded = decode_blob_payload(chunked, false, false).expect("decode chunked");
        assert!(decoded.starts_with(b"{\"_id\":\"d\""));

        let compressed = quorix_http::compress_response_body(
            ContentEncoding::Gzip,
            br#"{"_id":"e","_source":{"ok":true}}"#,
        )
        .expect("gzip");
        let decoded = decode_blob_payload(&compressed, false, false).expect("decode gzip");
        let docs = parse_document_stream(&decoded).expect("parse gzip docs");
        assert_eq!(docs.len(), 1);
        assert_eq!(docs[0].0.as_deref(), Some("e"));
    }

    #[test]
    fn parses_bulk_style_document_stream() {
        let bulk = br#"{"index":{"_index":"orders","_id":"x"}}
{"title":"bulk doc"}
"#;
        let docs = parse_document_stream(bulk).expect("parse bulk ndjson");
        assert_eq!(docs.len(), 1);
        assert_eq!(docs[0].0.as_deref(), Some("x"));
    }

    #[test]
    fn extracts_snapshot_indices_shapes() {
        let snapshot = json!({
            "name": "snap-1",
            "uuid": "abc",
            "indices": {
                "orders": { "uuid": "11111111-1111-1111-1111-111111111111" },
                "logs": "22222222222222222222222222222222"
            }
        });
        let mut entries = Vec::new();
        collect_snapshot_entries(&snapshot, &mut entries);
        assert_eq!(entries.len(), 2);
        assert!(entries.iter().any(|e| e.name == "orders"));
        assert!(entries.iter().any(|e| e.name == "logs"));
    }

    #[test]
    fn rejects_xxh3_mismatch_helper_detects_hex() {
        assert_eq!(xxh3_hex(b"quorix"), xxh3_hex(b"quorix"));
        assert_ne!(xxh3_hex(b"quorix"), xxh3_hex(b"quorix2"));
        assert_eq!(xxh3_hex(b"quorix").len(), 16);
    }
}
