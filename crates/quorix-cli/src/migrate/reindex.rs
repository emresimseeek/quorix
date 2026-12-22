//! Sliced parallel document reindexing from OpenSearch to Quorix
//! (`quorix migrate reindex`).

use std::collections::BTreeMap;
use std::path::PathBuf;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{Duration, Instant};

use serde::{Deserialize, Serialize};
use serde_json::{Value, json};

use super::clone_meta::{
    CloneMetaArgs, CloneMetaReport, is_dashboard_index, run_clone_meta_with_clients,
};
use super::http_client::{HttpClientConfig, MigrateHttpClient, MigrateHttpError};

/// Default number of parallel reindex slices.
pub const DEFAULT_REINDEX_SLICES: usize = 4;
/// Default `_bulk` batch size per slice request.
pub const DEFAULT_REINDEX_BATCH_SIZE: usize = 500;
/// Maximum retry attempts for a failed bulk batch.
pub const MAX_REINDEX_RETRIES: usize = 5;
const ID_SCAN_PAGE_SIZE: usize = 1000;
const DOC_FETCH_ATTEMPTS: usize = 3;

/// Parsed CLI flags for `quorix migrate reindex`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ReindexArgs {
    /// Source OpenSearch URL (`--source <url>`).
    pub source: String,
    /// Target Quorix URL (`--target <url>`).
    pub target: String,
    /// Optional Basic Auth for source (`--source-user` or `--user`).
    pub source_user: Option<String>,
    /// Optional Basic Auth for target (`--target-user` or `--user`).
    pub target_user: Option<String>,
    /// Optional PEM CA cert path (`--ca-cert`).
    pub ca_cert: Option<PathBuf>,
    /// Skip TLS verification (`--insecure`).
    pub insecure: bool,
    /// Number of parallel reindex slices (`--slices <N>`).
    pub slices: usize,
    /// Documents per `_bulk` batch (`--batch-size <N>`).
    pub batch_size: usize,
    /// Include `.opensearch-dashboards*` / `.kibana*` saved-object indices.
    pub include_dashboards: bool,
    /// Report planned metadata + document copy without mutating target.
    pub dry_run: bool,
    /// Optional explicit index allowlist (`--indices <csv>`).
    pub indices: Option<Vec<String>>,
    /// Emit structured JSON output (`--json`).
    pub json: bool,
}

/// Per-index reindex result.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ReindexIndexResult {
    pub index: String,
    pub docs_copied: u64,
    pub batches: u64,
    pub slices: usize,
    pub slices_completed: usize,
    pub retries: u64,
    pub failed: u64,
    pub elapsed_ms: u64,
    pub planned: bool,
    pub errors: Vec<String>,
}

/// Full report produced by [`run_reindex`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ReindexReport {
    pub source: String,
    pub target: String,
    pub dry_run: bool,
    pub include_dashboards: bool,
    pub meta: CloneMetaReport,
    pub indices: Vec<ReindexIndexResult>,
    pub docs_copied: u64,
    pub docs_per_sec: f64,
    pub slices_completed: u64,
    pub total_slices: u64,
    pub elapsed_ms: u64,
    pub retries: u64,
    pub failed: u64,
    pub errors: Vec<String>,
}

impl ReindexReport {
    /// Returns exit code `0` when all metadata and documents succeeded, `2` otherwise.
    #[must_use]
    pub fn exit_code(&self) -> u8 {
        if self.meta.failed > 0 || self.failed > 0 || !self.errors.is_empty() {
            2
        } else {
            0
        }
    }
}

/// Runs metadata clone + sliced document reindex from `--source` to `--target`.
pub async fn run_reindex(args: &ReindexArgs) -> Result<ReindexReport, MigrateHttpError> {
    let source = MigrateHttpClient::new(
        HttpClientConfig::new(&args.source)
            .with_basic_auth(args.source_user.clone())
            .with_ca_cert(args.ca_cert.clone())
            .with_insecure(args.insecure),
    )?;
    let target = MigrateHttpClient::new(
        HttpClientConfig::new(&args.target)
            .with_basic_auth(args.target_user.clone())
            .with_ca_cert(args.ca_cert.clone())
            .with_insecure(args.insecure),
    )?;
    run_reindex_with_clients(&source, &target, args).await
}

/// Runs metadata clone + sliced document reindex using pre-built HTTP/HTTPS clients.
pub async fn run_reindex_with_clients(
    source: &MigrateHttpClient,
    target: &MigrateHttpClient,
    args: &ReindexArgs,
) -> Result<ReindexReport, MigrateHttpError> {
    let started = Instant::now();
    let slices = args.slices.max(1);
    let batch_size = args.batch_size.clamp(1, 10_000);

    // 1. Clone templates, mappings, settings, and aliases using the shared clone-meta path.
    let clone_args = CloneMetaArgs {
        from: source.base_url().to_owned(),
        to: target.base_url().to_owned(),
        from_user: args.source_user.clone(),
        to_user: args.target_user.clone(),
        ca_cert: args.ca_cert.clone(),
        insecure: args.insecure,
        dry_run: args.dry_run,
        include_security: false,
        include_ism: false,
        json: false,
        include_dashboards: args.include_dashboards,
        indices: args.indices.clone(),
    };
    let meta = run_clone_meta_with_clients(source, target, &clone_args).await?;

    // 2. Resolve the index set to reindex.
    let indices = resolve_indices(source, args).await?;

    if args.dry_run {
        let planned_total_slices = (indices.len() as u64).saturating_mul(slices as u64);
        let mut index_results = Vec::with_capacity(indices.len());
        for index in indices {
            let (status, json) = source.get_json(&format!("/{index}/_count")).await?;
            let count = status
                .is_success()
                .then(|| json.get("count").and_then(Value::as_u64))
                .flatten()
                .unwrap_or(0);
            index_results.push(ReindexIndexResult {
                index,
                docs_copied: 0,
                batches: 0,
                slices,
                slices_completed: 0,
                retries: 0,
                failed: 0,
                elapsed_ms: 0,
                planned: true,
                errors: vec![format!("planned: {count} document(s) to copy")],
            });
        }
        return Ok(ReindexReport {
            source: source.base_url().to_owned(),
            target: target.base_url().to_owned(),
            dry_run: true,
            include_dashboards: args.include_dashboards,
            meta,
            indices: index_results,
            docs_copied: 0,
            docs_per_sec: 0.0,
            slices_completed: 0,
            total_slices: planned_total_slices,
            elapsed_ms: u64::try_from(started.elapsed().as_millis()).unwrap_or(u64::MAX),
            retries: 0,
            failed: 0,
            errors: Vec::new(),
        });
    }

    // 3. Reindex each selected index using sliced parallel search_after -> _bulk pipeline.
    let progress = Arc::new(ProgressState::new(started));
    let mut index_results = Vec::with_capacity(indices.len());
    let mut total_errors = Vec::new();
    let mut total_docs = 0u64;
    let mut total_retries = 0u64;
    let mut total_failed = 0u64;
    let mut total_slices_completed = 0u64;
    let mut total_slices = 0u64;

    for index in indices {
        let result = reindex_one_index(source, target, &index, slices, batch_size, &progress).await;
        total_docs = total_docs.saturating_add(result.docs_copied);
        total_retries = total_retries.saturating_add(result.retries);
        total_failed = total_failed.saturating_add(result.failed);
        total_slices_completed =
            total_slices_completed.saturating_add(result.slices_completed as u64);
        total_slices = total_slices.saturating_add(result.slices as u64);
        for err in &result.errors {
            total_errors.push(format!("{index}: {err}"));
        }
        index_results.push(result);
    }

    let elapsed_ms = u64::try_from(started.elapsed().as_millis()).unwrap_or(u64::MAX);
    let elapsed_secs = started.elapsed().as_secs_f64().max(0.001);
    Ok(ReindexReport {
        source: source.base_url().to_owned(),
        target: target.base_url().to_owned(),
        dry_run: false,
        include_dashboards: args.include_dashboards,
        meta,
        indices: index_results,
        docs_copied: total_docs,
        docs_per_sec: total_docs as f64 / elapsed_secs,
        slices_completed: total_slices_completed,
        total_slices,
        elapsed_ms,
        retries: total_retries,
        failed: total_failed,
        errors: total_errors,
    })
}

async fn resolve_indices(
    source: &MigrateHttpClient,
    args: &ReindexArgs,
) -> Result<Vec<String>, MigrateHttpError> {
    if let Some(list) = &args.indices {
        let mut out = list.clone();
        out.sort();
        out.dedup();
        return Ok(out);
    }
    let (status, json) = source.get_json("/_cat/indices?format=json").await?;
    if !status.is_success() {
        return Err(MigrateHttpError::Protocol(format!(
            "GET /_cat/indices?format=json returned HTTP {status}"
        )));
    }
    let mut out = Vec::new();
    if let Some(rows) = json.as_array() {
        for row in rows {
            let Some(name) = row.get("index").and_then(Value::as_str) else {
                continue;
            };
            let include = if name.starts_with('.') {
                args.include_dashboards && is_dashboard_index(name)
            } else {
                true
            };
            if include {
                out.push(name.to_owned());
            }
        }
    }
    out.sort();
    out.dedup();
    Ok(out)
}

struct ProgressState {
    docs_copied: AtomicU64,
    slices_completed: AtomicU64,
    start: Instant,
}

impl ProgressState {
    fn new(start: Instant) -> Self {
        Self {
            docs_copied: AtomicU64::new(0),
            slices_completed: AtomicU64::new(0),
            start,
        }
    }

    fn emit(&self, index: &str, slice_id: usize, slice_count: usize) {
        let docs = self.docs_copied.load(Ordering::Relaxed);
        let elapsed = self.start.elapsed();
        let elapsed_ms = u64::try_from(elapsed.as_millis()).unwrap_or(u64::MAX);
        let rate = docs as f64 / elapsed.as_secs_f64().max(0.001);
        let slices_done = self.slices_completed.load(Ordering::Relaxed);
        eprintln!(
            "[reindex] index={index} slice={}/{} docs_copied={} docs/sec={:.1} slices_completed={} elapsed_ms={}",
            slice_id + 1,
            slice_count,
            docs,
            rate,
            slices_done,
            elapsed_ms
        );
    }
}

struct SliceOutcome {
    docs_copied: u64,
    batches: u64,
    retries: u64,
    failed: u64,
    errors: Vec<String>,
}

async fn reindex_one_index(
    source: &MigrateHttpClient,
    target: &MigrateHttpClient,
    index: &str,
    slices: usize,
    batch_size: usize,
    progress: &Arc<ProgressState>,
) -> ReindexIndexResult {
    let started = Instant::now();
    let mut errors = Vec::new();
    let ids = match collect_doc_ids(source, index).await {
        Ok(ids) => ids,
        Err(err) => {
            return ReindexIndexResult {
                index: index.to_owned(),
                docs_copied: 0,
                batches: 0,
                slices,
                slices_completed: 0,
                retries: 0,
                failed: 1,
                elapsed_ms: u64::try_from(started.elapsed().as_millis()).unwrap_or(u64::MAX),
                planned: false,
                errors: vec![format!("failed to enumerate source documents: {err}")],
            };
        }
    };

    // Deterministic hash partition of source document IDs into slices.
    let mut buckets: Vec<Vec<String>> = vec![Vec::new(); slices];
    for id in ids {
        let bucket = (fnv1a_64(id.as_bytes()) as usize) % slices;
        buckets[bucket].push(id);
    }

    let mut handles = Vec::with_capacity(slices);
    for (slice_id, bucket) in buckets.into_iter().enumerate() {
        let source = source.clone();
        let target = target.clone();
        let index_owned = index.to_owned();
        let progress = Arc::clone(progress);
        handles.push(tokio::spawn(async move {
            let outcome = run_slice(
                &source,
                &target,
                &index_owned,
                bucket,
                slice_id,
                slices,
                batch_size,
                &progress,
            )
            .await;
            progress.slices_completed.fetch_add(1, Ordering::Relaxed);
            progress.emit(&index_owned, slice_id, slices);
            outcome
        }));
    }

    let mut docs_copied = 0u64;
    let mut batches = 0u64;
    let mut retries = 0u64;
    let mut failed = 0u64;
    let mut slices_completed = 0usize;
    for handle in handles {
        match handle.await {
            Ok(outcome) => {
                docs_copied = docs_copied.saturating_add(outcome.docs_copied);
                batches = batches.saturating_add(outcome.batches);
                retries = retries.saturating_add(outcome.retries);
                failed = failed.saturating_add(outcome.failed);
                errors.extend(outcome.errors);
                slices_completed += 1;
            }
            Err(join_err) => {
                failed = failed.saturating_add(1);
                errors.push(format!("slice task failed: {join_err}"));
            }
        }
    }

    // Make all copied documents searchable on target before verify runs.
    if docs_copied > 0
        && let Ok((status, resp)) = target
            .post_json(&format!("/{index}/_refresh"), &json!({}))
            .await
        && !status.is_success()
    {
        errors.push(format!(
            "POST /{index}/_refresh returned HTTP {status}: {resp}"
        ));
    }

    ReindexIndexResult {
        index: index.to_owned(),
        docs_copied,
        batches,
        slices,
        slices_completed,
        retries,
        failed,
        elapsed_ms: u64::try_from(started.elapsed().as_millis()).unwrap_or(u64::MAX),
        planned: false,
        errors,
    }
}

#[allow(clippy::too_many_arguments)]
async fn run_slice(
    source: &MigrateHttpClient,
    target: &MigrateHttpClient,
    index: &str,
    ids: Vec<String>,
    slice_id: usize,
    slice_count: usize,
    batch_size: usize,
    progress: &Arc<ProgressState>,
) -> SliceOutcome {
    let mut docs_copied = 0u64;
    let mut batches = 0u64;
    let mut retries = 0u64;
    let mut failed = 0u64;
    let mut errors = Vec::new();

    for chunk in ids.chunks(batch_size) {
        batches += 1;
        match fetch_docs(source, index, chunk).await {
            Ok((docs, missing)) => {
                for missing_id in missing {
                    failed += 1;
                    errors.push(format!(
                        "source document [{missing_id}] missing in index [{index}]"
                    ));
                }
                if docs.is_empty() {
                    continue;
                }
                match bulk_write_with_retries(target, index, &docs).await {
                    Ok(outcome) => {
                        docs_copied = docs_copied.saturating_add(outcome.succeeded);
                        progress
                            .docs_copied
                            .fetch_add(outcome.succeeded, Ordering::Relaxed);
                        retries = retries.saturating_add(outcome.retries);
                        failed = failed.saturating_add(outcome.failures.len() as u64);
                        for (id, err) in outcome.failures {
                            errors.push(format!(
                                "bulk write failed for document [{id}] in index [{index}]: {err}"
                            ));
                        }
                    }
                    Err(err) => {
                        failed = failed.saturating_add(docs.len() as u64);
                        errors.push(format!(
                            "bulk request failed for index [{index}] slice {slice_id}/{slice_count}: {err}"
                        ));
                    }
                }
            }
            Err(err) => {
                failed = failed.saturating_add(chunk.len() as u64);
                errors.push(format!(
                    "fetch failed for index [{index}] slice {slice_id}/{slice_count}: {err}"
                ));
            }
        }
        progress.emit(index, slice_id, slice_count);
    }

    SliceOutcome {
        docs_copied,
        batches,
        retries,
        failed,
        errors,
    }
}

async fn collect_doc_ids(
    client: &MigrateHttpClient,
    index: &str,
) -> Result<Vec<String>, MigrateHttpError> {
    let mut ids = Vec::new();
    let mut search_after: Option<Value> = None;
    for _page in 0..1_000_000 {
        let mut body = json!({
            "size": ID_SCAN_PAGE_SIZE,
            "query": { "match_all": {} },
            "sort": [{ "_doc": "asc" }],
            "_source": false,
            "track_total_hits": false
        });
        if let Some(cursor) = &search_after {
            body["search_after"] = cursor.clone();
        }
        let (status, resp) = client
            .post_json(&format!("/{index}/_search"), &body)
            .await?;
        if !status.is_success() {
            return Err(MigrateHttpError::Protocol(format!(
                "enumerate document IDs for [{index}] returned HTTP {status}"
            )));
        }
        let hits = resp
            .pointer("/hits/hits")
            .and_then(Value::as_array)
            .cloned()
            .unwrap_or_default();
        if hits.is_empty() {
            break;
        }
        for hit in &hits {
            if let Some(id) = hit.get("_id").and_then(Value::as_str) {
                ids.push(id.to_owned());
            }
        }
        if hits.len() < ID_SCAN_PAGE_SIZE {
            break;
        }
        let last_sort = hits.last().and_then(|h| h.get("sort")).cloned();
        match last_sort {
            Some(cursor) if Some(&cursor) != search_after.as_ref() => search_after = Some(cursor),
            _ => break,
        }
    }
    Ok(ids)
}

async fn fetch_docs(
    client: &MigrateHttpClient,
    index: &str,
    ids: &[String],
) -> Result<(Vec<(String, Value)>, Vec<String>), MigrateHttpError> {
    let mut remaining: Vec<String> = ids.to_vec();
    let mut found_docs: BTreeMap<String, Value> = BTreeMap::new();
    for attempt in 0..DOC_FETCH_ATTEMPTS {
        if remaining.is_empty() {
            break;
        }
        let body = json!({
            "size": remaining.len(),
            "query": { "ids": { "values": remaining } },
            "_source": true
        });
        let (status, resp) = client
            .post_json(&format!("/{index}/_search"), &body)
            .await?;
        if !status.is_success() {
            if attempt + 1 == DOC_FETCH_ATTEMPTS {
                return Err(MigrateHttpError::Protocol(format!(
                    "fetch documents for [{index}] returned HTTP {status}"
                )));
            }
            tokio::time::sleep(retry_backoff(attempt)).await;
            continue;
        }
        let hits = resp
            .pointer("/hits/hits")
            .and_then(Value::as_array)
            .cloned()
            .unwrap_or_default();
        for hit in hits {
            let Some(id) = hit.get("_id").and_then(Value::as_str) else {
                continue;
            };
            if let Some(source) = hit.get("_source")
                && !source.is_null()
            {
                found_docs.insert(id.to_owned(), source.clone());
            }
        }
        remaining.retain(|id| !found_docs.contains_key(id));
    }
    let mut docs = Vec::with_capacity(found_docs.len());
    let mut missing = Vec::new();
    for id in ids {
        if let Some(source) = found_docs.remove(id) {
            docs.push((id.clone(), source));
        } else {
            missing.push(id.clone());
        }
    }
    Ok((docs, missing))
}

struct BulkOutcome {
    succeeded: u64,
    retries: u64,
    failures: Vec<(String, String)>,
}

struct PendingDoc {
    id: String,
    source: Value,
    last_error: String,
}

async fn bulk_write_with_retries(
    target: &MigrateHttpClient,
    index: &str,
    docs: &[(String, Value)],
) -> Result<BulkOutcome, MigrateHttpError> {
    let mut pending: Vec<PendingDoc> = docs
        .iter()
        .map(|(id, source)| PendingDoc {
            id: id.clone(),
            source: source.clone(),
            last_error: String::new(),
        })
        .collect();
    let mut succeeded = 0u64;
    let mut retries = 0u64;

    for attempt in 0..=MAX_REINDEX_RETRIES {
        if pending.is_empty() {
            break;
        }
        let payload = build_bulk_ndjson(index, &pending)?;
        let (status, resp) = target.post_ndjson("/_bulk", &payload).await?;
        if !status.is_success() {
            for doc in &mut pending {
                doc.last_error = format!("HTTP {status}: {resp}");
            }
            if attempt == MAX_REINDEX_RETRIES {
                break;
            }
            retries += 1;
            tokio::time::sleep(retry_backoff(attempt)).await;
            continue;
        }
        let items = resp
            .get("items")
            .and_then(Value::as_array)
            .cloned()
            .unwrap_or_default();
        if items.len() != pending.len() {
            let expected_items = pending.len();
            for doc in &mut pending {
                doc.last_error = format!(
                    "bulk response item count mismatch: expected {expected_items}, got {}",
                    items.len()
                );
            }
            if attempt == MAX_REINDEX_RETRIES {
                break;
            }
            retries += 1;
            tokio::time::sleep(retry_backoff(attempt)).await;
            continue;
        }
        let mut next_pending = Vec::new();
        for (doc, item) in pending.into_iter().zip(items.iter()) {
            let op_obj = item.as_object().and_then(|o| o.values().next());
            let status_code = op_obj
                .and_then(|v| v.get("status"))
                .and_then(Value::as_u64)
                .unwrap_or(0);
            if (200..300).contains(&status_code) {
                succeeded += 1;
            } else {
                let reason = op_obj
                    .and_then(|v| v.get("error"))
                    .map(|err| {
                        err.get("reason")
                            .and_then(Value::as_str)
                            .map_or_else(|| err.to_string(), str::to_owned)
                    })
                    .unwrap_or_else(|| format!("bulk item status {status_code}"));
                next_pending.push(PendingDoc {
                    id: doc.id,
                    source: doc.source,
                    last_error: reason,
                });
            }
        }
        if next_pending.is_empty() {
            pending = Vec::new();
            break;
        }
        if attempt == MAX_REINDEX_RETRIES {
            pending = next_pending;
            break;
        }
        retries += 1;
        pending = next_pending;
        tokio::time::sleep(retry_backoff(attempt)).await;
    }

    let failures = pending
        .into_iter()
        .map(|doc| (doc.id, doc.last_error))
        .collect();
    Ok(BulkOutcome {
        succeeded,
        retries,
        failures,
    })
}

fn build_bulk_ndjson(index: &str, docs: &[PendingDoc]) -> Result<Vec<u8>, MigrateHttpError> {
    let mut out = Vec::with_capacity(docs.len() * 128);
    for doc in docs {
        let action = json!({
            "index": { "_index": index, "_id": doc.id }
        });
        serde_json::to_writer(&mut out, &action)
            .map_err(|e| MigrateHttpError::Json(format!("serialize bulk action: {e}")))?;
        out.push(b'\n');
        serde_json::to_writer(&mut out, &doc.source)
            .map_err(|e| MigrateHttpError::Json(format!("serialize bulk source: {e}")))?;
        out.push(b'\n');
    }
    Ok(out)
}

fn retry_backoff(attempt: usize) -> Duration {
    Duration::from_millis(50 * (attempt as u64 + 1))
}

fn fnv1a_64(bytes: &[u8]) -> u64 {
    let mut hash = 0xcbf2_9ce4_8422_2325u64;
    for b in bytes {
        hash ^= u64::from(*b);
        hash = hash.wrapping_mul(0x0100_0000_01b3u64);
    }
    hash
}

/// Renders a concise human-readable report for [`ReindexReport`].
#[must_use]
pub fn format_reindex_report(report: &ReindexReport) -> String {
    let mode = if report.dry_run { "DRY-RUN" } else { "APPLY" };
    let mut out = format!(
        "Quorix Migrate reindex ({mode})\n\
         Source: {}\n\
         Target: {}\n\
         Metadata operations: {} total | {} failed\n\
         Documents copied: {} | docs/sec: {:.1} | slices completed: {}/{} | elapsed: {} ms\n\n",
        report.source,
        report.target,
        report.meta.total,
        report.meta.failed,
        report.docs_copied,
        report.docs_per_sec,
        report.slices_completed,
        report.total_slices,
        report.elapsed_ms
    );
    for idx in &report.indices {
        let status = if idx.failed == 0 && idx.errors.is_empty() {
            "OK"
        } else if idx.planned {
            "PLAN"
        } else {
            "FAIL"
        };
        out.push_str(&format!(
            "  [{status}] {}: docs_copied={} batches={} slices={}/{} retries={} failed={} elapsed={}ms\n",
            idx.index,
            idx.docs_copied,
            idx.batches,
            idx.slices_completed,
            idx.slices,
            idx.retries,
            idx.failed,
            idx.elapsed_ms
        ));
        for err in &idx.errors {
            out.push_str(&format!("         detail: {err}\n"));
        }
    }
    if report.meta.failed > 0 || !report.meta.operations.is_empty() {
        out.push_str("\nMetadata operations:\n");
        for op in &report.meta.operations {
            out.push_str(&format!(
                "  {:<20} {:<28} {:<10} {}\n",
                op.kind, op.name, op.action, op.detail
            ));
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
