//! Sliced parallel document reindexing from OpenSearch to Quorix
//! (`quorix migrate reindex`).

use std::path::PathBuf;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{Duration, Instant};

use serde::{Deserialize, Serialize};
use serde_json::{Map, Value, json};

use super::clone_meta::{
    CloneMetaArgs, CloneMetaReport, cat_indices, clone_metadata, is_dashboard_index,
};
use super::deferred;
use super::http_client::{HttpClientConfig, MigrateHttpClient, MigrateHttpError};
use super::scroll::Scroll;

/// Default number of parallel reindex slices.
pub const DEFAULT_REINDEX_SLICES: usize = 4;
/// Default `_bulk` batch size per slice request.
pub const DEFAULT_REINDEX_BATCH_SIZE: usize = 500;
/// Maximum retry attempts for a failed bulk batch.
pub const MAX_REINDEX_RETRIES: usize = 5;
/// The most slices a source takes by default (`index.max_slices_per_scroll`).
const MAX_SLICES: usize = 1024;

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
    /// Data streams of the source are left behind on purpose (`--skip-data-streams`).
    pub skip_data_streams: bool,
    /// Report planned metadata + document copy without mutating target.
    pub dry_run: bool,
    /// Replace documents that the target already has (`--overwrite`), else leave them.
    pub overwrite: bool,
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
    /// Documents that the target already had and that were left as they are.
    #[serde(default)]
    pub docs_present: u64,
    pub batches: u64,
    pub slices: usize,
    pub slices_completed: usize,
    pub retries: u64,
    pub failed: u64,
    pub elapsed_ms: u64,
    pub planned: bool,
    pub errors: Vec<String>,
    /// What an operator should know of a copy that succeeded.
    #[serde(default)]
    pub warnings: Vec<String>,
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
    #[serde(default)]
    pub docs_present: u64,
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
    let slices = args.slices.clamp(1, MAX_SLICES);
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
        skip_data_streams: args.skip_data_streams,
        indices: args.indices.clone(),
    };
    let meta = clone_metadata(source, target, &clone_args, true).await?;

    // 2. Resolve the index set to reindex. Where the mappings of the source could not be read no
    // index was made, and a bulk request would make one with mappings of its own.
    let unmapped = meta
        .operations
        .iter()
        .any(|op| op.kind == "mapping" && op.action == "failed");
    let indices = if unmapped {
        Vec::new()
    } else {
        resolve_indices(source, args).await?
    };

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
                docs_present: 0,
                batches: 0,
                slices,
                slices_completed: 0,
                retries: 0,
                failed: 0,
                elapsed_ms: 0,
                planned: true,
                errors: vec![format!("planned: {count} document(s) to copy")],
                warnings: Vec::new(),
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
            docs_present: 0,
            docs_per_sec: 0.0,
            slices_completed: 0,
            total_slices: planned_total_slices,
            elapsed_ms: u64::try_from(started.elapsed().as_millis()).unwrap_or(u64::MAX),
            retries: 0,
            failed: 0,
            errors: Vec::new(),
        });
    }

    // 3. Copy each selected index: one scroll per slice into `_bulk`.
    let progress = Arc::new(ProgressState::new(started));
    let mut index_results = Vec::with_capacity(indices.len());
    let mut total_errors = Vec::new();
    let mut total_docs = 0u64;
    let mut total_present = 0u64;
    let mut total_retries = 0u64;
    let mut total_failed = 0u64;
    let mut total_slices_completed = 0u64;
    let mut total_slices = 0u64;

    for index in indices {
        let result = reindex_one_index(
            source,
            target,
            &index,
            slices,
            batch_size,
            args.overwrite,
            &progress,
        )
        .await;
        total_docs = total_docs.saturating_add(result.docs_copied);
        total_present = total_present.saturating_add(result.docs_present);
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
        docs_present: total_present,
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
    let rows = cat_indices(source)
        .await?
        .map_err(MigrateHttpError::Protocol)?;
    // A closed index is named by the metadata report, and has nothing to read.
    let mut out: Vec<String> = rows
        .into_iter()
        .filter(|(name, closed)| {
            !closed
                && (!name.starts_with('.') || args.include_dashboards && is_dashboard_index(name))
        })
        .map(|(name, _)| name)
        .collect();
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

#[derive(Default)]
struct SliceOutcome {
    docs_copied: u64,
    docs_present: u64,
    /// Documents that the slice of the source has when its scroll is opened.
    total: u64,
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
    overwrite: bool,
    progress: &Arc<ProgressState>,
) -> ReindexIndexResult {
    let started = Instant::now();
    let mut result = ReindexIndexResult {
        index: index.to_owned(),
        docs_copied: 0,
        docs_present: 0,
        batches: 0,
        slices,
        slices_completed: 0,
        retries: 0,
        failed: 0,
        elapsed_ms: 0,
        planned: false,
        errors: Vec::new(),
        warnings: Vec::new(),
    };
    // The source's pipelines and blocks, which the target gets after the documents.
    let held = async {
        let held = deferred::settings_of(source, index).await?;
        deferred::writable(target, index).await?;
        // Taken before the scrolls open: they must not give fewer.
        let before = count(source, index).await?;
        Ok::<_, String>((held, before))
    }
    .await;
    let (held, before) = match held {
        Ok(held) => held,
        Err(why) => {
            result.failed = 1;
            result.errors.push(why);
            result.elapsed_ms = u64::try_from(started.elapsed().as_millis()).unwrap_or(u64::MAX);
            return result;
        }
    };

    let slices = usable_slices(slices, before, held.as_ref());
    result.slices = slices;
    let copy = Arc::new(Copy {
        source: source.clone(),
        target: target.clone(),
        index: index.to_owned(),
        slices,
        batch_size,
        overwrite,
        progress: Arc::clone(progress),
    });
    let mut handles = Vec::with_capacity(slices);
    for slice_id in 0..slices {
        let copy = Arc::clone(&copy);
        handles.push(tokio::spawn(async move {
            let outcome = run_slice(&copy, slice_id).await;
            copy.progress
                .slices_completed
                .fetch_add(1, Ordering::Relaxed);
            copy.progress.emit(&copy.index, slice_id, copy.slices);
            outcome
        }));
    }

    let mut total = 0u64;
    for handle in handles {
        match handle.await {
            Ok(outcome) => {
                result.docs_copied = result.docs_copied.saturating_add(outcome.docs_copied);
                result.docs_present = result.docs_present.saturating_add(outcome.docs_present);
                total = total.saturating_add(outcome.total);
                result.batches = result.batches.saturating_add(outcome.batches);
                result.retries = result.retries.saturating_add(outcome.retries);
                result.failed = result.failed.saturating_add(outcome.failed);
                result.errors.extend(outcome.errors);
                result.slices_completed += 1;
            }
            Err(join_err) => {
                result.failed = result.failed.saturating_add(1);
                result.errors.push(format!("slice task failed: {join_err}"));
            }
        }
    }
    let arrived = result.docs_copied.saturating_add(result.docs_present);
    if arrived < total {
        result.failed = result.failed.max(total - arrived);
        result.errors.push(format!(
            "{arrived} of {total} documents that the scroll of the source gave arrived \
             ({} written, {} present)",
            result.docs_copied, result.docs_present
        ));
    }
    if total < before && result.errors.is_empty() {
        result.failed = result.failed.max(before - total);
        result.errors.push(format!(
            "the scroll of the source gave {total} documents, and it had {before} before; \
             documents that the application deleted meanwhile do this too"
        ));
    }

    // Make all copied documents searchable on target before verify runs.
    if result.docs_copied > 0
        && let Ok((status, resp)) = target
            .post_json(&format!("/{index}/_refresh"), &json!({}))
            .await
        && !status.is_success()
    {
        result.errors.push(format!(
            "POST /{index}/_refresh returned HTTP {status}: {resp}"
        ));
    }

    // Only a complete copy gets them: another run could not write past a block.
    if result.errors.is_empty()
        && let Some(held) = &held
    {
        let mut warnings = Vec::new();
        let done = async {
            deferred::set_pipelines(target, index, held, &mut warnings).await?;
            deferred::set_blocks(target, index, held, &mut warnings).await
        }
        .await;
        if let Err(why) = done {
            result.errors.push(why);
        }
        result.warnings = warnings;
    }

    result.elapsed_ms = u64::try_from(started.elapsed().as_millis()).unwrap_or(u64::MAX);
    result
}

/// The slices a source takes for an index. OpenSearch cuts a shard into parts by `_id`, which a
/// shard without documents does not have: it refuses such a search. With no more slices than shards
/// each slice has whole shards. An index without documents is read by one scroll, which is not
/// sliced and still gives what arrived since the count.
fn usable_slices(wanted: usize, documents: u64, settings: Option<&Map<String, Value>>) -> usize {
    if documents == 0 {
        return 1;
    }
    // A name without settings of its own, such as an alias, has shards that are not known.
    match settings
        .and_then(|settings| settings.get("index.number_of_shards"))
        .and_then(Value::as_str)
        .and_then(|shards| shards.parse::<usize>().ok())
    {
        Some(1) => wanted,
        Some(shards) => wanted.min(shards),
        None => 1,
    }
}

/// The documents a search of `index` sees now.
async fn count(client: &MigrateHttpClient, index: &str) -> Result<u64, String> {
    let (status, reply) = client
        .get_json(&format!("/{index}/_count"))
        .await
        .map_err(|err| err.to_string())?;
    reply["count"]
        .as_u64()
        .filter(|_| status.is_success() && reply["_shards"]["failed"] == 0)
        .ok_or_else(|| format!("counting the source returned HTTP {status}: {reply}"))
}

/// A document as a scroll of the source returns it.
struct Document {
    id: String,
    routing: Option<String>,
    source: Value,
}

/// What the slices of one index share.
struct Copy {
    source: MigrateHttpClient,
    target: MigrateHttpClient,
    index: String,
    slices: usize,
    batch_size: usize,
    overwrite: bool,
    progress: Arc<ProgressState>,
}

/// One slice: a scroll sees each of its documents once, as they were when it was opened.
async fn run_slice(copy: &Copy, slice_id: usize) -> SliceOutcome {
    let mut outcome = SliceOutcome::default();
    let mut scroll = Scroll::new(
        &copy.source,
        &copy.index,
        copy.batch_size,
        Some((slice_id, copy.slices)),
    );
    if let Err(why) = copy_slice(copy, slice_id, &mut scroll, &mut outcome).await {
        outcome.failed = outcome.failed.saturating_add(1);
        outcome.errors.push(format!(
            "index [{}] slice {slice_id}/{}: {why}",
            copy.index, copy.slices
        ));
    }
    scroll.close().await;
    outcome
}

async fn copy_slice(
    copy: &Copy,
    slice_id: usize,
    scroll: &mut Scroll<'_>,
    outcome: &mut SliceOutcome,
) -> Result<(), String> {
    let Copy {
        target,
        index,
        slices: slice_count,
        overwrite,
        progress,
        ..
    } = copy;
    let (slice_count, overwrite) = (*slice_count, *overwrite);
    while let Some(hits) = scroll.next().await? {
        outcome.total = scroll.total();
        outcome.batches += 1;
        let mut docs = Vec::with_capacity(hits.len());
        for mut hit in hits {
            let id = hit["_id"].as_str().unwrap_or_default().to_owned();
            let routing = hit["_routing"].as_str().map(str::to_owned);
            match hit["_source"].take() {
                Value::Null => {
                    outcome.failed += 1;
                    outcome.errors.push(format!(
                        "document [{id}] of index [{index}] has no `_source`"
                    ));
                }
                source => docs.push(Document {
                    id,
                    routing,
                    source,
                }),
            }
        }
        if !docs.is_empty() {
            let written = bulk_write_with_retries(target, index, docs, overwrite)
                .await
                .map_err(|err| err.to_string())?;
            outcome.docs_copied = outcome.docs_copied.saturating_add(written.succeeded);
            outcome.docs_present = outcome.docs_present.saturating_add(written.present);
            progress
                .docs_copied
                .fetch_add(written.succeeded, Ordering::Relaxed);
            outcome.retries = outcome.retries.saturating_add(written.retries);
            outcome.failed = outcome.failed.saturating_add(written.failures.len() as u64);
            for (id, err) in written.failures {
                outcome.errors.push(format!(
                    "bulk write failed for document [{id}] in index [{index}]: {err}"
                ));
            }
        }
        progress.emit(index, slice_id, slice_count);
    }
    outcome.total = scroll.total();
    Ok(())
}

struct BulkOutcome {
    succeeded: u64,
    present: u64,
    retries: u64,
    failures: Vec<(String, String)>,
}

struct PendingDoc {
    doc: Document,
    last_error: String,
}

async fn bulk_write_with_retries(
    target: &MigrateHttpClient,
    index: &str,
    docs: Vec<Document>,
    overwrite: bool,
) -> Result<BulkOutcome, MigrateHttpError> {
    let mut pending: Vec<PendingDoc> = docs
        .into_iter()
        .map(|doc| PendingDoc {
            doc,
            last_error: String::new(),
        })
        .collect();
    let mut succeeded = 0u64;
    let mut present = 0u64;
    let mut retries = 0u64;

    for attempt in 0..=MAX_REINDEX_RETRIES {
        if pending.is_empty() {
            break;
        }
        let payload = build_bulk_ndjson(index, &pending, overwrite)?;
        let (status, resp) = target
            .post_ndjson("/_bulk?pipeline=_none", &payload)
            .await?;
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
            } else if status_code == 409 && !overwrite {
                present += 1;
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
                    doc: doc.doc,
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
        .map(|pending| (pending.doc.id, pending.last_error))
        .collect();
    Ok(BulkOutcome {
        succeeded,
        present,
        retries,
        failures,
    })
}

fn build_bulk_ndjson(
    index: &str,
    docs: &[PendingDoc],
    overwrite: bool,
) -> Result<Vec<u8>, MigrateHttpError> {
    // `create` leaves a document that is there: it may be newer than what the scroll saw.
    let operation = if overwrite { "index" } else { "create" };
    let mut out = Vec::with_capacity(docs.len() * 128);
    for pending in docs {
        let doc = &pending.doc;
        let mut action = json!({
            operation: { "_index": index, "_id": doc.id }
        });
        if let Some(routing) = &doc.routing {
            action[operation]["routing"] = json!(routing);
        }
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

/// Renders a concise human-readable report for [`ReindexReport`].
#[must_use]
pub fn format_reindex_report(report: &ReindexReport) -> String {
    let mode = if report.dry_run { "DRY-RUN" } else { "APPLY" };
    let mut out = format!(
        "Quorix Migrate reindex ({mode})\n\
         Source: {}\n\
         Target: {}\n\
         Metadata operations: {} total | {} failed\n\
         Documents copied: {} | present and left: {} | docs/sec: {:.1} | slices completed: {}/{} | elapsed: {} ms\n\n",
        report.source,
        report.target,
        report.meta.total,
        report.meta.failed,
        report.docs_copied,
        report.docs_present,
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
            "  [{status}] {}: docs_copied={} docs_present={} batches={} slices={}/{} retries={} failed={} elapsed={}ms\n",
            idx.index,
            idx.docs_copied,
            idx.docs_present,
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
        for warning in &idx.warnings {
            out.push_str(&format!("         warning: {warning}\n"));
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
    if report.docs_present > 0 {
        out.push_str(
            "Documents that the target already had were left as they are; --overwrite replaces them.\n",
        );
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
    fn a_source_is_not_asked_for_more_slices_than_it_takes() {
        let shards = |n: &str| {
            let mut settings = Map::new();
            settings.insert("index.number_of_shards".to_owned(), json!(n));
            settings
        };
        assert_eq!(usable_slices(4, 0, Some(&shards("1"))), 1);
        assert_eq!(usable_slices(4, 9, Some(&shards("1"))), 4);
        assert_eq!(usable_slices(4, 9, Some(&shards("3"))), 3);
        assert_eq!(usable_slices(2, 9, Some(&shards("5"))), 2);
        assert_eq!(usable_slices(4, 9, None), 1);
    }
}
