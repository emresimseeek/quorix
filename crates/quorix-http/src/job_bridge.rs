//! Moves documents between the indices of the node and the scratch backend that the rollup and
//! transform engines compute on. Reads and writes run with the permissions of the job creator.

#![deny(unsafe_code)]

use std::collections::BTreeMap;
use std::sync::Arc;

use quorix_common::SecurityContext;
use quorix_plugins::rollups::json::{JsonValue, parse_json};
use quorix_plugins::{DataDocument, InMemoryDataBackend};

use crate::engine::{RefreshPolicy, SingleNodeEngine, WriteOptions};

/// Source documents one page loads at most.
pub(crate) const MAX_PAGE_DOCS: usize = 10_000;
/// Documents of an existing target index that are loaded for merging.
pub(crate) const MAX_TARGET_DOCS: usize = 100_000;

/// Documents of the target index as they were before the engine ran, by id.
pub(crate) type TargetSnapshot = BTreeMap<String, String>;

fn hits_of(
    engine: &SingleNodeEngine,
    targets: &[String],
    body: &str,
    creator: &SecurityContext,
    as_index: &str,
) -> Result<Vec<DataDocument>, String> {
    let parsed = crate::search_dsl::parse_search_request(body.as_bytes(), &BTreeMap::new())
        .map_err(|err| err.to_string())?;
    let result = engine
        .search_with_security(targets, &parsed.request, creator)
        .map_err(|err| err.to_string())?;
    let mut docs = Vec::with_capacity(result.response.hits.len());
    for hit in &result.response.hits {
        let Some(source) = hit.source.as_ref() else {
            continue;
        };
        let Ok(text) = std::str::from_utf8(source) else {
            continue;
        };
        if let Ok(value) = parse_json(text) {
            docs.push(DataDocument::new(as_index, hit.id.clone(), value));
        }
    }
    Ok(docs)
}

/// Loads up to `size` documents of `source` that match `query`, in `sort` order, as the creator
/// sees them, and puts them into `backend` under the name of the source.
pub(crate) fn load_source(
    engine: &SingleNodeEngine,
    backend: &InMemoryDataBackend,
    creator: &SecurityContext,
    source: &str,
    query: &serde_json::Value,
    sort: &serde_json::Value,
    size: usize,
) -> Result<usize, String> {
    let targets = engine
        .resolve_indices(Some(source), true, true)
        .map_err(|err| err.to_string())?;
    if targets.is_empty() {
        return Err(format!("no such index [{source}]"));
    }
    let body = serde_json::json!({
        "size": size.min(MAX_PAGE_DOCS),
        "query": query,
        "sort": sort,
        "track_total_hits": false,
    })
    .to_string();
    let docs = hits_of(engine, &targets, &body, creator, source)?;
    let count = docs.len();
    backend.clear_index(source);
    for doc in docs {
        backend.add_document(doc);
    }
    Ok(count)
}

/// Loads the documents of the target index, if it exists, so the engine can merge into them.
pub(crate) fn load_target(
    engine: &SingleNodeEngine,
    backend: &InMemoryDataBackend,
    target: &str,
) -> Result<TargetSnapshot, String> {
    backend.clear_index(target);
    let mut before = TargetSnapshot::new();
    if !engine.exists_index(target) {
        return Ok(before);
    }
    let body = serde_json::json!({
        "size": MAX_TARGET_DOCS.min(MAX_PAGE_DOCS),
        "query": {"match_all": {}},
        "track_total_hits": false,
    })
    .to_string();
    let docs = hits_of(
        engine,
        &[target.to_owned()],
        &body,
        &SecurityContext::unrestricted(),
        target,
    )?;
    for doc in docs {
        before.insert(doc.id.clone(), doc.source.to_json_string());
        backend.add_document(doc);
    }
    Ok(before)
}

/// Writes the documents of `target` that the engine changed into the real index, creating the
/// index when it does not exist.
pub(crate) fn write_back(
    engine: &Arc<SingleNodeEngine>,
    backend: &InMemoryDataBackend,
    creator: &SecurityContext,
    target: &str,
    before: &TargetSnapshot,
    mapping: &serde_json::Value,
) -> Result<usize, String> {
    creator
        .check_index("indices:data/write/index", &[target])
        .map_err(|err| err.to_string())?;
    let changed: Vec<DataDocument> = backend
        .documents_in_index(target)
        .into_iter()
        .filter(|doc| before.get(&doc.id) != Some(&doc.source.to_json_string()))
        .collect();
    if changed.is_empty() {
        return Ok(0);
    }
    if !engine.exists_index(target) {
        let body = serde_json::json!({"mappings": mapping}).to_string();
        engine
            .create_index(target, body.as_bytes())
            .map_err(|err| err.to_string())?;
    }
    let options = WriteOptions {
        user: Some(creator.clone()),
        refresh: RefreshPolicy::None,
        ..WriteOptions::default()
    };
    for doc in &changed {
        let source: &JsonValue = &doc.source;
        engine
            .index_doc(
                target,
                Some(&doc.id),
                source.to_json_string().as_bytes(),
                &options,
            )
            .map_err(|err| err.to_string())?;
    }
    engine
        .refresh_index(target)
        .map_err(|err| err.to_string())?;
    Ok(changed.len())
}

/// Empties the scratch copies of `index`.
pub(crate) fn clear(backend: &InMemoryDataBackend, index: &str) {
    backend.clear_index(index);
}

/// When a job with `schedule` that last ran at `last_run_ms` runs next: the next cron time in
/// the time zone of the schedule, or one interval after the last run.
pub(crate) fn next_run_ms(schedule: &str, interval_ms: u64, last_run_ms: u64) -> u64 {
    if let Some((expression, zone)) = quorix_plugins::cron_of_schedule(schedule) {
        let offset = |at: u64| crate::ism_jobs::zone_offset_ms(&zone, at).unwrap_or(0);
        if let Ok(Some(next)) =
            quorix_plugins::cron_next_after_ms(&expression, last_run_ms, &offset)
        {
            return next;
        }
    }
    last_run_ms.saturating_add(interval_ms)
}
