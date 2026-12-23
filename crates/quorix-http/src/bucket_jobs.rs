//! What the rollup and transform runners share: searches and writes that run with the rights of
//! the job owner, identifiers, and the time of the next run.

#![deny(unsafe_code)]

use std::sync::Arc;

use quorix_common::SecurityContext;

use crate::engine::{RefreshPolicy, SingleNodeEngine, WriteOptions};

/// A random identifier of 20 URL-safe characters, as OpenSearch makes for documents.
pub(crate) fn random_id() -> String {
    quorix_index::id_index::FlakeIdGenerator::system()
        .next_id()
        .to_base64_url_string()
}

/// Runs a search on `expression` with the rights of the job owner. Searches of the jobs are not
/// rewritten for rollup indices.
pub(crate) fn search(
    engine: &SingleNodeEngine,
    expression: &str,
    body: &serde_json::Value,
    owner: &SecurityContext,
) -> Result<serde_json::Value, String> {
    let sec = crate::alerting_jobs::job_security(engine, owner);
    let mut body = body.clone();
    crate::rollup_search::mark_unrewritten(&mut body);
    crate::alerting_jobs::search_value(engine, expression, &body.to_string(), &sec)
}

/// Makes sure the target index exists, creating it with `mapping` when it does not. The owner
/// needs the right to write to it, and to create it when it is missing.
pub(crate) fn ensure_target(
    engine: &Arc<SingleNodeEngine>,
    owner: &SecurityContext,
    target: &str,
    mapping: &serde_json::Value,
) -> Result<(), String> {
    let sec = crate::alerting_jobs::job_security(engine, owner);
    sec.check_index("indices:data/write/index", &[target])
        .map_err(|err| err.to_string())?;
    if !engine.exists_index(target) {
        sec.check_index("indices:admin/create", &[target])
            .map_err(|err| err.to_string())?;
        let body = serde_json::json!({"mappings": mapping}).to_string();
        engine
            .create_index(target, body.as_bytes())
            .map_err(|err| err.to_string())?;
    }
    Ok(())
}

/// Writes `docs` (identifier and source) into `target` as the job owner, then refreshes it.
pub(crate) fn write_docs(
    engine: &Arc<SingleNodeEngine>,
    owner: &SecurityContext,
    target: &str,
    docs: &[(String, serde_json::Value)],
) -> Result<(), String> {
    if docs.is_empty() {
        return Ok(());
    }
    let options = WriteOptions {
        user: Some(crate::alerting_jobs::job_security(engine, owner)),
        refresh: RefreshPolicy::None,
        ..WriteOptions::default()
    };
    for (id, source) in docs {
        engine
            .index_doc(target, Some(id), source.to_string().as_bytes(), &options)
            .map_err(|err| err.to_string())?;
    }
    crate::job_access::refresh(engine, target)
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
