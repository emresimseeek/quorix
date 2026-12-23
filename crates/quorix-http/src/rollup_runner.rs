//! Rollup job round: runs the rollup jobs that are due against the real indices. A job pages
//! through the composite buckets of its source with an after key, one page of buckets in memory
//! at a time, and keeps the after key in its checkpoint.

#![deny(unsafe_code)]

use std::sync::Arc;
use std::time::{Duration, Instant};

use quorix_plugins::rollups::layout;
use quorix_plugins::{RollupCheckpoint, RollupDimension, RollupEngine, RollupJob};
use serde_json::Value;

use crate::bucket_jobs as jobs;
use crate::engine::SingleNodeEngine;
use crate::rollup_time::Rounding;

/// Wall-clock time one round may spend on rollups.
const ROUND_BUDGET: Duration = Duration::from_secs(20);
/// Pages one job runs in a round.
const MAX_PAGES_PER_JOB: usize = 200;

/// Runs the rollup jobs that are due at `now_ms`.
pub(crate) fn run_due(engine: &Arc<SingleNodeEngine>, now_ms: u64) {
    let Some(router) = engine
        .ism_backend()
        .jobs()
        .map(|jobs| Arc::clone(&jobs.rollups))
    else {
        return;
    };
    let rollups = router.rollup_engine();
    let all = rollups.list_jobs();
    if all.is_empty() {
        return;
    }
    let started = Instant::now();
    let mut changed = false;
    for job in all.iter().filter(|job| job.enabled && job.started) {
        if started.elapsed() >= ROUND_BUDGET {
            break;
        }
        let checkpoint = rollups.checkpoint_of(&job.id).unwrap_or_default();
        if checkpoint.finished {
            continue;
        }
        let due = checkpoint.executions == 0
            || checkpoint.after_key.is_some()
            || now_ms
                >= jobs::next_run_ms(
                    &job.schedule,
                    job.schedule_interval_ms,
                    checkpoint.last_run_ms,
                );
        if !due {
            continue;
        }
        if let Err(reason) = run_job(engine, &rollups, job, now_ms, started) {
            rollups.record_failure(&job.id, now_ms, &reason);
        }
        changed = true;
    }
    if changed {
        let _ = engine.plugin_registry().persist_all_plugin_state();
    }
}

fn date_dimension(job: &RollupJob) -> Option<&RollupDimension> {
    job.dimensions
        .iter()
        .find(|dimension| matches!(dimension, RollupDimension::DateHistogram { .. }))
}

/// The earliest value of the date field of the source, if the source has any.
fn earliest(
    engine: &SingleNodeEngine,
    job: &RollupJob,
    field: &str,
) -> Result<Option<i64>, String> {
    let body = serde_json::json!({
        "size": 0,
        "track_total_hits": false,
        "aggs": {"first": {"min": {"field": field}}},
    });
    let answer = jobs::search(engine, &job.source_index, &body, &job.creator)?;
    Ok(answer
        .pointer("/aggregations/first/value")
        .and_then(Value::as_f64)
        .map(|value| value as i64))
}

fn run_job(
    engine: &Arc<SingleNodeEngine>,
    rollups: &Arc<RollupEngine>,
    job: &RollupJob,
    now_ms: u64,
    started: Instant,
) -> Result<(), String> {
    if job.metadata_id.is_none() {
        rollups.set_metadata_id(&job.id, &jobs::random_id());
    }
    let sources = engine
        .resolve_indices(Some(&job.source_index), true, true)
        .map_err(|err| err.to_string())?;
    if sources.is_empty() {
        return Err(format!("No indices found for [{}]", job.source_index));
    }
    jobs::ensure_target(
        engine,
        &job.creator,
        &job.target_index,
        &layout::target_index_body(job)["mappings"],
    )?;
    let rounding = date_dimension(job).and_then(Rounding::of);
    let date_field = layout::date_source_field(job).map(str::to_owned);
    let mut checkpoint = rollups.checkpoint_of(&job.id).unwrap_or_default();
    let mut pages = 0_usize;
    let result = loop {
        if pages >= MAX_PAGES_PER_JOB || started.elapsed() >= ROUND_BUDGET {
            break Ok(());
        }
        let window = match (job.continuous, &rounding, &date_field) {
            (true, Some(rounding), Some(field)) => {
                if checkpoint.window_start_ms.is_none() {
                    let Some(first) = earliest(engine, job, field)? else {
                        break Ok(());
                    };
                    let start = rounding.round(first);
                    checkpoint.window_start_ms = u64::try_from(start).ok();
                    checkpoint.window_end_ms = u64::try_from(rounding.next(start)).ok();
                }
                let (Some(start), Some(end)) =
                    (checkpoint.window_start_ms, checkpoint.window_end_ms)
                else {
                    break Ok(());
                };
                if now_ms <= end.saturating_add(job.delay) {
                    break Ok(());
                }
                Some((start, end))
            }
            _ => None,
        };
        let after = checkpoint
            .after_key
            .as_deref()
            .and_then(|text| serde_json::from_str::<Value>(text).ok());
        let body = layout::composite_search_body(job, after.as_ref(), window);
        let answer = jobs::search(engine, &job.source_index, &body, &job.creator);
        let answer = match answer {
            Ok(answer) => answer,
            Err(reason) => break Err(reason),
        };
        let composite = answer
            .get("aggregations")
            .and_then(|aggs| aggs.get(&job.id))
            .cloned()
            .unwrap_or(Value::Null);
        let buckets = composite
            .get("buckets")
            .and_then(Value::as_array)
            .cloned()
            .unwrap_or_default();
        let docs: Vec<(String, Value)> = buckets
            .iter()
            .map(|bucket| layout::bucket_to_doc(job, bucket))
            .collect();
        if let Err(reason) = jobs::write_docs(engine, &job.creator, &job.target_index, &docs) {
            break Err(reason);
        }
        let processed: u64 = buckets
            .iter()
            .filter_map(|bucket| bucket.get("doc_count").and_then(Value::as_u64))
            .sum();
        checkpoint.docs_processed = checkpoint.docs_processed.saturating_add(processed);
        checkpoint.buckets_written = checkpoint
            .buckets_written
            .saturating_add(buckets.len() as u64);
        checkpoint.executions = checkpoint.executions.saturating_add(1);
        pages += 1;
        let more = buckets.len() >= job.page_size.clamp(1, 10_000)
            && composite.get("after_key").is_some_and(|key| !key.is_null());
        if more {
            checkpoint.after_key = composite.get("after_key").map(Value::to_string);
            continue;
        }
        checkpoint.after_key = None;
        match (job.continuous, window, &rounding) {
            (false, _, _) => {
                checkpoint.last_run_ms = now_ms;
                checkpoint.failure_reason = None;
                rollups.store_checkpoint(&job.id, checkpoint);
                rollups.mark_finished(&job.id);
                return Ok(());
            }
            (true, Some((_, end)), Some(rounding)) => {
                checkpoint.window_start_ms = Some(end);
                checkpoint.window_end_ms = u64::try_from(rounding.next(end as i64)).ok();
            }
            _ => break Ok(()),
        }
    };
    checkpoint.last_run_ms = now_ms;
    checkpoint.watermark_ms = now_ms.saturating_sub(job.delay);
    if result.is_ok() {
        checkpoint.failure_reason = None;
    }
    store(rollups, &job.id, checkpoint);
    result
}

fn store(rollups: &RollupEngine, id: &str, checkpoint: RollupCheckpoint) {
    rollups.store_checkpoint(id, checkpoint);
}
