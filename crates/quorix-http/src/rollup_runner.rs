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
    let Some(router) = crate::ism_live_backend::ism_backend(engine)
        .and_then(|backend| backend.jobs().map(|jobs| Arc::clone(&jobs.rollups)))
    else {
        return;
    };
    let rollups = router.rollup_engine();
    let all = rollups.list_job_snapshots();
    if all.is_empty() {
        return;
    }
    let started = Instant::now();
    for (job, start_gen, checkpoint) in all
        .into_iter()
        .filter(|(job, _, _)| job.enabled && job.started)
    {
        if started.elapsed() >= ROUND_BUDGET {
            break;
        }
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
        let _ = run_job(
            engine, &rollups, &job, start_gen, checkpoint, now_ms, started,
        );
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

struct RollupRunStamp {
    generation: Option<u64>,
    metadata_id: Option<String>,
    seq_no: u64,
    primary_term: u64,
    enabled_time_ms: Option<u64>,
    last_updated_time_ms: u64,
    start_checkpoint: RollupCheckpoint,
}

fn rollup_matches(rollups: &RollupEngine, id: &str, stamp: &RollupRunStamp) -> bool {
    let Some(cur) = rollups.get_job(id) else {
        return false;
    };
    cur.enabled
        && cur.started
        && rollups.job_generation(id) == stamp.generation
        && cur.metadata_id == stamp.metadata_id
        && cur.seq_no == stamp.seq_no
        && cur.primary_term == stamp.primary_term
        && cur.enabled_time_ms == stamp.enabled_time_ms
        && cur.last_updated_time_ms == stamp.last_updated_time_ms
        && rollups.checkpoint_of(id).unwrap_or_default() == stamp.start_checkpoint
}

fn run_job(
    engine: &Arc<SingleNodeEngine>,
    rollups: &Arc<RollupEngine>,
    job: &RollupJob,
    start_gen: Option<u64>,
    start_checkpoint: RollupCheckpoint,
    now_ms: u64,
    started: Instant,
) -> Result<(), String> {
    let prepared = engine
        .plugin_registry()
        .run_plugin_job_step("rollup", || {
            let cur = rollups.get_job(&job.id)?;
            if !cur.enabled
                || !cur.started
                || rollups.job_generation(&job.id) != start_gen
                || rollups.checkpoint_of(&job.id).unwrap_or_default() != start_checkpoint
            {
                return None;
            }
            if cur.metadata_id.is_none() {
                rollups.set_metadata_id(&job.id, &jobs::random_id());
            }
            rollups.get_job(&job.id)
        })
        .map_err(|err| err.to_string())?;
    let Some(job) = prepared else {
        return Ok(());
    };
    let stamp = RollupRunStamp {
        generation: start_gen,
        metadata_id: job.metadata_id.clone(),
        seq_no: job.seq_no,
        primary_term: job.primary_term,
        enabled_time_ms: job.enabled_time_ms,
        last_updated_time_ms: job.last_updated_time_ms,
        start_checkpoint: start_checkpoint.clone(),
    };
    let mut checkpoint = start_checkpoint;
    let exec = (|| -> Result<bool, String> {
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
            &layout::target_index_body(&job),
        )?;
        let rounding = date_dimension(&job).and_then(Rounding::of);
        let date_field = layout::date_source_field(&job).map(str::to_owned);
        let mut pages = 0_usize;
        loop {
            if pages >= MAX_PAGES_PER_JOB || started.elapsed() >= ROUND_BUDGET {
                return Ok(false);
            }
            let window = match (job.continuous, &rounding, &date_field) {
                (true, Some(rounding), Some(field)) => {
                    if checkpoint.window_start_ms.is_none() {
                        let Some(first) = earliest(engine, &job, field)? else {
                            return Ok(false);
                        };
                        let start = rounding.round(first);
                        checkpoint.window_start_ms = u64::try_from(start).ok();
                        checkpoint.window_end_ms = u64::try_from(rounding.next(start)).ok();
                    }
                    let (Some(start), Some(end)) =
                        (checkpoint.window_start_ms, checkpoint.window_end_ms)
                    else {
                        return Ok(false);
                    };
                    if now_ms <= end.saturating_add(job.delay) {
                        return Ok(false);
                    }
                    Some((start, end))
                }
                _ => None,
            };
            let after = checkpoint
                .after_key
                .as_deref()
                .and_then(|text| serde_json::from_str::<Value>(text).ok());
            let body = layout::composite_search_body(&job, after.as_ref(), window);
            let answer = jobs::search(engine, &job.source_index, &body, &job.creator)?;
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
                .map(|bucket| layout::bucket_to_doc(&job, bucket))
                .collect();
            jobs::write_docs(engine, &job.creator, &job.target_index, &docs)?;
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
                (false, _, _) => return Ok(true),
                (true, Some((_, end)), Some(rounding)) => {
                    checkpoint.window_start_ms = Some(end);
                    checkpoint.window_end_ms = u64::try_from(rounding.next(end as i64)).ok();
                }
                _ => return Ok(false),
            }
        }
    })();
    match exec {
        Ok(finished) => {
            checkpoint.last_run_ms = now_ms;
            if !finished {
                checkpoint.watermark_ms = now_ms.saturating_sub(job.delay);
            }
            checkpoint.failure_reason = None;
            let _ = engine.plugin_registry().run_plugin_job_step("rollup", || {
                if rollup_matches(rollups, &job.id, &stamp) {
                    store(rollups, &job.id, checkpoint);
                    if finished {
                        rollups.mark_finished(&job.id);
                    }
                }
            });
            Ok(())
        }
        Err(reason) => {
            let _ = engine.plugin_registry().run_plugin_job_step("rollup", || {
                if rollup_matches(rollups, &job.id, &stamp) {
                    rollups.record_failure(&job.id, now_ms, &reason);
                }
            });
            Err(reason)
        }
    }
}

fn store(rollups: &RollupEngine, id: &str, checkpoint: RollupCheckpoint) {
    rollups.store_checkpoint(id, checkpoint);
}
