//! Rollup job round: runs the rollup jobs that are due against the real indices.

#![deny(unsafe_code)]

use std::sync::Arc;
use std::time::{Duration, Instant};

use quorix_plugins::{RollupDimension, RollupJob};

use crate::engine::SingleNodeEngine;
use crate::job_bridge as bridge;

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
    let jobs = rollups.list_jobs();
    if jobs.is_empty() {
        return;
    }
    let started = Instant::now();
    let mut changed = false;
    for job in jobs.iter().filter(|job| job.enabled && job.started) {
        if started.elapsed() >= ROUND_BUDGET {
            break;
        }
        let checkpoint = rollups.checkpoint_of(&job.id).unwrap_or_default();
        if checkpoint.finished {
            continue;
        }
        let due = checkpoint.executions == 0
            || now_ms
                >= bridge::next_run_ms(
                    &job.schedule,
                    job.schedule_interval_ms,
                    checkpoint.last_run_ms,
                );
        if !due {
            continue;
        }
        run_job(
            engine,
            &router.rollup_engine(),
            &router.backend(),
            job,
            now_ms,
            started,
        );
        changed = true;
    }
    if changed {
        let _ = engine.plugin_registry().persist_all_plugin_state();
    }
}

fn date_field(job: &RollupJob) -> Option<String> {
    job.dimensions.iter().find_map(|dimension| match dimension {
        RollupDimension::DateHistogram { source_field, .. } => Some(source_field.clone()),
        _ => None,
    })
}

fn target_mapping(job: &RollupJob) -> serde_json::Value {
    let mut properties = serde_json::Map::new();
    for dimension in &job.dimensions {
        if let RollupDimension::DateHistogram { target_field, .. } = dimension {
            properties.insert(target_field.clone(), serde_json::json!({"type": "date"}));
        }
    }
    serde_json::json!({"properties": properties})
}

fn run_job(
    engine: &Arc<SingleNodeEngine>,
    rollups: &Arc<quorix_plugins::RollupEngine>,
    backend: &Arc<quorix_plugins::InMemoryDataBackend>,
    job: &RollupJob,
    now_ms: u64,
    started: Instant,
) {
    let date = date_field(job);
    for _ in 0..MAX_PAGES_PER_JOB {
        if started.elapsed() >= ROUND_BUDGET {
            return;
        }
        let checkpoint = rollups.checkpoint_of(&job.id).unwrap_or_default();
        let watermark = now_ms.saturating_sub(job.delay);
        let (query, sort) = match (&date, checkpoint.last_processed_timestamp_ms) {
            (Some(field), cursor) => (
                serde_json::json!({"range": {field: {
                    "gte": cursor.unwrap_or(0),
                    "lte": watermark,
                    "format": "epoch_millis",
                }}}),
                serde_json::json!([{field: "asc"}, {"_id": "asc"}]),
            ),
            (None, _) => (
                serde_json::json!({"match_all": {}}),
                serde_json::json!([{"_id": "asc"}]),
            ),
        };
        let page = job.page_size.max(1);
        let outcome = (|| -> Result<u64, String> {
            bridge::load_source(
                engine,
                backend,
                &job.creator,
                &job.source_index,
                &query,
                &sort,
                page.saturating_mul(2),
            )?;
            let before = bridge::load_target(engine, backend, &job.target_index)?;
            let slot = now_ms.max(checkpoint.last_run_ms.saturating_add(1));
            let report = rollups.execute_job_at(&job.id, slot, rollups.bucket_epoch())?;
            bridge::write_back(
                engine,
                backend,
                &job.creator,
                &job.target_index,
                &before,
                &target_mapping(job),
            )?;
            Ok(report.processed_docs)
        })();
        bridge::clear(backend, &job.source_index);
        bridge::clear(backend, &job.target_index);
        match outcome {
            Ok(0) => {
                if !job.continuous {
                    rollups.mark_finished(&job.id);
                }
                return;
            }
            Ok(_) => {}
            Err(reason) => {
                rollups.record_failure(&job.id, now_ms, &reason);
                return;
            }
        }
    }
}
