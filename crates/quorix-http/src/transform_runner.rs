//! Transform job round: runs the transform jobs that are due against the real indices.

#![deny(unsafe_code)]

use std::sync::Arc;
use std::time::{Duration, Instant};

use quorix_plugins::{TransformEngine, TransformJob, TransformRunOutcome};

use crate::engine::SingleNodeEngine;
use crate::job_bridge as bridge;

/// Wall-clock time one round may spend on transforms.
const ROUND_BUDGET: Duration = Duration::from_secs(20);

/// Runs the transform jobs that are due at `now_ms`.
pub(crate) fn run_due(engine: &Arc<SingleNodeEngine>, now_ms: u64) {
    let Some(router) = engine
        .ism_backend()
        .jobs()
        .map(|jobs| Arc::clone(&jobs.rollups))
    else {
        return;
    };
    let transforms = router.transform_engine();
    let jobs = transforms.list_jobs();
    if jobs.is_empty() {
        return;
    }
    let started = Instant::now();
    let mut changed = false;
    for job in jobs.iter().filter(|job| job.enabled && job.started) {
        if started.elapsed() >= ROUND_BUDGET {
            break;
        }
        let checkpoint = transforms.checkpoint_of(&job.id).unwrap_or_default();
        if !job.continuous && checkpoint.cycles_completed > 0 {
            continue;
        }
        let due = checkpoint.last_run_ms == 0
            || now_ms
                >= bridge::next_run_ms(
                    &job.schedule,
                    job.schedule_interval_ms,
                    checkpoint.last_run_ms,
                );
        if !due {
            continue;
        }
        run_job(engine, &transforms, &router.backend(), job, now_ms);
        changed = true;
    }
    if changed {
        let _ = engine.plugin_registry().persist_all_plugin_state();
    }
}

fn run_job(
    engine: &Arc<SingleNodeEngine>,
    transforms: &Arc<TransformEngine>,
    backend: &Arc<quorix_plugins::InMemoryDataBackend>,
    job: &TransformJob,
    now_ms: u64,
) {
    let selection = job
        .data_selection_query
        .get("query")
        .unwrap_or(&job.data_selection_query);
    let query = serde_json::from_str::<serde_json::Value>(&selection.to_json_string())
        .unwrap_or_else(|_| serde_json::json!({"match_all": {}}));
    let sort = serde_json::json!([{"_id": "asc"}]);
    let outcome = (|| -> Result<(), String> {
        let loaded = bridge::load_source(
            engine,
            backend,
            &job.creator,
            &job.source_index,
            &query,
            &sort,
            bridge::MAX_PAGE_DOCS,
        )?;
        if loaded >= bridge::MAX_PAGE_DOCS {
            return Err(format!(
                "the source has more than {} documents, more than a transform reads in one run",
                bridge::MAX_PAGE_DOCS
            ));
        }
        let before = bridge::load_target(engine, backend, &job.target_index)?;
        match transforms.run_due(&job.id) {
            TransformRunOutcome::Executed(_) => {}
            TransformRunOutcome::FenceRejected(_) => return Ok(()),
            TransformRunOutcome::NotFound(id) => return Err(format!("transform [{id}] not found")),
            TransformRunOutcome::Disabled(_) => return Ok(()),
        }
        bridge::write_back(
            engine,
            backend,
            &job.creator,
            &job.target_index,
            &before,
            &serde_json::json!({}),
        )?;
        Ok(())
    })();
    bridge::clear(backend, &job.source_index);
    bridge::clear(backend, &job.target_index);
    if let Err(reason) = outcome {
        transforms.record_failure(&job.id, now_ms, &reason);
    }
}
