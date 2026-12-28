//! Index State Management job round: attaches policies to new indices and runs the managed
//! index jobs that are due.

#![deny(unsafe_code)]

use std::sync::Arc;
use std::time::Duration;

use quorix_plugins::IsmRunSettings;

use crate::engine::SingleNodeEngine;

/// Managed-index jobs one round runs at most.
const MAX_JOBS_PER_ROUND: usize = 200;
/// Wall-clock time one round may spend.
const ROUND_BUDGET: Duration = Duration::from_secs(20);

const ENABLED: &str = "plugins.index_state_management.enabled";
const JOB_INTERVAL: &str = "plugins.index_state_management.job_interval";
const JITTER: &str = "plugins.index_state_management.jitter";

fn settings_of(engine: &SingleNodeEngine) -> IsmRunSettings {
    let defaults = IsmRunSettings::default();
    let enabled = engine
        .cluster_setting(ENABLED)
        .map_or(defaults.enabled, |text| text != "false");
    let minutes = engine
        .cluster_setting(JOB_INTERVAL)
        .and_then(|text| text.trim().parse::<u64>().ok())
        .filter(|minutes| *minutes >= 1);
    let jitter = engine
        .cluster_setting(JITTER)
        .and_then(|text| text.trim().parse::<f64>().ok())
        .filter(|jitter| (0.0..=1.0).contains(jitter))
        .unwrap_or(defaults.jitter);
    IsmRunSettings {
        enabled,
        job_interval_ms: minutes.map_or(defaults.job_interval_ms, |m| m * 60_000),
        jitter,
    }
}

/// Runs the ISM jobs that are due at `now_ms`.
pub(crate) fn run_due(engine: &Arc<SingleNodeEngine>, now_ms: u64) {
    let ism = engine.ism_engine();
    if !ism.has_native_work() {
        return;
    }
    let _ = engine.plugin_registry().run_plugin_job_step("ism", || {
        ism.run_due_at(
            now_ms,
            &settings_of(engine),
            MAX_JOBS_PER_ROUND,
            ROUND_BUDGET,
            &|| {
                let _ = engine.plugin_registry().persist_held_plugin_state("ism");
            },
        )
    });
}
