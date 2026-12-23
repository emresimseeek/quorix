//! Snapshot management job round: takes the scheduled snapshots and deletes the expired ones.

#![deny(unsafe_code)]

use std::sync::Arc;

use crate::engine::SingleNodeEngine;
use crate::ism_jobs::LiveSmHost;

/// Runs the snapshot management workflows that are due at `now_ms`.
pub(crate) fn run_due(engine: &Arc<SingleNodeEngine>, now_ms: u64) {
    let Some(jobs) = engine.ism_backend().jobs().map(|jobs| Arc::clone(&jobs.sm)) else {
        return;
    };
    if !jobs.has_active_policies() {
        return;
    }
    let host = LiveSmHost::new(Arc::clone(engine));
    let report = jobs.run_due(now_ms, &host);
    if report.changed {
        let _ = engine.plugin_registry().persist_all_plugin_state();
    }
}
