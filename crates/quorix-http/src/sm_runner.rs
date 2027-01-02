//! Snapshot management job round: takes the scheduled snapshots and deletes the expired ones.

#![deny(unsafe_code)]

use std::sync::Arc;

use crate::engine::SingleNodeEngine;
use crate::ism_jobs::LiveSmHost;

/// Runs the snapshot management workflows that are due at `now_ms`.
pub(crate) fn run_due(engine: &Arc<SingleNodeEngine>, now_ms: u64) {
    let Some(jobs) = crate::ism_live_backend::ism_backend(engine)
        .and_then(|backend| backend.jobs().map(|jobs| Arc::clone(&jobs.sm)))
    else {
        return;
    };
    if !jobs.has_active_policies() {
        return;
    }
    let host = LiveSmHost::new(Arc::clone(engine));
    let commit = engine.plugin_registry().commit_gate("ism");
    let _ = jobs.run_due_with_commit(now_ms, &host, &commit);
}
