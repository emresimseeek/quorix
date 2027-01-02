//! Follows the cluster state: transport peers, cluster uuid, and the engine.

use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU32, Ordering};
use std::time::Duration;

use quorix_common::{ClusterState, MetadataStore};
use tokio::sync::watch;
use tokio::task::JoinHandle;

use super::core::ClusterCore;
use super::engine_port::EnginePort;
use super::identity::write_atomic;

/// Peers are resolved again at this interval, so a moved node is found without a state change.
const REFRESH_EVERY: Duration = Duration::from_secs(10);
/// Pause before the engine gets the same state again after a failure.
const RETRY_AFTER_FAILURE: Duration = Duration::from_secs(1);

/// Told about every state that the engine applied successfully, on the blocking thread that
/// applied it. It must not block for long.
pub trait StateListener: Send + Sync + 'static {
    /// The engine follows `state` now.
    fn state_applied(&self, state: &Arc<ClusterState>);
}

/// Says so when the loop ends by a panic: a node that no longer follows the cluster state must
/// not go on as if it did.
struct PanicReport(watch::Sender<bool>);

impl Drop for PanicReport {
    fn drop(&mut self) {
        if std::thread::panicking() {
            let _ = self.0.send(true);
        }
    }
}

/// Starts the loop; it ends when `shutdown` turns `true`.
pub fn spawn(
    core: Arc<ClusterCore>,
    engine: Arc<dyn EnginePort>,
    listeners: Vec<Arc<dyn StateListener>>,
    mut shutdown: watch::Receiver<bool>,
    panicked: watch::Sender<bool>,
) -> JoinHandle<()> {
    tokio::spawn(async move {
        let _report = PanicReport(panicked);
        let mut versions = core.raft.subscribe();
        let mut applied: Option<(u64, bool)> = None;
        let mut saved_uuid = String::new();
        let sealed_version = Arc::new(AtomicU32::new(0));
        let sealing = Arc::new(AtomicBool::new(false));
        let mut saw_legacy_ml = false;
        let sealed_ml_scrub = Arc::new(AtomicBool::new(false));
        loop {
            if let Err(fatal) = core.metrics().running_state {
                core.logger
                    .error("cluster", "raft_stopped", &[("error", &fatal.to_string())]);
                break;
            }
            let state = core.state();
            // From the moment the state has a placement version, the files of this node must not
            // open in a build that would compute other states from them. Re-attempt after a
            // failure and whenever the version rises.
            if should_seal(
                state.placement_version,
                sealed_version.load(Ordering::Acquire),
                sealing.load(Ordering::Acquire),
            ) && sealing
                .compare_exchange(false, true, Ordering::AcqRel, Ordering::Acquire)
                .is_ok()
            {
                seal(
                    &core,
                    state.placement_version,
                    Arc::clone(&sealed_version),
                    Arc::clone(&sealing),
                );
            }
            // Scrub legacy plaintext ML connector credentials from Raft state once leader, then
            // snapshot and purge the local Raft log once the clean state is committed.
            let has_legacy_ml = state
                .custom_value("ml_state", "all")
                .and_then(quorix_http::ml_handler::strip_legacy_ml_credentials_json)
                .is_some();
            if has_legacy_ml {
                saw_legacy_ml = true;
                sealed_ml_scrub.store(false, Ordering::Release);
                if core.is_leader() {
                    let port = Arc::clone(&engine);
                    let logger = core.logger.clone();
                    tokio::task::spawn_blocking(move || {
                        if let Err(err) = port.scrub_legacy_ml_credentials() {
                            logger.warn(
                                "cluster",
                                "ml_state_scrub_failed",
                                &[("error", &err.to_string())],
                            );
                        }
                    });
                }
            } else if saw_legacy_ml
                && !sealed_ml_scrub.load(Ordering::Acquire)
                && sealing
                    .compare_exchange(false, true, Ordering::AcqRel, Ordering::Acquire)
                    .is_ok()
            {
                seal_with_flag(
                    &core,
                    state.placement_version,
                    Arc::clone(&sealed_version),
                    Arc::clone(&sealing),
                    Some(Arc::clone(&sealed_ml_scrub)),
                );
            }
            core.peers
                .sync(
                    state.nodes.values().map(|node| &**node),
                    &core.raft_members(),
                    state.state_version,
                )
                .await;
            core.prune_member_watchers(&state);
            sync_cluster_uuid(&core, &state, &mut saved_uuid);
            let mut failed = false;
            let caught_up = core.is_caught_up();
            let need_apply = match applied {
                Some((ver, was_caught_up)) => {
                    ver != state.state_version
                        || (!was_caught_up && caught_up)
                        || engine.has_deferred_history_ops()
                }
                None => true,
            };
            if need_apply {
                // Mark the cached report dirty before entering `apply_cluster_state`, because
                // opening existing shard files from disk can block while health and `_cat/shards`
                // requests arrive on this node.
                core.mark_local_open_dirty();
                let port = Arc::clone(&engine);
                let to_apply = Arc::clone(&state);
                let listening = listeners.clone();
                match tokio::task::spawn_blocking(move || {
                    port.apply_cluster_state(&to_apply)?;
                    for listener in &listening {
                        listener.state_applied(&to_apply);
                    }
                    Ok::<(), quorix_common::QuorixError>(())
                })
                .await
                {
                    Ok(Ok(())) => {
                        applied = Some((state.state_version, caught_up));
                        core.set_applied(Arc::clone(&state));
                        core.mark_local_open_dirty();
                    }
                    Ok(Err(err)) => {
                        failed = true;
                        core.logger.warn(
                            "cluster",
                            "apply_state_failed",
                            &[
                                ("version", &state.state_version.to_string()),
                                ("error", &err.to_string()),
                            ],
                        );
                    }
                    Err(err) => {
                        failed = true;
                        core.logger.warn(
                            "cluster",
                            "apply_state_panicked",
                            &[("error", &err.to_string())],
                        );
                    }
                }
            }
            let wait = if failed || engine.has_deferred_history_ops() {
                RETRY_AFTER_FAILURE
            } else {
                REFRESH_EVERY
            };
            tokio::select! {
                changed = versions.changed() => {
                    if changed.is_err() {
                        break;
                    }
                }
                () = tokio::time::sleep(wait) => {}
                _ = shutdown.changed() => break,
            }
            if *shutdown.borrow() {
                break;
            }
        }
    })
}

fn should_seal(state_version: u32, sealed_version: u32, in_flight: bool) -> bool {
    state_version > sealed_version && !in_flight
}

fn seal(
    core: &Arc<ClusterCore>,
    version: u32,
    sealed_version: Arc<AtomicU32>,
    sealing: Arc<AtomicBool>,
) {
    seal_with_flag(core, version, sealed_version, sealing, None);
}

fn seal_with_flag(
    core: &Arc<ClusterCore>,
    version: u32,
    sealed_version: Arc<AtomicU32>,
    sealing: Arc<AtomicBool>,
    done_flag: Option<Arc<AtomicBool>>,
) {
    let core = Arc::clone(core);
    tokio::spawn(async move {
        match core.raft.seal_applied_state().await {
            Ok(()) => {
                sealed_version.fetch_max(version, Ordering::Release);
                if let Some(flag) = done_flag {
                    flag.store(true, Ordering::Release);
                }
            }
            Err(err) => {
                core.logger
                    .warn("cluster", "seal_failed", &[("error", &err.to_string())]);
            }
        }
        sealing.store(false, Ordering::Release);
    });
}

/// A node that joined takes the uuid of the cluster: the transport checks it in every call and
/// the next start reads it from the file.
fn sync_cluster_uuid(core: &ClusterCore, state: &ClusterState, saved: &mut String) {
    if !core.has_cluster() || state.cluster_uuid.is_nil() {
        return;
    }
    let text = state.cluster_uuid.to_hyphenated_string();
    if *saved == text {
        return;
    }
    core.transport.set_cluster_uuid(&text);
    let path = core.state_dir.join("cluster_uuid");
    let current = std::fs::read_to_string(&path).unwrap_or_default();
    if current.trim() != text
        && let Err(err) = write_atomic(&path, text.as_bytes())
    {
        core.logger.warn(
            "cluster",
            "cluster_uuid_not_saved",
            &[("error", &err.to_string())],
        );
        return;
    }
    *saved = text;
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sealing_retries_after_failure_and_runs_again_when_version_rises() {
        assert!(!should_seal(0, 0, false));
        assert!(should_seal(1, 0, false));
        assert!(!should_seal(1, 0, true));
        // A failure leaves `sealed_version` at 0, so the next pass retries.
        assert!(should_seal(1, 0, false));
        assert!(!should_seal(1, 1, false));
        // A later upgrade raises the version and must seal again.
        assert!(should_seal(2, 1, false));
    }
}
