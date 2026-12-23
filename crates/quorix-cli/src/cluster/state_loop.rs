//! Follows the cluster state: transport peers, cluster uuid, and the engine.

use std::sync::Arc;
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

/// Starts the loop; it ends when `shutdown` turns `true`.
pub fn spawn(
    core: Arc<ClusterCore>,
    engine: Arc<dyn EnginePort>,
    listeners: Vec<Arc<dyn StateListener>>,
    mut shutdown: watch::Receiver<bool>,
) -> JoinHandle<()> {
    tokio::spawn(async move {
        let mut versions = core.raft.subscribe();
        let mut applied: Option<u64> = None;
        let mut saved_uuid = String::new();
        loop {
            let state = core.state();
            core.peers
                .sync(
                    state.nodes.values().map(|node| &**node),
                    &core.raft_members(),
                )
                .await;
            sync_cluster_uuid(&core, &state, &mut saved_uuid);
            let mut failed = false;
            if applied != Some(state.state_version) {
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
                        applied = Some(state.state_version);
                        core.set_applied(Arc::clone(&state));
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
            let wait = if failed {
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
