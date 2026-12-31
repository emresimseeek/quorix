//! Starts the background work of a clustered node and ends it again.

use std::collections::BTreeSet;
use std::sync::Arc;
use std::sync::atomic::Ordering;
use std::time::Duration;

use openraft::error::Fatal;
use openraft::type_config::async_runtime::WatchReceiver;
use tokio::sync::watch;
use tokio::task::JoinHandle;

use super::calls::{CallSpec, call_collect};
use super::core::ClusterCore;
use super::discovery;
use super::engine_port::EnginePort;
use super::leader;
use super::membership::node_left;
use super::state_loop::{self, StateListener};
use super::wire::{LeaveRequest, METHOD_LEAVE, encode};
use quorix_transport::CallClass;

/// Longest wait for a new leader while this node says goodbye.
const LEAVE_WAIT: Duration = Duration::from_secs(10);
/// Time given to a leader to hand over its place.
const STEP_DOWN_WAIT: Duration = Duration::from_secs(5);
/// Longest wait for Raft and for the transport to stop.
const STOP_WAIT: Duration = Duration::from_secs(10);

/// The tasks of a clustered node.
pub struct ClusterRuntime {
    core: Arc<ClusterCore>,
    stop: watch::Sender<bool>,
    /// Turns `true` when the loop that follows the cluster state panicked.
    panicked: watch::Receiver<bool>,
    tasks: Vec<JoinHandle<()>>,
}

impl ClusterRuntime {
    /// Starts discovery, the leader tasks, and the loop that follows the cluster state.
    #[must_use]
    pub fn start(core: Arc<ClusterCore>, engine: Arc<dyn EnginePort>) -> Self {
        Self::start_with(core, engine, Vec::new())
    }

    /// [`Self::start`] with listeners that are told about every state the engine applied.
    #[must_use]
    pub fn start_with(
        core: Arc<ClusterCore>,
        engine: Arc<dyn EnginePort>,
        listeners: Vec<Arc<dyn StateListener>>,
    ) -> Self {
        let (stop, rx) = watch::channel(false);
        let (panic_report, panicked) = watch::channel(false);
        let tasks = vec![
            state_loop::spawn(
                Arc::clone(&core),
                engine,
                listeners,
                rx.clone(),
                panic_report,
            ),
            leader::spawn(Arc::clone(&core), rx.clone()),
            discovery::spawn(Arc::clone(&core), rx.clone()),
            core.spawn_disk_probe(rx),
        ];
        Self {
            core,
            stop,
            panicked,
            tasks,
        }
    }

    /// Waits until the node can no longer take part in the cluster and says why: Raft stopped
    /// for good, as after a failed write of its vote or log, or the loop that follows the
    /// cluster state panicked. Never ends while the node is well or is shutting down.
    pub async fn failed(&self) -> String {
        let mut metrics = self.core.raft.raft().metrics();
        let mut panicked = self.panicked.clone();
        loop {
            if *panicked.borrow() {
                return "the loop that follows the cluster state panicked".to_owned();
            }
            if let Err(fatal) = &metrics.borrow_watched().running_state
                && !matches!(fatal, Fatal::Stopped)
                && !self.core.is_shutting_down()
            {
                return format!("raft stopped: {fatal}");
            }
            tokio::select! {
                changed = metrics.changed() => {
                    if changed.is_err() {
                        if self.core.is_shutting_down() {
                            std::future::pending::<()>().await;
                        }
                        return "the raft core is gone".to_owned();
                    }
                }
                Ok(()) = panicked.changed() => {}
            }
        }
    }

    /// A receiver that turns `true` when the runtime stops.
    #[must_use]
    pub fn stop_signal(&self) -> watch::Receiver<bool> {
        self.stop.subscribe()
    }

    /// Hands a task to the runtime: it is ended together with the other tasks.
    pub fn adopt(&mut self, task: JoinHandle<()>) {
        self.tasks.push(task);
    }

    /// The core of the node.
    #[must_use]
    pub fn core(&self) -> &Arc<ClusterCore> {
        &self.core
    }

    /// Tells the cluster that this node goes: a leader hands over its place first, then the
    /// leader marks the node absent at once instead of after the failure detection.
    pub async fn leave(&self) {
        let core = &self.core;
        core.shutting_down.store(true, Ordering::Release);
        if others_have_left(core) {
            core.logger.info("cluster", "leave_without_quorum", &[]);
            return;
        }
        if core.is_leader()
            && let Err(err) = core.raft.graceful_step_down(STEP_DOWN_WAIT).await
        {
            core.logger.info(
                "cluster",
                "step_down_skipped",
                &[("reason", &err.to_string())],
            );
        }
        let deadline = tokio::time::Instant::now() + LEAVE_WAIT;
        while tokio::time::Instant::now() < deadline {
            if core.leader_id().as_ref() == Some(&core.node_id) {
                if node_left(core, &core.node_id).await.is_ok() {
                    return;
                }
            } else if let Some(leader) = core.leader_node() {
                core.peers.register(&leader).await;
                let Ok(body) = encode(&LeaveRequest {
                    node_id: core.node_id.clone(),
                }) else {
                    return;
                };
                let sent = call_collect(
                    &core.network,
                    &leader.id,
                    CallSpec {
                        class: CallClass::Control,
                        method: METHOD_LEAVE,
                        header: Vec::new(),
                        body,
                        timeout: Duration::from_secs(5),
                    },
                    1024,
                )
                .await;
                if sent.is_ok() {
                    return;
                }
            }
            tokio::time::sleep(Duration::from_millis(200)).await;
        }
        core.logger.warn("cluster", "leave_not_confirmed", &[]);
    }

    /// Stops the tasks, Raft and the transport.
    pub async fn stop(self) {
        let _ = self.stop.send(true);
        for task in &self.tasks {
            task.abort();
        }
        for task in self.tasks {
            let _ = task.await;
        }
        // A peer that never answers must not keep the process from ending.
        let _ = tokio::time::timeout(STOP_WAIT, self.core.raft.raft().shutdown()).await;
        let _ = tokio::time::timeout(STOP_WAIT, self.core.transport.shutdown()).await;
    }
}

/// `true` when so many voters have said goodbye that nothing can be committed any more, as at the
/// end of a full stop. Nobody could take over or confirm that this node leaves.
fn others_have_left(core: &ClusterCore) -> bool {
    let state = core.state();
    let present = state
        .nodes
        .values()
        .filter(|node| node.present)
        .map(|node| node.raft_id)
        .collect();
    !has_majority(&core.voters(), &present)
}

/// `true` when more than half of `voters` are in `present`.
fn has_majority(voters: &BTreeSet<u64>, present: &BTreeSet<u64>) -> bool {
    voters.intersection(present).count() * 2 > voters.len()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_majority_is_more_than_half_of_the_voters() {
        let voters = BTreeSet::from([1, 2, 3]);
        assert!(has_majority(&voters, &BTreeSet::from([1, 2, 9])));
        assert!(!has_majority(&voters, &BTreeSet::from([1, 9])));
        assert!(!has_majority(&BTreeSet::from([1, 2]), &BTreeSet::from([1])));
        assert!(has_majority(&BTreeSet::from([1]), &BTreeSet::from([1])));
    }
}
