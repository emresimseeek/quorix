//! The background job runner of a node: one task that, once a second, runs every registered job
//! module in turn on a blocking thread. Rounds never overlap, a panicking module does not stop
//! the others, and the task ends before the data of the node is flushed.

#![deny(unsafe_code)]

use std::panic::{AssertUnwindSafe, catch_unwind};
use std::sync::Arc;
use std::time::Duration;

use crate::engine::SingleNodeEngine;

/// One job module: runs what is due at `now_ms` and returns.
pub(crate) type JobFn = fn(&Arc<SingleNodeEngine>, u64);

/// The job modules, run in this order each round. A new module adds one line.
const JOBS: &[(&str, JobFn)] = &[
    #[cfg(any(feature = "all-plugins", feature = "plugin-ism"))]
    ("ism", crate::ism_runner::run_due),
    #[cfg(any(feature = "all-plugins", feature = "plugin-ism"))]
    ("snapshot-management", crate::sm_runner::run_due),
    #[cfg(all(
        any(feature = "all-plugins", feature = "plugin-ism"),
        any(feature = "all-plugins", feature = "plugin-rollups")
    ))]
    ("rollup", crate::rollup_runner::run_due),
    #[cfg(all(
        any(feature = "all-plugins", feature = "plugin-ism"),
        any(feature = "all-plugins", feature = "plugin-rollups")
    ))]
    ("transform", crate::transform_runner::run_due),
    #[cfg(any(feature = "all-plugins", feature = "plugin-ism"))]
    ("alerting", crate::alerting_jobs::run_due),
    #[cfg(any(feature = "all-plugins", feature = "plugin-ism"))]
    ("anomaly-detection", crate::detector_jobs::run_due),
];

/// Pause between two rounds.
const TICK: Duration = Duration::from_secs(1);

/// Handle of the running job runner.
#[derive(Debug)]
pub struct JobRunner {
    cancel: tokio::sync::watch::Sender<bool>,
    task: tokio::task::JoinHandle<()>,
}

impl JobRunner {
    /// Stops the runner and waits until the round that is running has ended.
    pub async fn stop(self) {
        let _ = self.cancel.send(true);
        let _ = self.task.await;
    }
}

/// Whether this node runs the jobs: a node that runs alone always does, in a cluster only the
/// elected cluster manager.
fn runs_jobs(engine: &SingleNodeEngine) -> bool {
    let cluster = engine.cluster();
    !cluster.is_clustered()
        || (cluster.cluster_manager() == Some(cluster.local_node_id())
            && cluster.holds_manager_lease())
}

fn now_ms(engine: &SingleNodeEngine) -> u64 {
    engine.clock.now_unix_ms()
}

/// One round: every module once, each shielded from the panic of another.
fn run_round(engine: &Arc<SingleNodeEngine>) {
    run_jobs_once(engine, now_ms(engine));
}

/// Runs one round of the job modules as of `now_ms`. The runner task calls this once a second;
/// a test calls it with a time of its own.
pub fn run_jobs_once(engine: &Arc<SingleNodeEngine>, now_ms: u64) {
    let _round = engine
        .job_round_lock
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    #[cfg(any(feature = "all-plugins", feature = "plugin-ism"))]
    engine.ism_engine().enable_native_runner();
    if !runs_jobs(engine) {
        return;
    }
    let _ = engine.apply_cluster_state();
    for (_name, job) in JOBS {
        let _ = catch_unwind(AssertUnwindSafe(|| job(engine, now_ms)));
    }
}

/// Starts the job runner of `engine` on the current tokio runtime.
#[must_use]
pub fn spawn_job_runner(engine: Arc<SingleNodeEngine>) -> JobRunner {
    #[cfg(any(feature = "all-plugins", feature = "plugin-ism"))]
    engine.ism_engine().enable_native_runner();
    let (cancel, mut cancelled) = tokio::sync::watch::channel(false);
    let task = tokio::spawn(async move {
        let mut interval = tokio::time::interval(TICK);
        interval.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Skip);
        interval.tick().await;
        loop {
            tokio::select! {
                biased;
                changed = cancelled.changed() => {
                    if changed.is_err() || *cancelled.borrow() {
                        break;
                    }
                }
                _ = interval.tick() => {
                    let round_engine = Arc::clone(&engine);
                    // Awaited here, so a slow round delays the next one instead of overlapping.
                    let _ = tokio::task::spawn_blocking(move || run_round(&round_engine)).await;
                }
            }
        }
    });
    JobRunner { cancel, task }
}
