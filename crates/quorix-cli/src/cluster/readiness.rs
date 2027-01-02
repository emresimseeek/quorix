//! Readiness latch for clustered nodes: after startup, wait once for the node to join and
//! for the shard copies assigned to it at join time to be open and in sync (up to a deadline),
//! then report ready whenever the node knows its cluster manager.

use std::collections::BTreeSet;
use std::sync::Arc;
use std::time::{Duration, Instant};

use quorix_common::metadata::allocation_rules::{
    AllocationSettings, CLUSTER_ENABLE, Enable, INDEX_ENABLE, lookup, parse_enable,
};
use quorix_common::{ClusterState, IndexAllocation, IndexMetadata, NodeId, ShardKey};
use quorix_http::{ReadinessFlag, SingleNodeEngine};
use tokio::task::JoinHandle;

use super::core::ClusterCore;
use crate::logging::NodeLogger;

/// Maximum pending shard entries included in the catch-up timeout log line.
const MAX_LOGGED_PENDING: usize = 32;

/// A shard unit captured in the initial post-join snapshot.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ReadinessTarget {
    /// Shard identifier.
    pub key: ShardKey,
    /// Index name for log lines.
    pub index: String,
}

/// One target copy still waiting when the catch-up deadline expires.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PendingCopy {
    /// Index name.
    pub index: String,
    /// Unit / shard number.
    pub shard: u32,
    /// Short explanation of why the copy is still pending.
    pub reason: &'static str,
}

/// Diagnostic payload emitted once when the catch-up deadline expires before latching naturally.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TimeoutReport {
    /// Phase that was still waiting (`waiting_for_join` or `waiting_for_copies`).
    pub phase: &'static str,
    /// Total copies still pending (may exceed `pending.len()` due to truncation).
    pub total_pending: usize,
    /// First [`MAX_LOGGED_PENDING`] pending copies with reasons.
    pub pending: Vec<PendingCopy>,
}

impl TimeoutReport {
    /// Formats a bounded comma-separated summary for structured logs.
    #[must_use]
    pub fn format_pending(&self) -> String {
        if self.pending.is_empty() {
            return String::new();
        }
        let mut parts: Vec<String> = self
            .pending
            .iter()
            .map(|p| format!("{}[{}]: {}", p.index, p.shard, p.reason))
            .collect();
        if self.total_pending > self.pending.len() {
            parts.push(format!(
                "... (+{} more)",
                self.total_pending - self.pending.len()
            ));
        }
        parts.join(", ")
    }
}

/// Outcome of one [`ReadinessLatch::evaluate`] step.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LatchOutcome {
    /// Value to publish to the lock-free `/_quorix/ready` flag.
    pub ready: bool,
    /// `true` on the tick where all initial copies settled and the latch flipped.
    pub newly_latched: bool,
    /// `Some` on the tick where the deadline expired and forced the latch open.
    pub timeout_report: Option<TimeoutReport>,
    /// Copies skipped for the first time because allocation rules prevent recovery.
    pub newly_skipped: Vec<(ShardKey, String, &'static str)>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
enum LatchState {
    WaitingForJoin,
    WaitingForCopies { targets: Vec<ReadinessTarget> },
    Latched,
}

/// Pure state machine tracking the one-shot startup catch-up latch.
pub struct ReadinessLatch {
    node_id: NodeId,
    process_id: String,
    timeout: Duration,
    deadline: Instant,
    state: LatchState,
    skipped_logged: BTreeSet<ShardKey>,
}

impl ReadinessLatch {
    /// Creates a latch starting its catch-up deadline at `now`.
    #[must_use]
    pub fn new(node_id: NodeId, process_id: String, timeout: Duration, now: Instant) -> Self {
        Self {
            node_id,
            process_id,
            timeout,
            deadline: now + timeout,
            state: LatchState::WaitingForJoin,
            skipped_logged: BTreeSet::new(),
        }
    }

    /// Returns `true` once the latch has opened permanently.
    #[must_use]
    pub const fn is_latched(&self) -> bool {
        matches!(self.state, LatchState::Latched)
    }

    /// Advances the latch using the latest cluster view and returns the readiness value.
    pub fn evaluate(
        &mut self,
        now: Instant,
        joined: bool,
        caught_up: bool,
        applied_state: Option<&ClusterState>,
        has_local_shard: impl Fn(ShardKey) -> bool,
    ) -> LatchOutcome {
        let mut outcome = LatchOutcome {
            ready: false,
            newly_latched: false,
            timeout_report: None,
            newly_skipped: Vec::new(),
        };

        if matches!(self.state, LatchState::Latched) {
            outcome.ready = joined;
            return outcome;
        }

        if self.timeout.is_zero() || now >= self.deadline {
            let report = match &self.state {
                LatchState::WaitingForJoin => TimeoutReport {
                    phase: "waiting_for_join",
                    total_pending: 0,
                    pending: Vec::new(),
                },
                LatchState::WaitingForCopies { targets } => {
                    let (pending, _) = collect_pending(
                        &self.node_id,
                        &mut self.skipped_logged,
                        targets,
                        applied_state,
                        &has_local_shard,
                    );
                    let total_pending = pending.len();
                    TimeoutReport {
                        phase: "waiting_for_copies",
                        total_pending,
                        pending: pending.into_iter().take(MAX_LOGGED_PENDING).collect(),
                    }
                }
                LatchState::Latched => unreachable!(),
            };
            self.state = LatchState::Latched;
            outcome.ready = joined;
            outcome.timeout_report = Some(report);
            return outcome;
        }

        if matches!(self.state, LatchState::WaitingForJoin) {
            let joined_this_process = applied_state.is_some_and(|state| {
                state
                    .node(&self.node_id)
                    .is_some_and(|n| n.present && n.process_id == self.process_id)
            });
            if !(joined && caught_up && joined_this_process) {
                return outcome;
            }
            let Some(state) = applied_state else {
                return outcome;
            };
            let targets = initial_targets(state, &self.node_id);
            if targets.is_empty() {
                self.state = LatchState::Latched;
                outcome.ready = joined;
                outcome.newly_latched = true;
                return outcome;
            }
            self.state = LatchState::WaitingForCopies { targets };
        }

        if let LatchState::WaitingForCopies { targets } = &self.state {
            let (pending, newly_skipped) = collect_pending(
                &self.node_id,
                &mut self.skipped_logged,
                targets,
                applied_state,
                &has_local_shard,
            );
            outcome.newly_skipped = newly_skipped;
            if pending.is_empty() {
                self.state = LatchState::Latched;
                outcome.ready = joined;
                outcome.newly_latched = true;
            }
        }
        outcome
    }
}

fn collect_pending(
    node_id: &NodeId,
    skipped_logged: &mut BTreeSet<ShardKey>,
    targets: &[ReadinessTarget],
    applied_state: Option<&ClusterState>,
    has_local_shard: &impl Fn(ShardKey) -> bool,
) -> (Vec<PendingCopy>, Vec<(ShardKey, String, &'static str)>) {
    let mut pending = Vec::new();
    let mut newly_skipped = Vec::new();
    let Some(state) = applied_state else {
        for target in targets {
            pending.push(PendingCopy {
                index: target.index.clone(),
                shard: target.key.shard,
                reason: "cluster state not applied",
            });
        }
        return (pending, newly_skipped);
    };
    let cluster_enable = AllocationSettings::from_state(state)
        .get(CLUSTER_ENABLE)
        .map_or(Enable::All, parse_enable);
    for target in targets {
        let Some(meta) = state.index_by_uuid(&target.key.uuid) else {
            continue;
        };
        if is_closed_index(meta) {
            continue;
        }
        let Some(alloc) = meta.unit_allocation(target.key.shard) else {
            continue;
        };
        if !holds_or_wants(alloc, node_id) {
            continue;
        }
        if alloc.is_ready_in_sync(node_id) && has_local_shard(target.key) {
            continue;
        }
        if let Some(reason) = allocation_blocks_copy(cluster_enable, meta, alloc, node_id) {
            if skipped_logged.insert(target.key) {
                newly_skipped.push((target.key, meta.name.clone(), reason));
            }
            continue;
        }
        let reason = if alloc.converting.contains(node_id) {
            "converting"
        } else if alloc.is_in_sync(node_id) {
            "not open locally"
        } else if alloc.recovering.contains(node_id) {
            "recovering"
        } else if alloc.primary.is_none() {
            "no primary and not in sync"
        } else {
            "not in sync"
        };
        pending.push(PendingCopy {
            index: meta.name.clone(),
            shard: target.key.shard,
            reason,
        });
    }
    (pending, newly_skipped)
}

fn is_closed_index(meta: &IndexMetadata) -> bool {
    meta.settings
        .extra
        .get("index.state")
        .is_some_and(|v| v == "close")
}

fn holds_or_wants(alloc: &IndexAllocation, node_id: &NodeId) -> bool {
    alloc.wanted.contains(node_id)
        || alloc.recovering.contains(node_id)
        || alloc.in_sync.contains(node_id)
        || alloc.primary.as_ref() == Some(node_id)
}

fn allocation_blocks_copy(
    cluster_enable: Enable,
    meta: &IndexMetadata,
    alloc: &IndexAllocation,
    node_id: &NodeId,
) -> Option<&'static str> {
    if alloc.is_ready_in_sync(node_id) || alloc.recovering.contains(node_id) {
        return None;
    }
    let effective = lookup(&meta.settings.extra, INDEX_ENABLE)
        .map(String::as_str)
        .map_or(cluster_enable, parse_enable);
    match effective {
        Enable::All => None,
        Enable::None => Some("allocation disabled (enable=none)"),
        Enable::NewPrimaries => {
            if !alloc.in_sync.contains(node_id) {
                Some("allocation disabled (enable=new_primaries)")
            } else {
                None
            }
        }
        Enable::Primaries => {
            if alloc.primary.is_some() && alloc.primary.as_ref() != Some(node_id) {
                Some("replica allocation disabled (enable=primaries)")
            } else {
                None
            }
        }
    }
}

/// Captures every open shard unit assigned to `node_id` in `state`.
#[must_use]
pub fn initial_targets(state: &ClusterState, node_id: &NodeId) -> Vec<ReadinessTarget> {
    let mut targets = Vec::new();
    for meta in state.indices.values() {
        if is_closed_index(meta) {
            continue;
        }
        for (unit, alloc) in meta.unit_allocations() {
            if holds_or_wants(alloc, node_id) {
                targets.push(ReadinessTarget {
                    key: ShardKey::new(meta.uuid, unit),
                    index: meta.name.clone(),
                });
            }
        }
    }
    targets.sort_by(|a, b| a.index.cmp(&b.index).then(a.key.shard.cmp(&b.key.shard)));
    targets
}

/// Spawns the background task that updates `ready_flag` from the latch and cluster manager state.
pub fn spawn(
    core: Arc<ClusterCore>,
    engine: Arc<SingleNodeEngine>,
    ready_flag: Arc<ReadinessFlag>,
    timeout: Duration,
    logger: NodeLogger,
) -> JoinHandle<()> {
    let process_id = core.describe().process_id;
    let node_id = core.node_id.clone();
    tokio::spawn(async move {
        let mut latch = ReadinessLatch::new(node_id, process_id, timeout, Instant::now());
        let mut versions = core.raft.subscribe_state_version();
        let mut interval = tokio::time::interval(Duration::from_millis(250));
        interval.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Skip);
        loop {
            let shutting_down = core.is_shutting_down() || ready_flag.is_stopped();
            if shutting_down {
                ready_flag.stop();
                break;
            }
            let joined = core.leader_id().is_some();
            let outcome = if latch.is_latched() {
                LatchOutcome {
                    ready: joined,
                    newly_latched: false,
                    timeout_report: None,
                    newly_skipped: Vec::new(),
                }
            } else {
                let applied = core.applied_state();
                let state_version = core.state().state_version;
                // Wait for standalone takeover to commit and apply before snapshotting initial
                // targets; otherwise a growing founder latches ready while its state is still empty.
                let caught_up = core.is_caught_up()
                    && !super::takeover::has_untaken_metadata(&core.state_dir)
                    && applied
                        .as_deref()
                        .is_some_and(|s| s.state_version >= state_version);
                let eng = Arc::clone(&engine);
                latch.evaluate(
                    Instant::now(),
                    joined,
                    caught_up,
                    applied.as_deref(),
                    |key| eng.has_local_shard(key),
                )
            };
            for (key, index, reason) in outcome.newly_skipped {
                logger.warn(
                    "cluster",
                    "readiness_copy_skipped",
                    &[
                        ("index", &index),
                        ("shard", &key.shard.to_string()),
                        ("reason", reason),
                    ],
                );
            }
            if let Some(report) = outcome.timeout_report {
                logger.warn(
                    "cluster",
                    "readiness_catch_up_timeout",
                    &[
                        ("phase", report.phase),
                        ("timeout_s", &timeout.as_secs().to_string()),
                        ("pending_count", &report.total_pending.to_string()),
                        ("pending", &report.format_pending()),
                    ],
                );
            } else if outcome.newly_latched {
                logger.info("cluster", "readiness_latched", &[]);
            }
            ready_flag.set_ready(outcome.ready && !core.is_shutting_down());
            tokio::select! {
                changed = versions.changed() => {
                    if changed.is_err() {
                        break;
                    }
                }
                _ = interval.tick() => {}
            }
        }
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use quorix_common::{ClusterNode, ClusterStateDelta, IndexSettings, IndexUuid};
    use std::collections::BTreeMap;

    fn nid(name: &str) -> NodeId {
        NodeId::new(name).expect("node id")
    }

    fn node(name: &str, pid: &str) -> ClusterNode {
        let id = nid(name);
        ClusterNode {
            id: id.clone(),
            raft_id: ClusterNode::raft_id_for(&id),
            name: name.to_owned(),
            control_addr: format!("{name}:9301"),
            data_addr: format!("{name}:9300"),
            http_addr: format!("{name}:9200"),
            roles: vec!["cluster_manager".to_owned(), "data".to_owned()],
            version: "1.1.0".to_owned(),
            attributes: BTreeMap::new(),
            present: true,
            placement_version: 0,
            process_id: pid.to_owned(),
        }
    }

    fn step(state: &ClusterState, delta: ClusterStateDelta) -> ClusterState {
        state.apply_delta_pure(delta).expect("delta").next_state
    }

    fn empty() -> ClusterState {
        ClusterState::empty(IndexUuid::from_bytes([1; 16]), "c")
    }

    #[test]
    fn empty_cluster_latches_immediately_on_join() {
        let state = step(
            &empty(),
            ClusterStateDelta::NodeJoined {
                node: node("a", "p1"),
            },
        );
        let t0 = Instant::now();
        let mut latch = ReadinessLatch::new(nid("a"), "p1".to_owned(), Duration::from_secs(60), t0);
        let out = latch.evaluate(t0, true, true, Some(&state), |_| false);
        assert!(out.ready);
        assert!(out.newly_latched);
        assert!(latch.is_latched());
    }

    #[test]
    fn waits_for_process_id_and_initial_copies_then_latches() {
        let uuid = IndexUuid::from_bytes([2; 16]);
        let key = ShardKey::whole(uuid);
        let mut state = step(
            &empty(),
            ClusterStateDelta::NodeJoined {
                node: node("a", "old"),
            },
        );
        state = step(
            &state,
            ClusterStateDelta::CreateIndex {
                uuid,
                name: "books".to_owned(),
                settings: IndexSettings::new(1, 0),
                mapping: quorix_common::IndexMapping::default(),
                shards: Vec::new(),
                primary_terms: Vec::new(),
            },
        );
        let t0 = Instant::now();
        let mut latch =
            ReadinessLatch::new(nid("a"), "new".to_owned(), Duration::from_secs(60), t0);

        // Old process_id in state must not trigger the snapshot yet.
        let out = latch.evaluate(t0, true, true, Some(&state), |_| true);
        assert!(!out.ready);
        assert!(!latch.is_latched());

        // New process_id joined, but shard is not open locally yet.
        let mut rejoined = step(
            &state,
            ClusterStateDelta::NodeJoined {
                node: node("a", "new"),
            },
        );
        let out = latch.evaluate(t0, true, true, Some(&rejoined), |_| false);
        assert!(!out.ready);
        assert!(!latch.is_latched());

        // A second index assigned after the snapshot must not hold back readiness.
        let uuid2 = IndexUuid::from_bytes([3; 16]);
        rejoined = step(
            &rejoined,
            ClusterStateDelta::CreateIndex {
                uuid: uuid2,
                name: "moved-later".to_owned(),
                settings: IndexSettings::new(1, 0),
                mapping: quorix_common::IndexMapping::default(),
                shards: Vec::new(),
                primary_terms: Vec::new(),
            },
        );
        let meta2 = Arc::make_mut(
            Arc::make_mut(&mut rejoined.indices)
                .get_mut(&uuid2)
                .unwrap(),
        );
        meta2.allocation.in_sync.clear();
        meta2.allocation.recovering.push(nid("a"));

        // First shard is now open and in sync -> latch opens even though `moved-later` is recovering.
        let out = latch.evaluate(t0, true, true, Some(&rejoined), |k| k == key);
        assert!(out.ready);
        assert!(out.newly_latched);
        assert!(latch.is_latched());

        // Losing another node later never un-readies a joined node; losing quorum does.
        let out = latch.evaluate(t0, true, true, Some(&rejoined), |_| false);
        assert!(out.ready);
        let out = latch.evaluate(t0, false, false, Some(&rejoined), |_| false);
        assert!(!out.ready);
    }

    #[test]
    fn skips_copies_blocked_by_allocation_enable_none() {
        let uuid = IndexUuid::from_bytes([4; 16]);
        let mut state = step(
            &empty(),
            ClusterStateDelta::NodeJoined {
                node: node("a", "p1"),
            },
        );
        state = step(
            &state,
            ClusterStateDelta::CreateIndex {
                uuid,
                name: "logs".to_owned(),
                settings: IndexSettings::new(1, 0),
                mapping: quorix_common::IndexMapping::default(),
                shards: Vec::new(),
                primary_terms: Vec::new(),
            },
        );
        state = step(
            &state,
            ClusterStateDelta::PutCustom {
                kind: "cluster_settings".to_owned(),
                id: "persistent".to_owned(),
                value: r#"{"cluster.routing.allocation.enable":"none"}"#.to_owned(),
            },
        );
        let meta = Arc::make_mut(Arc::make_mut(&mut state.indices).get_mut(&uuid).unwrap());
        meta.allocation.in_sync.clear();
        meta.allocation.wanted = vec![nid("a")];
        meta.allocation.primary = Some(nid("b"));

        let t0 = Instant::now();
        let mut latch = ReadinessLatch::new(nid("a"), "p1".to_owned(), Duration::from_secs(60), t0);
        let out = latch.evaluate(t0, true, true, Some(&state), |_| false);
        assert!(out.ready);
        assert!(out.newly_latched);
        assert_eq!(out.newly_skipped.len(), 1);
    }

    #[test]
    fn timeout_latches_and_reports_red_unrecoverable_copy() {
        let uuid = IndexUuid::from_bytes([5; 16]);
        let mut state = step(
            &empty(),
            ClusterStateDelta::NodeJoined {
                node: node("a", "p1"),
            },
        );
        state = step(
            &state,
            ClusterStateDelta::CreateIndex {
                uuid,
                name: "red".to_owned(),
                settings: IndexSettings::new(1, 1),
                mapping: quorix_common::IndexMapping::default(),
                shards: Vec::new(),
                primary_terms: Vec::new(),
            },
        );
        let meta = Arc::make_mut(Arc::make_mut(&mut state.indices).get_mut(&uuid).unwrap());
        meta.allocation.in_sync.clear();
        meta.allocation.primary = None;
        meta.allocation.wanted = vec![nid("a")];

        let t0 = Instant::now();
        let mut latch = ReadinessLatch::new(nid("a"), "p1".to_owned(), Duration::from_secs(10), t0);
        let out = latch.evaluate(t0, true, true, Some(&state), |_| false);
        assert!(!out.ready);
        let out = latch.evaluate(
            t0 + Duration::from_secs(10),
            true,
            true,
            Some(&state),
            |_| false,
        );
        assert!(out.ready);
        let report = out.timeout_report.expect("timeout report");
        assert_eq!(report.phase, "waiting_for_copies");
        assert!(
            report
                .format_pending()
                .contains("red[0]: no primary and not in sync")
        );
    }

    #[test]
    fn closed_index_does_not_block_and_converting_waits() {
        let closed_uuid = IndexUuid::from_bytes([6; 16]);
        let conv_uuid = IndexUuid::from_bytes([7; 16]);
        let conv_key = ShardKey::whole(conv_uuid);
        let mut state = step(
            &empty(),
            ClusterStateDelta::NodeJoined {
                node: node("a", "p1"),
            },
        );
        let mut closed_settings = IndexSettings::new(1, 0);
        closed_settings
            .extra
            .insert("index.state".to_owned(), "close".to_owned());
        state = step(
            &state,
            ClusterStateDelta::CreateIndex {
                uuid: closed_uuid,
                name: "closed-idx".to_owned(),
                settings: closed_settings,
                mapping: quorix_common::IndexMapping::default(),
                shards: Vec::new(),
                primary_terms: Vec::new(),
            },
        );
        state = step(
            &state,
            ClusterStateDelta::CreateIndex {
                uuid: conv_uuid,
                name: "conv-idx".to_owned(),
                settings: IndexSettings::new(1, 0),
                mapping: quorix_common::IndexMapping::default(),
                shards: Vec::new(),
                primary_terms: Vec::new(),
            },
        );
        let meta = Arc::make_mut(
            Arc::make_mut(&mut state.indices)
                .get_mut(&conv_uuid)
                .unwrap(),
        );
        meta.allocation.converting.push(nid("a"));

        let t0 = Instant::now();
        let mut latch = ReadinessLatch::new(nid("a"), "p1".to_owned(), Duration::from_secs(60), t0);
        let out = latch.evaluate(t0, true, true, Some(&state), |k| k == conv_key);
        assert!(!out.ready);

        let meta = Arc::make_mut(
            Arc::make_mut(&mut state.indices)
                .get_mut(&conv_uuid)
                .unwrap(),
        );
        meta.allocation.converting.clear();
        let out = latch.evaluate(t0, true, true, Some(&state), |k| k == conv_key);
        assert!(out.ready);
        assert!(out.newly_latched);
    }
}
