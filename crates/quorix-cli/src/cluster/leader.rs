//! Work that only the leader does: failure detection, release of absent nodes, and the
//! removal of released nodes from the Raft group.

use std::collections::{HashMap, HashSet};
use std::sync::Arc;
use std::sync::atomic::Ordering;
use std::time::{Duration, Instant};

use quorix_common::{ClusterNode, ClusterStateDelta, NodeId, QuorixError};
use quorix_transport::CallClass;
use tokio::sync::watch;
use tokio::task::{JoinHandle, JoinSet};

use super::calls::{CallSpec, call_collect};
use super::core::ClusterCore;
use super::membership::commit_delta;
use super::wire::{MAX_CONTROL_ANSWER, METHOD_PING, PingReply, decode, encode_ping_request};

/// How often leadership is looked at.
const LEADERSHIP_POLL: Duration = Duration::from_millis(200);

/// Starts the supervisor; it runs the leader tasks while this node leads and stops them when
/// it does not.
pub fn spawn(core: Arc<ClusterCore>, mut shutdown: watch::Receiver<bool>) -> JoinHandle<()> {
    tokio::spawn(async move {
        let mut running: Option<JoinHandle<()>> = None;
        loop {
            let leading = core.is_leader() && !core.is_shutting_down();
            if !leading && core.leader_raft_id().is_some() {
                // A running cluster has a leader already: its transient settings stay.
                core.drop_transient.store(false, Ordering::Relaxed);
            }
            if leading && running.as_ref().is_none_or(JoinHandle::is_finished) {
                core.logger.info("cluster", "leader_tasks_started", &[]);
                running = Some(tokio::spawn(follower_checks(Arc::clone(&core))));
            } else if !leading && let Some(task) = running.take() {
                task.abort();
                core.logger.info("cluster", "leader_tasks_stopped", &[]);
            }
            // After the leader tasks started: the commit can wait for a quorum.
            if leading && core.drop_transient.swap(false, Ordering::Relaxed) {
                drop_transient_settings(&core).await;
            }
            tokio::select! {
                () = tokio::time::sleep(LEADERSHIP_POLL) => {}
                _ = shutdown.changed() => break,
            }
            if *shutdown.borrow() {
                break;
            }
        }
        if let Some(task) = running {
            task.abort();
        }
    })
}

/// Removes the transient cluster settings that the stored state still holds after a restart of
/// the whole cluster.
async fn drop_transient_settings(core: &ClusterCore) {
    let delta = ClusterStateDelta::DeleteCustom {
        kind: quorix_http::KIND_CLUSTER_SETTINGS.to_owned(),
        id: quorix_http::CLUSTER_SETTINGS_TRANSIENT_ID.to_owned(),
    };
    if let Err(err) = commit_delta(core, delta).await {
        // The next look at leadership tries again.
        core.drop_transient.store(true, Ordering::Relaxed);
        core.logger.warn(
            "cluster",
            "transient_settings_not_dropped",
            &[("error", &err.to_string())],
        );
    }
}

/// What the leader knows about the health of one node.
#[derive(Debug, Default)]
struct Health {
    failures: u32,
    absent_since: Option<Instant>,
    /// Signature of `(index_uuid, in_sync)` when `NodeReleased` last returned `IllegalArgument`.
    /// Cleared automatically when an index is deleted or any copy set changes.
    release_blocked_sig: Option<u64>,
}

fn release_blocker_sig(state: &quorix_common::ClusterState) -> u64 {
    use std::hash::{Hash, Hasher};
    let mut entries: Vec<(quorix_common::IndexUuid, u32, Vec<&NodeId>)> = state
        .indices
        .values()
        .flat_map(|meta| {
            meta.unit_allocations().map(move |(unit, alloc)| {
                let mut copies: Vec<&NodeId> = alloc.in_sync.iter().collect();
                copies.sort();
                (meta.uuid, unit, copies)
            })
        })
        .collect();
    entries.sort_by_key(|(uuid, unit, _)| (*uuid, *unit));
    let mut hasher = std::collections::hash_map::DefaultHasher::new();
    for (uuid, unit, copies) in entries {
        uuid.hash(&mut hasher);
        unit.hash(&mut hasher);
        copies.hash(&mut hasher);
    }
    hasher.finish()
}

/// Result of one ping.
enum PingResult {
    Alive(
        Box<ClusterNode>,
        Option<quorix_http::cluster_service::PrimaryOpenReport>,
        Option<u64>,
    ),
    Failed {
        unreachable: bool,
        reason: String,
    },
}

async fn ping(core: &ClusterCore, node: &ClusterNode, body: Vec<u8>) -> PingResult {
    let timeout = core.settings.follower_check.timeout;
    let answer = call_collect(
        &core.network,
        &node.id,
        CallSpec {
            class: CallClass::Control,
            method: METHOD_PING,
            header: Vec::new(),
            body,
            timeout,
        },
        MAX_CONTROL_ANSWER,
    )
    .await;
    match answer.and_then(|bytes| decode::<PingReply>(&bytes)) {
        Ok(reply) if reply.node.id == node.id => PingResult::Alive(
            Box::new(reply.node),
            reply.primary_open,
            reply.applied_state_version,
        ),
        Ok(reply) => PingResult::Failed {
            unreachable: true,
            reason: format!("address answers as node [{}]", reply.node.id),
        },
        Err(err) => PingResult::Failed {
            unreachable: err.is_unreachable(),
            reason: err.to_string(),
        },
    }
}

async fn follower_checks(core: Arc<ClusterCore>) {
    let config = core.settings.follower_check;
    let mut health: HashMap<NodeId, Health> = HashMap::new();
    let mut round: u64 = 0;
    let mut ticker = tokio::time::interval(config.interval);
    ticker.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Delay);
    loop {
        ticker.tick().await;
        if !core.is_leader() {
            return;
        }
        round = round.wrapping_add(1);
        let term = core.metrics().current_term;
        let state = core.state();
        let others: Vec<Arc<ClusterNode>> = state
            .nodes
            .values()
            .filter(|node| node.id != core.node_id)
            .cloned()
            .collect();
        let listed: HashSet<&NodeId> = others.iter().map(|node| &node.id).collect();
        health.retain(|id, _| listed.contains(id));
        core.retain_open_reports(&listed);

        // On failover a new manager starts with the peer view it held as a follower (so healthy
        // indices stay green), then replaces or drops entries as its own pings are answered.
        core.scan_local_open_report();
        let ping_body = encode_ping_request(
            term,
            round,
            core.primary_open_reports(),
            quorix_http::cluster_service::MAX_PING_OPEN_REPORTS_BYTES,
        );

        // Pings run side by side; a slow node must not delay the others.
        let mut pings = JoinSet::new();
        for node in &others {
            let core = Arc::clone(&core);
            let node = Arc::clone(node);
            let body = ping_body.clone();
            pings.spawn(async move {
                let result = ping(&core, &node, body).await;
                (node, result)
            });
        }
        while let Some(joined) = pings.join_next().await {
            let Ok((node, result)) = joined else { continue };
            let entry = health.entry(node.id.clone()).or_default();
            let _ = handle_result(&core, &node, result, entry).await;
            if !core.is_leader() {
                return;
            }
        }
    }
}

async fn handle_result(
    core: &Arc<ClusterCore>,
    node: &Arc<ClusterNode>,
    result: PingResult,
    health: &mut Health,
) -> bool {
    let retry_count = core.settings.follower_check.retry_count;
    // A node that was put back to a version without the placement version of the cluster
    // would compute other allocations; it is treated like a node that does not answer.
    let needed = core.state().placement_version;
    let result = match result {
        PingResult::Alive(described, _, _) if described.placement_version < needed => {
            PingResult::Failed {
                unreachable: true,
                reason: format!("it runs a version without placement version [{needed}]"),
            }
        }
        other => other,
    };
    match result {
        PingResult::Alive(described, primary_open, applied_state_version) => {
            if let Some(version) = applied_state_version {
                core.record_member_applied(&described.id, &described.process_id, version);
            }
            match primary_open {
                Some(report) if report.unopened.is_some() => {
                    core.merge_open_report(node.id.clone(), report);
                }
                _ => {
                    // Older binary (1.1.2 / 1.2.0) sends no report: drop any previous entry so
                    // its primaries do not remain INITIALIZING forever.
                    core.drop_open_report(&node.id);
                }
            }
            health.failures = 0;
            health.absent_since = None;
            health.release_blocked_sig = None;
            if !node.present {
                core.logger.info(
                    "cluster",
                    "node_answers_again",
                    &[("node", node.name.as_str())],
                );
                let delta = ClusterStateDelta::NodeJoined { node: *described };
                match commit_delta(core, delta).await {
                    Ok(_) => return true,
                    Err(err) => log_failure(core, "node_rejoin_failed", node, &err),
                }
            } else if described.placement_version > node.placement_version {
                // A snapshot of a 1.0.0 node drops the version of a node, and the node itself
                // sees nothing to announce; the leader learns it from the answer to its ping.
                let delta = ClusterStateDelta::NodeJoined { node: *described };
                if let Err(err) = commit_delta(core, delta).await {
                    log_failure(core, "node_version_failed", node, &err);
                }
            }
        }
        PingResult::Failed {
            unreachable,
            reason,
        } => {
            if node.present {
                // A refused connection says the same as the last of several timeouts.
                health.failures = if unreachable {
                    retry_count
                } else {
                    health.failures.saturating_add(1)
                };
                if health.failures >= retry_count {
                    core.logger.warn(
                        "cluster",
                        "node_left",
                        &[("node", node.name.as_str()), ("reason", &reason)],
                    );
                    match commit_delta(
                        core,
                        ClusterStateDelta::NodeLeft {
                            node_id: node.id.clone(),
                        },
                    )
                    .await
                    {
                        Ok(_) => {
                            health.absent_since = Some(Instant::now());
                            return true;
                        }
                        Err(err) => log_failure(core, "node_left_failed", node, &err),
                    }
                }
            } else {
                let since = *health.absent_since.get_or_insert_with(Instant::now);
                let state = core.state();
                let blocked_same = health
                    .release_blocked_sig
                    .is_some_and(|sig| sig == release_blocker_sig(&state));
                if since.elapsed() >= core.settings.node_left_delay && !blocked_same {
                    release(core, node, health).await;
                }
            }
        }
    }
    false
}

fn log_failure(core: &ClusterCore, event: &str, node: &ClusterNode, err: &QuorixError) {
    core.logger.warn(
        "cluster",
        event,
        &[("node", node.name.as_str()), ("error", &err.to_string())],
    );
}

/// Forgets an absent node so that its copies are placed elsewhere, then removes it from the
/// Raft group when the group keeps a majority of reachable voters.
async fn release(core: &Arc<ClusterCore>, node: &Arc<ClusterNode>, health: &mut Health) {
    // Capture the signature from the state the decision rests on; reading it after the refusal
    // would miss an index deletion or copy-set change committed in between.
    let sig_before = release_blocker_sig(&core.state());
    let delta = ClusterStateDelta::NodeReleased {
        node_id: node.id.clone(),
    };
    match commit_delta(core, delta).await {
        Ok(_) => {
            core.logger
                .info("cluster", "node_released", &[("node", node.name.as_str())]);
            remove_from_raft(core, node).await;
            core.peers.forget(&node.id);
        }
        Err(err @ QuorixError::IllegalArgument { .. }) => {
            // The node holds the only in-sync copy of an index; re-check once indices or copy
            // sets change instead of blocking release permanently.
            health.release_blocked_sig = Some(sig_before);
            core.release_blocked_count.fetch_add(1, Ordering::Release);
            log_failure(core, "node_release_blocked", node, &err);
        }
        Err(err) => log_failure(core, "node_release_failed", node, &err),
    }
}

/// `true` when removing `removed` leaves a majority of the remaining voters reachable.
#[must_use]
pub fn removal_keeps_majority(
    voters: &std::collections::BTreeSet<u64>,
    removed: u64,
    reachable: &HashSet<u64>,
) -> bool {
    if !voters.contains(&removed) {
        return true;
    }
    let remaining: Vec<&u64> = voters.iter().filter(|id| **id != removed).collect();
    if remaining.is_empty() {
        return false;
    }
    let up = remaining
        .iter()
        .filter(|id| reachable.contains(*id))
        .count();
    up > remaining.len() / 2
}

async fn remove_from_raft(core: &Arc<ClusterCore>, node: &ClusterNode) {
    let _guard = core.membership_lock.lock().await;
    let voters = core.voters();
    let state = core.state();
    let mut reachable: HashSet<u64> = state
        .nodes
        .values()
        .filter(|n| n.present)
        .map(|n| n.raft_id)
        .collect();
    reachable.insert(core.raft_id);
    if !removal_keeps_majority(&voters, node.raft_id, &reachable) {
        core.logger.warn(
            "cluster",
            "raft_removal_skipped",
            &[
                ("node", node.name.as_str()),
                ("reason", "too few reachable voters would remain"),
            ],
        );
        return;
    }
    if let Err(err) = core.raft.handle_remove_request(node.raft_id).await {
        log_failure(core, "raft_removal_failed", node, &err);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::BTreeSet;

    #[test]
    fn removal_needs_a_reachable_majority_of_the_remaining_voters() {
        let voters: BTreeSet<u64> = [1, 2, 3].into_iter().collect();
        let up = |ids: &[u64]| ids.iter().copied().collect::<HashSet<u64>>();
        // 3 voters, one absent: both others are up, removal is fine.
        assert!(removal_keeps_majority(&voters, 3, &up(&[1, 2])));
        // The other voter is down as well: the remaining two would not have a majority.
        assert!(!removal_keeps_majority(&voters, 3, &up(&[1])));
        // A learner (not a voter) can always go.
        assert!(removal_keeps_majority(&voters, 9, &up(&[1])));
        // The last voter never goes.
        let single: BTreeSet<u64> = [1].into_iter().collect();
        assert!(!removal_keeps_majority(&single, 1, &up(&[1])));
    }

    #[test]
    fn release_blocker_sig_changes_when_blocking_index_is_deleted() {
        use quorix_common::{
            ClusterState, IndexAllocation, IndexMapping, IndexSettings, IndexUuid,
        };
        let state = ClusterState::empty(IndexUuid::from_bytes([1; 16]), "c");
        let uuid = IndexUuid::from_bytes([2; 16]);
        let node_c = NodeId::new("c").expect("node id");
        let with_idx = state
            .apply_delta_pure(ClusterStateDelta::CreateIndex {
                uuid,
                name: "only_c".to_owned(),
                settings: IndexSettings::new(2, 0),
                mapping: IndexMapping::default(),
                shards: Vec::new(),
                primary_terms: Vec::new(),
            })
            .expect("create")
            .next_state;
        let sig_before = release_blocker_sig(&with_idx);
        // Updating a secondary unit's in-sync set must change the signature.
        let mut with_unit1 = with_idx.clone();
        let meta = Arc::make_mut(
            Arc::make_mut(&mut with_unit1.indices)
                .get_mut(&uuid)
                .expect("meta"),
        );
        meta.shard_allocations.push(IndexAllocation {
            in_sync: [node_c].into_iter().collect(),
            ..IndexAllocation::default()
        });
        assert_ne!(
            sig_before,
            release_blocker_sig(&with_unit1),
            "secondary unit copy-set change must invalidate release blocker signature"
        );
        let after_del = with_idx
            .apply_delta_pure(ClusterStateDelta::DeleteIndex { index_uuid: uuid })
            .expect("delete")
            .next_state;
        let sig_after = release_blocker_sig(&after_del);
        assert_ne!(
            sig_before, sig_after,
            "deleting index must clear release_blocked"
        );
    }
}
