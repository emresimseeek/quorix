//! Finding the other nodes, founding a cluster, joining one, and keeping this node's entry in
//! the cluster state current.

use std::collections::{BTreeMap, BTreeSet};
use std::net::SocketAddr;
use std::sync::Arc;
use std::time::Duration;

use quorix_common::{ClusterNode, ClusterState, ClusterStateDelta, NodeId};
use quorix_raft::QuorixRaftNode;
use tokio::sync::watch;
use tokio::task::JoinHandle;

use super::calls::call_json;
use super::core::ClusterCore;
use super::membership::commit_delta;
use super::takeover;
use super::wire::{
    DiscoverReply, DiscoverRequest, JoinReply, JoinRequest, METHOD_DISCOVER, METHOD_JOIN,
};
use super::write_gate::check_lease;

const PROBE_TIMEOUT: Duration = Duration::from_secs(5);
const CALL_TIMEOUT: Duration = Duration::from_secs(10);
const JOIN_TIMEOUT: Duration = Duration::from_secs(45);
const FIRST_BACKOFF: Duration = Duration::from_millis(300);
const MAX_BACKOFF: Duration = Duration::from_secs(5);
const KEEPER_INTERVAL: Duration = Duration::from_secs(1);
const LEADER_WAIT: Duration = Duration::from_secs(30);
const ADOPTION_RETRY: Duration = Duration::from_secs(30);

/// Optional test hook: pauses the founder right before committing `SetPlacementVersion(1)` so
/// tests can issue index creation requests during the founding window without timing sleeps.
#[doc(hidden)]
#[derive(Clone)]
pub struct PlacementV1Hold {
    pub entered: tokio::sync::watch::Sender<bool>,
    pub release: tokio::sync::watch::Receiver<bool>,
    pub waiters: tokio::sync::watch::Sender<usize>,
    pub fail_once: Arc<std::sync::atomic::AtomicBool>,
}

#[doc(hidden)]
pub static PLACEMENT_V1_HOLD: std::sync::Mutex<Option<PlacementV1Hold>> =
    std::sync::Mutex::new(None);

async fn wait_placement_v1_hold() {
    let hook = PLACEMENT_V1_HOLD
        .lock()
        .unwrap_or_else(|p| p.into_inner())
        .clone();
    if let Some(hook) = hook {
        let _ = hook.entered.send(true);
        let mut release = hook.release;
        let _ = release.wait_for(|open| *open).await;
    }
}

fn take_fail_v1_once() -> bool {
    PLACEMENT_V1_HOLD
        .lock()
        .unwrap_or_else(|p| p.into_inner())
        .as_ref()
        .is_some_and(|hook| {
            hook.fail_once
                .swap(false, std::sync::atomic::Ordering::AcqRel)
        })
}

pub(super) fn note_placement_v1_waiter() -> Option<tokio::sync::watch::Sender<usize>> {
    let tx = PLACEMENT_V1_HOLD
        .lock()
        .unwrap_or_else(|p| p.into_inner())
        .as_ref()
        .map(|hook| hook.waiters.clone())?;
    tx.send_modify(|n| *n = n.saturating_add(1));
    Some(tx)
}

/// A node found at a seed address.
#[derive(Debug)]
struct Found {
    reply: DiscoverReply,
}

/// What one round of probing saw.
#[derive(Debug, Default)]
struct Probe {
    found: Vec<Found>,
}

/// Name of the node that founds the cluster: the smallest of the initial managers.
#[must_use]
pub fn founder_name(initial: &[String]) -> Option<&str> {
    initial.iter().map(String::as_str).min()
}

/// Names of the initial managers that are not among `known` yet.
#[must_use]
pub fn missing_initial<'a>(initial: &'a [String], known: &BTreeSet<&str>) -> Vec<&'a str> {
    initial
        .iter()
        .map(String::as_str)
        .filter(|name| !known.contains(name))
        .collect()
}

/// Initial Raft members for founding: while standalone metadata is still untaken, only the
/// founder enters Raft so empty peers cannot join and take primary placement before adoption.
fn founding_members(
    me: &ClusterNode,
    discovered: BTreeMap<u64, QuorixRaftNode>,
    adopt_first: bool,
) -> BTreeMap<u64, QuorixRaftNode> {
    if adopt_first {
        return BTreeMap::from([(
            me.raft_id,
            QuorixRaftNode::new(me.raft_id, me.data_addr.clone(), me.control_addr.clone()),
        )]);
    }
    discovered
}

/// Starts discovery; the task ends with shutdown. It first brings the node into a cluster, then
/// keeps its entry in the state current.
pub fn spawn(core: Arc<ClusterCore>, shutdown: watch::Receiver<bool>) -> JoinHandle<()> {
    tokio::spawn(async move {
        let mut shutdown = shutdown;
        if !core.has_cluster() && !find_or_found(&core, &mut shutdown).await {
            return;
        }
        keep_membership(&core, &mut shutdown).await;
    })
}

async fn pause(duration: Duration, shutdown: &mut watch::Receiver<bool>) -> bool {
    tokio::select! {
        () = tokio::time::sleep(duration) => !*shutdown.borrow(),
        _ = shutdown.changed() => false,
    }
}

/// Returns `false` when shutdown came first.
async fn find_or_found(core: &Arc<ClusterCore>, shutdown: &mut watch::Receiver<bool>) -> bool {
    let mut backoff = FIRST_BACKOFF;
    let mut round: u64 = 0;
    while !core.has_cluster() {
        if *shutdown.borrow() {
            return false;
        }
        round += 1;
        let probe = probe_seeds(core).await;
        match decide(core, &probe, round).await {
            Step::Done => return true,
            Step::Retry => {}
        }
        if !pause(backoff, shutdown).await {
            return false;
        }
        backoff = (backoff * 2).min(MAX_BACKOFF);
    }
    true
}

enum Step {
    Done,
    Retry,
}

async fn decide(core: &Arc<ClusterCore>, probe: &Probe, round: u64) -> Step {
    let clusters: BTreeSet<&str> = probe
        .found
        .iter()
        .filter(|f| f.reply.has_cluster && !f.reply.cluster_uuid.is_empty())
        .map(|f| f.reply.cluster_uuid.as_str())
        .collect();
    if clusters.len() > 1 {
        core.logger.error(
            "discovery",
            "two_clusters_found",
            &[(
                "cluster_uuids",
                &clusters.iter().copied().collect::<Vec<_>>().join(","),
            )],
        );
        return Step::Retry;
    }
    if probe.found.iter().any(|f| f.reply.has_cluster) {
        let leader = probe.found.iter().find_map(|f| f.reply.leader.as_ref());
        let Some(leader) = leader else {
            log_waiting(core, round, "a cluster exists but has no leader yet");
            return Step::Retry;
        };
        return if join(core, &leader.node).await {
            Step::Done
        } else {
            Step::Retry
        };
    }
    founding(core, probe, round).await
}

fn log_waiting(core: &ClusterCore, round: u64, why: &str) {
    // The first lines are cheap news; later rounds repeat only now and then.
    if round <= 3 || round.is_multiple_of(10) {
        core.logger.info(
            "discovery",
            "waiting",
            &[("round", &round.to_string()), ("why", why)],
        );
    }
}

async fn founding(core: &Arc<ClusterCore>, probe: &Probe, round: u64) -> Step {
    let settings = &core.settings;
    let initial = &settings.initial_cluster_manager_nodes;
    if initial.is_empty() {
        log_waiting(
            core,
            round,
            "no cluster found and no initial cluster manager nodes are set",
        );
        return Step::Retry;
    }
    if founder_name(initial) != Some(settings.node_name.as_str()) {
        log_waiting(core, round, "waiting for the founding node");
        return Step::Retry;
    }
    let mut members: BTreeMap<u64, QuorixRaftNode> = BTreeMap::new();
    let mut known: BTreeSet<&str> = BTreeSet::new();
    let me = core.describe();
    if initial.contains(&me.name) {
        known.insert(me.name.as_str());
        members.insert(
            me.raft_id,
            QuorixRaftNode::new(me.raft_id, me.data_addr.clone(), me.control_addr.clone()),
        );
    }
    let seekers = core.seekers();
    let described = probe.found.iter().map(|f| &f.reply.node).chain(
        seekers
            .iter()
            .filter(|s| !probe.found.iter().any(|f| f.reply.node.id == s.id)),
    );
    for node in described {
        if initial.contains(&node.name) {
            known.insert(node.name.as_str());
            members.insert(
                node.raft_id,
                QuorixRaftNode::new(
                    node.raft_id,
                    node.data_addr.clone(),
                    node.control_addr.clone(),
                ),
            );
        }
    }
    let missing = missing_initial(initial, &known);
    if !missing.is_empty() {
        log_waiting(
            core,
            round,
            &format!(
                "initial cluster manager nodes not found yet: {}",
                missing.join(",")
            ),
        );
        return Step::Retry;
    }
    let members = founding_members(
        &me,
        members,
        takeover::has_untaken_metadata(&core.state_dir),
    );
    if let Err(err) = core.raft.raft().initialize(members).await {
        // Another start of the same founder may have won; a cluster that exists is fine.
        if !core.has_cluster() {
            core.logger.warn(
                "discovery",
                "initialize_failed",
                &[("error", &err.to_string())],
            );
            return Step::Retry;
        }
    }
    core.logger.info(
        "discovery",
        "cluster_founded",
        &[("node", &settings.node_name)],
    );
    {
        // Hold the membership lock from founding until the fresh cluster commits NodeJoined,
        // steps placement_version 0 -> 1, and restores the founder's process_id. Otherwise peers
        // can join at placement_version 0 while OpenRaft leadership settles, and the later
        // 0 -> 1 switch clears every process_id and bumps primary_term 1 -> 2 on newly created
        // indices, leaving an uncreated sole copy permanently stuck in Recover.
        let _guard = core.membership_lock.lock().await;
        if !wait_for_leadership(core).await {
            core.logger
                .warn("discovery", "no_leader_after_founding", &[]);
            return Step::Retry;
        }
        let deadline = tokio::time::Instant::now() + LEADER_WAIT;
        if core.state().cluster_uuid.is_nil()
            && let Err(err) = commit_founding_delta(
                core,
                || ClusterStateDelta::SetClusterUuid {
                    cluster_uuid: core.own_cluster_uuid,
                },
                deadline,
            )
            .await
        {
            core.logger.warn(
                "discovery",
                "cluster_not_named",
                &[("error", &err.to_string())],
            );
        }
        if let Err(err) = commit_founding_delta(
            core,
            || ClusterStateDelta::NodeJoined {
                node: core.describe(),
            },
            deadline,
        )
        .await
        {
            core.logger.warn(
                "discovery",
                "self_join_failed",
                &[("error", &err.to_string())],
            );
        } else {
            let state = core.state();
            if state.placement_version == 0
                && state.nodes.len() == 1
                && next_placement_version(&state) == Some(quorix_common::PLACEMENT_VERSION)
            {
                let nodes: Vec<NodeId> = state.nodes.keys().cloned().collect();
                wait_placement_v1_hold().await;
                match commit_founding_v1(core, &nodes, deadline).await {
                    Ok(_) => {
                        core.logger.info(
                            "cluster",
                            "placement_version_set",
                            &[("version", &quorix_common::PLACEMENT_VERSION.to_string())],
                        );
                        if let Err(err) = commit_founding_delta(
                            core,
                            || ClusterStateDelta::NodeJoined {
                                node: core.describe(),
                            },
                            deadline,
                        )
                        .await
                        {
                            core.logger.warn(
                                "discovery",
                                "self_join_failed",
                                &[("error", &err.to_string())],
                            );
                        }
                    }
                    Err(err) => core.logger.warn(
                        "cluster",
                        "placement_version_failed",
                        &[("error", &err.to_string())],
                    ),
                }
            }
        }
    }
    if placement_ready_for_takeover(&core.state()) {
        match takeover::run(core).await {
            Ok(0) => {}
            Ok(count) => core.logger.info(
                "discovery",
                "standalone_state_adopted",
                &[("changes", &count.to_string())],
            ),
            Err(err) => core.logger.error(
                "discovery",
                "takeover_failed",
                &[("error", &err.to_string())],
            ),
        }
    }
    Step::Done
}

async fn commit_founding_v1(
    core: &ClusterCore,
    nodes: &[NodeId],
    deadline: tokio::time::Instant,
) -> Result<quorix_common::ApplyOutcome, quorix_common::QuorixError> {
    loop {
        if take_fail_v1_once() {
            core.logger.warn(
                "cluster",
                "placement_version_failed",
                &[("error", "injected placement v1 failure")],
            );
            tokio::time::sleep(Duration::from_millis(50)).await;
            continue;
        }
        let delta = ClusterStateDelta::SetPlacementVersion {
            version: quorix_common::PLACEMENT_VERSION,
            nodes: nodes.to_vec(),
        };
        match commit_delta(core, delta).await {
            Ok(state) => return Ok(state),
            Err(err)
                if (err.error_type() == quorix_common::NO_LEADER_ERROR_TYPE
                    || matches!(
                        err,
                        quorix_common::QuorixError::ServiceUnavailable { .. }
                            | quorix_common::QuorixError::Timeout { .. }
                            | quorix_common::QuorixError::Io { .. }
                    ))
                    && !core.is_shutting_down()
                    && tokio::time::Instant::now() < deadline =>
            {
                tokio::time::sleep(Duration::from_millis(50)).await;
            }
            Err(err) => return Err(err),
        }
    }
}

fn placement_ready_for_takeover(state: &ClusterState) -> bool {
    if state
        .nodes
        .values()
        .any(|node| node.placement_version < quorix_common::PLACEMENT_VERSION)
    {
        return true;
    }
    state.placement_version >= quorix_common::PLACEMENT_VERSION
        && !state
            .nodes
            .values()
            .any(|node| node.present && node.process_id.is_empty())
}

async fn commit_founding_delta(
    core: &ClusterCore,
    mut make_delta: impl FnMut() -> ClusterStateDelta,
    deadline: tokio::time::Instant,
) -> Result<quorix_common::ApplyOutcome, quorix_common::QuorixError> {
    loop {
        match commit_delta(core, make_delta()).await {
            Ok(state) => return Ok(state),
            Err(err)
                if err.error_type() == quorix_common::NO_LEADER_ERROR_TYPE
                    && !core.is_shutting_down()
                    && tokio::time::Instant::now() < deadline =>
            {
                tokio::time::sleep(Duration::from_millis(50)).await;
            }
            Err(err) => return Err(err),
        }
    }
}

/// Gives a cluster that has no uuid yet the one of this node, which must lead. Usually the
/// founder does this; when it stops right after the founding, the next leader does.
async fn name_cluster(core: &ClusterCore) {
    if !core.state().cluster_uuid.is_nil() {
        return;
    }
    let delta = ClusterStateDelta::SetClusterUuid {
        cluster_uuid: core.own_cluster_uuid,
    };
    if let Err(err) = commit_delta(core, delta).await {
        core.logger.warn(
            "discovery",
            "cluster_not_named",
            &[("error", &err.to_string())],
        );
    }
}

async fn wait_for_leadership(core: &ClusterCore) -> bool {
    let deadline = tokio::time::Instant::now() + LEADER_WAIT;
    while tokio::time::Instant::now() < deadline {
        if core.is_leader() {
            return true;
        }
        tokio::time::sleep(Duration::from_millis(100)).await;
    }
    false
}

async fn join(core: &Arc<ClusterCore>, leader: &ClusterNode) -> bool {
    core.peers.register(leader).await;
    let request = JoinRequest {
        node: core.describe(),
    };
    let answer: Result<JoinReply, _> = call_json(
        &core.network,
        &leader.id,
        METHOD_JOIN,
        &request,
        JOIN_TIMEOUT,
    )
    .await;
    match answer {
        Ok(_) => {
            core.logger
                .info("discovery", "joined", &[("leader", leader.name.as_str())]);
            true
        }
        Err(err) => {
            core.logger.warn(
                "discovery",
                "join_failed",
                &[
                    ("leader", leader.name.as_str()),
                    ("error", &err.to_string()),
                ],
            );
            false
        }
    }
}

async fn probe_seeds(core: &Arc<ClusterCore>) -> Probe {
    let mut addrs: Vec<SocketAddr> = Vec::new();
    for seed in &core.settings.seed_hosts {
        for addr in seed.resolve().await {
            if !addrs.contains(&addr) {
                addrs.push(addr);
            }
        }
    }
    let mut tasks = tokio::task::JoinSet::new();
    for addr in addrs {
        let core = Arc::clone(core);
        tasks.spawn(async move { probe_one(&core, addr).await });
    }
    let mut probe = Probe::default();
    while let Some(joined) = tasks.join_next().await {
        if let Ok(Some(found)) = joined
            && !probe
                .found
                .iter()
                .any(|f| f.reply.node.id == found.reply.node.id)
        {
            probe.found.push(found);
        }
    }
    probe
}

async fn probe_one(core: &Arc<ClusterCore>, addr: SocketAddr) -> Option<Found> {
    // A call needs the id of its target; a seed address does not tell it, so a placeholder
    // peer asks for the real id first.
    let placeholder = NodeId::new(format!("seed-{addr}")).ok()?;
    core.transport
        .register_peer(placeholder.clone(), addr, addr);
    let caps = tokio::time::timeout(
        PROBE_TIMEOUT,
        core.network.peer_capabilities(placeholder.clone()),
    )
    .await;
    core.transport.remove_peer(&placeholder);
    let caps = caps.ok()?.ok()?;
    if caps.node_id == core.node_id {
        return None;
    }
    if caps.cluster_name != core.settings.cluster_name {
        core.logger.warn(
            "discovery",
            "other_cluster_name",
            &[
                ("address", &addr.to_string()),
                ("cluster_name", &caps.cluster_name),
            ],
        );
        return None;
    }
    core.peers.register_probed(&caps.node_id, addr);
    let reply: DiscoverReply = call_json(
        &core.network,
        &caps.node_id,
        METHOD_DISCOVER,
        &DiscoverRequest {
            node: core.describe(),
        },
        CALL_TIMEOUT,
    )
    .await
    .ok()?;
    if reply.node.id != caps.node_id
        || reply.node.raft_id != ClusterNode::raft_id_for(&reply.node.id)
    {
        return None;
    }
    core.peers.register(&reply.node).await;
    Some(Found { reply })
}

/// Keeps this node's own entry in the state equal to what the node knows about itself.
async fn keep_membership(core: &Arc<ClusterCore>, shutdown: &mut watch::Receiver<bool>) {
    let mut next_adoption = tokio::time::Instant::now();
    loop {
        if core.is_shutting_down() || *shutdown.borrow() {
            return;
        }
        if core.is_leader() {
            name_cluster(core).await;
            raise_placement_version(core).await;
        }
        let mine = core.describe();
        let state = core.state();
        let current = state.node(&core.node_id);
        let up_to_date = current.is_some_and(|n| same_description(n, &mine) && n.present);
        if core.is_leader() {
            if !up_to_date {
                let delta = ClusterStateDelta::NodeJoined { node: mine };
                if let Err(err) = commit_delta(core, delta).await {
                    core.logger.warn(
                        "discovery",
                        "self_join_failed",
                        &[("error", &err.to_string())],
                    );
                }
            }
        } else {
            let heard = core.heard_leader.load(std::sync::atomic::Ordering::Acquire);
            // A node that was cut off or frozen may come back to a cluster that dropped it from
            // the Raft group: it hears no leader and its own entry still looks fine.
            let lease = Duration::from_millis(core.settings.raft_timing.election_timeout_max_ms);
            let cut_off = check_lease(core, lease).is_err();
            if !heard || cut_off || !up_to_date {
                // Until a leader has replicated to this node, the leader of its old vote may be
                // gone or may not reach it; the seeds say who leads now.
                let found = if heard && !cut_off {
                    None
                } else {
                    probe_seeds(core)
                        .await
                        .found
                        .iter()
                        .find_map(|f| f.reply.leader.as_ref().map(|l| l.node.clone()))
                };
                if let Some(leader) = found.or_else(|| core.leader_node()) {
                    let _ = join(core, &leader).await;
                }
            }
        }
        if tokio::time::Instant::now() >= next_adoption && adoption_due(core) {
            // A takeover that was cut short by a crash, or that the cluster refused, is tried
            // again; a refusal is logged at a slow pace.
            next_adoption = tokio::time::Instant::now() + ADOPTION_RETRY;
            if let Err(err) = takeover::run(core).await {
                core.logger.error(
                    "discovery",
                    "takeover_failed",
                    &[("error", &err.to_string())],
                );
            }
        }
        if !pause(KEEPER_INTERVAL, shutdown).await {
            return;
        }
    }
}

/// The placement version the cluster can be raised to: the highest one that every node it
/// knows, also the ones that are down, has said it supports, when that is above the current one.
/// Steps from 0 to 1 first so replicas that loaded a 1.0.0 snapshot agree on node versions.
fn next_placement_version(state: &ClusterState) -> Option<u32> {
    let lowest = state
        .nodes
        .values()
        .map(|node| node.placement_version)
        .min()?;
    let target = if state.placement_version == 0 {
        lowest.min(quorix_common::PLACEMENT_VERSION)
    } else if lowest == quorix_common::RESIZE_OWNER_PLACEMENT_VERSION {
        // Never auto-raise through version 5 (reserved for first resize); stay at 4 until every
        // known node supports LATEST_PLACEMENT_VERSION (6), then jump directly to 6.
        quorix_common::HISTORY_PLACEMENT_VERSION
    } else {
        lowest.min(quorix_common::LATEST_PLACEMENT_VERSION)
    };
    (target > state.placement_version).then_some(target)
}

/// Raises the placement version of the cluster once every node supports a higher one.
async fn raise_placement_version(core: &ClusterCore) {
    // Joins hold this lock, so no node enters between the look at the nodes and the change.
    let _guard = core.membership_lock.lock().await;
    loop {
        let state = core.state();
        let Some(version) = next_placement_version(&state) else {
            return;
        };
        if version == quorix_common::PLACEMENT_VERSION {
            wait_placement_v1_hold().await;
        }
        let delta = ClusterStateDelta::SetPlacementVersion {
            version,
            nodes: state.nodes.keys().cloned().collect(),
        };
        match commit_delta(core, delta).await {
            Ok(_) => {
                core.logger.info(
                    "cluster",
                    "placement_version_set",
                    &[("version", &version.to_string())],
                );
                // Switching 0 -> 1 clears every node's process_id; restore the leader's own
                // entry right away so it does not stay cleared until the next keeper tick.
                if version == quorix_common::PLACEMENT_VERSION {
                    let _ = commit_delta(
                        core,
                        ClusterStateDelta::NodeJoined {
                            node: core.describe(),
                        },
                    )
                    .await;
                }
            }
            Err(err) => {
                core.logger.warn(
                    "cluster",
                    "placement_version_failed",
                    &[("error", &err.to_string())],
                );
                return;
            }
        }
    }
}

/// `true` when this node is the founder, still holds standalone metadata, and a leader exists
/// that can commit it.
fn adoption_due(core: &ClusterCore) -> bool {
    founder_name(&core.settings.initial_cluster_manager_nodes)
        == Some(core.settings.node_name.as_str())
        && takeover::has_untaken_metadata(&core.state_dir)
        && core.leader_id().is_some()
        && !core.state().cluster_uuid.is_nil()
        && placement_ready_for_takeover(&core.state())
        // The copies are placed by the order in which nodes got data: this node comes first.
        && core
            .state()
            .node(&core.node_id)
            .is_some_and(|node| node.present)
}

pub fn same_description(a: &ClusterNode, b: &ClusterNode) -> bool {
    a.name == b.name
        && a.control_addr == b.control_addr
        && a.data_addr == b.data_addr
        && a.http_addr == b.http_addr
        && a.roles == b.roles
        && a.version == b.version
        && a.attributes == b.attributes
        && a.placement_version == b.placement_version
        && a.process_id == b.process_id
}

#[cfg(test)]
mod tests {
    use quorix_common::IndexUuid;

    use super::*;

    #[test]
    fn the_placement_version_follows_the_node_that_knows_the_lowest_one() {
        let mut state = ClusterState::empty(IndexUuid::from_bytes([1; 16]), "c");
        assert_eq!(next_placement_version(&state), None);
        for (name, version) in [("a", 2), ("b", 1)] {
            let node = ClusterNode {
                id: NodeId::new(name).expect("id"),
                raft_id: u64::from(version),
                name: name.to_owned(),
                control_addr: format!("{name}:9301"),
                data_addr: format!("{name}:9300"),
                http_addr: format!("{name}:9200"),
                roles: vec!["cluster_manager".to_owned()],
                version: "1".to_owned(),
                attributes: Default::default(),
                present: true,
                placement_version: version,
                process_id: String::new(),
            };
            let delta = ClusterStateDelta::NodeJoined { node };
            state = state.apply_delta_pure(delta).expect("joins").next_state;
        }
        assert_eq!(next_placement_version(&state), Some(1));
        state.placement_version = 1;
        assert_eq!(next_placement_version(&state), None);

        let mut all_v2 = ClusterState::empty(IndexUuid::from_bytes([2; 16]), "c2");
        for (name, raft_id) in [("a", 1u64), ("b", 2u64)] {
            let node = ClusterNode {
                id: NodeId::new(name).expect("id"),
                raft_id,
                name: name.to_owned(),
                control_addr: format!("{name}:9301"),
                data_addr: format!("{name}:9300"),
                http_addr: format!("{name}:9200"),
                roles: vec!["cluster_manager".to_owned()],
                version: "1".to_owned(),
                attributes: Default::default(),
                present: true,
                placement_version: quorix_common::SHARD_PLACEMENT_VERSION,
                process_id: String::new(),
            };
            let delta = ClusterStateDelta::NodeJoined { node };
            all_v2 = all_v2.apply_delta_pure(delta).expect("joins").next_state;
        }
        assert_eq!(next_placement_version(&all_v2), Some(1));
        all_v2.placement_version = 1;
        assert_eq!(
            next_placement_version(&all_v2),
            Some(quorix_common::SHARD_PLACEMENT_VERSION)
        );
        all_v2.placement_version = quorix_common::SHARD_PLACEMENT_VERSION;
        assert_eq!(next_placement_version(&all_v2), None);

        // A 1.0.6 node (version 2) alongside a 1.0.7 node (version 3) keeps the cluster at 2.
        let mut mixed = ClusterState::empty(IndexUuid::from_bytes([3; 16]), "c3");
        for (name, raft_id, ver) in [("a", 1u64, 3u32), ("b", 2u64, 2u32)] {
            let node = ClusterNode {
                id: NodeId::new(name).expect("id"),
                raft_id,
                name: name.to_owned(),
                control_addr: format!("{name}:9301"),
                data_addr: format!("{name}:9300"),
                http_addr: format!("{name}:9200"),
                roles: vec!["cluster_manager".to_owned()],
                version: "1".to_owned(),
                attributes: Default::default(),
                present: true,
                placement_version: ver,
                process_id: String::new(),
            };
            mixed = mixed
                .apply_delta_pure(ClusterStateDelta::NodeJoined { node })
                .expect("joins")
                .next_state;
        }
        assert_eq!(next_placement_version(&mixed), Some(1));
        mixed.placement_version = 1;
        assert_eq!(
            next_placement_version(&mixed),
            Some(quorix_common::SHARD_PLACEMENT_VERSION)
        );
        mixed.placement_version = quorix_common::SHARD_PLACEMENT_VERSION;
        assert_eq!(next_placement_version(&mixed), None);

        // All 1.0.7 nodes jump from 1 straight to 3, and advance from 2 to 3.
        let mut all_v3 = ClusterState::empty(IndexUuid::from_bytes([4; 16]), "c4");
        for (name, raft_id) in [("a", 1u64), ("b", 2u64)] {
            let node = ClusterNode {
                id: NodeId::new(name).expect("id"),
                raft_id,
                name: name.to_owned(),
                control_addr: format!("{name}:9301"),
                data_addr: format!("{name}:9300"),
                http_addr: format!("{name}:9200"),
                roles: vec!["cluster_manager".to_owned()],
                version: "1".to_owned(),
                attributes: Default::default(),
                present: true,
                placement_version: quorix_common::PRIMARY_TERM_PLACEMENT_VERSION,
                process_id: String::new(),
            };
            all_v3 = all_v3
                .apply_delta_pure(ClusterStateDelta::NodeJoined { node })
                .expect("joins")
                .next_state;
        }
        assert_eq!(next_placement_version(&all_v3), Some(1));
        all_v3.placement_version = 1;
        assert_eq!(
            next_placement_version(&all_v3),
            Some(quorix_common::PRIMARY_TERM_PLACEMENT_VERSION)
        );
        all_v3.placement_version = quorix_common::SHARD_PLACEMENT_VERSION;
        assert_eq!(
            next_placement_version(&all_v3),
            Some(quorix_common::PRIMARY_TERM_PLACEMENT_VERSION)
        );
        all_v3.placement_version = quorix_common::PRIMARY_TERM_PLACEMENT_VERSION;
        assert_eq!(next_placement_version(&all_v3), None);

        // Mixed v3 + v4 cluster holds at placement version 3 until every node supports 4.
        let mut mixed_v3_v4 = ClusterState::empty(IndexUuid::from_bytes([0x14; 16]), "c");
        for (idx, (name, ver)) in [
            ("a", quorix_common::PRIMARY_TERM_PLACEMENT_VERSION),
            ("b", quorix_common::HISTORY_PLACEMENT_VERSION),
        ]
        .into_iter()
        .enumerate()
        {
            let node = ClusterNode {
                id: NodeId::new(name).expect("id"),
                raft_id: (idx + 1) as u64,
                name: name.to_owned(),
                control_addr: format!("{name}:9301"),
                data_addr: format!("{name}:9300"),
                http_addr: format!("{name}:9200"),
                roles: vec!["cluster_manager".to_owned()],
                version: "1".to_owned(),
                attributes: Default::default(),
                present: true,
                placement_version: ver,
                process_id: String::new(),
            };
            mixed_v3_v4 = mixed_v3_v4
                .apply_delta_pure(ClusterStateDelta::NodeJoined { node })
                .expect("joins")
                .next_state;
        }
        assert_eq!(next_placement_version(&mixed_v3_v4), Some(1));
        mixed_v3_v4.placement_version = 1;
        assert_eq!(
            next_placement_version(&mixed_v3_v4),
            Some(quorix_common::PRIMARY_TERM_PLACEMENT_VERSION)
        );
        mixed_v3_v4.placement_version = quorix_common::PRIMARY_TERM_PLACEMENT_VERSION;
        assert_eq!(next_placement_version(&mixed_v3_v4), None);

        // Once every node supports placement version 4, the cluster advances from 3 to 4.
        let mut all_v4 = ClusterState::empty(IndexUuid::from_bytes([0x15; 16]), "c");
        for (raft_id, name) in [(1, "a"), (2, "b")] {
            let node = ClusterNode {
                id: NodeId::new(name).expect("id"),
                raft_id,
                name: name.to_owned(),
                control_addr: format!("{name}:9301"),
                data_addr: format!("{name}:9300"),
                http_addr: format!("{name}:9200"),
                roles: vec!["cluster_manager".to_owned()],
                version: "1".to_owned(),
                attributes: Default::default(),
                present: true,
                placement_version: quorix_common::HISTORY_PLACEMENT_VERSION,
                process_id: String::new(),
            };
            all_v4 = all_v4
                .apply_delta_pure(ClusterStateDelta::NodeJoined { node })
                .expect("joins")
                .next_state;
        }
        assert_eq!(next_placement_version(&all_v4), Some(1));
        all_v4.placement_version = 1;
        assert_eq!(
            next_placement_version(&all_v4),
            Some(quorix_common::HISTORY_PLACEMENT_VERSION)
        );
        all_v4.placement_version = quorix_common::PRIMARY_TERM_PLACEMENT_VERSION;
        assert_eq!(
            next_placement_version(&all_v4),
            Some(quorix_common::HISTORY_PLACEMENT_VERSION)
        );
        all_v4.placement_version = quorix_common::HISTORY_PLACEMENT_VERSION;
        assert_eq!(next_placement_version(&all_v4), None);

        // Mixed [5, 6] cluster on v4 stays at 4 instead of proposing 5; once all report 6, it
        // jumps directly from 4 to 6.
        let mut mixed_v5_v6 = ClusterState::empty(IndexUuid::from_bytes([0x16; 16]), "c56");
        for (raft_id, (name, ver)) in [
            ("a", quorix_common::RESIZE_OWNER_PLACEMENT_VERSION),
            ("b", quorix_common::LATEST_PLACEMENT_VERSION),
        ]
        .into_iter()
        .enumerate()
        {
            let node = ClusterNode {
                id: NodeId::new(name).expect("id"),
                raft_id: (raft_id + 1) as u64,
                name: name.to_owned(),
                control_addr: format!("{name}:9301"),
                data_addr: format!("{name}:9300"),
                http_addr: format!("{name}:9200"),
                roles: vec!["cluster_manager".to_owned()],
                version: "1".to_owned(),
                attributes: Default::default(),
                present: true,
                placement_version: ver,
                process_id: String::new(),
            };
            mixed_v5_v6 = mixed_v5_v6
                .apply_delta_pure(ClusterStateDelta::NodeJoined { node })
                .expect("joins")
                .next_state;
        }
        mixed_v5_v6.placement_version = quorix_common::HISTORY_PLACEMENT_VERSION;
        assert_eq!(next_placement_version(&mixed_v5_v6), None);

        let all_v6 = mixed_v5_v6
            .apply_delta_pure(ClusterStateDelta::NodeJoined {
                node: ClusterNode {
                    id: NodeId::new("a").expect("id"),
                    raft_id: 1,
                    name: "a".to_owned(),
                    control_addr: "a:9301".to_owned(),
                    data_addr: "a:9300".to_owned(),
                    http_addr: "a:9200".to_owned(),
                    roles: vec!["cluster_manager".to_owned()],
                    version: "1".to_owned(),
                    attributes: Default::default(),
                    present: true,
                    placement_version: quorix_common::LATEST_PLACEMENT_VERSION,
                    process_id: String::new(),
                },
            })
            .expect("upgrade a")
            .next_state;
        assert_eq!(
            next_placement_version(&all_v6),
            Some(quorix_common::LATEST_PLACEMENT_VERSION)
        );
    }

    #[test]
    fn founder_is_the_smallest_initial_name() {
        let names = vec![
            "node-b".to_owned(),
            "node-a".to_owned(),
            "node-c".to_owned(),
        ];
        assert_eq!(founder_name(&names), Some("node-a"));
        assert_eq!(founder_name(&[]), None);
    }

    #[test]
    fn missing_initial_lists_unknown_names() {
        let names = vec!["a".to_owned(), "b".to_owned(), "c".to_owned()];
        let known: BTreeSet<&str> = ["a", "c"].into_iter().collect();
        assert_eq!(missing_initial(&names, &known), vec!["b"]);
    }

    #[test]
    fn founding_members_keeps_only_founder_when_adopting_metadata() {
        let me = ClusterNode {
            id: NodeId::new("a").expect("id"),
            raft_id: 1,
            name: "a".to_owned(),
            control_addr: "a:9301".to_owned(),
            data_addr: "a:9300".to_owned(),
            http_addr: "a:9200".to_owned(),
            roles: vec!["cluster_manager".to_owned(), "data".to_owned()],
            version: "1".to_owned(),
            attributes: Default::default(),
            present: true,
            placement_version: 1,
            process_id: String::new(),
        };
        let discovered = BTreeMap::from([
            (1, QuorixRaftNode::new(1, "a:9300", "a:9301")),
            (2, QuorixRaftNode::new(2, "b:9300", "b:9301")),
            (3, QuorixRaftNode::new(3, "c:9300", "c:9301")),
        ]);
        let solo = founding_members(&me, discovered.clone(), true);
        assert_eq!(solo.keys().copied().collect::<Vec<_>>(), vec![1]);
        let all = founding_members(&me, discovered, false);
        assert_eq!(all.keys().copied().collect::<Vec<_>>(), vec![1, 2, 3]);
    }
}
