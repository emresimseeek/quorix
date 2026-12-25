//! Tier-1 deterministic 5-node Cluster Manager / metadata OpenRaft DST harness.
//!
//! The seed simulation is a virtual-tick Raft state machine with durable WAL recovery backed
//! by [`SimStorageIo`], deterministic [`SimRng`] fault schedules, and real
//! [`ClusterStateDelta`] / [`CanonicalPutMappingDelta`] commands. Every decision that affects
//! execution is derived from the seed and a simulated clock/tick counter; no wall-clock time or
//! operating-system RNG is consulted.

use std::collections::{BTreeMap, BTreeSet};
use std::future::Future;
use std::path::{Path, PathBuf};
use std::pin::pin;
use std::task::{Context, Poll, Waker};

use quorix_common::{
    ClusterStateDelta, FieldMapping, FieldType, IndexMapping, IndexSettings, IndexUuid,
    PutMappingDelta, QuorixRng, SimRng,
};
use quorix_raft::{CanonicalPutMappingDelta, DocMappingGroup, FieldMappingEntry};
use quorix_storage::{
    AlignedBuf, OpenFlags, PAGE_SIZE, RandomReadWrite, SimStorageIo, StorageIo, SyncMode,
};
use serde::{Deserialize, Serialize};

/// Environment variable that pins the DST seed for bit-identical reproduction.
pub const QUORIX_DST_SEED_ENV: &str = "QUORIX_DST_SEED";

const NODE_IDS: [u64; 5] = [1, 2, 3, 4, 5];
const INITIAL_VOTERS: [u64; 3] = [1, 2, 3];
const MEMBERSHIP_CATCHUP_LAG: u64 = 2;
const BASE_INDEX_NAME: &str = "idx-base";
const BASE_INDEX_PROPOSAL_ID: u64 = 1;
const DST_WAL_MAGIC: [u8; 4] = *b"QDGW";

/// Configuration for a single-seed or batched 5-node Raft DST run.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RaftDstConfig {
    /// Minimum number of virtual ticks to execute. Fault plans may extend the run slightly.
    pub ticks: u64,
    /// Cluster name embedded in simulated metadata operations.
    pub cluster_name: String,
    /// Enables randomized partition, crash, and torn-WAL fault injection.
    pub enable_faults: bool,
    /// Maximum number of nodes that may be crashed simultaneously.
    pub max_concurrent_crashes: usize,
    /// Enables concurrent `ClusterStateDelta` and `CanonicalPutMappingDelta` proposals.
    pub proposals_enabled: bool,
}

impl Default for RaftDstConfig {
    fn default() -> Self {
        Self {
            ticks: 64,
            cluster_name: "quorix-raft-dst".to_owned(),
            enable_faults: true,
            max_concurrent_crashes: 2,
            proposals_enabled: true,
        }
    }
}

/// Fault/topology action recorded in the deterministic schedule trace.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum DstFaultKind {
    /// Symmetric partition isolating a group of nodes from the rest.
    SymmetricPartition,
    /// One-way partition blocking traffic from the isolated group to the rest.
    AsymmetricPartition,
    /// Removes all active network partitions.
    Heal,
    /// Simultaneously crashes one or more nodes.
    Crash,
    /// Power-loss recovery drops the unflushed/torn WAL tail on a crashed node.
    TornWalReset,
    /// Restarts a previously crashed node after durable WAL recovery.
    Restart,
    /// Proposes adding a learner through consensus.
    AddLearner,
    /// Proposes promoting a caught-up learner to voter through consensus.
    PromoteVoter,
}

/// One deterministic fault-schedule trace record.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct DstFaultEvent {
    /// Virtual tick at which the event was applied.
    pub tick: u64,
    /// Event category.
    pub kind: DstFaultKind,
    /// Node identifiers participating in the event (sorted).
    pub nodes: Vec<u64>,
    /// Deterministic detail value (bitmask, torn-tail length, or leader id).
    pub detail: u64,
}

/// Result of running one deterministic 5-node Raft DST seed.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct RaftDstReport {
    /// Seed that produced this report.
    pub seed: u64,
    /// Final converged `ClusterState` digest shared by all active nodes.
    pub state_digest: u64,
    /// Per-node final state digests.
    pub node_state_digests: BTreeMap<u64, u64>,
    /// Ordered fault-schedule trace.
    pub fault_trace: Vec<DstFaultEvent>,
    /// 64-bit digest of the fault-schedule trace.
    pub fault_trace_digest: u64,
    /// Historical term -> leader mapping recorded whenever a node becomes leader.
    pub term_leaders: BTreeMap<u64, u64>,
    /// Number of acknowledged `ClusterStateDelta` / `CanonicalPutMappingDelta` proposals.
    pub acknowledged_proposals: usize,
    /// Number of committed log entries observed at the final converged state.
    pub committed_entries: u64,
    /// Election-safety violations detected (must be `0`).
    pub election_safety_violations: usize,
    /// Acknowledged proposals lost by any active node (must be `0`).
    pub lost_acknowledged_writes: usize,
    /// Number of active nodes sharing the converged digest (`5` for a clean seed).
    pub converged_nodes: usize,
    /// Final voter set on the converged cluster.
    pub final_voters: Vec<u64>,
    /// Virtual ticks executed (including post-fault convergence ticks).
    pub ticks_executed: u64,
    /// Number of crashed nodes whose torn WAL tail was recovered via `SimStorageIo`.
    pub torn_tail_recoveries: usize,
    /// Number of fault-schedule events executed.
    pub fault_count: usize,
}

/// Aggregated result of a sequential multi-seed Raft DST batch.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RaftDstBatchReport {
    /// First seed in the batch.
    pub start_seed: u64,
    /// Number of seeds executed.
    pub seed_count: u64,
    /// Final state digest for each seed, in seed order.
    pub state_digests: Vec<u64>,
    /// Fault-trace digest for each seed, in seed order.
    pub fault_trace_digests: Vec<u64>,
    /// Sum of acknowledged proposals across all seeds.
    pub total_acknowledged_proposals: u64,
    /// Sum of election-safety violations across all seeds (must be `0`).
    pub election_safety_violations: u64,
    /// Sum of lost acknowledged writes across all seeds (must be `0`).
    pub lost_acknowledged_writes: u64,
    /// Number of seeds where all five nodes converged.
    pub converged_seeds: u64,
    /// Sum of torn-WAL recoveries executed across all seeds.
    pub total_torn_tail_recoveries: u64,
    /// Stable digest over the batch's seed results.
    pub batch_digest: u64,
}

/// Parses a `--seed <N>` (or `--seed=<N>`) CLI argument, falling back to [`QUORIX_DST_SEED_ENV`].
#[must_use]
pub fn parse_seed_arg<I, S>(args: I) -> Option<u64>
where
    I: IntoIterator<Item = S>,
    S: AsRef<str>,
{
    let args: Vec<String> = args
        .into_iter()
        .map(|arg| arg.as_ref().to_owned())
        .collect();
    let mut index = 0usize;
    while index < args.len() {
        let arg = &args[index];
        if arg == "--seed" {
            if let Some(raw) = args.get(index + 1)
                && let Ok(seed) = raw.trim().parse::<u64>()
            {
                return Some(seed);
            }
        } else if let Some(raw) = arg.strip_prefix("--seed=")
            && let Ok(seed) = raw.trim().parse::<u64>()
        {
            return Some(seed);
        }
        index += 1;
    }
    std::env::var(QUORIX_DST_SEED_ENV)
        .ok()
        .and_then(|raw| raw.trim().parse::<u64>().ok())
}

/// Runs a single deterministic 5-node Raft DST seed.
///
/// # Panics
///
/// Panics with the seed and tick when election safety is violated, an acknowledged proposal is
/// lost, or the cluster does not converge after all partitions have healed.
#[must_use]
pub fn run_raft_dst_seed(seed: u64, config: &RaftDstConfig) -> RaftDstReport {
    let simulator = Simulator::new(seed, config.clone());
    simulator.run()
}

/// Runs a sequential batch of deterministic 5-node Raft DST seeds.
///
/// # Panics
///
/// Panics with the failing seed and tick when any seed violates an invariant.
#[must_use]
pub fn run_raft_dst_seeds(
    start_seed: u64,
    count: u64,
    config: &RaftDstConfig,
) -> RaftDstBatchReport {
    let mut state_digests = Vec::with_capacity(usize::try_from(count).unwrap_or(0));
    let mut fault_trace_digests = Vec::with_capacity(state_digests.capacity());
    let mut total_acknowledged_proposals = 0u64;
    let mut total_torn_tail_recoveries = 0u64;
    let mut converged_seeds = 0u64;
    let mut election_safety_violations = 0u64;
    let mut lost_acknowledged_writes = 0u64;

    for offset in 0..count {
        let seed = start_seed.wrapping_add(offset);
        let report = run_raft_dst_seed(seed, config);
        state_digests.push(report.state_digest);
        fault_trace_digests.push(report.fault_trace_digest);
        total_acknowledged_proposals =
            total_acknowledged_proposals.saturating_add(report.acknowledged_proposals as u64);
        total_torn_tail_recoveries =
            total_torn_tail_recoveries.saturating_add(report.torn_tail_recoveries as u64);
        election_safety_violations =
            election_safety_violations.saturating_add(report.election_safety_violations as u64);
        lost_acknowledged_writes =
            lost_acknowledged_writes.saturating_add(report.lost_acknowledged_writes as u64);
        if report.converged_nodes == NODE_IDS.len() {
            converged_seeds = converged_seeds.saturating_add(1);
        }
    }

    let mut batch_digest = fnv1a_init();
    fnv_u64(&mut batch_digest, start_seed);
    fnv_u64(&mut batch_digest, count);
    for (&state_digest, &trace_digest) in state_digests.iter().zip(&fault_trace_digests) {
        fnv_u64(&mut batch_digest, state_digest);
        fnv_u64(&mut batch_digest, trace_digest);
    }

    RaftDstBatchReport {
        start_seed,
        seed_count: count,
        state_digests,
        fault_trace_digests,
        total_acknowledged_proposals,
        election_safety_violations,
        lost_acknowledged_writes,
        converged_seeds,
        total_torn_tail_recoveries,
        batch_digest,
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Role {
    Follower,
    Candidate,
    Leader,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
enum SimCommand {
    Noop,
    AddLearner {
        node: u64,
    },
    PromoteVoter {
        node: u64,
    },
    ClusterDelta {
        proposal_id: u64,
        delta: Box<ClusterStateDelta>,
    },
    MappingDelta {
        proposal_id: u64,
        delta: CanonicalPutMappingDelta,
    },
}

impl SimCommand {
    fn is_acknowledged_proposal(&self) -> bool {
        matches!(self, Self::ClusterDelta { .. } | Self::MappingDelta { .. })
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
struct LogEntry {
    index: u64,
    term: u64,
    command: SimCommand,
    proposal_id: Option<u64>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct SimState {
    state_version: u64,
    cluster_version: u32,
    security_epoch: u64,
    index_count: usize,
    mapping_version: u64,
    index_names: BTreeSet<String>,
    fields: BTreeSet<String>,
    applied_proposals: BTreeSet<u64>,
}

impl SimState {
    fn new() -> Self {
        Self {
            state_version: 0,
            cluster_version: 1,
            security_epoch: 0,
            index_count: 0,
            mapping_version: 0,
            index_names: BTreeSet::new(),
            fields: BTreeSet::new(),
            applied_proposals: BTreeSet::new(),
        }
    }

    fn apply(&mut self, command: &SimCommand) {
        match command {
            SimCommand::Noop | SimCommand::AddLearner { .. } | SimCommand::PromoteVoter { .. } => {}
            SimCommand::ClusterDelta { proposal_id, delta } => {
                match delta.as_ref() {
                    ClusterStateDelta::CreateIndex { name, .. } => {
                        self.index_count = self.index_count.saturating_add(1);
                        self.index_names.insert(name.clone());
                    }
                    ClusterStateDelta::AdvanceSecurityEpoch { new_epoch } => {
                        self.security_epoch =
                            new_epoch.unwrap_or_else(|| self.security_epoch.saturating_add(1));
                    }
                    ClusterStateDelta::PutMappingDelta(put) => {
                        for group in &put.groups {
                            self.mapping_version = self.mapping_version.saturating_add(1);
                            for field in &group.fields {
                                self.fields
                                    .insert(format!("cluster:{}:{}", put.index_uuid, field.name));
                            }
                        }
                    }
                    _ => {}
                }
                self.state_version = self.state_version.saturating_add(1);
                self.applied_proposals.insert(*proposal_id);
            }
            SimCommand::MappingDelta { proposal_id, delta } => {
                for group in &delta.groups {
                    self.mapping_version = self.mapping_version.saturating_add(1);
                    for field in &group.fields {
                        self.fields
                            .insert(format!("{}:{}", delta.index_name, field.field_name));
                    }
                }
                self.state_version = self.state_version.saturating_add(1);
                self.applied_proposals.insert(*proposal_id);
            }
        }
    }

    fn digest(&self) -> u64 {
        let mut hasher = fnv1a_init();
        fnv_bytes(&mut hasher, b"quorix-raft-dst-state-v1");
        fnv_u64(&mut hasher, self.state_version);
        fnv_u64(&mut hasher, u64::from(self.cluster_version));
        fnv_u64(&mut hasher, self.security_epoch);
        fnv_u64(&mut hasher, self.index_count as u64);
        fnv_u64(&mut hasher, self.mapping_version);
        for name in &self.index_names {
            fnv_bytes(&mut hasher, name.as_bytes());
            fnv_u64(&mut hasher, 0);
        }
        for field in &self.fields {
            fnv_bytes(&mut hasher, field.as_bytes());
            fnv_u64(&mut hasher, 1);
        }
        for proposal_id in &self.applied_proposals {
            fnv_u64(&mut hasher, *proposal_id);
        }
        hasher
    }
}

#[derive(Debug)]
struct VirtualNode {
    id: u64,
    storage: SimStorageIo,
    dir: PathBuf,
    alive: bool,
    term: u64,
    voted_for: Option<u64>,
    role: Role,
    leader_id: Option<u64>,
    log: Vec<LogEntry>,
    commit_index: u64,
    last_applied: u64,
    state: SimState,
    voters: BTreeSet<u64>,
    learners: BTreeSet<u64>,
    election_deadline: u64,
    votes_received: BTreeSet<u64>,
    next_index: BTreeMap<u64, u64>,
    match_index: BTreeMap<u64, u64>,
    pending_membership: Option<(BTreeSet<u64>, BTreeSet<u64>)>,
}

impl VirtualNode {
    fn new(id: u64, bootstrap_tick: u64, rng: &mut SimRng) -> Self {
        let storage = SimStorageIo::new();
        let dir = PathBuf::from(format!("/raft-dst-node-{id}"));
        storage
            .create_dir_all(&dir)
            .expect("create simulated DST node directory");
        let (role, voted_for) = if id == 1 {
            (Role::Leader, Some(1))
        } else {
            (Role::Follower, Some(1))
        };
        Self {
            id,
            storage,
            dir,
            alive: true,
            term: 1,
            voted_for,
            role,
            leader_id: Some(1),
            log: Vec::new(),
            commit_index: 0,
            last_applied: 0,
            state: SimState::new(),
            voters: INITIAL_VOTERS.iter().copied().collect(),
            learners: BTreeSet::new(),
            election_deadline: next_election_deadline(bootstrap_tick, rng),
            votes_received: BTreeSet::new(),
            next_index: BTreeMap::new(),
            match_index: BTreeMap::new(),
            pending_membership: None,
        }
    }

    fn last_log_index(&self) -> u64 {
        self.log.len() as u64
    }

    fn last_log_term(&self) -> u64 {
        self.log.last().map_or(0, |entry| entry.term)
    }

    fn log_term_at(&self, index: u64) -> Option<u64> {
        if index == 0 {
            Some(0)
        } else {
            self.log
                .get(usize::try_from(index - 1).unwrap_or(usize::MAX))
                .map(|entry| entry.term)
        }
    }
}

fn next_election_deadline(tick: u64, rng: &mut SimRng) -> u64 {
    tick.saturating_add(3).saturating_add(rng.gen_range_u64(4))
}

#[derive(Debug, Clone)]
struct PartitionFault {
    index: u64,
    start_tick: u64,
    heal_tick: u64,
    symmetric: bool,
}

#[derive(Debug, Clone)]
struct CrashFault {
    start_tick: u64,
    restart_tick: u64,
    crash_count: usize,
    crash_seed: u64,
}

#[derive(Debug, Clone)]
struct FaultPlan {
    partitions: Vec<PartitionFault>,
    crash: Option<CrashFault>,
    end_tick: u64,
    proposal_stop_tick: u64,
}

fn build_fault_plan(seed: u64, config: &RaftDstConfig) -> FaultPlan {
    if !config.enable_faults {
        let end_tick = config.ticks.max(1);
        return FaultPlan {
            partitions: Vec::new(),
            crash: None,
            end_tick,
            proposal_stop_tick: end_tick.saturating_sub(8),
        };
    }

    let mut rng = SimRng::from_seed(seed ^ 0xA5A5_5A5A_F0F0_0F0F);
    let part1_start = 12 + rng.gen_range_u64(3);
    let part1_duration = 8 + rng.gen_range_u64(2);
    let part1_heal = part1_start + part1_duration;
    let part1_symmetric = rng.gen_range_u64(2) == 0;

    let crash_start = part1_heal + 4 + rng.gen_range_u64(2);
    let restart_tick = crash_start + 2 + rng.gen_range_u64(2);
    let max_crashes = config.max_concurrent_crashes.clamp(1, 2);
    let crash_count = if max_crashes == 1 || rng.gen_range_u64(4) == 0 {
        1
    } else {
        2
    };
    let crash_seed = rng.next_u64();

    let part2_start = restart_tick + 4 + rng.gen_range_u64(2);
    let part2_duration = 8 + rng.gen_range_u64(2);
    let part2_heal = part2_start + part2_duration;

    let end_tick = config.ticks.max(part2_heal + 20);
    let proposal_stop_tick = end_tick.saturating_sub(9);

    FaultPlan {
        partitions: vec![
            PartitionFault {
                index: 1,
                start_tick: part1_start,
                heal_tick: part1_heal,
                symmetric: part1_symmetric,
            },
            PartitionFault {
                index: 2,
                start_tick: part2_start,
                heal_tick: part2_heal,
                symmetric: !part1_symmetric,
            },
        ],
        crash: Some(CrashFault {
            start_tick: crash_start,
            restart_tick,
            crash_count,
            crash_seed,
        }),
        end_tick,
        proposal_stop_tick,
    }
}

#[derive(Debug)]
struct Simulator {
    seed: u64,
    config: RaftDstConfig,
    rng: SimRng,
    tick: u64,
    nodes: BTreeMap<u64, VirtualNode>,
    blocked: BTreeSet<(u64, u64)>,
    term_leaders: BTreeMap<u64, u64>,
    fault_trace: Vec<DstFaultEvent>,
    acknowledged: BTreeMap<u64, ()>,
    next_proposal_id: u64,
    base_index_proposed: bool,
    membership_queue: Vec<u64>,
    fault_plan: FaultPlan,
    pending_restart: Option<(u64, Vec<u64>)>,
    seen_applied: BTreeMap<u64, BTreeSet<u64>>,
    torn_tail_recoveries: usize,
    election_safety_violations: usize,
    lost_acknowledged_writes: usize,
}

impl Simulator {
    fn new(seed: u64, config: RaftDstConfig) -> Self {
        let fault_plan = build_fault_plan(seed, &config);
        let mut rng = SimRng::from_seed(seed ^ 0x9E37_79B9_7F4A_7C15);
        let mut nodes = BTreeMap::new();
        for id in NODE_IDS {
            nodes.insert(id, VirtualNode::new(id, 0, &mut rng));
        }
        let mut membership_queue = vec![4, 5];
        if rng.gen_range_u64(2) == 0 {
            membership_queue.reverse();
        }
        let mut term_leaders = BTreeMap::new();
        term_leaders.insert(1, 1);
        Self {
            seed,
            config,
            rng,
            tick: 0,
            nodes,
            blocked: BTreeSet::new(),
            term_leaders,
            fault_trace: Vec::new(),
            acknowledged: BTreeMap::new(),
            next_proposal_id: 1,
            base_index_proposed: false,
            membership_queue,
            fault_plan,
            pending_restart: None,
            seen_applied: BTreeMap::new(),
            torn_tail_recoveries: 0,
            election_safety_violations: 0,
            lost_acknowledged_writes: 0,
        }
    }

    fn run(mut self) -> RaftDstReport {
        for tick in 0..self.fault_plan.end_tick {
            self.tick = tick;
            self.apply_scheduled_faults(tick);
            self.drive_membership(tick);
            self.generate_proposals(tick);
            self.run_elections(tick);
            self.run_replication(tick);
            self.check_tick_invariants(tick);
        }
        self.finish()
    }

    fn push_event(&mut self, kind: DstFaultKind, nodes: Vec<u64>, detail: u64) {
        self.fault_trace.push(DstFaultEvent {
            tick: self.tick,
            kind,
            nodes,
            detail,
        });
    }

    fn record_term_leader(&mut self, term: u64, leader: u64, tick: u64) {
        if let Some(&existing) = self.term_leaders.get(&term) {
            if existing != leader {
                self.election_safety_violations = self.election_safety_violations.saturating_add(1);
                panic!(
                    "seed {} tick {}: election safety violated in term {}: node {} and node {} both claimed leadership",
                    self.seed, tick, term, existing, leader
                );
            }
        } else {
            self.term_leaders.insert(term, leader);
        }
    }

    fn apply_scheduled_faults(&mut self, tick: u64) {
        let partitions = self.fault_plan.partitions.clone();
        for partition in &partitions {
            if partition.start_tick == tick {
                self.install_partition(partition);
            } else if partition.heal_tick == tick {
                self.heal_partition(partition);
            }
        }

        if let Some(crash) = self.fault_plan.crash.clone() {
            if crash.start_tick == tick {
                self.crash_nodes(&crash);
            }
            if crash.restart_tick == tick {
                self.restart_pending_nodes(tick);
            }
        }
    }

    fn install_partition(&mut self, partition: &PartitionFault) {
        let alive: Vec<u64> = self
            .nodes
            .values()
            .filter(|node| node.alive)
            .map(|node| node.id)
            .collect();
        let leader = self
            .nodes
            .values()
            .filter(|node| node.alive && node.role == Role::Leader)
            .max_by_key(|node| (node.term, node.id))
            .map(|node| node.id);
        let Some(leader) = leader else {
            self.push_event(
                if partition.symmetric {
                    DstFaultKind::SymmetricPartition
                } else {
                    DstFaultKind::AsymmetricPartition
                },
                Vec::new(),
                partition.index,
            );
            return;
        };
        let candidates: Vec<u64> = alive.iter().copied().filter(|id| *id != leader).collect();
        if candidates.is_empty() {
            return;
        }
        let companion = candidates[self.rng.gen_range_u64(candidates.len() as u64) as usize];
        let mut group = vec![leader, companion];
        group.sort_unstable();
        let rest: Vec<u64> = alive
            .iter()
            .copied()
            .filter(|id| !group.contains(id))
            .collect();
        if rest.is_empty() {
            return;
        }

        if partition.symmetric {
            for &a in &group {
                for &b in &rest {
                    self.blocked.insert((a, b));
                    self.blocked.insert((b, a));
                }
            }
        } else {
            // Asymmetric partition: the isolated minority cannot send to the majority, while
            // the majority can still send vote/election traffic back to the minority.
            for &a in &group {
                for &b in &rest {
                    self.blocked.insert((a, b));
                }
            }
        }
        let mut detail = partition.index;
        for &id in &rest {
            detail |= 1u64 << (id.saturating_sub(1));
        }
        self.push_event(
            if partition.symmetric {
                DstFaultKind::SymmetricPartition
            } else {
                DstFaultKind::AsymmetricPartition
            },
            group,
            detail,
        );
    }

    fn heal_partition(&mut self, partition: &PartitionFault) {
        let removed = self.blocked.len() as u64;
        self.blocked.clear();
        self.push_event(DstFaultKind::Heal, Vec::new(), removed ^ partition.index);
    }

    fn crash_nodes(&mut self, crash: &CrashFault) {
        let alive: Vec<u64> = self
            .nodes
            .values()
            .filter(|node| node.alive)
            .map(|node| node.id)
            .collect();
        let crash_count = crash
            .crash_count
            .min(self.config.max_concurrent_crashes)
            .min(alive.len().saturating_sub(3));
        if crash_count == 0 {
            return;
        }
        let mut pool = alive;
        for i in 0..crash_count {
            let remaining = pool.len() - i;
            let pick = i + self.rng.gen_range_u64(remaining as u64) as usize;
            pool.swap(i, pick);
        }
        let mut crashed = pool[..crash_count].to_vec();
        crashed.sort_unstable();
        self.push_event(DstFaultKind::Crash, crashed.clone(), crash.crash_seed);

        for (offset, id) in crashed.iter().copied().enumerate() {
            let crash_seed = crash
                .crash_seed
                .wrapping_add(id.wrapping_mul(0x9E37_79B9))
                .wrapping_add(offset as u64);
            let torn_bytes = self.perform_power_loss_reset(id, crash_seed);
            self.push_event(DstFaultKind::TornWalReset, vec![id], torn_bytes as u64);
        }
        self.pending_restart = Some((crash.restart_tick, crashed));
    }

    fn restart_pending_nodes(&mut self, tick: u64) {
        let Some((restart_tick, nodes)) = self.pending_restart.take() else {
            return;
        };
        if restart_tick != tick {
            self.pending_restart = Some((restart_tick, nodes));
            return;
        }
        let deadline = next_election_deadline(tick, &mut self.rng);
        let mut restarted = Vec::with_capacity(nodes.len());
        for id in nodes {
            let Some(node) = self.nodes.get_mut(&id) else {
                continue;
            };
            if node.alive {
                continue;
            }
            node.alive = true;
            node.role = Role::Follower;
            node.leader_id = None;
            node.votes_received.clear();
            node.next_index.clear();
            node.match_index.clear();
            node.pending_membership = None;
            node.election_deadline = deadline;
            restarted.push(id);
        }
        restarted.sort_unstable();
        if !restarted.is_empty() {
            self.push_event(DstFaultKind::Restart, restarted, tick);
        }
    }

    fn perform_power_loss_reset(&mut self, node_id: u64, crash_seed: u64) -> usize {
        let Some(node) = self.nodes.get_mut(&node_id) else {
            return 0;
        };
        node.alive = false;
        node.role = Role::Follower;
        node.leader_id = None;
        node.votes_received.clear();
        node.next_index.clear();
        node.match_index.clear();
        node.pending_membership = None;

        let committed_count = usize::try_from(node.commit_index).unwrap_or(usize::MAX);
        let committed_entries: Vec<LogEntry> =
            node.log[..committed_count.min(node.log.len())].to_vec();
        let path = node.dir.join("raft_log.bin");
        let mut bytes = Vec::new();
        for entry in &committed_entries {
            let payload = encode_wal_entry(entry);
            bytes.extend_from_slice(&encode_dst_wal_frame(&payload));
        }
        let torn = build_torn_tail(crash_seed, node_id, node.log.get(committed_count));
        let torn_len = torn.len();
        bytes.extend_from_slice(&torn);
        wal_write_sync(&node.storage, &path, &bytes);
        let _report = node.storage.simulate_power_loss(crash_seed);
        let durable = node.storage.snapshot_durable_files();
        let recovered_bytes = durable.get(&path).unwrap_or_else(|| {
            panic!("seed {}: missing durable WAL for node {node_id}", self.seed)
        });
        let frames = decode_dst_wal_frames(recovered_bytes);
        let recovered_entries: Vec<LogEntry> = frames
            .into_iter()
            .map(|frame| decode_wal_entry(&frame).expect("decode DST WAL entry"))
            .collect();
        assert_eq!(
            recovered_entries, committed_entries,
            "seed {}: durable WAL recovery mismatch on node {node_id}",
            self.seed
        );

        let mut state = SimState::new();
        let mut voters: BTreeSet<u64> = INITIAL_VOTERS.iter().copied().collect();
        let mut learners = BTreeSet::new();
        for entry in &recovered_entries {
            state.apply(&entry.command);
            apply_membership_command(&mut voters, &mut learners, &entry.command);
        }
        node.log = recovered_entries;
        node.last_applied = node.commit_index;
        node.state = state;
        node.voters = voters;
        node.learners = learners;
        self.torn_tail_recoveries = self.torn_tail_recoveries.saturating_add(1);
        torn_len
    }

    fn has_active_fault(&self, tick: u64) -> bool {
        if self.pending_restart.is_some() || !self.blocked.is_empty() {
            return true;
        }
        if self
            .fault_plan
            .partitions
            .iter()
            .any(|part| tick >= part.start_tick && tick < part.heal_tick)
        {
            return true;
        }
        self.fault_plan
            .crash
            .as_ref()
            .is_some_and(|crash| tick >= crash.start_tick && tick < crash.restart_tick)
    }

    fn drive_membership(&mut self, tick: u64) {
        if tick > self.fault_plan.proposal_stop_tick.saturating_sub(20)
            || self.has_active_fault(tick)
        {
            return;
        }
        if self.membership_queue.is_empty() {
            return;
        }
        let Some(leader_id) = self.healthy_leader_id() else {
            return;
        };
        let target = self.membership_queue[0];
        let Some(leader) = self.nodes.get(&leader_id) else {
            return;
        };
        if leader.pending_membership.is_some() {
            return;
        }
        if leader.voters.contains(&target) {
            self.membership_queue.remove(0);
            return;
        }
        if leader.learners.contains(&target) {
            let matched = leader.match_index.get(&target).copied().unwrap_or(0);
            let lag = leader.last_log_index().saturating_sub(matched);
            if lag > MEMBERSHIP_CATCHUP_LAG {
                return;
            }
            let old_voters = leader.voters.clone();
            let mut new_voters = old_voters.clone();
            new_voters.insert(target);
            let term = leader.term;
            let index = leader.last_log_index() + 1;
            let entry = LogEntry {
                index,
                term,
                command: SimCommand::PromoteVoter { node: target },
                proposal_id: None,
            };
            if let Some(leader) = self.nodes.get_mut(&leader_id) {
                leader.log.push(entry);
                leader.pending_membership = Some((old_voters, new_voters));
            }
            self.push_event(DstFaultKind::PromoteVoter, vec![target], leader_id);
        } else {
            let term = leader.term;
            let index = leader.last_log_index() + 1;
            let entry = LogEntry {
                index,
                term,
                command: SimCommand::AddLearner { node: target },
                proposal_id: None,
            };
            if let Some(leader) = self.nodes.get_mut(&leader_id) {
                leader.log.push(entry);
            }
            self.push_event(DstFaultKind::AddLearner, vec![target], leader_id);
        }
    }

    fn healthy_leader_id(&self) -> Option<u64> {
        let leaders: Vec<&VirtualNode> = self
            .nodes
            .values()
            .filter(|node| node.alive && node.role == Role::Leader)
            .collect();
        if leaders.len() == 1 {
            Some(leaders[0].id)
        } else {
            leaders
                .into_iter()
                .max_by_key(|node| (node.term, node.id))
                .map(|node| node.id)
        }
    }

    fn can_send(&self, from: u64, to: u64) -> bool {
        if from == to {
            return false;
        }
        if self.nodes.get(&from).is_some_and(|node| !node.alive) {
            return false;
        }
        if self.nodes.get(&to).is_some_and(|node| !node.alive) {
            return false;
        }
        !self.blocked.contains(&(from, to))
    }

    fn generate_proposals(&mut self, tick: u64) {
        if !self.config.proposals_enabled {
            return;
        }
        if !self.base_index_proposed {
            self.base_index_proposed = true;
            let proposal_id = BASE_INDEX_PROPOSAL_ID;
            self.next_proposal_id = BASE_INDEX_PROPOSAL_ID + 1;
            let command = create_base_index_command(proposal_id);
            self.append_client_command(1, command, tick);
            return;
        }
        if tick > self.fault_plan.proposal_stop_tick
            || !self.acknowledged.contains_key(&BASE_INDEX_PROPOSAL_ID)
        {
            return;
        }
        let roll = self.rng.gen_range_u64(100);
        if roll >= 26 {
            return;
        }

        let mut leader_ids: Vec<(u64, u64)> = self
            .nodes
            .values()
            .filter(|node| node.alive && node.role == Role::Leader)
            .map(|node| (node.term, node.id))
            .collect();
        if leader_ids.is_empty() {
            return;
        }
        leader_ids.sort_unstable();
        let chosen = if leader_ids.len() > 1 && self.rng.gen_range_u64(4) == 0 {
            leader_ids[0].1
        } else {
            leader_ids[leader_ids.len() - 1].1
        };

        let concurrent = self.rng.gen_range_u64(2) == 0;
        let first_kind = self.rng.gen_range_u64(2);
        let mut commands = Vec::new();
        if concurrent {
            commands.push(self.build_cluster_delta_command());
            commands.push(self.build_mapping_delta_command());
        } else if first_kind == 0 {
            commands.push(self.build_cluster_delta_command());
        } else {
            commands.push(self.build_mapping_delta_command());
        }
        for command in commands {
            self.append_client_command(chosen, command, tick);
        }
    }

    fn next_proposal_id(&mut self) -> u64 {
        let id = self.next_proposal_id;
        self.next_proposal_id = self.next_proposal_id.saturating_add(1);
        id
    }

    fn build_cluster_delta_command(&mut self) -> SimCommand {
        let proposal_id = self.next_proposal_id();
        let choice = self.rng.gen_range_u64(3);
        let delta = match choice {
            0 => ClusterStateDelta::AdvanceSecurityEpoch { new_epoch: None },
            1 => ClusterStateDelta::CreateIndex {
                uuid: uuid_from_u64(0x1000_0000 + proposal_id),
                name: format!("idx-{proposal_id}"),
                settings: IndexSettings::default(),
                mapping: IndexMapping::default(),
                shards: Vec::new(),
                primary_terms: Vec::new(),
            },
            _ => ClusterStateDelta::PutMappingDelta(PutMappingDelta::new(
                uuid_from_u64(1),
                vec![quorix_common::DocMappingGroup::new(
                    0,
                    vec![FieldMapping::new(
                        format!("cf-{proposal_id}"),
                        FieldType::Keyword,
                    )],
                )],
            )),
        };
        SimCommand::ClusterDelta {
            proposal_id,
            delta: Box::new(delta),
        }
    }

    fn build_mapping_delta_command(&mut self) -> SimCommand {
        let proposal_id = self.next_proposal_id();
        let field_type = if proposal_id.is_multiple_of(2) {
            "keyword"
        } else {
            "long"
        };
        let group = DocMappingGroup::new(
            format!("doc-{proposal_id}"),
            0,
            vec![FieldMappingEntry::new(
                format!("mf-{proposal_id}"),
                field_type,
            )],
        )
        .expect("valid canonical doc mapping group");
        let delta = CanonicalPutMappingDelta::new(BASE_INDEX_NAME, vec![group])
            .expect("valid canonical put mapping delta");
        SimCommand::MappingDelta { proposal_id, delta }
    }

    fn append_client_command(&mut self, leader_id: u64, command: SimCommand, tick: u64) {
        let proposal_id = match &command {
            SimCommand::ClusterDelta { proposal_id, .. }
            | SimCommand::MappingDelta { proposal_id, .. } => Some(*proposal_id),
            _ => None,
        };
        let Some(leader) = self.nodes.get_mut(&leader_id) else {
            return;
        };
        if !leader.alive || leader.role != Role::Leader {
            return;
        }
        let index = leader.last_log_index() + 1;
        let term = leader.term;
        let entry = LogEntry {
            index,
            term,
            command,
            proposal_id,
        };
        leader.log.push(entry);
        let _ = tick;
    }

    fn run_elections(&mut self, tick: u64) {
        let eligible: Vec<u64> = self
            .nodes
            .values()
            .filter(|node| {
                node.alive
                    && node.role != Role::Leader
                    && tick >= node.election_deadline
                    && node.voters.contains(&node.id)
            })
            .map(|node| node.id)
            .collect();

        for node_id in eligible {
            let still_eligible = self.nodes.get(&node_id).is_some_and(|node| {
                node.alive
                    && node.role != Role::Leader
                    && tick >= node.election_deadline
                    && node.voters.contains(&node.id)
            });
            if still_eligible {
                self.start_election(node_id, tick);
            }
        }
    }

    fn start_election(&mut self, node_id: u64, tick: u64) {
        let Some(mut candidate) = self.nodes.remove(&node_id) else {
            return;
        };
        candidate.term = candidate.term.saturating_add(1);
        candidate.voted_for = Some(node_id);
        candidate.role = Role::Candidate;
        candidate.leader_id = None;
        candidate.votes_received.clear();
        candidate.votes_received.insert(node_id);
        candidate.pending_membership = None;
        candidate.next_index.clear();
        candidate.match_index.clear();
        candidate.election_deadline = next_election_deadline(tick, &mut self.rng);
        let term = candidate.term;
        let last_term = candidate.last_log_term();
        let last_index = candidate.last_log_index();
        let voters = candidate.voters.clone();

        for peer_id in voters.iter().copied().collect::<Vec<_>>() {
            if peer_id == node_id || !self.can_send(node_id, peer_id) {
                continue;
            }
            let granted =
                self.handle_request_vote(peer_id, node_id, term, last_term, last_index, tick);
            if granted && self.can_send(peer_id, node_id) {
                candidate.votes_received.insert(peer_id);
            }
        }

        let majority = quorum_size(voters.len());
        if candidate.votes_received.len() >= majority {
            candidate.role = Role::Leader;
            candidate.leader_id = Some(node_id);
            candidate.votes_received.clear();
            candidate.pending_membership = None;
            candidate.next_index.clear();
            candidate.match_index.clear();
            candidate.election_deadline = u64::MAX;
            self.record_term_leader(term, node_id, tick);
            let noop_index = candidate.last_log_index() + 1;
            candidate.log.push(LogEntry {
                index: noop_index,
                term,
                command: SimCommand::Noop,
                proposal_id: None,
            });
        }
        self.nodes.insert(node_id, candidate);
    }

    fn handle_request_vote(
        &mut self,
        peer_id: u64,
        candidate_id: u64,
        candidate_term: u64,
        candidate_last_term: u64,
        candidate_last_index: u64,
        tick: u64,
    ) -> bool {
        let new_deadline = next_election_deadline(tick, &mut self.rng);
        let Some(peer) = self.nodes.get_mut(&peer_id) else {
            return false;
        };
        if !peer.alive {
            return false;
        }
        if candidate_term < peer.term {
            return false;
        }
        if candidate_term > peer.term {
            peer.term = candidate_term;
            peer.voted_for = None;
            peer.role = Role::Follower;
            peer.leader_id = None;
            peer.pending_membership = None;
            peer.next_index.clear();
            peer.match_index.clear();
        }
        if peer.role == Role::Leader {
            return false;
        }
        let log_ok = candidate_last_term > peer.last_log_term()
            || (candidate_last_term == peer.last_log_term()
                && candidate_last_index >= peer.last_log_index());
        if !log_ok {
            return false;
        }
        let can_vote = peer.voted_for.is_none_or(|voted| voted == candidate_id);
        if !can_vote {
            return false;
        }
        peer.voted_for = Some(candidate_id);
        peer.election_deadline = new_deadline;
        true
    }

    fn run_replication(&mut self, tick: u64) {
        let leaders: Vec<u64> = self
            .nodes
            .values()
            .filter(|node| node.alive && node.role == Role::Leader)
            .map(|node| node.id)
            .collect();
        for leader_id in leaders {
            let still_leader = self
                .nodes
                .get(&leader_id)
                .is_some_and(|node| node.alive && node.role == Role::Leader);
            if !still_leader {
                continue;
            }
            self.replicate_from_leader(leader_id, tick);
        }
    }

    fn replicate_from_leader(&mut self, leader_id: u64, tick: u64) {
        let Some(mut leader) = self.nodes.remove(&leader_id) else {
            return;
        };
        if !leader.alive || leader.role != Role::Leader {
            self.nodes.insert(leader_id, leader);
            return;
        }
        let mut targets: BTreeSet<u64> = leader.voters.clone();
        targets.extend(leader.learners.iter().copied());
        if let Some((_, new_voters)) = &leader.pending_membership {
            targets.extend(new_voters.iter().copied());
        }
        targets.insert(leader_id);

        for peer_id in targets {
            if peer_id == leader_id || !self.can_send(leader_id, peer_id) {
                continue;
            }
            let last_log_index = leader.last_log_index();
            let next = leader
                .next_index
                .get(&peer_id)
                .copied()
                .unwrap_or(1)
                .clamp(1, last_log_index.saturating_add(1));
            let prev_index = next - 1;
            let prev_term = leader.log_term_at(prev_index).unwrap_or(0);
            let entries: Vec<LogEntry> = leader
                .log
                .iter()
                .skip(usize::try_from(prev_index).unwrap_or(usize::MAX))
                .cloned()
                .collect();
            let request = AppendRequest {
                term: leader.term,
                leader_id,
                prev_index,
                prev_term,
                entries,
                leader_commit: leader.commit_index,
            };
            let response = self.handle_append_entries(peer_id, &request, tick);
            let Some(response) = response else {
                continue;
            };
            if response.term > leader.term {
                leader.term = response.term;
                leader.voted_for = None;
                leader.role = Role::Follower;
                leader.leader_id = None;
                leader.votes_received.clear();
                leader.pending_membership = None;
                leader.next_index.clear();
                leader.match_index.clear();
                leader.election_deadline = next_election_deadline(tick, &mut self.rng);
                break;
            }
            if response.success {
                leader.next_index.insert(peer_id, response.match_index + 1);
                leader.match_index.insert(peer_id, response.match_index);
            } else {
                // Re-send the full log from index 1 on the next heartbeat; logs are small and
                // this handles divergent suffixes from prior minority leaders deterministically.
                leader.next_index.insert(peer_id, 1);
            }
        }

        if leader.role == Role::Leader {
            let last_log_index = leader.last_log_index();
            let self_index = last_log_index;
            let mut new_commit = leader.commit_index;
            for index in (leader.commit_index + 1)..=last_log_index {
                let entry_term = leader
                    .log
                    .get(usize::try_from(index - 1).unwrap_or(usize::MAX))
                    .map_or(0, |entry| entry.term);
                if entry_term != leader.term {
                    continue;
                }
                if self.quorum_acknowledged(
                    &leader,
                    index,
                    self_index,
                    &leader.match_index,
                    &leader.voters,
                    leader.pending_membership.as_ref(),
                ) {
                    new_commit = index;
                }
            }
            if new_commit > leader.commit_index {
                let old_commit = leader.commit_index;
                leader.commit_index = new_commit;
                let promoted = self.apply_committed_range(&mut leader, old_commit + 1, new_commit);
                if promoted {
                    leader.pending_membership = None;
                }
            }
        }
        self.nodes.insert(leader_id, leader);
    }

    fn quorum_acknowledged(
        &self,
        _leader: &VirtualNode,
        index: u64,
        leader_last_index: u64,
        match_index: &BTreeMap<u64, u64>,
        voters: &BTreeSet<u64>,
        pending: Option<&(BTreeSet<u64>, BTreeSet<u64>)>,
    ) -> bool {
        let check = |voter_set: &BTreeSet<u64>| -> bool {
            if voter_set.is_empty() {
                return false;
            }
            let needed = quorum_size(voter_set.len());
            let mut count = 0usize;
            for voter in voter_set {
                let matched = if *voter == _leader.id {
                    leader_last_index
                } else {
                    match_index.get(voter).copied().unwrap_or(0)
                };
                if matched >= index {
                    count += 1;
                }
            }
            count >= needed
        };
        match pending {
            Some((old_voters, new_voters)) => check(old_voters) && check(new_voters),
            None => check(voters),
        }
    }

    fn handle_append_entries(
        &mut self,
        peer_id: u64,
        request: &AppendRequest,
        tick: u64,
    ) -> Option<AppendResponse> {
        let response_reachable = self.can_send(peer_id, request.leader_id);
        let new_deadline = next_election_deadline(tick, &mut self.rng);
        let Self {
            nodes,
            acknowledged,
            ..
        } = self;
        let peer = nodes.get_mut(&peer_id)?;
        if !peer.alive {
            return None;
        }
        if request.term < peer.term {
            return response_reachable.then_some(AppendResponse {
                term: peer.term,
                success: false,
                match_index: 0,
            });
        }
        if request.term > peer.term {
            peer.term = request.term;
            peer.voted_for = None;
            peer.role = Role::Follower;
            peer.leader_id = None;
            peer.pending_membership = None;
            peer.next_index.clear();
            peer.match_index.clear();
        }
        if peer.role == Role::Leader && request.term == peer.term && request.leader_id != peer.id {
            return response_reachable.then_some(AppendResponse {
                term: peer.term,
                success: false,
                match_index: 0,
            });
        }
        peer.role = Role::Follower;
        peer.leader_id = Some(request.leader_id);
        peer.election_deadline = new_deadline;

        if request.prev_index > 0 {
            let prev_ok = peer
                .log
                .get(usize::try_from(request.prev_index - 1).unwrap_or(usize::MAX))
                .is_some_and(|entry| entry.term == request.prev_term);
            if !prev_ok {
                return response_reachable.then_some(AppendResponse {
                    term: peer.term,
                    success: false,
                    match_index: 0,
                });
            }
        }

        if request.prev_index == 0 {
            // Full log snapshot from index 1: replace any divergent suffix.
            let required_len = usize::try_from(peer.commit_index).unwrap_or(usize::MAX);
            assert!(
                request.entries.len() >= required_len,
                "leader {} full log ({} entries) would truncate committed index {} on node {}",
                request.leader_id,
                request.entries.len(),
                peer.commit_index,
                peer.id
            );
            peer.log.clear();
        }
        for entry in &request.entries {
            let slot = usize::try_from(entry.index.saturating_sub(1)).unwrap_or(usize::MAX);
            if peer.log.len() > slot {
                if peer.log[slot].term != entry.term {
                    assert!(
                        entry.index > peer.commit_index,
                        "seed tick {}: refusing to truncate committed index {} on node {}",
                        tick,
                        entry.index,
                        peer.id
                    );
                    peer.log.truncate(slot);
                    peer.log.push(entry.clone());
                }
            } else if peer.log.len() == slot {
                peer.log.push(entry.clone());
            } else {
                break;
            }
        }
        let matched_index = request.prev_index + request.entries.len() as u64;
        let covered_index = matched_index.min(peer.last_log_index());

        if request.leader_commit > peer.commit_index {
            let new_commit = request.leader_commit.min(covered_index);
            if new_commit > peer.commit_index {
                let old_commit = peer.commit_index;
                peer.commit_index = new_commit;
                let _ = apply_committed_entries(peer, old_commit + 1, new_commit, acknowledged);
            }
        }

        response_reachable.then_some(AppendResponse {
            term: peer.term,
            success: true,
            match_index: matched_index,
        })
    }

    fn apply_committed_range(
        &mut self,
        node: &mut VirtualNode,
        start_index: u64,
        end_index: u64,
    ) -> bool {
        apply_committed_entries(node, start_index, end_index, &mut self.acknowledged)
    }

    fn check_tick_invariants(&mut self, tick: u64) {
        let mut current_term_leaders: BTreeMap<u64, u64> = BTreeMap::new();
        for node in self.nodes.values() {
            if !node.alive || node.role != Role::Leader {
                continue;
            }
            if let Some(&recorded) = self.term_leaders.get(&node.term)
                && recorded != node.id
            {
                self.election_safety_violations = self.election_safety_violations.saturating_add(1);
                panic!(
                    "seed {} tick {}: election safety violated in term {}: recorded leader {}, current leader {}",
                    self.seed, tick, node.term, recorded, node.id
                );
            }
            if let Some(&existing) = current_term_leaders.get(&node.term)
                && existing != node.id
            {
                self.election_safety_violations = self.election_safety_violations.saturating_add(1);
                panic!(
                    "seed {} tick {}: election safety violated in term {}: node {} and node {} both claim leadership",
                    self.seed, tick, node.term, existing, node.id
                );
            }
            current_term_leaders.insert(node.term, node.id);
            if node.voters.contains(&node.id) && node.leader_id != Some(node.id) {
                panic!(
                    "seed {} tick {}: node {} is Leader with inconsistent leader_id {:?}",
                    self.seed, tick, node.id, node.leader_id
                );
            }
        }

        let mut next_seen = BTreeMap::new();
        for node in self.nodes.values() {
            let applied = node.state.applied_proposals.clone();
            if let Some(previous) = self.seen_applied.get(&node.id)
                && !previous.is_subset(&applied)
            {
                let lost = previous.difference(&applied).copied().collect::<Vec<_>>();
                self.lost_acknowledged_writes =
                    self.lost_acknowledged_writes.saturating_add(lost.len());
                panic!(
                    "seed {} tick {}: node {} lost previously applied proposals {:?}",
                    self.seed, tick, node.id, lost
                );
            }
            next_seen.insert(node.id, applied);
        }
        self.seen_applied = next_seen;

        // Once all partitions are healed and nodes are active, any fully synced cluster must
        // have identical state digests.
        if !self.has_active_fault(tick)
            && self.nodes.values().all(|node| node.alive)
            && self
                .nodes
                .values()
                .all(|node| node.commit_index == self.nodes[&1].commit_index)
        {
            let expected = self.nodes[&1].state.digest();
            for node in self.nodes.values() {
                let actual = node.state.digest();
                if actual != expected {
                    panic!(
                        "seed {} tick {}: state divergence on node {} (digest {} != {})",
                        self.seed, tick, node.id, actual, expected
                    );
                }
            }
        }
    }

    fn finish(self) -> RaftDstReport {
        let seed = self.seed;
        let active: Vec<&VirtualNode> = self.nodes.values().filter(|node| node.alive).collect();
        assert_eq!(
            active.len(),
            NODE_IDS.len(),
            "seed {seed}: expected all 5 nodes alive at end of DST run"
        );
        let reference = &self.nodes[&1];
        let reference_digest = reference.state.digest();
        let mut node_state_digests = BTreeMap::new();
        for node in self.nodes.values() {
            node_state_digests.insert(node.id, node.state.digest());
        }
        let converged_nodes = node_state_digests
            .values()
            .filter(|digest| **digest == reference_digest)
            .count();

        let mut lost_ids = Vec::new();
        for proposal_id in self.acknowledged.keys() {
            for node in self.nodes.values() {
                if !node.state.applied_proposals.contains(proposal_id) {
                    lost_ids.push((node.id, *proposal_id));
                }
            }
        }
        if !lost_ids.is_empty() {
            panic!(
                "seed {seed}: {} acknowledged proposals missing from converged state: {:?}",
                lost_ids.len(),
                lost_ids
            );
        }
        if converged_nodes != NODE_IDS.len() {
            let states: Vec<(u64, u64, u64, u64, u64)> = self
                .nodes
                .values()
                .map(|node| {
                    (
                        node.id,
                        node.state.digest(),
                        node.state.state_version,
                        node.state.mapping_version,
                        node.state.security_epoch,
                    )
                })
                .collect();
            panic!(
                "seed {seed}: only {converged_nodes}/5 nodes converged to digest {reference_digest}; states={states:?}"
            );
        }
        let final_voters: Vec<u64> = reference.voters.iter().copied().collect();
        assert_eq!(
            final_voters,
            NODE_IDS.to_vec(),
            "seed {seed}: learner promotion did not reach a 5-voter cluster"
        );
        assert!(
            self.acknowledged.len() >= 2,
            "seed {seed}: expected acknowledged proposals beyond the bootstrap index"
        );

        let fault_trace_digest = digest_fault_trace(&self.fault_trace);
        RaftDstReport {
            seed,
            state_digest: reference_digest,
            node_state_digests,
            fault_count: self.fault_trace.len(),
            fault_trace: self.fault_trace,
            fault_trace_digest,
            term_leaders: self.term_leaders,
            acknowledged_proposals: self.acknowledged.len(),
            committed_entries: reference.commit_index,
            election_safety_violations: self.election_safety_violations,
            lost_acknowledged_writes: self.lost_acknowledged_writes,
            converged_nodes,
            final_voters,
            ticks_executed: self.fault_plan.end_tick,
            torn_tail_recoveries: self.torn_tail_recoveries,
        }
    }
}

#[derive(Debug)]
struct AppendRequest {
    term: u64,
    leader_id: u64,
    prev_index: u64,
    prev_term: u64,
    entries: Vec<LogEntry>,
    leader_commit: u64,
}

#[derive(Debug)]
struct AppendResponse {
    term: u64,
    success: bool,
    match_index: u64,
}

fn quorum_size(voters: usize) -> usize {
    voters / 2 + 1
}

fn apply_membership_command(
    voters: &mut BTreeSet<u64>,
    learners: &mut BTreeSet<u64>,
    command: &SimCommand,
) {
    match command {
        SimCommand::AddLearner { node } => {
            if !voters.contains(node) {
                learners.insert(*node);
            }
        }
        SimCommand::PromoteVoter { node } => {
            learners.remove(node);
            voters.insert(*node);
        }
        _ => {}
    }
}

fn apply_committed_entries(
    node: &mut VirtualNode,
    start_index: u64,
    end_index: u64,
    acknowledged: &mut BTreeMap<u64, ()>,
) -> bool {
    let mut promoted = false;
    for index in start_index..=end_index {
        let Some(slot) = index.checked_sub(1) else {
            continue;
        };
        let Some(entry) = node
            .log
            .get(usize::try_from(slot).unwrap_or(usize::MAX))
            .cloned()
        else {
            break;
        };
        if entry.index != index {
            break;
        }
        node.state.apply(&entry.command);
        apply_membership_command(&mut node.voters, &mut node.learners, &entry.command);
        if matches!(entry.command, SimCommand::PromoteVoter { .. }) {
            promoted = true;
        }
        if entry.command.is_acknowledged_proposal()
            && let Some(proposal_id) = entry.proposal_id
        {
            acknowledged.insert(proposal_id, ());
        }
        node.last_applied = index;
    }
    promoted
}

fn create_base_index_command(proposal_id: u64) -> SimCommand {
    SimCommand::ClusterDelta {
        proposal_id,
        delta: Box::new(ClusterStateDelta::CreateIndex {
            uuid: uuid_from_u64(1),
            name: BASE_INDEX_NAME.to_owned(),
            settings: IndexSettings::default(),
            mapping: IndexMapping::default(),
            shards: Vec::new(),
            primary_terms: Vec::new(),
        }),
    }
}

fn uuid_from_u64(value: u64) -> IndexUuid {
    let mut bytes = [0u8; 16];
    bytes[..8].copy_from_slice(&value.to_le_bytes());
    IndexUuid::from_bytes(bytes)
}

fn encode_wal_entry(entry: &LogEntry) -> Vec<u8> {
    let mut out = Vec::new();
    put_u64(&mut out, entry.index);
    put_u64(&mut out, entry.term);
    match entry.proposal_id {
        Some(id) => {
            out.push(1);
            put_u64(&mut out, id);
        }
        None => out.push(0),
    }
    match &entry.command {
        SimCommand::Noop => out.push(0),
        SimCommand::AddLearner { node } => {
            out.push(1);
            put_u64(&mut out, *node);
        }
        SimCommand::PromoteVoter { node } => {
            out.push(2);
            put_u64(&mut out, *node);
        }
        SimCommand::ClusterDelta { proposal_id, delta } => {
            out.push(3);
            put_u64(&mut out, *proposal_id);
            match delta.as_ref() {
                ClusterStateDelta::AdvanceSecurityEpoch { new_epoch } => {
                    out.push(0);
                    match new_epoch {
                        Some(epoch) => {
                            out.push(1);
                            put_u64(&mut out, *epoch);
                        }
                        None => out.push(0),
                    }
                }
                ClusterStateDelta::CreateIndex { uuid, name, .. } => {
                    out.push(1);
                    out.extend_from_slice(uuid.as_bytes());
                    put_str(&mut out, name);
                }
                ClusterStateDelta::PutMappingDelta(put) => {
                    out.push(2);
                    out.extend_from_slice(put.index_uuid.as_bytes());
                    put_u32(&mut out, put.groups.len() as u32);
                    for group in &put.groups {
                        put_u32(&mut out, group.doc_group_id);
                        put_u32(&mut out, group.fields.len() as u32);
                        for field in &group.fields {
                            put_str(&mut out, &field.name);
                            let type_json = serde_json::to_string(&field.field_type)
                                .expect("serialize field type");
                            put_str(&mut out, &type_json);
                        }
                    }
                }
                _ => out.push(255),
            }
        }
        SimCommand::MappingDelta { proposal_id, delta } => {
            out.push(4);
            put_u64(&mut out, *proposal_id);
            put_str(&mut out, &delta.index_name);
            put_u32(&mut out, delta.groups.len() as u32);
            for group in &delta.groups {
                put_str(&mut out, &group.doc_id);
                put_u32(&mut out, group.group_index);
                put_u32(&mut out, group.fields.len() as u32);
                for field in &group.fields {
                    put_str(&mut out, &field.field_name);
                    put_str(&mut out, &field.field_type);
                }
            }
        }
    }
    out
}

fn decode_wal_entry(bytes: &[u8]) -> Option<LogEntry> {
    let mut pos = 0usize;
    let index = take_u64(bytes, &mut pos)?;
    let term = take_u64(bytes, &mut pos)?;
    let proposal_tag = *bytes.get(pos)?;
    pos += 1;
    let proposal_id = if proposal_tag == 1 {
        Some(take_u64(bytes, &mut pos)?)
    } else {
        None
    };
    let command_tag = *bytes.get(pos)?;
    pos += 1;
    let command = match command_tag {
        0 => SimCommand::Noop,
        1 => SimCommand::AddLearner {
            node: take_u64(bytes, &mut pos)?,
        },
        2 => SimCommand::PromoteVoter {
            node: take_u64(bytes, &mut pos)?,
        },
        3 => {
            let proposal_id = take_u64(bytes, &mut pos)?;
            let sub = *bytes.get(pos)?;
            pos += 1;
            let delta = match sub {
                0 => {
                    let has_epoch = *bytes.get(pos)?;
                    pos += 1;
                    let new_epoch = if has_epoch == 1 {
                        Some(take_u64(bytes, &mut pos)?)
                    } else {
                        None
                    };
                    ClusterStateDelta::AdvanceSecurityEpoch { new_epoch }
                }
                1 => {
                    let uuid = take_uuid(bytes, &mut pos)?;
                    let name = take_str(bytes, &mut pos)?;
                    ClusterStateDelta::CreateIndex {
                        uuid,
                        name,
                        settings: IndexSettings::default(),
                        mapping: IndexMapping::default(),
                        shards: Vec::new(),
                        primary_terms: Vec::new(),
                    }
                }
                2 => {
                    let index_uuid = take_uuid(bytes, &mut pos)?;
                    let group_count = take_u32(bytes, &mut pos)? as usize;
                    let mut groups = Vec::with_capacity(group_count);
                    for _ in 0..group_count {
                        let doc_group_id = take_u32(bytes, &mut pos)?;
                        let field_count = take_u32(bytes, &mut pos)? as usize;
                        let mut fields = Vec::with_capacity(field_count);
                        for _ in 0..field_count {
                            let name = take_str(bytes, &mut pos)?;
                            let type_json = take_str(bytes, &mut pos)?;
                            let field_type: FieldType = serde_json::from_str(&type_json).ok()?;
                            fields.push(FieldMapping::new(name, field_type));
                        }
                        groups.push(quorix_common::DocMappingGroup::new(doc_group_id, fields));
                    }
                    ClusterStateDelta::PutMappingDelta(PutMappingDelta::new(index_uuid, groups))
                }
                _ => return None,
            };
            SimCommand::ClusterDelta {
                proposal_id,
                delta: Box::new(delta),
            }
        }
        4 => {
            let proposal_id = take_u64(bytes, &mut pos)?;
            let index_name = take_str(bytes, &mut pos)?;
            let group_count = take_u32(bytes, &mut pos)? as usize;
            let mut groups = Vec::with_capacity(group_count);
            for _ in 0..group_count {
                let doc_id = take_str(bytes, &mut pos)?;
                let group_index = take_u32(bytes, &mut pos)?;
                let field_count = take_u32(bytes, &mut pos)? as usize;
                let mut fields = Vec::with_capacity(field_count);
                for _ in 0..field_count {
                    let field_name = take_str(bytes, &mut pos)?;
                    let field_type = take_str(bytes, &mut pos)?;
                    fields.push(FieldMappingEntry::new(field_name, field_type));
                }
                groups.push(DocMappingGroup::new(doc_id, group_index, fields).ok()?);
            }
            SimCommand::MappingDelta {
                proposal_id,
                delta: CanonicalPutMappingDelta::new(index_name, groups).ok()?,
            }
        }
        _ => return None,
    };
    Some(LogEntry {
        index,
        term,
        command,
        proposal_id,
    })
}

fn put_u32(out: &mut Vec<u8>, value: u32) {
    out.extend_from_slice(&value.to_le_bytes());
}

fn put_u64(out: &mut Vec<u8>, value: u64) {
    out.extend_from_slice(&value.to_le_bytes());
}

fn put_str(out: &mut Vec<u8>, value: &str) {
    put_u32(out, value.len() as u32);
    out.extend_from_slice(value.as_bytes());
}

fn take_u32(bytes: &[u8], pos: &mut usize) -> Option<u32> {
    let end = (*pos).checked_add(4)?;
    let slice = bytes.get(*pos..end)?;
    *pos = end;
    Some(u32::from_le_bytes(slice.try_into().ok()?))
}

fn take_u64(bytes: &[u8], pos: &mut usize) -> Option<u64> {
    let end = (*pos).checked_add(8)?;
    let slice = bytes.get(*pos..end)?;
    *pos = end;
    Some(u64::from_le_bytes(slice.try_into().ok()?))
}

fn take_uuid(bytes: &[u8], pos: &mut usize) -> Option<IndexUuid> {
    let end = (*pos).checked_add(16)?;
    let slice = bytes.get(*pos..end)?;
    *pos = end;
    let mut raw = [0u8; 16];
    raw.copy_from_slice(slice);
    Some(IndexUuid::from_bytes(raw))
}

fn take_str(bytes: &[u8], pos: &mut usize) -> Option<String> {
    let len = take_u32(bytes, pos)? as usize;
    let end = (*pos).checked_add(len)?;
    let slice = bytes.get(*pos..end)?;
    *pos = end;
    String::from_utf8(slice.to_vec()).ok()
}

fn encode_dst_wal_frame(payload: &[u8]) -> Vec<u8> {
    let payload_len = u32::try_from(payload.len()).unwrap_or(u32::MAX);
    let mut frame = Vec::with_capacity(4 + 4 + payload.len() + 8);
    frame.extend_from_slice(&DST_WAL_MAGIC);
    frame.extend_from_slice(&payload_len.to_le_bytes());
    frame.extend_from_slice(payload);
    let checksum = fnv1a_bytes(&frame);
    frame.extend_from_slice(&checksum.to_le_bytes());
    frame
}

fn decode_dst_wal_frames(bytes: &[u8]) -> Vec<Vec<u8>> {
    let mut frames = Vec::new();
    let mut offset = 0usize;
    while offset + 16 <= bytes.len() {
        if bytes[offset..offset + 4] != DST_WAL_MAGIC {
            break;
        }
        let payload_len = u32::from_le_bytes([
            bytes[offset + 4],
            bytes[offset + 5],
            bytes[offset + 6],
            bytes[offset + 7],
        ]) as usize;
        let Some(frame_len) = 4usize
            .checked_add(4)
            .and_then(|head| head.checked_add(payload_len))
            .and_then(|head| head.checked_add(8))
        else {
            break;
        };
        if offset + frame_len > bytes.len() {
            break;
        }
        let checksum_offset = offset + frame_len - 8;
        let expected_checksum = u64::from_le_bytes(
            bytes[checksum_offset..checksum_offset + 8]
                .try_into()
                .expect("checksum slice length"),
        );
        let actual_checksum = fnv1a_bytes(&bytes[offset..checksum_offset]);
        if actual_checksum != expected_checksum {
            break;
        }
        frames.push(bytes[offset + 8..checksum_offset].to_vec());
        offset += frame_len;
    }
    frames
}

fn build_torn_tail(crash_seed: u64, node_id: u64, dropped_entry: Option<&LogEntry>) -> Vec<u8> {
    let mut rng = SimRng::from_seed(crash_seed ^ node_id.wrapping_mul(0xD1B5_4A32_D192_ED03));
    let mut torn = Vec::new();
    if let Some(entry) = dropped_entry {
        let payload = encode_wal_entry(entry);
        let full = encode_dst_wal_frame(&payload);
        let keep = (full.len() / 2).max(8).min(full.len().saturating_sub(1));
        torn.extend_from_slice(&full[..keep]);
        let budget = full.len().saturating_sub(1).saturating_sub(torn.len());
        let junk_len = (rng.gen_range_u64(16) as usize).min(budget);
        for _ in 0..junk_len {
            torn.push((rng.next_u64() & 0xFF) as u8);
        }
    } else {
        torn.extend_from_slice(&DST_WAL_MAGIC);
        torn.extend_from_slice(&u32::MAX.to_le_bytes());
        let junk_len = 4 + rng.gen_range_u64(24) as usize;
        for _ in 0..junk_len {
            torn.push((rng.next_u64() & 0xFF) as u8);
        }
    }
    torn
}

fn poll_ready<F: Future>(future: F) -> F::Output {
    let mut future = pin!(future);
    let waker = Waker::noop();
    let mut cx = Context::from_waker(waker);
    loop {
        match future.as_mut().poll(&mut cx) {
            Poll::Ready(output) => return output,
            Poll::Pending => std::thread::yield_now(),
        }
    }
}

fn wal_write_sync(storage: &SimStorageIo, path: &Path, bytes: &[u8]) {
    let file = poll_ready(storage.open_buffered(path, OpenFlags::create_truncate()))
        .expect("open simulated WAL");
    let mut offset = 0u64;
    for chunk in bytes.chunks(PAGE_SIZE) {
        let mut buffer = AlignedBuf::new_unpooled(chunk.len().next_multiple_of(PAGE_SIZE));
        buffer
            .write_from_slice(chunk)
            .expect("copy DST WAL bytes into aligned buffer");
        let (result, _buffer) = poll_ready(file.write_at(offset, buffer, SyncMode::None));
        result.expect("write simulated WAL chunk");
        offset = offset.saturating_add(chunk.len() as u64);
    }
    poll_ready(file.fsync()).expect("fsync simulated WAL");
    if let Some(parent) = path.parent() {
        poll_ready(storage.fsync_dir(parent)).expect("fsync simulated WAL directory");
    }
}

fn digest_fault_trace(events: &[DstFaultEvent]) -> u64 {
    let mut hasher = fnv1a_init();
    fnv_bytes(&mut hasher, b"quorix-raft-dst-fault-trace-v1");
    fnv_u64(&mut hasher, events.len() as u64);
    for event in events {
        fnv_u64(&mut hasher, event.tick);
        fnv_u64(&mut hasher, event.kind as u64);
        fnv_u64(&mut hasher, event.nodes.len() as u64);
        for node in &event.nodes {
            fnv_u64(&mut hasher, *node);
        }
        fnv_u64(&mut hasher, event.detail);
    }
    hasher
}

fn fnv1a_init() -> u64 {
    0xcbf2_9ce4_8422_2325
}

fn fnv1a_bytes(bytes: &[u8]) -> u64 {
    let mut hasher = fnv1a_init();
    fnv_bytes(&mut hasher, bytes);
    hasher
}

fn fnv_bytes(hasher: &mut u64, bytes: &[u8]) {
    for &byte in bytes {
        *hasher ^= u64::from(byte);
        *hasher = hasher.wrapping_mul(0x0000_0100_0000_01b3);
    }
}

fn fnv_u64(hasher: &mut u64, value: u64) {
    fnv_bytes(hasher, &value.to_le_bytes());
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parse_seed_arg_handles_cli_forms() {
        assert_eq!(parse_seed_arg(["--seed", "42"]), Some(42));
        assert_eq!(parse_seed_arg(["--verbose", "--seed=7"]), Some(7));
        assert_eq!(parse_seed_arg(["no-seed"]), None);
    }
}
