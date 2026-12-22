//! Tier-1 5-node distributed job scheduler failover DST harness.
//!
//! Models the exact virtual bucket lease protocol (`64..=256` buckets, rendezvous HRW
//! ownership, graceful `Draining -> Owned` handoff, and abrupt crash takeover after
//! `lease_ttl + max_clock_skew`), the mandatory job-lock CAS slot fence, ISM rollover
//! `write_index_generation` CAS fencing, alerting monitor slot fencing with deterministic
//! `idempotency_key` webhook deliveries, and SM scheduled snapshot slot fencing.
//!
//! Every random choice comes from a seeded [`SplitMix64`] PRNG and simulated timestamps come
//! from [`SimClock`] with deterministic per-node clock skew; no wall-clock time or OS RNG is
//! consulted. Strictly 100% safe Rust (`#![deny(unsafe_code)]`).

#![deny(unsafe_code)]

use std::collections::{BTreeMap, BTreeSet};
use std::net::{IpAddr, Ipv4Addr, SocketAddr};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use quorix_common::{QuorixClock, SimClock, murmurhash3_x86_32};
use quorix_transport::{RpcOpcode, TransportFrame, TurmoilSimLink};
use serde::{Deserialize, Serialize};

use crate::painless_bench::SplitMix64;

/// Default 5-node cluster size for the scheduler DST harness.
pub const DEFAULT_SCHEDULER_DST_NODES: usize = 5;
/// Default virtual bucket count (`64..=256`).
pub const DEFAULT_SCHEDULER_DST_BUCKETS: u16 = 128;
/// Default virtual tick count per seed.
pub const DEFAULT_SCHEDULER_DST_TICKS: u64 = 64;
/// Default virtual tick duration in milliseconds.
pub const DEFAULT_SCHEDULER_DST_TICK_MS: u64 = 250;
/// Default bucket lease TTL in milliseconds.
pub const DEFAULT_SCHEDULER_DST_LEASE_TTL_MS: u64 = 1_000;
/// Default maximum per-node clock skew in milliseconds.
pub const DEFAULT_SCHEDULER_DST_MAX_CLOCK_SKEW_MS: u64 = 250;
/// Default scheduled job interval in milliseconds.
pub const DEFAULT_SCHEDULER_DST_INTERVAL_MS: u64 = 1_000;
/// Default number of alerting monitors per seed.
pub const DEFAULT_SCHEDULER_DST_ALERT_MONITORS: usize = 3;
/// Default number of ISM rollover policies per seed.
pub const DEFAULT_SCHEDULER_DST_ISM_POLICIES: usize = 3;
/// Default number of SM snapshot policies per seed.
pub const DEFAULT_SCHEDULER_DST_SM_POLICIES: usize = 3;
/// Base simulated Unix timestamp in milliseconds.
pub const SCHEDULER_DST_INITIAL_UNIX_MS: u64 = 1_735_689_600_000;

/// Mandatory CAS fencing mode, including an explicit bypass mode for negative self-tests.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum FencingMode {
    /// Enforce job-lock slot fences, stale-epoch fencing, and ISM generation CAS.
    Enabled,
    /// Bypass CAS fencing so the DST harness must detect duplicate side effects.
    DisabledForNegativeTest,
}

impl FencingMode {
    /// Returns `true` when fencing is enforced.
    #[must_use]
    pub const fn is_enabled(self) -> bool {
        matches!(self, Self::Enabled)
    }
}

/// Configuration for a single-seed or batched 5-node scheduler failover DST run.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SchedulerDstConfig {
    /// Number of cluster nodes (default `5`, must be `>= 3`).
    pub num_nodes: usize,
    /// Number of virtual buckets (must be within `64..=256`).
    pub num_buckets: u16,
    /// Minimum virtual ticks executed per seed.
    pub ticks: u64,
    /// Virtual tick duration in milliseconds.
    pub tick_ms: u64,
    /// Bucket lease TTL in milliseconds.
    pub lease_ttl_ms: u64,
    /// Maximum per-node clock skew in milliseconds.
    pub max_clock_skew_ms: u64,
    /// Scheduled job interval in milliseconds.
    pub interval_ms: u64,
    /// Number of active alerting monitor jobs.
    pub alert_monitors: usize,
    /// Number of active ISM rollover policy jobs.
    pub ism_policies: usize,
    /// Number of active SM scheduled snapshot policy jobs.
    pub sm_policies: usize,
    /// Whether crash, partition, clock-skew, and rolling-restart faults are injected.
    pub enable_faults: bool,
    /// CAS fencing mode (`Enabled` in production gates; `DisabledForNegativeTest` only for
    /// negative self-tests).
    pub fencing_mode: FencingMode,
    /// Base simulated Unix timestamp in milliseconds.
    pub initial_unix_ms: u64,
}

impl Default for SchedulerDstConfig {
    fn default() -> Self {
        Self {
            num_nodes: DEFAULT_SCHEDULER_DST_NODES,
            num_buckets: DEFAULT_SCHEDULER_DST_BUCKETS,
            ticks: DEFAULT_SCHEDULER_DST_TICKS,
            tick_ms: DEFAULT_SCHEDULER_DST_TICK_MS,
            lease_ttl_ms: DEFAULT_SCHEDULER_DST_LEASE_TTL_MS,
            max_clock_skew_ms: DEFAULT_SCHEDULER_DST_MAX_CLOCK_SKEW_MS,
            interval_ms: DEFAULT_SCHEDULER_DST_INTERVAL_MS,
            alert_monitors: DEFAULT_SCHEDULER_DST_ALERT_MONITORS,
            ism_policies: DEFAULT_SCHEDULER_DST_ISM_POLICIES,
            sm_policies: DEFAULT_SCHEDULER_DST_SM_POLICIES,
            enable_faults: true,
            fencing_mode: FencingMode::Enabled,
            initial_unix_ms: SCHEDULER_DST_INITIAL_UNIX_MS,
        }
    }
}

/// Fault/lifecycle event recorded in the deterministic scheduler DST trace.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SchedulerDstFaultKind {
    /// Symmetric network partition isolating a minority of nodes.
    SymmetricPartition,
    /// Asymmetric one-way network partition isolating a minority of nodes.
    AsymmetricPartition,
    /// Partition heal and membership convergence.
    PartitionHeal,
    /// Abrupt node crash.
    NodeCrash,
    /// Crashed node restart after durable recovery.
    NodeRestart,
    /// Rolling restart starts with graceful `SIGTERM` shutdown.
    RollingRestartStart,
    /// Rolling restart node rejoins membership.
    RollingRestartFinish,
    /// Graceful `Owned -> Draining -> Owned` bucket handoffs completed.
    GracefulDrainHandoff,
    /// Abrupt crash/failover bucket takeovers after `lease_ttl + max_clock_skew`.
    CrashFailover,
    /// Partitioned zombie old-owner attempted stale `bucket_epoch` job executions.
    ZombieStaleEpochAttempt,
}

/// One deterministic scheduler DST fault-trace record.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SchedulerDstFaultEvent {
    /// Virtual tick at which the event happened.
    pub tick: u64,
    /// Fault/lifecycle category.
    pub kind: SchedulerDstFaultKind,
    /// Primary node index involved (`usize::MAX` for multi-node/aggregate events).
    pub node_idx: usize,
    /// Deterministic detail (bitmask, count, or epoch).
    pub detail: u64,
}

/// Per-seed result report for the 5-node scheduler failover DST.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SchedulerDstSeedReport {
    /// Seed that produced this report.
    pub seed: u64,
    /// Configured node count.
    pub num_nodes: usize,
    /// Configured virtual bucket count.
    pub num_buckets: u16,
    /// Total virtual ticks executed.
    pub ticks_executed: u64,
    /// Canonical digest of final scheduler state and telemetry.
    pub state_digest: u64,
    /// Digest of the ordered fault trace.
    pub fault_trace_digest: u64,
    /// Ordered deterministic fault/lifecycle trace.
    pub fault_trace: Vec<SchedulerDstFaultEvent>,
    /// Total webhook alert deliveries executed.
    pub alert_deliveries: usize,
    /// Total ISM rollovers executed.
    pub ism_rollovers: usize,
    /// Total SM snapshots executed.
    pub sm_snapshots: usize,
    /// Duplicate alert deliveries for any `(monitor_id, scheduled_slot)` (MUST be `0`).
    pub duplicate_alert_deliveries: usize,
    /// Duplicate ISM rollovers for any `(alias, write_index_generation)` (MUST be `0`).
    pub duplicate_ism_rollovers: usize,
    /// Duplicate SM snapshots for any `(sm_policy_id, scheduled_slot)` (MUST be `0`).
    pub duplicate_sm_snapshots: usize,
    /// Stale `bucket_epoch` job-slot fences that rejected partitioned zombies.
    pub stale_epoch_fences_caught: usize,
    /// Duplicate `(job_id, scheduled_slot)` fences that rejected repeated executions.
    pub slot_fences_caught: usize,
    /// Fence rejections bypassed when using `FencingMode::DisabledForNegativeTest`.
    pub fences_bypassed: usize,
    /// ISM `write_index_generation` CAS conflicts rejected.
    pub generation_cas_conflicts: usize,
    /// Zombie stale-epoch execution attempts injected during partitions.
    pub zombie_probe_attempts: usize,
    /// Abrupt crash/failover bucket takeovers completed.
    pub crash_failovers: usize,
    /// Graceful `Draining -> Owned` handoffs completed.
    pub graceful_drains: usize,
    /// Enabled jobs that failed to complete a slot after the final partition heal.
    pub permanently_stalled_jobs: usize,
    /// Number of rolling restarts executed.
    pub rolling_restarts: usize,
    /// Unique deterministic webhook idempotency keys delivered.
    pub unique_webhook_idempotency_keys: usize,
    /// Total bucket lease renewals/handoffs applied.
    pub lease_updates: u64,
}

/// Aggregated report across a sequential batch of deterministic scheduler DST seeds.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SchedulerDstBatchReport {
    /// First seed executed.
    pub start_seed: u64,
    /// Number of seeds executed.
    pub seed_count: usize,
    /// Total alert deliveries across all seeds.
    pub total_alert_deliveries: usize,
    /// Total ISM rollovers across all seeds.
    pub total_ism_rollovers: usize,
    /// Total SM snapshots across all seeds.
    pub total_sm_snapshots: usize,
    /// Total duplicate alert deliveries across all seeds (MUST be `0`).
    pub total_duplicate_alert_deliveries: usize,
    /// Total duplicate ISM rollovers across all seeds (MUST be `0`).
    pub total_duplicate_ism_rollovers: usize,
    /// Total duplicate SM snapshots across all seeds (MUST be `0`).
    pub total_duplicate_sm_snapshots: usize,
    /// Total stale-epoch fences caught across all seeds.
    pub total_stale_epoch_fences_caught: usize,
    /// Total duplicate-slot fences caught across all seeds.
    pub total_slot_fences_caught: usize,
    /// Total bypassed fence checks across all seeds.
    pub total_fences_bypassed: usize,
    /// Total ISM generation CAS conflicts across all seeds.
    pub total_generation_cas_conflicts: usize,
    /// Total zombie probe attempts across all seeds.
    pub total_zombie_probe_attempts: usize,
    /// Total crash failovers across all seeds.
    pub total_crash_failovers: usize,
    /// Total graceful drains across all seeds.
    pub total_graceful_drains: usize,
    /// Total permanently stalled jobs across all seeds (MUST be `0`).
    pub total_permanently_stalled_jobs: usize,
    /// Number of seeds with zero duplicate deliveries and zero stalled jobs.
    pub clean_seeds: usize,
    /// Deterministic digest over all per-seed state digests.
    pub batch_digest: u64,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum JobKind {
    Alert,
    Ism,
    Sm,
}

impl JobKind {
    fn kind_bit(self) -> u8 {
        match self {
            Self::Alert => 1,
            Self::Ism => 2,
            Self::Sm => 4,
        }
    }
}

#[derive(Debug, Clone)]
struct JobDef {
    job_id: String,
    kind: JobKind,
    target: String,
    bucket: u16,
    interval_ms: u64,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct LocalLease {
    epoch: u64,
    expires_at_ms: u64,
}

#[derive(Debug, Clone, PartialEq, Eq)]
enum Lease {
    Unassigned,
    Owned {
        owner: usize,
        epoch: u64,
        expires_at_ms: u64,
    },
    Draining {
        old_owner: usize,
        new_owner: usize,
        epoch: u64,
        drain_started_at_ms: u64,
    },
}

#[derive(Debug)]
struct NodeState {
    alive: bool,
    skew_ms: i64,
    local_owned: Vec<Option<LocalLease>>,
    last_attempted_slot: Vec<Option<u64>>,
}

#[derive(Debug, Clone, Copy)]
struct PartitionPlan {
    start_tick: u64,
    heal_tick: u64,
    symmetric: bool,
    selector: u64,
}

#[derive(Debug, Clone, Copy)]
struct RollingPlan {
    start_tick: u64,
    restart_tick: u64,
    selector: u64,
}

#[derive(Debug, Clone, Copy)]
struct CrashPlan {
    crash_tick: u64,
    restart_tick: u64,
    count: usize,
    selector: u64,
}

#[derive(Debug, Clone, Copy)]
struct SchedulerFaultPlan {
    partition1: Option<PartitionPlan>,
    rolling: Option<RollingPlan>,
    crash: Option<CrashPlan>,
    partition2: Option<PartitionPlan>,
    end_tick: u64,
    delay_ticks: u64,
}

#[derive(Debug, Clone)]
struct StaleJob {
    job_idx: usize,
    stale_epoch: u64,
    stale_generation: Option<u64>,
}

#[derive(Debug, Clone)]
struct StaleOwner {
    node: usize,
    stale_jobs: Vec<StaleJob>,
}

#[derive(Debug, Clone)]
struct PartitionRuntime {
    isolated: Vec<usize>,
    symmetric: bool,
    takeover_tick: u64,
    stale_owners: Vec<StaleOwner>,
}

#[derive(Debug, Clone)]
struct SlotLockRecord {
    #[allow(dead_code)]
    owner_node: usize,
    #[allow(dead_code)]
    bucket_epoch: u64,
    #[allow(dead_code)]
    seq_no: u64,
}

#[derive(Debug, Default)]
struct JobLockEntry {
    max_epoch: u64,
    next_seq_no: u64,
    slots: BTreeMap<u64, SlotLockRecord>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum LockAttempt {
    Acquired,
    AlreadyExecuted,
    StaleEpoch,
}

struct SchedulerSim {
    seed: u64,
    config: SchedulerDstConfig,
    clock: SimClock,
    tick: u64,
    jobs: Vec<JobDef>,
    nodes: Vec<NodeState>,
    leases: Vec<Lease>,
    job_locks: BTreeMap<String, JobLockEntry>,
    unavailable_since_ms: BTreeMap<usize, u64>,
    isolated: BTreeSet<usize>,
    partition: Option<PartitionRuntime>,
    rolling_down_node: Option<usize>,
    crashed_nodes: Vec<usize>,
    fault_plan: SchedulerFaultPlan,
    last_heal_tick: u64,
    fault_trace: Vec<SchedulerDstFaultEvent>,
    alert_ledger: BTreeMap<(String, u64), usize>,
    ism_ledger: BTreeMap<(String, u64), usize>,
    sm_ledger: BTreeMap<(String, u64), usize>,
    webhook_idempotency_keys: BTreeSet<String>,
    ism_generation: BTreeMap<String, u64>,
    current_job_slot: Vec<Option<u64>>,
    last_success_tick: Vec<Option<u64>>,
    alert_deliveries: usize,
    ism_rollovers: usize,
    sm_snapshots: usize,
    duplicate_alert_deliveries: usize,
    duplicate_ism_rollovers: usize,
    duplicate_sm_snapshots: usize,
    stale_epoch_fences_caught: usize,
    slot_fences_caught: usize,
    fences_bypassed: usize,
    generation_cas_conflicts: usize,
    zombie_probe_attempts: usize,
    crash_failovers: usize,
    graceful_drains: usize,
    rolling_restarts: usize,
    lease_updates: u64,
}

fn host_name(node: usize) -> String {
    format!("node-{}", node + 1)
}

fn assign_job_bucket(job_id: &str, num_buckets: u16) -> u16 {
    let hash = murmurhash3_x86_32(job_id.as_bytes(), 0) as u32;
    (hash % u32::from(num_buckets)) as u16
}

fn rendezvous_owner(bucket: u16, active_nodes: &[usize]) -> Option<usize> {
    let mut best: Option<(u32, String, usize)> = None;
    for &node in active_nodes {
        let name = host_name(node);
        let score = murmurhash3_x86_32(name.as_bytes(), u32::from(bucket)) as u32;
        let replace = match &best {
            None => true,
            Some((best_score, best_name, _)) => {
                score > *best_score || (score == *best_score && name < *best_name)
            }
        };
        if replace {
            best = Some((score, name, node));
        }
    }
    best.map(|(_, _, node)| node)
}

fn skewed_now(base_now_ms: u64, skew_ms: i64) -> u64 {
    if skew_ms >= 0 {
        base_now_ms.saturating_add(skew_ms as u64)
    } else {
        base_now_ms.saturating_sub(skew_ms.unsigned_abs())
    }
}

struct Fnv64(u64);

impl Fnv64 {
    const OFFSET: u64 = 0xcbf2_9ce4_8422_2325;
    const PRIME: u64 = 0x0000_0100_0000_01b3;

    const fn new() -> Self {
        Self(Self::OFFSET)
    }

    fn write_bytes(&mut self, bytes: &[u8]) {
        for &byte in bytes {
            self.0 ^= u64::from(byte);
            self.0 = self.0.wrapping_mul(Self::PRIME);
        }
    }

    fn write_u64(&mut self, value: u64) {
        self.write_bytes(&value.to_le_bytes());
    }

    fn write_i64(&mut self, value: i64) {
        self.write_bytes(&value.to_le_bytes());
    }

    fn write_usize(&mut self, value: usize) {
        self.write_u64(value as u64);
    }

    fn write_str(&mut self, value: &str) {
        self.write_u64(value.len() as u64);
        self.write_bytes(value.as_bytes());
    }

    fn write_bool(&mut self, value: bool) {
        self.write_bytes(&[u8::from(value)]);
    }

    const fn finish(self) -> u64 {
        self.0
    }
}

fn digest_fault_trace(trace: &[SchedulerDstFaultEvent]) -> u64 {
    let mut hasher = Fnv64::new();
    hasher.write_u64(trace.len() as u64);
    for event in trace {
        hasher.write_u64(event.tick);
        hasher.write_u64(event.kind as u64);
        hasher.write_usize(event.node_idx);
        hasher.write_u64(event.detail);
    }
    hasher.finish()
}

fn build_fault_plan(seed: u64, config: &SchedulerDstConfig) -> SchedulerFaultPlan {
    let interval_ticks = config.interval_ms.div_ceil(config.tick_ms).max(1);
    let post_heal = interval_ticks.saturating_mul(2).saturating_add(2);
    if !config.enable_faults {
        return SchedulerFaultPlan {
            partition1: None,
            rolling: None,
            crash: None,
            partition2: None,
            end_tick: config
                .ticks
                .max(interval_ticks.saturating_mul(2).saturating_add(1)),
            delay_ticks: 0,
        };
    }

    let mut rng = SplitMix64::new(seed ^ 0x5343_4845_4455_4C31);
    let delay_ticks = config
        .lease_ttl_ms
        .saturating_add(config.max_clock_skew_ms)
        .div_ceil(config.tick_ms)
        .max(1);

    let p1_start = 4 + rng.gen_range(2) as u64;
    let p1_duration = delay_ticks + 6 + rng.gen_range(2) as u64;
    let p1_heal = p1_start + p1_duration;
    let p1_symmetric = rng.gen_bool();
    let p1_selector = rng.next_u64();

    let rolling_start = p1_heal + 1;
    let rolling_restart = rolling_start + 2;
    let rolling_selector = rng.next_u64();

    let crash_tick = rolling_restart + 2;
    let crash_restart = crash_tick + delay_ticks + 2;
    let crash_count = if rng.gen_range(3) == 0 { 2 } else { 1 };
    let crash_selector = rng.next_u64();

    let p2_start = crash_restart + 2;
    let p2_duration = delay_ticks + 6 + rng.gen_range(2) as u64;
    let p2_heal = p2_start + p2_duration;
    let p2_symmetric = !p1_symmetric;
    let p2_selector = rng.next_u64();

    let last_heal_tick = p1_heal.max(p2_heal);
    let end_tick = config.ticks.max(last_heal_tick.saturating_add(post_heal));

    SchedulerFaultPlan {
        partition1: Some(PartitionPlan {
            start_tick: p1_start,
            heal_tick: p1_heal,
            symmetric: p1_symmetric,
            selector: p1_selector,
        }),
        rolling: Some(RollingPlan {
            start_tick: rolling_start,
            restart_tick: rolling_restart,
            selector: rolling_selector,
        }),
        crash: Some(CrashPlan {
            crash_tick,
            restart_tick: crash_restart,
            count: crash_count,
            selector: crash_selector,
        }),
        partition2: Some(PartitionPlan {
            start_tick: p2_start,
            heal_tick: p2_heal,
            symmetric: p2_symmetric,
            selector: p2_selector,
        }),
        end_tick,
        delay_ticks,
    }
}

impl SchedulerSim {
    fn new(seed: u64, config: SchedulerDstConfig) -> Self {
        assert!(config.num_nodes >= 3, "scheduler DST requires >= 3 nodes");
        assert!(
            (64..=256).contains(&config.num_buckets),
            "num_buckets must be within 64..=256"
        );
        assert!(config.tick_ms > 0, "tick_ms must be greater than zero");
        assert!(
            config.lease_ttl_ms > 0,
            "lease_ttl_ms must be greater than zero"
        );
        assert!(
            config.interval_ms > 0,
            "interval_ms must be greater than zero"
        );

        let mut jobs = Vec::new();
        for i in 0..config.alert_monitors {
            let target = format!("monitor-{i}");
            let job_id = target.clone();
            jobs.push(JobDef {
                bucket: assign_job_bucket(&job_id, config.num_buckets),
                job_id,
                kind: JobKind::Alert,
                target,
                interval_ms: config.interval_ms,
            });
        }
        for i in 0..config.ism_policies {
            let alias = format!("logs-{i}-write");
            let job_id = format!("ism-rollover:{alias}");
            jobs.push(JobDef {
                bucket: assign_job_bucket(&job_id, config.num_buckets),
                job_id,
                kind: JobKind::Ism,
                target: alias,
                interval_ms: config.interval_ms,
            });
        }
        for i in 0..config.sm_policies {
            let policy = format!("sm-policy-{i}");
            let job_id = format!("sm-snapshot:{policy}");
            jobs.push(JobDef {
                bucket: assign_job_bucket(&job_id, config.num_buckets),
                job_id,
                kind: JobKind::Sm,
                target: policy,
                interval_ms: config.interval_ms,
            });
        }
        assert!(!jobs.is_empty(), "at least one scheduled job is required");

        let mut skew_rng = SplitMix64::new(seed ^ 0x534B_4557_0000_0001);
        let max_skew_i64 = i64::try_from(config.max_clock_skew_ms).unwrap_or(i64::MAX);
        let nodes: Vec<NodeState> = (0..config.num_nodes)
            .map(|_| {
                let skew_ms = if max_skew_i64 == 0 {
                    0
                } else {
                    skew_rng.gen_i64(-max_skew_i64, max_skew_i64)
                };
                NodeState {
                    alive: true,
                    skew_ms,
                    local_owned: vec![None; usize::from(config.num_buckets)],
                    last_attempted_slot: vec![None; jobs.len()],
                }
            })
            .collect();

        let job_count = jobs.len();
        let mut ism_generation = BTreeMap::new();
        for job in &jobs {
            if job.kind == JobKind::Ism {
                ism_generation.insert(job.target.clone(), 1);
            }
        }

        let mut sim = Self {
            seed,
            clock: SimClock::new(config.initial_unix_ms),
            config,
            tick: 0,
            jobs,
            nodes,
            leases: vec![Lease::Unassigned; 0],
            job_locks: BTreeMap::new(),
            unavailable_since_ms: BTreeMap::new(),
            isolated: BTreeSet::new(),
            partition: None,
            rolling_down_node: None,
            crashed_nodes: Vec::new(),
            fault_plan: SchedulerFaultPlan {
                partition1: None,
                rolling: None,
                crash: None,
                partition2: None,
                end_tick: 0,
                delay_ticks: 0,
            },
            last_heal_tick: 0,
            fault_trace: Vec::new(),
            alert_ledger: BTreeMap::new(),
            ism_ledger: BTreeMap::new(),
            sm_ledger: BTreeMap::new(),
            webhook_idempotency_keys: BTreeSet::new(),
            ism_generation,
            current_job_slot: vec![None; job_count],
            last_success_tick: vec![None; job_count],
            alert_deliveries: 0,
            ism_rollovers: 0,
            sm_snapshots: 0,
            duplicate_alert_deliveries: 0,
            duplicate_ism_rollovers: 0,
            duplicate_sm_snapshots: 0,
            stale_epoch_fences_caught: 0,
            slot_fences_caught: 0,
            fences_bypassed: 0,
            generation_cas_conflicts: 0,
            zombie_probe_attempts: 0,
            crash_failovers: 0,
            graceful_drains: 0,
            rolling_restarts: 0,
            lease_updates: 0,
        };
        sim.fault_plan = build_fault_plan(seed, &sim.config);
        sim.leases = vec![Lease::Unassigned; usize::from(sim.config.num_buckets)];
        sim
    }

    fn active_nodes(&self) -> Vec<usize> {
        (0..self.nodes.len())
            .filter(|&node| self.nodes[node].alive && !self.isolated.contains(&node))
            .collect()
    }

    fn alive_nodes(&self) -> Vec<usize> {
        (0..self.nodes.len())
            .filter(|&node| self.nodes[node].alive)
            .collect()
    }

    fn push_event(&mut self, kind: SchedulerDstFaultKind, node_idx: usize, detail: u64) {
        self.fault_trace.push(SchedulerDstFaultEvent {
            tick: self.tick,
            kind,
            node_idx,
            detail,
        });
    }

    fn bootstrap_leases(&mut self, now_ms: u64) {
        let active = self.active_nodes();
        let expires_at_ms = now_ms.saturating_add(self.config.lease_ttl_ms);
        for bucket in 0..self.leases.len() {
            if let Some(owner) = rendezvous_owner(bucket as u16, &active) {
                self.leases[bucket] = Lease::Owned {
                    owner,
                    epoch: 1,
                    expires_at_ms,
                };
            }
        }
        self.resync_local_views();
        self.lease_updates = self.lease_updates.saturating_add(1);
    }

    fn resync_local_views(&mut self) {
        let bucket_count = usize::from(self.config.num_buckets);
        for node in &mut self.nodes {
            node.local_owned.clear();
            node.local_owned.resize(bucket_count, None);
        }
        for bucket in 0..self.leases.len() {
            if let Lease::Owned {
                owner,
                epoch,
                expires_at_ms,
            } = self.leases[bucket].clone()
                && self.nodes[owner].alive
            {
                self.nodes[owner].local_owned[bucket] = Some(LocalLease {
                    epoch,
                    expires_at_ms,
                });
            }
        }
    }

    fn graceful_handoff(
        &mut self,
        bucket: usize,
        old_owner: usize,
        new_owner: usize,
        now_ms: u64,
        epoch: u64,
    ) -> bool {
        let draining = Lease::Draining {
            old_owner,
            new_owner,
            epoch,
            drain_started_at_ms: now_ms,
        };
        // Owned -> Draining CAS.
        if !matches!(
            self.leases[bucket],
            Lease::Owned {
                owner,
                epoch: current_epoch,
                ..
            } if owner == old_owner && current_epoch == epoch
        ) {
            return false;
        }
        self.leases[bucket] = draining;
        // In-flight tracker is empty in deterministic ticks, so drain ACK succeeds immediately.
        let next_epoch = epoch.saturating_add(1);
        let expires_at_ms = now_ms.saturating_add(self.config.lease_ttl_ms);
        self.leases[bucket] = Lease::Owned {
            owner: new_owner,
            epoch: next_epoch,
            expires_at_ms,
        };
        self.nodes[old_owner].local_owned[bucket] = None;
        self.nodes[new_owner].local_owned[bucket] = Some(LocalLease {
            epoch: next_epoch,
            expires_at_ms,
        });
        self.graceful_drains = self.graceful_drains.saturating_add(1);
        self.lease_updates = self.lease_updates.saturating_add(2);
        true
    }

    fn rebalance_membership(&mut self, now_ms: u64, active: &[usize]) {
        if active.is_empty() {
            return;
        }
        let before_drains = self.graceful_drains;
        let expires_at_ms = now_ms.saturating_add(self.config.lease_ttl_ms);
        for bucket in 0..self.leases.len() {
            let desired = rendezvous_owner(bucket as u16, active);
            match self.leases[bucket].clone() {
                Lease::Unassigned => {
                    if let Some(owner) = desired {
                        let next_epoch = 1;
                        self.leases[bucket] = Lease::Owned {
                            owner,
                            epoch: next_epoch,
                            expires_at_ms,
                        };
                        self.nodes[owner].local_owned[bucket] = Some(LocalLease {
                            epoch: next_epoch,
                            expires_at_ms,
                        });
                        self.lease_updates = self.lease_updates.saturating_add(1);
                    }
                }
                Lease::Owned { owner, epoch, .. } => {
                    if let Some(new_owner) = desired
                        && new_owner != owner
                    {
                        if active.contains(&owner) {
                            self.graceful_handoff(bucket, owner, new_owner, now_ms, epoch);
                        } else {
                            self.unavailable_since_ms.entry(owner).or_insert(now_ms);
                        }
                    }
                }
                Lease::Draining {
                    old_owner,
                    new_owner,
                    epoch,
                    ..
                } => {
                    let next_epoch = epoch.saturating_add(1);
                    self.leases[bucket] = Lease::Owned {
                        owner: new_owner,
                        epoch: next_epoch,
                        expires_at_ms,
                    };
                    self.nodes[old_owner].local_owned[bucket] = None;
                    self.nodes[new_owner].local_owned[bucket] = Some(LocalLease {
                        epoch: next_epoch,
                        expires_at_ms,
                    });
                    self.graceful_drains = self.graceful_drains.saturating_add(1);
                    self.lease_updates = self.lease_updates.saturating_add(1);
                }
            }
        }
        let drained = self.graceful_drains.saturating_sub(before_drains);
        if drained > 0 {
            self.push_event(
                SchedulerDstFaultKind::GracefulDrainHandoff,
                usize::MAX,
                drained as u64,
            );
        }
    }

    fn renew_leases(&mut self, now_ms: u64, active: &[usize]) {
        let expires_at_ms = now_ms.saturating_add(self.config.lease_ttl_ms);
        for bucket in 0..self.leases.len() {
            if let Lease::Owned {
                owner,
                epoch,
                expires_at_ms: current_expires,
            } = self.leases[bucket].clone()
                && active.contains(&owner)
            {
                self.leases[bucket] = Lease::Owned {
                    owner,
                    epoch,
                    expires_at_ms,
                };
                if let Some(local) = self.nodes[owner].local_owned[bucket].as_mut() {
                    local.epoch = epoch;
                    local.expires_at_ms = expires_at_ms;
                } else {
                    self.nodes[owner].local_owned[bucket] = Some(LocalLease {
                        epoch,
                        expires_at_ms,
                    });
                }
                let _ = current_expires;
                self.lease_updates = self.lease_updates.saturating_add(1);
            }
        }
    }

    fn claim_unavailable_buckets(&mut self, now_ms: u64, active: &[usize]) {
        if active.is_empty() {
            return;
        }
        let failover_delay_ms = self
            .config
            .lease_ttl_ms
            .saturating_add(self.config.max_clock_skew_ms);
        let mut claimed = 0usize;
        for bucket in 0..self.leases.len() {
            let Lease::Owned {
                owner,
                epoch,
                expires_at_ms,
            } = self.leases[bucket].clone()
            else {
                continue;
            };
            if active.contains(&owner) {
                continue;
            }
            let Some(unavailable_at_ms) = self.unavailable_since_ms.get(&owner).copied() else {
                continue;
            };
            let eligible_at_ms = unavailable_at_ms
                .saturating_add(failover_delay_ms)
                .max(expires_at_ms.saturating_add(self.config.max_clock_skew_ms));
            if now_ms < eligible_at_ms {
                continue;
            }
            let Some(new_owner) = rendezvous_owner(bucket as u16, active) else {
                continue;
            };
            if new_owner == owner {
                continue;
            }
            let next_epoch = epoch.saturating_add(1);
            let new_expires = now_ms.saturating_add(self.config.lease_ttl_ms);
            self.leases[bucket] = Lease::Owned {
                owner: new_owner,
                epoch: next_epoch,
                expires_at_ms: new_expires,
            };
            self.nodes[new_owner].local_owned[bucket] = Some(LocalLease {
                epoch: next_epoch,
                expires_at_ms: new_expires,
            });
            self.crash_failovers = self.crash_failovers.saturating_add(1);
            self.lease_updates = self.lease_updates.saturating_add(1);
            claimed += 1;
        }
        if claimed > 0 {
            self.push_event(
                SchedulerDstFaultKind::CrashFailover,
                usize::MAX,
                claimed as u64,
            );
        }
    }

    fn choose_isolated_nodes(&self, alive: &[usize], selector: u64) -> Vec<usize> {
        let max_isolated = alive.len().saturating_sub(3).clamp(1, 2).min(alive.len());
        let mut rng = SplitMix64::new(selector);
        let mut best_score = (0u32, 0usize);
        let mut best_candidates: Vec<Vec<usize>> = Vec::new();
        let masks = 1u32 << alive.len();
        for mask in 1u32..masks {
            if mask.count_ones() as usize > max_isolated {
                continue;
            }
            let subset: Vec<usize> = (0..alive.len())
                .filter(|bit| mask & (1u32 << bit) != 0)
                .map(|bit| alive[bit])
                .collect();
            let mut kinds = 0u8;
            let mut jobs_covered = 0usize;
            for job in &self.jobs {
                let owner = match self.leases[usize::from(job.bucket)] {
                    Lease::Owned { owner, .. } => Some(owner),
                    _ => None,
                };
                if let Some(owner) = owner
                    && subset.contains(&owner)
                {
                    kinds |= job.kind.kind_bit();
                    jobs_covered += 1;
                }
            }
            let score = (kinds.count_ones(), jobs_covered);
            if score > best_score {
                best_score = score;
                best_candidates.clear();
                best_candidates.push(subset);
            } else if score == best_score {
                best_candidates.push(subset);
            }
        }
        if best_candidates.is_empty() {
            return alive.first().copied().into_iter().collect();
        }
        let pick = rng.gen_range(best_candidates.len());
        best_candidates.swap_remove(pick)
    }

    fn install_partition(&mut self, now_ms: u64, plan: PartitionPlan) {
        let alive = self.alive_nodes();
        let isolated = self.choose_isolated_nodes(&alive, plan.selector);
        let mut mask = 0u64;
        for &node in &isolated {
            self.unavailable_since_ms.insert(node, now_ms);
            mask |= 1u64 << node;
        }
        self.isolated = isolated.iter().copied().collect();
        let mut stale_owners = Vec::with_capacity(isolated.len());
        for &node in &isolated {
            let mut stale_jobs = Vec::new();
            for (job_idx, job) in self.jobs.iter().enumerate() {
                if let Some(local) = self.nodes[node].local_owned[usize::from(job.bucket)] {
                    let stale_generation = if job.kind == JobKind::Ism {
                        Some(self.ism_generation.get(&job.target).copied().unwrap_or(1))
                    } else {
                        None
                    };
                    stale_jobs.push(StaleJob {
                        job_idx,
                        stale_epoch: local.epoch,
                        stale_generation,
                    });
                }
            }
            stale_owners.push(StaleOwner { node, stale_jobs });
        }
        self.partition = Some(PartitionRuntime {
            isolated: isolated.clone(),
            symmetric: plan.symmetric,
            takeover_tick: self.tick.saturating_add(self.fault_plan.delay_ticks),
            stale_owners,
        });
        let active = self.active_nodes();
        self.rebalance_membership(now_ms, &active);
        let first = isolated.first().copied().unwrap_or(usize::MAX);
        self.push_event(
            if plan.symmetric {
                SchedulerDstFaultKind::SymmetricPartition
            } else {
                SchedulerDstFaultKind::AsymmetricPartition
            },
            first,
            mask,
        );
    }

    fn heal_partition(&mut self, now_ms: u64) {
        let Some(partition) = self.partition.take() else {
            return;
        };
        self.isolated.clear();
        for &node in &partition.isolated {
            self.unavailable_since_ms.remove(&node);
        }
        self.resync_local_views();
        let active = self.active_nodes();
        self.rebalance_membership(now_ms, &active);
        self.last_heal_tick = self.last_heal_tick.max(self.tick);
        let _ = partition.symmetric;
        self.push_event(
            SchedulerDstFaultKind::PartitionHeal,
            partition.isolated.first().copied().unwrap_or(usize::MAX),
            partition.isolated.len() as u64,
        );
    }

    fn crash_nodes(&mut self, now_ms: u64, plan: CrashPlan) {
        let alive = self.alive_nodes();
        if alive.is_empty() {
            return;
        }
        let mut pool = alive;
        let mut rng = SplitMix64::new(plan.selector);
        let max_crash = pool.len().saturating_sub(3).max(1);
        let count = plan.count.clamp(1, max_crash).min(pool.len());
        for i in 0..count {
            let remaining = pool.len() - i;
            let pick = i + rng.gen_range(remaining);
            pool.swap(i, pick);
        }
        let mut crashed = pool[..count].to_vec();
        crashed.sort_unstable();
        let mut mask = 0u64;
        for &node in &crashed {
            self.nodes[node].alive = false;
            self.nodes[node].local_owned.fill(None);
            self.nodes[node].last_attempted_slot.fill(None);
            self.unavailable_since_ms.insert(node, now_ms);
            mask |= 1u64 << node;
        }
        self.crashed_nodes = crashed.clone();
        let active = self.active_nodes();
        self.rebalance_membership(now_ms, &active);
        self.push_event(
            SchedulerDstFaultKind::NodeCrash,
            crashed.first().copied().unwrap_or(usize::MAX),
            mask,
        );
    }

    fn restart_crashed_nodes(&mut self, now_ms: u64) {
        let crashed = std::mem::take(&mut self.crashed_nodes);
        if crashed.is_empty() {
            return;
        }
        let mut mask = 0u64;
        for &node in &crashed {
            self.nodes[node].alive = true;
            self.nodes[node].local_owned.fill(None);
            self.nodes[node].last_attempted_slot.fill(None);
            self.unavailable_since_ms.remove(&node);
            mask |= 1u64 << node;
        }
        self.resync_local_views();
        let active = self.active_nodes();
        self.rebalance_membership(now_ms, &active);
        self.push_event(
            SchedulerDstFaultKind::NodeRestart,
            crashed.first().copied().unwrap_or(usize::MAX),
            mask,
        );
    }

    fn rolling_shutdown(&mut self, now_ms: u64, plan: RollingPlan) {
        let alive = self.alive_nodes();
        if alive.is_empty() {
            return;
        }
        let mut rng = SplitMix64::new(plan.selector);
        let node = alive[rng.gen_range(alive.len())];
        let remaining: Vec<usize> = alive.iter().copied().filter(|&n| n != node).collect();
        let before_drains = self.graceful_drains;
        for bucket in 0..self.leases.len() {
            let Lease::Owned { owner, epoch, .. } = self.leases[bucket].clone() else {
                continue;
            };
            if owner != node {
                continue;
            }
            if remaining.is_empty() {
                self.leases[bucket] = Lease::Unassigned;
                self.nodes[node].local_owned[bucket] = None;
            } else if let Some(new_owner) = rendezvous_owner(bucket as u16, &remaining) {
                self.graceful_handoff(bucket, owner, new_owner, now_ms, epoch);
            }
        }
        self.nodes[node].alive = false;
        self.nodes[node].local_owned.fill(None);
        self.nodes[node].last_attempted_slot.fill(None);
        self.rolling_down_node = Some(node);
        self.rolling_restarts = self.rolling_restarts.saturating_add(1);
        let drained = self.graceful_drains.saturating_sub(before_drains);
        if drained > 0 {
            self.push_event(
                SchedulerDstFaultKind::GracefulDrainHandoff,
                node,
                drained as u64,
            );
        }
        self.rebalance_membership(now_ms, &remaining);
        self.push_event(
            SchedulerDstFaultKind::RollingRestartStart,
            node,
            drained as u64,
        );
    }

    fn rolling_restart_node(&mut self, now_ms: u64) {
        let Some(node) = self.rolling_down_node.take() else {
            return;
        };
        self.nodes[node].alive = true;
        self.nodes[node].local_owned.fill(None);
        self.nodes[node].last_attempted_slot.fill(None);
        self.unavailable_since_ms.remove(&node);
        self.push_event(SchedulerDstFaultKind::RollingRestartFinish, node, 0);
        let active = self.active_nodes();
        self.rebalance_membership(now_ms, &active);
    }

    fn apply_scheduled_faults(&mut self, now_ms: u64) {
        let tick = self.tick;
        let plan = self.fault_plan;
        if let Some(partition) = plan.partition1 {
            if partition.start_tick == tick {
                self.install_partition(now_ms, partition);
            }
            if partition.heal_tick == tick {
                self.heal_partition(now_ms);
            }
        }
        if let Some(rolling) = plan.rolling {
            if rolling.start_tick == tick {
                self.rolling_shutdown(now_ms, rolling);
            }
            if rolling.restart_tick == tick {
                self.rolling_restart_node(now_ms);
            }
        }
        if let Some(crash) = plan.crash {
            if crash.crash_tick == tick {
                self.crash_nodes(now_ms, crash);
            }
            if crash.restart_tick == tick {
                self.restart_crashed_nodes(now_ms);
            }
        }
        if let Some(partition) = plan.partition2 {
            if partition.start_tick == tick {
                self.install_partition(now_ms, partition);
            }
            if partition.heal_tick == tick {
                self.heal_partition(now_ms);
            }
        }
    }

    fn try_acquire_slot(
        &mut self,
        job_id: &str,
        slot_ms: u64,
        node_idx: usize,
        bucket_epoch: u64,
    ) -> LockAttempt {
        let fencing_enabled = self.config.fencing_mode.is_enabled();
        let (already, stale, next_seq_no, max_epoch_after) = {
            let entry = self.job_locks.entry(job_id.to_owned()).or_default();
            let already = entry.slots.contains_key(&slot_ms);
            let stale = bucket_epoch < entry.max_epoch;
            let next_seq = entry.next_seq_no.saturating_add(1);
            (already, stale, next_seq, entry.max_epoch.max(bucket_epoch))
        };
        if fencing_enabled {
            if already {
                self.slot_fences_caught = self.slot_fences_caught.saturating_add(1);
                return LockAttempt::AlreadyExecuted;
            }
            if stale {
                self.stale_epoch_fences_caught = self.stale_epoch_fences_caught.saturating_add(1);
                return LockAttempt::StaleEpoch;
            }
        } else if already || stale {
            self.fences_bypassed = self.fences_bypassed.saturating_add(1);
        }
        let entry = self
            .job_locks
            .get_mut(job_id)
            .expect("job lock entry inserted above");
        entry.next_seq_no = next_seq_no;
        entry.max_epoch = max_epoch_after;
        entry.slots.insert(
            slot_ms,
            SlotLockRecord {
                owner_node: node_idx,
                bucket_epoch,
                seq_no: next_seq_no,
            },
        );
        LockAttempt::Acquired
    }

    fn execute_job(
        &mut self,
        job_idx: usize,
        slot_ms: u64,
        node_idx: usize,
        bucket_epoch: u64,
        expected_generation: Option<u64>,
    ) {
        let job_id = self.jobs[job_idx].job_id.clone();
        if self.try_acquire_slot(&job_id, slot_ms, node_idx, bucket_epoch) != LockAttempt::Acquired
        {
            return;
        }
        let kind = self.jobs[job_idx].kind;
        let target = self.jobs[job_idx].target.clone();
        match kind {
            JobKind::Alert => {
                let idempotency = format!("{target}:trigger-1:action-1:{slot_ms}");
                self.webhook_idempotency_keys.insert(idempotency);
                let count = self.alert_ledger.entry((target, slot_ms)).or_insert(0);
                *count += 1;
                if *count > 1 {
                    self.duplicate_alert_deliveries =
                        self.duplicate_alert_deliveries.saturating_add(1);
                }
                self.alert_deliveries = self.alert_deliveries.saturating_add(1);
                self.last_success_tick[job_idx] = Some(self.tick);
            }
            JobKind::Ism => {
                let current = self.ism_generation.get(&target).copied().unwrap_or(1);
                let expected = expected_generation.unwrap_or(current);
                if expected != current {
                    if self.config.fencing_mode.is_enabled() {
                        self.generation_cas_conflicts =
                            self.generation_cas_conflicts.saturating_add(1);
                        return;
                    }
                    self.fences_bypassed = self.fences_bypassed.saturating_add(1);
                }
                let count = self
                    .ism_ledger
                    .entry((target.clone(), expected))
                    .or_insert(0);
                *count += 1;
                if *count > 1 {
                    self.duplicate_ism_rollovers = self.duplicate_ism_rollovers.saturating_add(1);
                }
                self.ism_rollovers = self.ism_rollovers.saturating_add(1);
                if expected >= current {
                    self.ism_generation
                        .insert(target, expected.saturating_add(1));
                }
                self.last_success_tick[job_idx] = Some(self.tick);
            }
            JobKind::Sm => {
                let count = self.sm_ledger.entry((target, slot_ms)).or_insert(0);
                *count += 1;
                if *count > 1 {
                    self.duplicate_sm_snapshots = self.duplicate_sm_snapshots.saturating_add(1);
                }
                self.sm_snapshots = self.sm_snapshots.saturating_add(1);
                self.last_success_tick[job_idx] = Some(self.tick);
            }
        }
    }

    fn run_node_scheduler(&mut self, node_idx: usize, base_now_ms: u64) {
        let is_isolated = self.isolated.contains(&node_idx);
        let local_now = skewed_now(base_now_ms, self.nodes[node_idx].skew_ms);
        let job_count = self.jobs.len();
        for job_idx in 0..job_count {
            let bucket = usize::from(self.jobs[job_idx].bucket);
            let interval_ms = self.jobs[job_idx].interval_ms;
            let Some(local) = self.nodes[node_idx].local_owned[bucket] else {
                continue;
            };
            if local_now >= local.expires_at_ms {
                continue;
            }
            let slot_ms = (local_now / interval_ms) * interval_ms;
            if let Some(previous) = self.nodes[node_idx].last_attempted_slot[job_idx]
                && previous >= slot_ms
            {
                continue;
            }
            self.nodes[node_idx].last_attempted_slot[job_idx] = Some(slot_ms);
            if !is_isolated {
                self.current_job_slot[job_idx] = Some(slot_ms);
            }
            self.execute_job(job_idx, slot_ms, node_idx, local.epoch, None);
        }
    }

    fn run_zombie_probes(&mut self, base_now_ms: u64) {
        let Some(partition) = self.partition.as_ref() else {
            return;
        };
        if self.tick < partition.takeover_tick {
            return;
        }
        let mut probes: Vec<(usize, usize, u64, Option<u64>, u64)> = Vec::new();
        for stale_owner in &partition.stale_owners {
            for stale_job in &stale_owner.stale_jobs {
                let interval_ms = self.jobs[stale_job.job_idx].interval_ms;
                let slot_ms = self.current_job_slot[stale_job.job_idx]
                    .unwrap_or_else(|| (base_now_ms / interval_ms) * interval_ms);
                probes.push((
                    stale_job.job_idx,
                    stale_owner.node,
                    stale_job.stale_epoch,
                    stale_job.stale_generation,
                    slot_ms,
                ));
            }
        }
        let first_isolated = partition.isolated.first().copied().unwrap_or(usize::MAX);
        if probes.is_empty() {
            return;
        }
        let mut attempts = 0usize;
        for (job_idx, node_idx, stale_epoch, stale_generation, slot_ms) in probes {
            let job_id = self.jobs[job_idx].job_id.clone();
            let future_allowed = self
                .job_locks
                .get(&job_id)
                .is_some_and(|entry| entry.max_epoch > stale_epoch);
            let interval_ms = self.jobs[job_idx].interval_ms;
            self.execute_job(job_idx, slot_ms, node_idx, stale_epoch, stale_generation);
            self.zombie_probe_attempts = self.zombie_probe_attempts.saturating_add(1);
            attempts += 1;
            if future_allowed {
                let future_slot = slot_ms.saturating_add(interval_ms);
                self.execute_job(
                    job_idx,
                    future_slot,
                    node_idx,
                    stale_epoch,
                    stale_generation,
                );
                self.zombie_probe_attempts = self.zombie_probe_attempts.saturating_add(1);
                attempts += 1;
            }
        }
        if attempts > 0 {
            self.push_event(
                SchedulerDstFaultKind::ZombieStaleEpochAttempt,
                first_isolated,
                attempts as u64,
            );
        }
    }

    fn compute_state_digest(&self, trace_digest: u64, stalled_jobs: usize) -> u64 {
        let mut hasher = Fnv64::new();
        hasher.write_u64(self.seed);
        hasher.write_usize(self.nodes.len());
        hasher.write_usize(usize::from(self.config.num_buckets));
        hasher.write_u64(trace_digest);
        hasher.write_u64(self.alert_deliveries as u64);
        hasher.write_u64(self.ism_rollovers as u64);
        hasher.write_u64(self.sm_snapshots as u64);
        hasher.write_u64(self.duplicate_alert_deliveries as u64);
        hasher.write_u64(self.duplicate_ism_rollovers as u64);
        hasher.write_u64(self.duplicate_sm_snapshots as u64);
        hasher.write_u64(self.stale_epoch_fences_caught as u64);
        hasher.write_u64(self.slot_fences_caught as u64);
        hasher.write_u64(self.fences_bypassed as u64);
        hasher.write_u64(self.generation_cas_conflicts as u64);
        hasher.write_u64(self.crash_failovers as u64);
        hasher.write_u64(self.graceful_drains as u64);
        hasher.write_u64(stalled_jobs as u64);
        for ((mile, slot), count) in &self.alert_ledger {
            hasher.write_str(mile);
            hasher.write_u64(*slot);
            hasher.write_u64(*count as u64);
        }
        for ((alias, generation), count) in &self.ism_ledger {
            hasher.write_str(alias);
            hasher.write_u64(*generation);
            hasher.write_u64(*count as u64);
        }
        for ((policy, slot), count) in &self.sm_ledger {
            hasher.write_str(policy);
            hasher.write_u64(*slot);
            hasher.write_u64(*count as u64);
        }
        for key in &self.webhook_idempotency_keys {
            hasher.write_str(key);
        }
        for (alias, generation) in &self.ism_generation {
            hasher.write_str(alias);
            hasher.write_u64(*generation);
        }
        for (bucket, lease) in self.leases.iter().enumerate() {
            hasher.write_usize(bucket);
            match lease {
                Lease::Unassigned => hasher.write_u64(0),
                Lease::Owned { owner, epoch, .. } => {
                    hasher.write_u64(1);
                    hasher.write_usize(*owner);
                    hasher.write_u64(*epoch);
                }
                Lease::Draining {
                    old_owner,
                    new_owner,
                    epoch,
                    ..
                } => {
                    hasher.write_u64(2);
                    hasher.write_usize(*old_owner);
                    hasher.write_usize(*new_owner);
                    hasher.write_u64(*epoch);
                }
            }
        }
        for node in &self.nodes {
            hasher.write_bool(node.alive);
            hasher.write_i64(node.skew_ms);
        }
        hasher.finish()
    }

    fn finish(self, stalled_jobs: usize) -> SchedulerDstSeedReport {
        let fault_trace_digest = digest_fault_trace(&self.fault_trace);
        let state_digest = self.compute_state_digest(fault_trace_digest, stalled_jobs);
        SchedulerDstSeedReport {
            seed: self.seed,
            num_nodes: self.nodes.len(),
            num_buckets: self.config.num_buckets,
            ticks_executed: self.fault_plan.end_tick,
            state_digest,
            fault_trace_digest,
            fault_trace: self.fault_trace,
            alert_deliveries: self.alert_deliveries,
            ism_rollovers: self.ism_rollovers,
            sm_snapshots: self.sm_snapshots,
            duplicate_alert_deliveries: self.duplicate_alert_deliveries,
            duplicate_ism_rollovers: self.duplicate_ism_rollovers,
            duplicate_sm_snapshots: self.duplicate_sm_snapshots,
            stale_epoch_fences_caught: self.stale_epoch_fences_caught,
            slot_fences_caught: self.slot_fences_caught,
            fences_bypassed: self.fences_bypassed,
            generation_cas_conflicts: self.generation_cas_conflicts,
            zombie_probe_attempts: self.zombie_probe_attempts,
            crash_failovers: self.crash_failovers,
            graceful_drains: self.graceful_drains,
            permanently_stalled_jobs: stalled_jobs,
            rolling_restarts: self.rolling_restarts,
            unique_webhook_idempotency_keys: self.webhook_idempotency_keys.len(),
            lease_updates: self.lease_updates,
        }
    }

    fn run(mut self) -> SchedulerDstSeedReport {
        let now0 = self.clock.now_unix_ms();
        self.bootstrap_leases(now0);
        let end_tick = self.fault_plan.end_tick;
        for tick in 0..end_tick {
            self.tick = tick;
            if tick > 0 {
                self.clock.advance_ms(self.config.tick_ms);
            }
            let now_ms = self.clock.now_unix_ms();
            self.apply_scheduled_faults(now_ms);
            let active = self.active_nodes();
            self.renew_leases(now_ms, &active);
            self.claim_unavailable_buckets(now_ms, &active);
            for node_idx in 0..self.nodes.len() {
                if self.nodes[node_idx].alive && !self.isolated.contains(&node_idx) {
                    self.run_node_scheduler(node_idx, now_ms);
                }
            }
            for node_idx in 0..self.nodes.len() {
                if self.nodes[node_idx].alive && self.isolated.contains(&node_idx) {
                    self.run_node_scheduler(node_idx, now_ms);
                }
            }
            if self.partition.is_some() {
                self.run_zombie_probes(now_ms);
            }
        }
        let liveness_tick = if self.config.enable_faults {
            self.last_heal_tick
        } else {
            0
        };
        let stalled_jobs = self
            .jobs
            .iter()
            .enumerate()
            .filter(|(job_idx, _)| {
                !self.last_success_tick[*job_idx].is_some_and(|tick| tick > liveness_tick)
            })
            .count();
        self.finish(stalled_jobs)
    }
}

/// Runs a single deterministic 5-node scheduler failover DST seed.
///
/// # Panics
///
/// Panics if the configuration is invalid.
#[must_use]
pub fn run_scheduler_dst_seed(seed: u64, config: &SchedulerDstConfig) -> SchedulerDstSeedReport {
    SchedulerSim::new(seed, config.clone()).run()
}

/// Runs a deterministic range of scheduler DST seeds (`start_seed..start_seed + count`).
///
/// # Panics
///
/// Panics if the configuration is invalid.
#[must_use]
pub fn run_scheduler_dst_seeds(
    start_seed: u64,
    count: usize,
    config: &SchedulerDstConfig,
) -> SchedulerDstBatchReport {
    let mut report = SchedulerDstBatchReport {
        start_seed,
        seed_count: count,
        total_alert_deliveries: 0,
        total_ism_rollovers: 0,
        total_sm_snapshots: 0,
        total_duplicate_alert_deliveries: 0,
        total_duplicate_ism_rollovers: 0,
        total_duplicate_sm_snapshots: 0,
        total_stale_epoch_fences_caught: 0,
        total_slot_fences_caught: 0,
        total_fences_bypassed: 0,
        total_generation_cas_conflicts: 0,
        total_zombie_probe_attempts: 0,
        total_crash_failovers: 0,
        total_graceful_drains: 0,
        total_permanently_stalled_jobs: 0,
        clean_seeds: 0,
        batch_digest: 0,
    };
    let mut digests = Vec::with_capacity(count);
    for offset in 0..count {
        let seed = start_seed.wrapping_add(offset as u64);
        let seed_report = run_scheduler_dst_seed(seed, config);
        report.total_alert_deliveries = report
            .total_alert_deliveries
            .saturating_add(seed_report.alert_deliveries);
        report.total_ism_rollovers = report
            .total_ism_rollovers
            .saturating_add(seed_report.ism_rollovers);
        report.total_sm_snapshots = report
            .total_sm_snapshots
            .saturating_add(seed_report.sm_snapshots);
        report.total_duplicate_alert_deliveries = report
            .total_duplicate_alert_deliveries
            .saturating_add(seed_report.duplicate_alert_deliveries);
        report.total_duplicate_ism_rollovers = report
            .total_duplicate_ism_rollovers
            .saturating_add(seed_report.duplicate_ism_rollovers);
        report.total_duplicate_sm_snapshots = report
            .total_duplicate_sm_snapshots
            .saturating_add(seed_report.duplicate_sm_snapshots);
        report.total_stale_epoch_fences_caught = report
            .total_stale_epoch_fences_caught
            .saturating_add(seed_report.stale_epoch_fences_caught);
        report.total_slot_fences_caught = report
            .total_slot_fences_caught
            .saturating_add(seed_report.slot_fences_caught);
        report.total_fences_bypassed = report
            .total_fences_bypassed
            .saturating_add(seed_report.fences_bypassed);
        report.total_generation_cas_conflicts = report
            .total_generation_cas_conflicts
            .saturating_add(seed_report.generation_cas_conflicts);
        report.total_zombie_probe_attempts = report
            .total_zombie_probe_attempts
            .saturating_add(seed_report.zombie_probe_attempts);
        report.total_crash_failovers = report
            .total_crash_failovers
            .saturating_add(seed_report.crash_failovers);
        report.total_graceful_drains = report
            .total_graceful_drains
            .saturating_add(seed_report.graceful_drains);
        report.total_permanently_stalled_jobs = report
            .total_permanently_stalled_jobs
            .saturating_add(seed_report.permanently_stalled_jobs);
        if seed_report.duplicate_alert_deliveries == 0
            && seed_report.duplicate_ism_rollovers == 0
            && seed_report.duplicate_sm_snapshots == 0
            && seed_report.permanently_stalled_jobs == 0
        {
            report.clean_seeds = report.clean_seeds.saturating_add(1);
        }
        digests.push((seed_report.state_digest, seed_report.fault_trace_digest));
    }
    let mut batch_hasher = Fnv64::new();
    batch_hasher.write_u64(start_seed);
    batch_hasher.write_usize(count);
    for (state_digest, trace_digest) in digests {
        batch_hasher.write_u64(state_digest);
        batch_hasher.write_u64(trace_digest);
    }
    report.batch_digest = batch_hasher.finish();
    report
}

// ---------------------------------------------------------------------------
// Turmoil 5-node wire simulation
// ---------------------------------------------------------------------------

const WIRE_PORT: u16 = 9331;
const WIRE_MAGIC: [u8; 4] = *b"QSDW";
const WIRE_PAYLOAD_LEN: usize = 24;
const WIRE_HOSTS: [&str; 5] = ["node-0", "node-1", "node-2", "node-3", "node-4"];
const WIRE_ENTITIES: usize = 5;
const WIRE_VALUES_PER_ENTITY: u64 = 2;

/// Report from the deterministic 5-node turmoil scheduler wire simulation.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SchedulerTurmoilWireReport {
    /// Seed used for turmoil network randomness and simulation.
    pub seed: u64,
    /// Number of simulation steps executed.
    pub steps: u64,
    /// Total request frames handed to the simulated transport.
    pub frames_sent: usize,
    /// Request frames accepted by the simulated transport.
    pub frames_sent_ok: usize,
    /// Total request and response frames received.
    pub frames_received: usize,
    /// Parsed request payloads processed by sink nodes.
    pub requests_received: usize,
    /// Parsed response payloads received by clients.
    pub responses_received: usize,
    /// Unique webhook deliveries recorded by idempotency key (`kind=0`).
    pub unique_webhook_deliveries: usize,
    /// Unique ISM rollover deliveries recorded by `(alias, generation)` (`kind=1`).
    pub unique_rollover_deliveries: usize,
    /// Expected unique webhook deliveries (`WIRE_ENTITIES * WIRE_VALUES_PER_ENTITY`).
    pub expected_webhook_deliveries: usize,
    /// Expected unique rollover deliveries (`WIRE_ENTITIES * WIRE_VALUES_PER_ENTITY`).
    pub expected_rollover_deliveries: usize,
    /// Duplicate wire attempts fenced before applying a second side effect.
    pub duplicate_attempts_fenced: usize,
    /// Stale `bucket_epoch` attempts fenced during the partition/zombie phase.
    pub stale_epoch_fences: usize,
    /// Duplicate side effects that leaked past fencing (MUST be `0`).
    pub duplicate_effect_count: usize,
    /// Rolling-restart `Draining -> Owned` epoch handoffs observed at sinks.
    pub rolling_restart_handoffs: usize,
    /// Expected unique effects that never arrived after heal (MUST be `0`).
    pub missing_deliveries: usize,
    /// Deterministic digest over per-host wire counters.
    pub wire_digest: u64,
}

#[derive(Debug, Default)]
struct WireHostStats {
    frames_sent: usize,
    frames_sent_ok: usize,
    frames_received: usize,
    requests_received: usize,
    responses_received: usize,
    unique_webhook_deliveries: usize,
    unique_rollover_deliveries: usize,
    duplicate_attempts_fenced: usize,
    stale_epoch_fences: usize,
    duplicate_effect_count: usize,
    epoch_advances: usize,
    max_epoch: BTreeMap<(u8, u8), u64>,
    seen: BTreeSet<(u8, u8, u64)>,
}

fn encode_wire_payload(
    kind: u8,
    entity: u8,
    status_or_flags: u8,
    epoch: u64,
    value: u64,
) -> Vec<u8> {
    let mut payload = vec![0u8; WIRE_PAYLOAD_LEN];
    payload[..4].copy_from_slice(&WIRE_MAGIC);
    payload[4] = kind;
    payload[5] = entity;
    payload[6] = status_or_flags;
    payload[8..16].copy_from_slice(&epoch.to_le_bytes());
    payload[16..24].copy_from_slice(&value.to_le_bytes());
    payload
}

fn wire_sink_host(kind: u8, entity: usize) -> usize {
    // Route each (kind, entity) to one deterministic sink node; equals `(entity + 2 + kind) % 5`.
    (entity + 2 + usize::from(kind)) % WIRE_ENTITIES
}

fn wire_owner_host(entity: usize) -> usize {
    entity % WIRE_ENTITIES
}

async fn send_wire_payload(
    link: &TurmoilSimLink,
    sink_addr: SocketAddr,
    payload: Vec<u8>,
    stats: &Arc<Mutex<WireHostStats>>,
) {
    let frame = TransportFrame::new(RpcOpcode::Control, payload);
    let result = link.send_frame_to(&frame, sink_addr).await;
    let mut guard = stats
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    guard.frames_sent = guard.frames_sent.saturating_add(1);
    if result.is_ok() {
        guard.frames_sent_ok = guard.frames_sent_ok.saturating_add(1);
    }
}

async fn dispatch_phase_sends(
    link: &TurmoilSimLink,
    node_idx: usize,
    phase: u64,
    peer_addrs: &[SocketAddr; WIRE_ENTITIES],
    stats: &Arc<Mutex<WireHostStats>>,
) {
    for entity in 0..WIRE_ENTITIES {
        let sink_epoch = if entity == 0 && (phase == 1 || phase == 2 || phase == 3) {
            2
        } else {
            1
        };
        let owner = wire_owner_host(entity);
        let normal_sender = if entity == 0 {
            match phase {
                1 | 2 => node_idx == 1, // backup takes over during rolling restart / zombie phase
                _ => node_idx == 0,
            }
        } else {
            node_idx == owner
        };
        if normal_sender {
            for kind in 0u8..=1 {
                let sink = wire_sink_host(kind, entity);
                for value in 0..WIRE_VALUES_PER_ENTITY {
                    let payload =
                        encode_wire_payload(kind, entity as u8, node_idx as u8, sink_epoch, value);
                    send_wire_payload(link, peer_addrs[sink], payload, stats).await;
                }
            }
        } else if phase == 2 && node_idx == 0 && entity == 0 {
            // Partitioned zombie old owner probes stale epochs; a new value ensures the
            // server's stale-epoch fence (not the duplicate-slot fence) is exercised.
            for kind in 0u8..=1 {
                let sink = wire_sink_host(kind, entity);
                let payload = encode_wire_payload(kind, entity as u8, 0, 1, 900 + u64::from(kind));
                send_wire_payload(link, peer_addrs[sink], payload, stats).await;
            }
        }
    }
}

fn handle_wire_frame(
    frame: &TransportFrame,
    stats: &Arc<Mutex<WireHostStats>>,
) -> Option<TransportFrame> {
    if frame.header.opcode != RpcOpcode::Control {
        return None;
    }
    let payload = &frame.payload;
    if payload.len() != WIRE_PAYLOAD_LEN || payload[..4] != WIRE_MAGIC {
        return None;
    }
    let kind = payload[4];
    let entity = payload[5];
    let _owner = payload[6];
    let epoch = u64::from_le_bytes(payload[8..16].try_into().expect("epoch bytes"));
    let value = u64::from_le_bytes(payload[16..24].try_into().expect("value bytes"));
    let mut guard = stats
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    guard.frames_received = guard.frames_received.saturating_add(1);
    if kind == 2 {
        guard.responses_received = guard.responses_received.saturating_add(1);
        return None;
    }
    if kind > 1 {
        return None;
    }
    guard.requests_received = guard.requests_received.saturating_add(1);
    let entity_key = (kind, entity);
    let previous_max = guard.max_epoch.get(&entity_key).copied().unwrap_or(0);
    let already_seen = guard.seen.contains(&(kind, entity, value));
    // Mirrors the plugin job-lock store: duplicate slot check precedes stale-epoch check.
    if already_seen {
        guard.duplicate_attempts_fenced = guard.duplicate_attempts_fenced.saturating_add(1);
        if epoch > previous_max {
            guard.max_epoch.insert(entity_key, epoch);
            if previous_max < 2 && epoch >= 2 {
                guard.epoch_advances = guard.epoch_advances.saturating_add(1);
            }
        }
        let ack = TransportFrame::new(
            RpcOpcode::Control,
            encode_wire_payload(2, entity, 1, epoch, value),
        );
        return Some(ack);
    }
    if epoch < previous_max {
        guard.stale_epoch_fences = guard.stale_epoch_fences.saturating_add(1);
        let ack = TransportFrame::new(
            RpcOpcode::Control,
            encode_wire_payload(2, entity, 2, epoch, value),
        );
        return Some(ack);
    }
    if epoch > previous_max {
        guard.max_epoch.insert(entity_key, epoch);
        if previous_max < 2 && epoch >= 2 {
            guard.epoch_advances = guard.epoch_advances.saturating_add(1);
        }
    }
    if guard.seen.insert((kind, entity, value)) {
        if kind == 0 {
            guard.unique_webhook_deliveries = guard.unique_webhook_deliveries.saturating_add(1);
        } else {
            guard.unique_rollover_deliveries = guard.unique_rollover_deliveries.saturating_add(1);
        }
    } else {
        guard.duplicate_effect_count = guard.duplicate_effect_count.saturating_add(1);
    }
    let ack = TransportFrame::new(
        RpcOpcode::Control,
        encode_wire_payload(2, entity, 0, epoch, value),
    );
    Some(ack)
}

async fn run_wire_host(
    node_idx: usize,
    phase: Arc<AtomicU64>,
    stats: Arc<Mutex<WireHostStats>>,
) -> turmoil::Result<()> {
    let bind_addr = SocketAddr::new(IpAddr::V4(Ipv4Addr::UNSPECIFIED), WIRE_PORT);
    let placeholder = SocketAddr::new(IpAddr::V4(Ipv4Addr::LOCALHOST), WIRE_PORT);
    let link = TurmoilSimLink::bind(bind_addr, placeholder)
        .await
        .map_err(|err| std::io::Error::other(err.to_string()))?;
    let mut peer_addrs = [placeholder; WIRE_ENTITIES];
    for (idx, host) in WIRE_HOSTS.iter().enumerate() {
        let ip = turmoil::lookup(*host);
        peer_addrs[idx] = SocketAddr::new(ip, WIRE_PORT);
    }
    let mut ticker = tokio::time::interval(Duration::from_millis(25));
    loop {
        tokio::select! {
            _ = ticker.tick() => {
                let current_phase = phase.load(Ordering::Acquire);
                dispatch_phase_sends(&link, node_idx, current_phase, &peer_addrs, &stats).await;
            }
            received = link.recv_frame_from() => {
                if let Ok((frame, from)) = received
                    && let Some(ack) = handle_wire_frame(&frame, &stats)
                    && let Err(err) = link.send_frame_to(&ack, from).await
                {
                    return Err(std::io::Error::other(err.to_string()).into());
                }
            }
        }
    }
}

/// Runs a deterministic 5-node turmoil UDP wire simulation delivering webhook/rollover RPCs
/// under symmetric partition, one-way partition, link drop, heal, and rolling restart.
///
/// # Panics
///
/// Panics if turmoil simulation stepping fails.
#[must_use]
pub fn run_scheduler_turmoil_wire(seed: u64) -> SchedulerTurmoilWireReport {
    let mut builder = turmoil::Builder::new();
    builder
        .rng_seed(seed)
        .tick_duration(Duration::from_millis(10))
        .min_message_latency(Duration::from_millis(1))
        .max_message_latency(Duration::from_millis(4));
    let mut sim = builder.build();
    let phase = Arc::new(AtomicU64::new(0));
    let stats: Vec<Arc<Mutex<WireHostStats>>> = (0..WIRE_ENTITIES)
        .map(|_| Arc::new(Mutex::new(WireHostStats::default())))
        .collect();
    for node_idx in 0..WIRE_ENTITIES {
        let phase = Arc::clone(&phase);
        let node_stats = Arc::clone(&stats[node_idx]);
        sim.host(WIRE_HOSTS[node_idx], move || {
            let phase = Arc::clone(&phase);
            let node_stats = Arc::clone(&node_stats);
            async move { run_wire_host(node_idx, phase, node_stats).await }
        });
    }
    let steps = 240u64;
    for step in 0..steps {
        match step {
            20 => {
                for a in [0usize, 1] {
                    for b in [2usize, 3, 4] {
                        sim.partition(format!("node-{a}"), format!("node-{b}"));
                        sim.partition(format!("node-{b}"), format!("node-{a}"));
                    }
                }
            }
            40 => {
                for a in [0usize, 1] {
                    for b in [2usize, 3, 4] {
                        sim.repair(format!("node-{a}"), format!("node-{b}"));
                        sim.repair(format!("node-{b}"), format!("node-{a}"));
                    }
                }
            }
            55 => phase.store(1, Ordering::Release),
            86 => phase.store(2, Ordering::Release),
            112 => phase.store(3, Ordering::Release),
            125 => {
                for b in [0usize, 1, 2, 3] {
                    sim.partition_oneway("node-4", format!("node-{b}"));
                }
            }
            150 => {
                for b in [0usize, 1, 2, 3] {
                    sim.repair_oneway("node-4", format!("node-{b}"));
                }
            }
            160 => {
                sim.set_link_fail_rate("node-2", "node-3", 0.35);
                sim.set_link_fail_rate("node-3", "node-2", 0.35);
            }
            185 => {
                sim.set_link_fail_rate("node-2", "node-3", 0.0);
                sim.set_link_fail_rate("node-3", "node-2", 0.0);
            }
            _ => {}
        }
        let _finished = sim
            .step()
            .expect("turmoil scheduler wire simulation step must succeed");
    }

    let mut frames_sent = 0usize;
    let mut frames_sent_ok = 0usize;
    let mut frames_received = 0usize;
    let mut requests_received = 0usize;
    let mut responses_received = 0usize;
    let mut unique_webhook_deliveries = 0usize;
    let mut unique_rollover_deliveries = 0usize;
    let mut duplicate_attempts_fenced = 0usize;
    let mut stale_epoch_fences = 0usize;
    let mut duplicate_effect_count = 0usize;
    let mut rolling_restart_handoffs = 0usize;
    let mut digest = Fnv64::new();
    digest.write_u64(seed);
    for node_stats in &stats {
        let guard = node_stats
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        frames_sent = frames_sent.saturating_add(guard.frames_sent);
        frames_sent_ok = frames_sent_ok.saturating_add(guard.frames_sent_ok);
        frames_received = frames_received.saturating_add(guard.frames_received);
        requests_received = requests_received.saturating_add(guard.requests_received);
        responses_received = responses_received.saturating_add(guard.responses_received);
        unique_webhook_deliveries =
            unique_webhook_deliveries.saturating_add(guard.unique_webhook_deliveries);
        unique_rollover_deliveries =
            unique_rollover_deliveries.saturating_add(guard.unique_rollover_deliveries);
        duplicate_attempts_fenced =
            duplicate_attempts_fenced.saturating_add(guard.duplicate_attempts_fenced);
        stale_epoch_fences = stale_epoch_fences.saturating_add(guard.stale_epoch_fences);
        duplicate_effect_count =
            duplicate_effect_count.saturating_add(guard.duplicate_effect_count);
        rolling_restart_handoffs = rolling_restart_handoffs.saturating_add(guard.epoch_advances);
        digest.write_usize(guard.frames_sent);
        digest.write_usize(guard.frames_sent_ok);
        digest.write_usize(guard.frames_received);
        digest.write_usize(guard.unique_webhook_deliveries);
        digest.write_usize(guard.unique_rollover_deliveries);
        digest.write_usize(guard.duplicate_attempts_fenced);
        digest.write_usize(guard.stale_epoch_fences);
        digest.write_usize(guard.epoch_advances);
    }
    let expected_webhook_deliveries = WIRE_ENTITIES * WIRE_VALUES_PER_ENTITY as usize;
    let expected_rollover_deliveries = WIRE_ENTITIES * WIRE_VALUES_PER_ENTITY as usize;
    let missing_deliveries = expected_webhook_deliveries
        .saturating_sub(unique_webhook_deliveries)
        .saturating_add(expected_rollover_deliveries.saturating_sub(unique_rollover_deliveries));
    SchedulerTurmoilWireReport {
        seed,
        steps,
        frames_sent,
        frames_sent_ok,
        frames_received,
        requests_received,
        responses_received,
        unique_webhook_deliveries,
        unique_rollover_deliveries,
        expected_webhook_deliveries,
        expected_rollover_deliveries,
        duplicate_attempts_fenced,
        stale_epoch_fences,
        duplicate_effect_count,
        rolling_restart_handoffs,
        missing_deliveries,
        wire_digest: digest.finish(),
    }
}
