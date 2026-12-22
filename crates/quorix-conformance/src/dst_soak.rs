//! Unified Tier-1 DST soak orchestrator and Tier-2 72-hour chaos burn-in coordinator.
//!
//! This module composes the existing deterministic Tier-1 DST suites into a single
//! seed-range soak driver with deterministic failure reproduction and steady-state RSS
//! monitoring, and generates/validates the 72-hour real-kernel Tier-2 burn-in plan on top
//! of [`crate::chaos_tier2`].

#![deny(unsafe_code)]

use std::any::Any;
use std::collections::BTreeMap;
use std::fmt::Write as _;
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::time::{Instant, SystemTime, UNIX_EPOCH};

use serde::{Deserialize, Serialize};

use crate::chaos_tier2::{
    AcknowledgedWriteLedger, ChaosConfig, ChaosCycleAction, ChaosCycleStep, ObservedDocState,
    file_xxh3_128_hex, generate_chaos_schedule_filtered, verify_acknowledged_writes,
};
use crate::failover_remote_dst::{FailoverDstConfig, run_failover_dst_seed};
use crate::raft_dst::{RaftDstConfig, run_raft_dst_seed};
use crate::scheduler_dst::{SchedulerDstConfig, run_scheduler_dst_seed};

/// Environment variable selecting the Tier-1 soak seed count per subsystem.
pub const QUORIX_SOAK_SEEDS_ENV: &str = "QUORIX_SOAK_SEEDS";
/// Environment variable selecting the Tier-1 soak start seed.
pub const QUORIX_SOAK_START_SEED_ENV: &str = "QUORIX_SOAK_START_SEED";
/// Environment variable selecting the Tier-1 soak batch size.
pub const QUORIX_SOAK_BATCH_SIZE_ENV: &str = "QUORIX_SOAK_BATCH_SIZE";
/// Environment variable receiving a JSON Tier-1 soak report path.
pub const QUORIX_SOAK_REPORT_JSON_ENV: &str = "QUORIX_SOAK_REPORT_JSON";
/// Environment variable receiving a Markdown Tier-1 soak report path.
pub const QUORIX_SOAK_REPORT_MD_ENV: &str = "QUORIX_SOAK_REPORT_MD";

/// Default CI Tier-1 soak seed count per subsystem (2,000 seeds per subsystem).
pub const DEFAULT_TIER1_SOAK_SEEDS: u64 = 2_000;
/// Full release-mode Tier-1 soak seed count per subsystem (100,000+ seeds).
pub const FULL_TIER1_SOAK_SEEDS: u64 = 100_000;
/// Default number of seeds executed between RSS samples.
pub const DEFAULT_TIER1_SOAK_BATCH_SIZE: u64 = 100;
/// Default maximum RSS growth allowed after warmup before a soak is considered leaking.
pub const DEFAULT_RSS_MAX_GROWTH_BYTES: u64 = 32 * 1024 * 1024;
/// Default number of initial RSS samples treated as allocator warmup.
pub const DEFAULT_RSS_WARMUP_SAMPLES: usize = 1;
/// Maximum deterministic failure records retained in a soak report.
pub const MAX_RECORDED_SOAK_FAILURES: usize = 64;

/// Default Tier-2 burn-in duration in hours.
pub const TIER2_BURNIN_HOURS: u64 = 72;
/// Default number of chaos cycles executed per hour of the Tier-2 burn-in.
pub const DEFAULT_TIER2_CYCLES_PER_HOUR: usize = 12;
/// Default continuous RSS sample interval during the Tier-2 burn-in.
pub const DEFAULT_TIER2_RSS_SAMPLE_INTERVAL_S: u64 = 60;
/// Default maximum steady-state RSS slope in bytes per hour for the Tier-2 burn-in.
pub const DEFAULT_TIER2_MAX_RSS_SLOPE_BYTES_PER_HOUR: u64 = 1024 * 1024;
/// Minimum RSS samples required to evaluate a steady-state slope.
pub const DEFAULT_TIER2_MIN_RSS_SAMPLES: usize = 12;

/// Curated permanent PR CI regression seed bank.
///
/// Every seed below reproduces a hard-won deterministic edge case across the Tier-1 DST
/// suites and is exercised on every PR:
/// - `0x5EED_0001`: simultaneous network partition + abrupt crash at quorum boundary.
/// - `0x5EED_0002`: dual zombie S3 `If-Match` CAS race (`412` fencing storm).
/// - `0x5EED_0003`: double leader step-down with in-flight metadata proposals.
/// - `0x5EED_0004`: scheduler rebalance storm during crash/rolling-restart overlap.
/// - `0x5EED_0005`: torn WAL tail on a node that rejoins after power-loss recovery.
/// - `0x5EED_0006`: asymmetric partition paired with rolling restart drain handoff.
/// - `0x5EED_0007`: S3 `503 SlowDown` retries overlapping zombie primary fencing.
/// - `0x5EED_0008`: clock-skew lease expiry race against bucket generation CAS.
/// - `0x5EED_0009`: multi-node crash/recovery with torn tails on two followers.
/// - `0x5EED_000A`: `dm-flakey` `corrupt_bio` power-loss replay with primary failover.
/// - `0x5EED_000B`: learner add/promote membership change under partition.
/// - `0x5EED_000C`: scheduler graceful drain + rebalance storm + zombie probe.
pub const REGRESSION_SEEDS: &[u64] = &[
    0x5EED_0001,
    0x5EED_0002,
    0x5EED_0003,
    0x5EED_0004,
    0x5EED_0005,
    0x5EED_0006,
    0x5EED_0007,
    0x5EED_0008,
    0x5EED_0009,
    0x5EED_000A,
    0x5EED_000B,
    0x5EED_000C,
];

/// Tier-1 DST subsystem identifiers.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SoakSubsystem {
    OpenRaft,
    FailoverRemote,
    Scheduler,
    RssMonitor,
}

impl SoakSubsystem {
    /// Human-readable subsystem identifier.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::OpenRaft => "openraft",
            Self::FailoverRemote => "failover_remote",
            Self::Scheduler => "scheduler",
            Self::RssMonitor => "rss_monitor",
        }
    }
}

/// Invariant violation category tracked by the Tier-1 soak orchestrator.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SoakViolationKind {
    DataLoss,
    SplitBrain,
    DuplicateFiring,
    Linearizability,
    RssGrowth,
}

/// Exact failing seed/subsystem record for deterministic reproduction.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SoakFailure {
    pub subsystem: SoakSubsystem,
    pub seed: u64,
    pub kind: SoakViolationKind,
    pub reason: String,
}

/// Configuration for the unified Tier-1 multi-subsystem DST soak.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Tier1SoakConfig {
    /// First seed of the contiguous range (or first seed in an explicit seed run).
    pub start_seed: u64,
    /// Number of seeds executed per enabled Tier-1 subsystem.
    pub seed_count: u64,
    /// Number of seeds between steady-state RSS samples.
    pub batch_size: u64,
    /// Enables the 5-node OpenRaft consensus/split-brain suite.
    pub enable_raft: bool,
    /// Enables the primary failover + WAL + S3 `412` zombie fencing suite.
    pub enable_failover: bool,
    /// Enables the virtual bucket scheduler duplicate-firing suite.
    pub enable_scheduler: bool,
    /// Enables steady-state RSS sampling across batches.
    pub enable_rss_monitor: bool,
    /// Number of initial RSS samples treated as allocator warmup.
    pub rss_warmup_samples: usize,
    /// Maximum allowed RSS growth after warmup.
    pub rss_max_growth_bytes: u64,
    /// OpenRaft DST configuration.
    pub raft: RaftDstConfig,
    /// Failover/remote-storage DST configuration.
    pub failover: FailoverDstConfig,
    /// Scheduler DST configuration.
    pub scheduler: SchedulerDstConfig,
}

impl Default for Tier1SoakConfig {
    fn default() -> Self {
        Self {
            start_seed: env_u64(QUORIX_SOAK_START_SEED_ENV).unwrap_or(0),
            seed_count: env_u64(QUORIX_SOAK_SEEDS_ENV)
                .filter(|count| *count > 0)
                .unwrap_or(DEFAULT_TIER1_SOAK_SEEDS),
            batch_size: env_u64(QUORIX_SOAK_BATCH_SIZE_ENV)
                .filter(|size| *size > 0)
                .unwrap_or(DEFAULT_TIER1_SOAK_BATCH_SIZE),
            enable_raft: true,
            enable_failover: true,
            enable_scheduler: true,
            enable_rss_monitor: true,
            rss_warmup_samples: DEFAULT_RSS_WARMUP_SAMPLES,
            rss_max_growth_bytes: DEFAULT_RSS_MAX_GROWTH_BYTES,
            raft: RaftDstConfig::default(),
            failover: FailoverDstConfig::default(),
            scheduler: SchedulerDstConfig::default(),
        }
    }
}

impl Tier1SoakConfig {
    /// Builds the fast CI profile while still honoring `QUORIX_SOAK_SEEDS` if set.
    #[must_use]
    pub fn ci() -> Self {
        Self::default()
    }

    /// Builds the full 100,000-seed release soak profile (unless overridden by env).
    #[must_use]
    pub fn full_soak() -> Self {
        let mut config = Self::default();
        if env_u64(QUORIX_SOAK_SEEDS_ENV).is_none() {
            config.seed_count = FULL_TIER1_SOAK_SEEDS;
        }
        if env_u64(QUORIX_SOAK_BATCH_SIZE_ENV).is_none() {
            config.batch_size = 500;
        }
        config
    }
}

/// Aggregate stats for the OpenRaft subsystem soak.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct RaftSoakStats {
    pub seeds: u64,
    pub acknowledged_proposals: u64,
    pub torn_tail_recoveries: u64,
    pub faults_injected: u64,
}

/// Aggregate stats for the failover/remote-storage subsystem soak.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct FailoverSoakStats {
    pub seeds: u64,
    pub acknowledged_writes: u64,
    pub acknowledged_deletes: u64,
    pub failovers_completed: u64,
    pub zombie_412_fenced_attempts: u64,
    pub torn_wal_recoveries: u64,
    pub s3_transient_retries: u64,
}

/// Aggregate stats for the virtual bucket scheduler subsystem soak.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct SchedulerSoakStats {
    pub seeds: u64,
    pub alert_deliveries: u64,
    pub ism_rollovers: u64,
    pub sm_snapshots: u64,
    pub stale_epoch_fences_caught: u64,
    pub slot_fences_caught: u64,
    pub crash_failovers: u64,
    pub graceful_drains: u64,
}

/// Sampled process RSS measurement.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct RssSample {
    pub sequence: u64,
    pub elapsed_ms: u64,
    pub rss_bytes: u64,
}

/// Steady-state RSS report produced by the Tier-1 soak monitor.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct RssSteadyStateReport {
    pub samples: usize,
    pub warmup_samples: usize,
    pub baseline_rss_bytes: u64,
    pub final_rss_bytes: u64,
    pub peak_rss_bytes: u64,
    pub max_growth_bytes: u64,
    pub max_allowed_growth_bytes: u64,
    pub first_exceeding_sequence: Option<u64>,
    pub steady_state: bool,
}

impl RssSteadyStateReport {
    fn disabled() -> Self {
        Self {
            samples: 0,
            warmup_samples: 0,
            baseline_rss_bytes: 0,
            final_rss_bytes: 0,
            peak_rss_bytes: 0,
            max_growth_bytes: 0,
            max_allowed_growth_bytes: 0,
            first_exceeding_sequence: None,
            steady_state: true,
        }
    }
}

/// Full report returned by [`run_tier1_soak`] / [`run_tier1_soak_for_seeds`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Tier1SoakReport {
    pub start_seed: u64,
    pub seed_count_per_subsystem: u64,
    pub total_seed_runs: u64,
    pub batches: u64,
    pub subsystems: Vec<SoakSubsystem>,
    pub raft: RaftSoakStats,
    pub failover: FailoverSoakStats,
    pub scheduler: SchedulerSoakStats,
    pub data_loss_violations: u64,
    pub split_brain_violations: u64,
    pub duplicate_firing_violations: u64,
    pub linearizability_violations: u64,
    pub rss_violations: u64,
    pub failures: Vec<SoakFailure>,
    pub failures_dropped: u64,
    pub rss: RssSteadyStateReport,
    pub elapsed_ms: u64,
    pub completed_at_unix_s: u64,
}

impl Tier1SoakReport {
    /// Returns `true` when every enforced invariant held with zero violations and flat RSS.
    #[must_use]
    pub fn is_clean(&self) -> bool {
        self.data_loss_violations == 0
            && self.split_brain_violations == 0
            && self.duplicate_firing_violations == 0
            && self.linearizability_violations == 0
            && self.rss_violations == 0
            && self.failures.is_empty()
            && self.rss.steady_state
    }

    /// Returns the total number of invariant violations across all categories.
    #[must_use]
    pub fn total_violations(&self) -> u64 {
        self.data_loss_violations
            .saturating_add(self.split_brain_violations)
            .saturating_add(self.duplicate_firing_violations)
            .saturating_add(self.linearizability_violations)
            .saturating_add(self.rss_violations)
    }

    /// Renders the report as pretty-printed JSON.
    pub fn to_json(&self) -> Result<String, serde_json::Error> {
        serde_json::to_string_pretty(self)
    }

    /// Renders a concise Markdown operator report.
    #[must_use]
    pub fn to_markdown(&self) -> String {
        let mut out = String::new();
        let _ = writeln!(out, "# Tier-1 DST Soak Report");
        let _ = writeln!(out);
        let _ = writeln!(
            out,
            "- Status: **{}**",
            if self.is_clean() { "PASS" } else { "FAIL" }
        );
        let _ = writeln!(out, "- Start seed: `{}`", self.start_seed);
        let _ = writeln!(
            out,
            "- Seeds per subsystem: `{}` (total seed runs: `{}`)",
            self.seed_count_per_subsystem, self.total_seed_runs
        );
        let _ = writeln!(out, "- Batches: `{}`", self.batches);
        let _ = writeln!(out, "- Elapsed: `{} ms`", self.elapsed_ms);
        let _ = writeln!(out);
        let _ = writeln!(out, "## Invariants");
        let _ = writeln!(out, "| Invariant | Violations |");
        let _ = writeln!(out, "| --- | ---: |");
        let _ = writeln!(out, "| Data loss | {} |", self.data_loss_violations);
        let _ = writeln!(out, "| Split brain | {} |", self.split_brain_violations);
        let _ = writeln!(
            out,
            "| Duplicate firing | {} |",
            self.duplicate_firing_violations
        );
        let _ = writeln!(
            out,
            "| Linearizability | {} |",
            self.linearizability_violations
        );
        let _ = writeln!(out, "| RSS growth | {} |", self.rss_violations);
        let _ = writeln!(out);
        let _ = writeln!(out, "## Subsystems");
        let _ = writeln!(
            out,
            "- OpenRaft: `{}` seeds, `{}` acknowledged proposals, `{}` torn-tail recoveries",
            self.raft.seeds, self.raft.acknowledged_proposals, self.raft.torn_tail_recoveries
        );
        let _ = writeln!(
            out,
            "- Failover/remote: `{}` seeds, `{}` writes, `{}` zombie-412 fences, `{}` failovers",
            self.failover.seeds,
            self.failover.acknowledged_writes,
            self.failover.zombie_412_fenced_attempts,
            self.failover.failovers_completed
        );
        let _ = writeln!(
            out,
            "- Scheduler: `{}` seeds, `{}` alerts, `{}` ISM rollovers, `{}` SM snapshots",
            self.scheduler.seeds,
            self.scheduler.alert_deliveries,
            self.scheduler.ism_rollovers,
            self.scheduler.sm_snapshots
        );
        let _ = writeln!(
            out,
            "- RSS: `{}` samples, baseline `{}` B, peak `{}` B, growth `{}` B (limit `{}` B), steady-state `{}`",
            self.rss.samples,
            self.rss.baseline_rss_bytes,
            self.rss.peak_rss_bytes,
            self.rss.max_growth_bytes,
            self.rss.max_allowed_growth_bytes,
            self.rss.steady_state
        );
        if !self.failures.is_empty() {
            let _ = writeln!(out);
            let _ = writeln!(out, "## Failing Seeds");
            for failure in &self.failures {
                let _ = writeln!(
                    out,
                    "- `{}` seed `{}` ({:?}): {}",
                    failure.subsystem.as_str(),
                    failure.seed,
                    failure.kind,
                    failure.reason
                );
            }
        }
        out
    }
}

fn env_u64(name: &str) -> Option<u64> {
    std::env::var(name)
        .ok()
        .and_then(|value| value.trim().parse::<u64>().ok())
}

fn unix_now_s() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|duration| duration.as_secs())
        .unwrap_or(0)
}

/// Samples the current process resident set size (`RSS`) in bytes using 100% safe Rust.
#[must_use]
pub fn sample_current_rss_bytes() -> u64 {
    if let Ok(status) = std::fs::read_to_string("/proc/self/status") {
        for line in status.lines() {
            if let Some(rest) = line.strip_prefix("VmRSS:")
                && let Some(kb) = rest
                    .split_whitespace()
                    .next()
                    .and_then(|value| value.parse::<u64>().ok())
            {
                return kb.saturating_mul(1024);
            }
        }
    }

    let pid = std::process::id().to_string();
    if let Ok(output) = std::process::Command::new("ps")
        .args(["-o", "rss=", "-p", &pid])
        .output()
        && output.status.success()
        && let Ok(kb) = String::from_utf8_lossy(&output.stdout)
            .trim()
            .parse::<u64>()
    {
        return kb.saturating_mul(1024);
    }
    0
}

/// Evaluates post-warmup RSS samples for flat steady-state memory.
#[must_use]
pub fn evaluate_rss_steady_state(
    samples: &[RssSample],
    warmup_samples: usize,
    max_allowed_growth_bytes: u64,
) -> RssSteadyStateReport {
    if samples.is_empty() {
        return RssSteadyStateReport {
            samples: 0,
            warmup_samples,
            baseline_rss_bytes: 0,
            final_rss_bytes: 0,
            peak_rss_bytes: 0,
            max_growth_bytes: 0,
            max_allowed_growth_bytes,
            first_exceeding_sequence: None,
            steady_state: false,
        };
    }

    let baseline_index = warmup_samples.min(samples.len() - 1);
    let baseline = samples[baseline_index].rss_bytes;
    let final_rss = samples[samples.len() - 1].rss_bytes;
    let mut peak = 0_u64;
    let mut first_exceeding_sequence = None;
    let mut max_growth = 0_u64;
    for sample in samples.iter().skip(baseline_index + 1) {
        peak = peak.max(sample.rss_bytes);
        let growth = sample.rss_bytes.saturating_sub(baseline);
        max_growth = max_growth.max(growth);
        if growth > max_allowed_growth_bytes && first_exceeding_sequence.is_none() {
            first_exceeding_sequence = Some(sample.sequence);
        }
    }
    if peak == 0 {
        peak = samples[baseline_index].rss_bytes;
    }
    let steady_state = samples.len() > baseline_index + 1 && first_exceeding_sequence.is_none();

    RssSteadyStateReport {
        samples: samples.len(),
        warmup_samples,
        baseline_rss_bytes: baseline,
        final_rss_bytes: final_rss,
        peak_rss_bytes: peak,
        max_growth_bytes: max_growth,
        max_allowed_growth_bytes,
        first_exceeding_sequence,
        steady_state,
    }
}

fn panic_message(payload: Box<dyn Any + Send>) -> String {
    if let Some(message) = payload.downcast_ref::<&str>() {
        (*message).to_owned()
    } else if let Some(message) = payload.downcast_ref::<String>() {
        message.clone()
    } else {
        "non-string panic payload".to_owned()
    }
}

fn run_guarded<T>(f: impl FnOnce() -> T) -> Result<T, String> {
    catch_unwind(AssertUnwindSafe(f)).map_err(panic_message)
}

fn classify_panic(subsystem: SoakSubsystem, message: &str) -> SoakViolationKind {
    let lower = message.to_ascii_lowercase();
    if lower.contains("zombie")
        || lower.contains("fenc")
        || lower.contains("412")
        || lower.contains("split")
        || lower.contains("election")
        || lower.contains("leader")
    {
        SoakViolationKind::SplitBrain
    } else if lower.contains("duplicate")
        || lower.contains("rollover")
        || lower.contains("alert")
        || lower.contains("stall")
    {
        SoakViolationKind::DuplicateFiring
    } else if lower.contains("lost") || lower.contains("wal") || lower.contains("write") {
        SoakViolationKind::DataLoss
    } else {
        match subsystem {
            SoakSubsystem::OpenRaft => SoakViolationKind::Linearizability,
            SoakSubsystem::FailoverRemote => SoakViolationKind::DataLoss,
            SoakSubsystem::Scheduler => SoakViolationKind::DuplicateFiring,
            SoakSubsystem::RssMonitor => SoakViolationKind::RssGrowth,
        }
    }
}

struct SoakState {
    raft: RaftSoakStats,
    failover: FailoverSoakStats,
    scheduler: SchedulerSoakStats,
    data_loss_violations: u64,
    split_brain_violations: u64,
    duplicate_firing_violations: u64,
    linearizability_violations: u64,
    rss_violations: u64,
    failures: Vec<SoakFailure>,
    failures_dropped: u64,
}

impl SoakState {
    fn new() -> Self {
        Self {
            raft: RaftSoakStats::default(),
            failover: FailoverSoakStats::default(),
            scheduler: SchedulerSoakStats::default(),
            data_loss_violations: 0,
            split_brain_violations: 0,
            duplicate_firing_violations: 0,
            linearizability_violations: 0,
            rss_violations: 0,
            failures: Vec::new(),
            failures_dropped: 0,
        }
    }

    fn record_failure(
        &mut self,
        subsystem: SoakSubsystem,
        seed: u64,
        kind: SoakViolationKind,
        reason: String,
    ) {
        match kind {
            SoakViolationKind::DataLoss => {
                self.data_loss_violations = self.data_loss_violations.saturating_add(1);
            }
            SoakViolationKind::SplitBrain => {
                self.split_brain_violations = self.split_brain_violations.saturating_add(1);
            }
            SoakViolationKind::DuplicateFiring => {
                self.duplicate_firing_violations =
                    self.duplicate_firing_violations.saturating_add(1);
            }
            SoakViolationKind::Linearizability => {
                self.linearizability_violations = self.linearizability_violations.saturating_add(1);
            }
            SoakViolationKind::RssGrowth => {
                self.rss_violations = self.rss_violations.saturating_add(1);
            }
        }
        if self.failures.len() < MAX_RECORDED_SOAK_FAILURES {
            self.failures.push(SoakFailure {
                subsystem,
                seed,
                kind,
                reason,
            });
        } else {
            self.failures_dropped = self.failures_dropped.saturating_add(1);
        }
    }

    fn run_raft_seed(&mut self, seed: u64, config: &RaftDstConfig) {
        match run_guarded(|| run_raft_dst_seed(seed, config)) {
            Ok(report) => {
                self.raft.seeds = self.raft.seeds.saturating_add(1);
                self.raft.acknowledged_proposals = self
                    .raft
                    .acknowledged_proposals
                    .saturating_add(report.acknowledged_proposals as u64);
                self.raft.torn_tail_recoveries = self
                    .raft
                    .torn_tail_recoveries
                    .saturating_add(report.torn_tail_recoveries as u64);
                self.raft.faults_injected = self
                    .raft
                    .faults_injected
                    .saturating_add(report.fault_count as u64);
                if report.election_safety_violations > 0 {
                    self.record_failure(
                        SoakSubsystem::OpenRaft,
                        seed,
                        SoakViolationKind::SplitBrain,
                        format!(
                            "election safety violations: {}",
                            report.election_safety_violations
                        ),
                    );
                }
                if report.lost_acknowledged_writes > 0 {
                    self.record_failure(
                        SoakSubsystem::OpenRaft,
                        seed,
                        SoakViolationKind::DataLoss,
                        format!(
                            "lost acknowledged writes: {}",
                            report.lost_acknowledged_writes
                        ),
                    );
                }
                if report.converged_nodes != 5 {
                    self.record_failure(
                        SoakSubsystem::OpenRaft,
                        seed,
                        SoakViolationKind::Linearizability,
                        format!(
                            "cluster did not converge: {}/5 nodes",
                            report.converged_nodes
                        ),
                    );
                }
            }
            Err(message) => {
                let kind = classify_panic(SoakSubsystem::OpenRaft, &message);
                self.record_failure(
                    SoakSubsystem::OpenRaft,
                    seed,
                    kind,
                    format!("panic: {message}"),
                );
            }
        }
    }

    fn run_failover_seed(&mut self, seed: u64, config: &FailoverDstConfig) {
        match run_guarded(|| run_failover_dst_seed(seed, config)) {
            Ok(report) => {
                self.failover.seeds = self.failover.seeds.saturating_add(1);
                self.failover.acknowledged_writes = self
                    .failover
                    .acknowledged_writes
                    .saturating_add(report.acknowledged_writes as u64);
                self.failover.acknowledged_deletes = self
                    .failover
                    .acknowledged_deletes
                    .saturating_add(report.acknowledged_deletes as u64);
                self.failover.failovers_completed = self
                    .failover
                    .failovers_completed
                    .saturating_add(report.failovers_completed as u64);
                self.failover.zombie_412_fenced_attempts = self
                    .failover
                    .zombie_412_fenced_attempts
                    .saturating_add(report.zombie_412_fenced_attempts as u64);
                self.failover.torn_wal_recoveries = self
                    .failover
                    .torn_wal_recoveries
                    .saturating_add(report.torn_wal_recoveries as u64);
                self.failover.s3_transient_retries = self
                    .failover
                    .s3_transient_retries
                    .saturating_add(report.s3_transient_retries);
                if report.lost_acknowledged_docs > 0 {
                    self.record_failure(
                        SoakSubsystem::FailoverRemote,
                        seed,
                        SoakViolationKind::DataLoss,
                        format!("lost acknowledged docs: {}", report.lost_acknowledged_docs),
                    );
                }
                if report.zombie_manifest_overwrites > 0
                    || report.zombie_resurrections > 0
                    || report.s3_412_retried_count > 0
                {
                    self.record_failure(
                        SoakSubsystem::FailoverRemote,
                        seed,
                        SoakViolationKind::SplitBrain,
                        format!(
                            "zombie fencing failure: overwrites={}, resurrections={}, s3_412_retries={}",
                            report.zombie_manifest_overwrites,
                            report.zombie_resurrections,
                            report.s3_412_retried_count
                        ),
                    );
                }
                if report.converged_shards != report.total_shards {
                    self.record_failure(
                        SoakSubsystem::FailoverRemote,
                        seed,
                        SoakViolationKind::Linearizability,
                        format!(
                            "shards did not converge: {}/{}",
                            report.converged_shards, report.total_shards
                        ),
                    );
                }
            }
            Err(message) => {
                let kind = classify_panic(SoakSubsystem::FailoverRemote, &message);
                self.record_failure(
                    SoakSubsystem::FailoverRemote,
                    seed,
                    kind,
                    format!("panic: {message}"),
                );
            }
        }
    }

    fn run_scheduler_seed(&mut self, seed: u64, config: &SchedulerDstConfig) {
        match run_guarded(|| run_scheduler_dst_seed(seed, config)) {
            Ok(report) => {
                self.scheduler.seeds = self.scheduler.seeds.saturating_add(1);
                self.scheduler.alert_deliveries = self
                    .scheduler
                    .alert_deliveries
                    .saturating_add(report.alert_deliveries as u64);
                self.scheduler.ism_rollovers = self
                    .scheduler
                    .ism_rollovers
                    .saturating_add(report.ism_rollovers as u64);
                self.scheduler.sm_snapshots = self
                    .scheduler
                    .sm_snapshots
                    .saturating_add(report.sm_snapshots as u64);
                self.scheduler.stale_epoch_fences_caught = self
                    .scheduler
                    .stale_epoch_fences_caught
                    .saturating_add(report.stale_epoch_fences_caught as u64);
                self.scheduler.slot_fences_caught = self
                    .scheduler
                    .slot_fences_caught
                    .saturating_add(report.slot_fences_caught as u64);
                self.scheduler.crash_failovers = self
                    .scheduler
                    .crash_failovers
                    .saturating_add(report.crash_failovers as u64);
                self.scheduler.graceful_drains = self
                    .scheduler
                    .graceful_drains
                    .saturating_add(report.graceful_drains as u64);
                let duplicates = report.duplicate_alert_deliveries
                    + report.duplicate_ism_rollovers
                    + report.duplicate_sm_snapshots;
                if duplicates > 0 || report.permanently_stalled_jobs > 0 {
                    self.record_failure(
                        SoakSubsystem::Scheduler,
                        seed,
                        SoakViolationKind::DuplicateFiring,
                        format!(
                            "duplicate/stalled jobs: alerts={}, ism={}, sm={}, stalled={}",
                            report.duplicate_alert_deliveries,
                            report.duplicate_ism_rollovers,
                            report.duplicate_sm_snapshots,
                            report.permanently_stalled_jobs
                        ),
                    );
                }
                if report.fences_bypassed > 0 {
                    self.record_failure(
                        SoakSubsystem::Scheduler,
                        seed,
                        SoakViolationKind::SplitBrain,
                        format!("fences bypassed: {}", report.fences_bypassed),
                    );
                }
            }
            Err(message) => {
                let kind = classify_panic(SoakSubsystem::Scheduler, &message);
                self.record_failure(
                    SoakSubsystem::Scheduler,
                    seed,
                    kind,
                    format!("panic: {message}"),
                );
            }
        }
    }
}

fn run_seed_stream(
    config: &Tier1SoakConfig,
    mut seeds: impl Iterator<Item = u64>,
) -> Tier1SoakReport {
    let started = Instant::now();
    let batch_size = usize::try_from(config.batch_size.max(1)).unwrap_or(usize::MAX);
    let mut state = SoakState::new();
    let mut rss_samples = Vec::new();
    let mut batches = 0_u64;
    let mut seeds_seen = 0_u64;
    let mut last_seed = config.start_seed;
    let mut sample_sequence = 0_u64;

    loop {
        let mut batch = Vec::with_capacity(batch_size.min(1024));
        for _ in 0..batch_size {
            let Some(seed) = seeds.next() else {
                break;
            };
            batch.push(seed);
        }
        if batch.is_empty() {
            break;
        }
        for &seed in &batch {
            last_seed = seed;
            seeds_seen = seeds_seen.saturating_add(1);
            if config.enable_raft {
                state.run_raft_seed(seed, &config.raft);
            }
            if config.enable_failover {
                state.run_failover_seed(seed, &config.failover);
            }
            if config.enable_scheduler {
                state.run_scheduler_seed(seed, &config.scheduler);
            }
        }
        batches = batches.saturating_add(1);
        if config.enable_rss_monitor {
            sample_sequence = sample_sequence.saturating_add(1);
            rss_samples.push(RssSample {
                sequence: sample_sequence,
                elapsed_ms: u64::try_from(started.elapsed().as_millis()).unwrap_or(u64::MAX),
                rss_bytes: sample_current_rss_bytes(),
            });
        }
    }

    let rss = if config.enable_rss_monitor {
        evaluate_rss_steady_state(
            &rss_samples,
            config.rss_warmup_samples,
            config.rss_max_growth_bytes,
        )
    } else {
        RssSteadyStateReport::disabled()
    };

    if config.enable_rss_monitor && !rss.steady_state {
        let exceeding = rss
            .first_exceeding_sequence
            .map_or_else(|| "insufficient-samples".to_owned(), |seq| seq.to_string());
        state.record_failure(
            SoakSubsystem::RssMonitor,
            last_seed,
            SoakViolationKind::RssGrowth,
            format!(
                "RSS growth {} B exceeded budget {} B (first exceeding sample: {})",
                rss.max_growth_bytes, rss.max_allowed_growth_bytes, exceeding
            ),
        );
    }

    let mut subsystems = Vec::new();
    if config.enable_raft {
        subsystems.push(SoakSubsystem::OpenRaft);
    }
    if config.enable_failover {
        subsystems.push(SoakSubsystem::FailoverRemote);
    }
    if config.enable_scheduler {
        subsystems.push(SoakSubsystem::Scheduler);
    }
    if config.enable_rss_monitor {
        subsystems.push(SoakSubsystem::RssMonitor);
    }

    let subsystem_count = u64::try_from(
        usize::from(config.enable_raft)
            + usize::from(config.enable_failover)
            + usize::from(config.enable_scheduler),
    )
    .unwrap_or(0);
    let total_seed_runs = seeds_seen.saturating_mul(subsystem_count);

    Tier1SoakReport {
        start_seed: config.start_seed,
        seed_count_per_subsystem: seeds_seen,
        total_seed_runs,
        batches,
        subsystems,
        raft: state.raft,
        failover: state.failover,
        scheduler: state.scheduler,
        data_loss_violations: state.data_loss_violations,
        split_brain_violations: state.split_brain_violations,
        duplicate_firing_violations: state.duplicate_firing_violations,
        linearizability_violations: state.linearizability_violations,
        rss_violations: state.rss_violations,
        failures: state.failures,
        failures_dropped: state.failures_dropped,
        rss,
        elapsed_ms: u64::try_from(started.elapsed().as_millis()).unwrap_or(u64::MAX),
        completed_at_unix_s: unix_now_s(),
    }
}

/// Runs the unified Tier-1 multi-subsystem DST soak over `start_seed..start_seed + seed_count`.
///
/// The orchestrator composes OpenRaft consensus, failover/remote-storage `412` fencing, and
/// scheduler duplicate-firing suites over the same seed range, samples steady-state process RSS
/// across batches, and records exact failing seeds without retaining per-seed state (safe for
/// 100,000+ seed release soaks with flat memory).
#[must_use]
pub fn run_tier1_soak(config: &Tier1SoakConfig) -> Tier1SoakReport {
    run_seed_stream(
        config,
        (0..config.seed_count).map(|offset| config.start_seed.wrapping_add(offset)),
    )
}

/// Runs the unified Tier-1 multi-subsystem DST soak over an explicit curated seed list.
#[must_use]
pub fn run_tier1_soak_for_seeds(config: &Tier1SoakConfig, seeds: &[u64]) -> Tier1SoakReport {
    run_seed_stream(config, seeds.iter().copied())
}

/// Accepted-variant wallet for Tier-2 burn-in workload actions layered on chaos cycles.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum Tier2WorkloadAction {
    /// Zero-downtime `N -> N+1` rolling upgrade of one node.
    RollingUpgrade {
        node_index: usize,
        drain_timeout_ms: u64,
    },
    /// Forced heavy segment merge on the burn-in index.
    HeavyMerge { index: String, target_segments: u32 },
    /// k-NN vector workload refresh during the burn-in.
    KnnVectorUpdate {
        index: String,
        vector_count: usize,
        dimension: usize,
    },
    /// Final 100% post-soak XXH3 checksum and acknowledged-ledger verification gate.
    PostSoakVerify {
        require_xxh3_checksums: bool,
        require_acknowledged_ledger: bool,
    },
}

/// One hourly segment of the continuous 72-hour Tier-2 burn-in schedule.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Tier2BurninSegment {
    pub hour: u64,
    pub start_offset_ms: u64,
    pub end_offset_ms: u64,
    pub chaos_steps: Vec<ChaosCycleStep>,
    pub workload_actions: Vec<Tier2WorkloadAction>,
    pub rss_sample_offsets_ms: Vec<u64>,
}

/// Complete generated 72-hour Tier-2 burn-in schedule.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Tier2BurninSchedule {
    pub plan: Tier2SoakPlan,
    pub segments: Vec<Tier2BurninSegment>,
    pub total_chaos_cycles: u64,
    pub total_rss_samples: u64,
    pub total_workload_actions: u64,
}

/// Configuration for the 72-hour real-kernel Tier-2 chaos burn-in plan.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Tier2SoakPlan {
    pub duration_hours: u64,
    pub base_seed: u64,
    pub chaos_cycles_per_hour: usize,
    pub node_count: usize,
    pub rss_sample_interval_s: u64,
    pub rss_max_slope_bytes_per_hour: u64,
    pub min_rss_samples: usize,
    pub enable_dm_flakey: bool,
    pub enable_tc_netem: bool,
    pub enable_sigkill: bool,
    pub enable_rolling_upgrade: bool,
    pub enable_heavy_merges: bool,
    pub enable_knn_vector_updates: bool,
    pub verify_post_soak_xxh3: bool,
    pub verify_acknowledged_ledger: bool,
}

impl Default for Tier2SoakPlan {
    fn default() -> Self {
        Self {
            duration_hours: TIER2_BURNIN_HOURS,
            base_seed: 42,
            chaos_cycles_per_hour: DEFAULT_TIER2_CYCLES_PER_HOUR,
            node_count: 3,
            rss_sample_interval_s: DEFAULT_TIER2_RSS_SAMPLE_INTERVAL_S,
            rss_max_slope_bytes_per_hour: DEFAULT_TIER2_MAX_RSS_SLOPE_BYTES_PER_HOUR,
            min_rss_samples: DEFAULT_TIER2_MIN_RSS_SAMPLES,
            enable_dm_flakey: true,
            enable_tc_netem: true,
            enable_sigkill: true,
            enable_rolling_upgrade: true,
            enable_heavy_merges: true,
            enable_knn_vector_updates: true,
            verify_post_soak_xxh3: true,
            verify_acknowledged_ledger: true,
        }
    }
}

/// Verification report for a 72-hour Tier-2 burn-in plan and its generated schedule.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Tier2SoakPlanVerification {
    pub passed: bool,
    pub duration_hours: u64,
    pub segment_count: usize,
    pub total_chaos_cycles: u64,
    pub total_rss_samples: u64,
    pub dm_flakey_drop_actions: u64,
    pub dm_flakey_corrupt_actions: u64,
    pub tc_netem_actions: u64,
    pub sigkill_actions: u64,
    pub heal_actions: u64,
    pub rolling_upgrades: u64,
    pub heavy_merges: u64,
    pub knn_vector_updates: u64,
    pub post_soak_verifications: u64,
    pub failures: Vec<String>,
}

impl Tier2SoakPlanVerification {
    /// Returns `true` when the plan and generated schedule passed every validation gate.
    #[must_use]
    pub fn is_passed(&self) -> bool {
        self.passed && self.failures.is_empty()
    }
}

/// Generates the deterministic 72-hour hourly burn-in schedule from `plan`.
#[must_use]
pub fn generate_72h_burnin_schedule(plan: &Tier2SoakPlan) -> Tier2BurninSchedule {
    let node_count = plan.node_count.max(1);
    let cycles_per_hour = plan.chaos_cycles_per_hour;
    let interval_ms = plan.rss_sample_interval_s.saturating_mul(1_000).max(1);
    let mut segments = Vec::with_capacity(usize::try_from(plan.duration_hours).unwrap_or(0));
    let mut total_chaos_cycles = 0_u64;
    let mut total_rss_samples = 0_u64;
    let mut total_workload_actions = 0_u64;

    for hour in 0..plan.duration_hours {
        let start_offset_ms = hour.saturating_mul(3_600_000);
        let end_offset_ms = start_offset_ms.saturating_add(3_600_000);
        let hour_seed = plan
            .base_seed
            .wrapping_add(hour.wrapping_mul(0x9E37_79B9_7F4A_7C15));
        let chaos_config = ChaosConfig {
            cycles: cycles_per_hour,
            base_seed: hour_seed,
            endpoints: vec![String::new(); node_count],
            enable_dm_flakey: plan.enable_dm_flakey,
            enable_tc_netem: plan.enable_tc_netem,
            enable_sigkill: plan.enable_sigkill,
            ..ChaosConfig::default()
        };
        let mut chaos_steps = generate_chaos_schedule_filtered(&chaos_config);
        let base_cycle = usize::try_from(hour)
            .unwrap_or(usize::MAX)
            .saturating_mul(cycles_per_hour);
        for step in &mut chaos_steps {
            step.cycle = base_cycle.saturating_add(step.cycle);
        }
        total_chaos_cycles = total_chaos_cycles.saturating_add(chaos_steps.len() as u64);

        let mut workload_actions = Vec::new();
        if plan.enable_rolling_upgrade && hour % 8 == 7 {
            let node_index = ((hour / 8) as usize) % node_count;
            workload_actions.push(Tier2WorkloadAction::RollingUpgrade {
                node_index,
                drain_timeout_ms: 30_000,
            });
        }
        if plan.enable_heavy_merges && hour % 6 == 5 {
            workload_actions.push(Tier2WorkloadAction::HeavyMerge {
                index: "quorix-tier2-chaos".to_owned(),
                target_segments: 1,
            });
        }
        if plan.enable_knn_vector_updates && hour % 2 == 1 {
            workload_actions.push(Tier2WorkloadAction::KnnVectorUpdate {
                index: "quorix-tier2-knn".to_owned(),
                vector_count: 256,
                dimension: 768,
            });
        }
        if hour + 1 == plan.duration_hours {
            workload_actions.push(Tier2WorkloadAction::PostSoakVerify {
                require_xxh3_checksums: plan.verify_post_soak_xxh3,
                require_acknowledged_ledger: plan.verify_acknowledged_ledger,
            });
        }
        total_workload_actions =
            total_workload_actions.saturating_add(workload_actions.len() as u64);

        let mut rss_sample_offsets_ms = Vec::new();
        let mut offset = 0_u64;
        while offset < 3_600_000 {
            rss_sample_offsets_ms.push(start_offset_ms.saturating_add(offset));
            offset = offset.saturating_add(interval_ms);
        }
        total_rss_samples = total_rss_samples.saturating_add(rss_sample_offsets_ms.len() as u64);

        segments.push(Tier2BurninSegment {
            hour,
            start_offset_ms,
            end_offset_ms,
            chaos_steps,
            workload_actions,
            rss_sample_offsets_ms,
        });
    }

    Tier2BurninSchedule {
        plan: plan.clone(),
        segments,
        total_chaos_cycles,
        total_rss_samples,
        total_workload_actions,
    }
}

fn verify_burnin_schedule_impl(
    plan: &Tier2SoakPlan,
    schedule: &Tier2BurninSchedule,
) -> Tier2SoakPlanVerification {
    let mut failures = Vec::new();
    let mut dm_drop = 0_u64;
    let mut dm_corrupt = 0_u64;
    let mut tc_actions = 0_u64;
    let mut sigkill_actions = 0_u64;
    let mut heal_actions = 0_u64;
    let mut rolling_upgrades = 0_u64;
    let mut heavy_merges = 0_u64;
    let mut knn_updates = 0_u64;
    let mut post_soak = 0_u64;

    if plan.duration_hours != TIER2_BURNIN_HOURS {
        failures.push(format!(
            "duration_hours must be {TIER2_BURNIN_HOURS}, got {}",
            plan.duration_hours
        ));
    }
    if plan.chaos_cycles_per_hour == 0 {
        failures.push("chaos_cycles_per_hour must be > 0".to_owned());
    }
    if !plan.enable_dm_flakey {
        failures.push("dm-flakey must be enabled".to_owned());
    }
    if !plan.enable_tc_netem {
        failures.push("tc netem must be enabled".to_owned());
    }
    if !plan.enable_sigkill {
        failures.push("SIGKILL must be enabled".to_owned());
    }
    if !plan.enable_rolling_upgrade {
        failures.push("rolling upgrade workload must be enabled".to_owned());
    }
    if !plan.enable_heavy_merges {
        failures.push("heavy merge workload must be enabled".to_owned());
    }
    if !plan.enable_knn_vector_updates {
        failures.push("k-NN vector update workload must be enabled".to_owned());
    }
    if !plan.verify_post_soak_xxh3 {
        failures.push("post-soak XXH3 checksum verification must be enabled".to_owned());
    }
    if !plan.verify_acknowledged_ledger {
        failures.push("post-soak acknowledged ledger verification must be enabled".to_owned());
    }
    if plan.rss_sample_interval_s == 0 || plan.rss_sample_interval_s > 3_600 {
        failures.push("rss_sample_interval_s must be within 1..=3600".to_owned());
    }
    if plan.rss_max_slope_bytes_per_hour == 0 {
        failures.push("rss_max_slope_bytes_per_hour must be > 0".to_owned());
    }
    if plan.min_rss_samples < 2 {
        failures.push("min_rss_samples must be >= 2".to_owned());
    }

    let expected_segments = usize::try_from(plan.duration_hours).unwrap_or(usize::MAX);
    if schedule.segments.len() != expected_segments {
        failures.push(format!(
            "expected {expected_segments} hourly segments, got {}",
            schedule.segments.len()
        ));
    }
    let mut expected_start_ms = 0_u64;
    for (index, segment) in schedule.segments.iter().enumerate() {
        if segment.hour != index as u64 {
            failures.push(format!(
                "segment {index} has non-contiguous hour {}",
                segment.hour
            ));
        }
        if segment.start_offset_ms != expected_start_ms
            || segment.end_offset_ms != expected_start_ms.saturating_add(3_600_000)
        {
            failures.push(format!(
                "segment {index} covers invalid interval {}..{}",
                segment.start_offset_ms, segment.end_offset_ms
            ));
        }
        expected_start_ms = expected_start_ms.saturating_add(3_600_000);
        if segment.chaos_steps.is_empty() {
            failures.push(format!("segment {index} has no chaos steps"));
        }
        if segment.rss_sample_offsets_ms.is_empty() {
            failures.push(format!("segment {index} has no RSS samples"));
        }
        for step in &segment.chaos_steps {
            for action in &step.actions {
                match action {
                    ChaosCycleAction::SigkillNode { .. } => {
                        sigkill_actions = sigkill_actions.saturating_add(1);
                    }
                    ChaosCycleAction::TcNetemLossReorder {
                        loss_pct,
                        reorder_pct,
                        delay_ms,
                        jitter_ms,
                        ..
                    } => {
                        if *loss_pct == 0 || *reorder_pct == 0 || *delay_ms == 0 || *jitter_ms == 0
                        {
                            failures
                                .push(format!("segment {index} has zeroed tc netem parameters"));
                        }
                        tc_actions = tc_actions.saturating_add(1);
                    }
                    ChaosCycleAction::DmFlakeyDropWrites { .. } => {
                        dm_drop = dm_drop.saturating_add(1);
                    }
                    ChaosCycleAction::DmFlakeyCorruptBio { .. } => {
                        dm_corrupt = dm_corrupt.saturating_add(1);
                    }
                    ChaosCycleAction::HealAll => {
                        heal_actions = heal_actions.saturating_add(1);
                    }
                }
            }
            if !matches!(step.actions.last(), Some(ChaosCycleAction::HealAll)) {
                failures.push(format!(
                    "segment {index} cycle {} does not end with HealAll",
                    step.cycle
                ));
            }
        }
        for action in &segment.workload_actions {
            match action {
                Tier2WorkloadAction::RollingUpgrade { .. } => {
                    rolling_upgrades = rolling_upgrades.saturating_add(1);
                }
                Tier2WorkloadAction::HeavyMerge { .. } => {
                    heavy_merges = heavy_merges.saturating_add(1);
                }
                Tier2WorkloadAction::KnnVectorUpdate { .. } => {
                    knn_updates = knn_updates.saturating_add(1);
                }
                Tier2WorkloadAction::PostSoakVerify {
                    require_xxh3_checksums,
                    require_acknowledged_ledger,
                } => {
                    if !*require_xxh3_checksums || !*require_acknowledged_ledger {
                        failures.push(
                            "post-soak verification action missing XXH3/ledger gate".to_owned(),
                        );
                    }
                    post_soak = post_soak.saturating_add(1);
                }
            }
        }
    }

    if schedule.total_chaos_cycles == 0 {
        failures.push("schedule contains zero chaos cycles".to_owned());
    }
    if schedule.total_rss_samples == 0 {
        failures.push("schedule contains zero RSS samples".to_owned());
    }
    if dm_drop == 0 {
        failures.push("schedule is missing dm-flakey drop_writes actions".to_owned());
    }
    if dm_corrupt == 0 {
        failures.push("schedule is missing dm-flakey corrupt_bio actions".to_owned());
    }
    if tc_actions == 0 {
        failures.push("schedule is missing tc netem loss/reorder/latency actions".to_owned());
    }
    if sigkill_actions == 0 {
        failures.push("schedule is missing SIGKILL actions".to_owned());
    }
    if heal_actions == 0 {
        failures.push("schedule is missing HealAll actions".to_owned());
    }
    if rolling_upgrades == 0 {
        failures.push("schedule is missing rolling upgrade actions".to_owned());
    }
    if heavy_merges == 0 {
        failures.push("schedule is missing heavy merge actions".to_owned());
    }
    if knn_updates == 0 {
        failures.push("schedule is missing k-NN vector update actions".to_owned());
    }
    if post_soak == 0 {
        failures.push("schedule is missing final post-soak verification".to_owned());
    }

    let passed = failures.is_empty();
    Tier2SoakPlanVerification {
        passed,
        duration_hours: plan.duration_hours,
        segment_count: schedule.segments.len(),
        total_chaos_cycles: schedule.total_chaos_cycles,
        total_rss_samples: schedule.total_rss_samples,
        dm_flakey_drop_actions: dm_drop,
        dm_flakey_corrupt_actions: dm_corrupt,
        tc_netem_actions: tc_actions,
        sigkill_actions,
        heal_actions,
        rolling_upgrades,
        heavy_merges,
        knn_vector_updates: knn_updates,
        post_soak_verifications: post_soak,
        failures,
    }
}

/// Generated 72-hour plan for the supplied Tier-2 configuration.
#[must_use]
pub fn generate_tier2_soak_plan(plan: &Tier2SoakPlan) -> Tier2BurninSchedule {
    generate_72h_burnin_schedule(plan)
}

/// Validates an already-generated Tier-2 burn-in schedule against its plan.
#[must_use]
pub fn verify_tier2_burnin_schedule(
    plan: &Tier2SoakPlan,
    schedule: &Tier2BurninSchedule,
) -> Tier2SoakPlanVerification {
    verify_burnin_schedule_impl(plan, schedule)
}

/// Generates and validates the default 72-hour Tier-2 burn-in plan.
#[must_use]
pub fn verify_tier2_soak_plan(plan: &Tier2SoakPlan) -> Tier2SoakPlanVerification {
    let schedule = generate_72h_burnin_schedule(plan);
    verify_burnin_schedule_impl(plan, &schedule)
}

/// Steady-state RSS slope report produced by [`evaluate_rss_slope`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct RssSlopeReport {
    pub sample_count: usize,
    pub duration_ms: u64,
    pub first_rss_bytes: u64,
    pub last_rss_bytes: u64,
    pub min_rss_bytes: u64,
    pub max_rss_bytes: u64,
    pub drift_bytes: i64,
    pub slope_bytes_per_hour: i64,
    pub max_allowed_slope_bytes_per_hour: u64,
    pub steady_state: bool,
    pub reason: Option<String>,
}

/// Evaluates a least-squares RSS slope (`bytes/hour`) across timestamped samples.
#[must_use]
pub fn evaluate_rss_slope(
    samples: &[RssSample],
    max_allowed_slope_bytes_per_hour: u64,
    min_samples: usize,
) -> RssSlopeReport {
    if samples.is_empty() {
        return RssSlopeReport {
            sample_count: 0,
            duration_ms: 0,
            first_rss_bytes: 0,
            last_rss_bytes: 0,
            min_rss_bytes: 0,
            max_rss_bytes: 0,
            drift_bytes: 0,
            slope_bytes_per_hour: 0,
            max_allowed_slope_bytes_per_hour,
            steady_state: false,
            reason: Some("no RSS samples".to_owned()),
        };
    }

    let first = &samples[0];
    let last = &samples[samples.len() - 1];
    let duration_ms = last.elapsed_ms.saturating_sub(first.elapsed_ms);
    let first_rss = first.rss_bytes;
    let last_rss = last.rss_bytes;
    let min_rss = samples
        .iter()
        .map(|sample| sample.rss_bytes)
        .min()
        .unwrap_or(0);
    let max_rss = samples
        .iter()
        .map(|sample| sample.rss_bytes)
        .max()
        .unwrap_or(0);
    let drift = i128::from(last_rss) - i128::from(first_rss);
    let drift_bytes = i64::try_from(drift).unwrap_or(if drift < 0 { i64::MIN } else { i64::MAX });

    let n = samples.len() as f64;
    let mut sum_x = 0.0_f64;
    let mut sum_y = 0.0_f64;
    let mut sum_xx = 0.0_f64;
    let mut sum_xy = 0.0_f64;
    for sample in samples {
        let x = (sample.elapsed_ms.saturating_sub(first.elapsed_ms) as f64) / 3_600_000.0;
        let y = sample.rss_bytes as f64;
        sum_x += x;
        sum_y += y;
        sum_xx += x * x;
        sum_xy += x * y;
    }
    let denominator = n * sum_xx - sum_x * sum_x;
    let slope = if denominator.abs() <= f64::EPSILON {
        0.0
    } else {
        (n * sum_xy - sum_x * sum_y) / denominator
    };
    let slope_bytes_per_hour = if slope.is_finite() {
        slope.round().clamp(i64::MIN as f64, i64::MAX as f64) as i64
    } else {
        0
    };

    let duration_hours = (duration_ms as f64) / 3_600_000.0;
    let allowed_drift = max_allowed_slope_bytes_per_hour as f64 * duration_hours.max(1.0);
    let enough_samples = samples.len() >= min_samples.max(2);
    let slope_ok = slope <= max_allowed_slope_bytes_per_hour as f64;
    let drift_ok = drift as f64 <= allowed_drift;
    let (steady_state, reason) = if !enough_samples {
        (
            false,
            Some(format!(
                "insufficient RSS samples: {} < {}",
                samples.len(),
                min_samples.max(2)
            )),
        )
    } else if !slope_ok || !drift_ok {
        (
            false,
            Some(format!(
                "RSS slope {} B/h exceeds budget {} B/h (drift {} B, allowed {} B)",
                slope_bytes_per_hour,
                max_allowed_slope_bytes_per_hour,
                drift_bytes,
                allowed_drift.round() as i64
            )),
        )
    } else {
        (true, None)
    };

    RssSlopeReport {
        sample_count: samples.len(),
        duration_ms,
        first_rss_bytes: first_rss,
        last_rss_bytes: last_rss,
        min_rss_bytes: min_rss,
        max_rss_bytes: max_rss,
        drift_bytes,
        slope_bytes_per_hour,
        max_allowed_slope_bytes_per_hour,
        steady_state,
        reason,
    }
}

/// Expected post-soak storage-file XXH3-128 manifest.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct PostSoakChecksumManifest {
    /// Map of storage path -> XXH3-128 hex digest.
    pub files: BTreeMap<String, String>,
}

impl PostSoakChecksumManifest {
    /// Computes a manifest from in-memory storage files (`path -> bytes`).
    #[must_use]
    pub fn from_files(files: &BTreeMap<String, Vec<u8>>) -> Self {
        let manifest = files
            .iter()
            .map(|(path, bytes)| (path.clone(), file_xxh3_128_hex(bytes)))
            .collect();
        Self { files: manifest }
    }
}

/// Combined post-soak ledger + XXH3 checksum verification report.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PostSoakVerificationReport {
    pub ledger: crate::chaos_tier2::ChaosVerificationReport,
    pub checked_checksums: usize,
    pub missing_checksums: Vec<String>,
    pub mismatched_checksums: Vec<String>,
    pub passed: bool,
}

/// Verifies 100% of acknowledged writes and every expected storage file XXH3-128 digest.
#[must_use]
pub fn verify_post_soak_data(
    ledger: &AcknowledgedWriteLedger,
    observed: &[ObservedDocState],
    expected_manifest: &PostSoakChecksumManifest,
    files: &BTreeMap<String, Vec<u8>>,
) -> PostSoakVerificationReport {
    let ledger_report = verify_acknowledged_writes(ledger, observed);
    let mut missing_checksums = Vec::new();
    let mut mismatched_checksums = Vec::new();
    let mut checked = 0_usize;
    for (path, expected) in &expected_manifest.files {
        match files.get(path) {
            None => missing_checksums.push(path.clone()),
            Some(bytes) => {
                checked += 1;
                let actual = file_xxh3_128_hex(bytes);
                if actual != *expected {
                    mismatched_checksums.push(path.clone());
                }
            }
        }
    }
    let passed =
        ledger_report.is_clean() && missing_checksums.is_empty() && mismatched_checksums.is_empty();
    PostSoakVerificationReport {
        ledger: ledger_report,
        checked_checksums: checked,
        missing_checksums,
        mismatched_checksums,
        passed,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rss_steady_state_detects_growth() {
        let flat = vec![
            RssSample {
                sequence: 1,
                elapsed_ms: 0,
                rss_bytes: 100 * 1024 * 1024,
            },
            RssSample {
                sequence: 2,
                elapsed_ms: 1_000,
                rss_bytes: 100 * 1024 * 1024 + 4096,
            },
            RssSample {
                sequence: 3,
                elapsed_ms: 2_000,
                rss_bytes: 100 * 1024 * 1024 + 8192,
            },
        ];
        assert!(evaluate_rss_steady_state(&flat, 1, 1024 * 1024).steady_state);

        let leaky = vec![
            RssSample {
                sequence: 1,
                elapsed_ms: 0,
                rss_bytes: 100 * 1024 * 1024,
            },
            RssSample {
                sequence: 2,
                elapsed_ms: 1_000,
                rss_bytes: 104 * 1024 * 1024,
            },
            RssSample {
                sequence: 3,
                elapsed_ms: 2_000,
                rss_bytes: 108 * 1024 * 1024,
            },
        ];
        let report = evaluate_rss_steady_state(&leaky, 1, 1024 * 1024);
        assert!(!report.steady_state);
        assert_eq!(report.first_exceeding_sequence, Some(3));
    }

    #[test]
    fn rss_slope_separates_flat_and_leaking_series() {
        let flat: Vec<RssSample> = (0..24)
            .map(|hour| RssSample {
                sequence: hour,
                elapsed_ms: hour * 3_600_000,
                rss_bytes: 200 * 1024 * 1024 + (hour % 2) * 4096,
            })
            .collect();
        assert!(
            evaluate_rss_slope(&flat, 1024 * 1024, 12).steady_state,
            "flat series should pass slope check"
        );

        let leaky: Vec<RssSample> = (0..24)
            .map(|hour| RssSample {
                sequence: hour,
                elapsed_ms: hour * 3_600_000,
                rss_bytes: 200 * 1024 * 1024 + hour * 2 * 1024 * 1024,
            })
            .collect();
        let report = evaluate_rss_slope(&leaky, 1024 * 1024, 12);
        assert!(!report.steady_state);
        assert!(report.slope_bytes_per_hour >= 2 * 1024 * 1024);
    }

    #[test]
    fn default_plan_generates_contiguous_72h_schedule() {
        let plan = Tier2SoakPlan::default();
        let schedule = generate_72h_burnin_schedule(&plan);
        assert_eq!(schedule.segments.len(), 72);
        let verification = verify_tier2_burnin_schedule(&plan, &schedule);
        assert!(
            verification.is_passed(),
            "default 72h plan failed: {:?}",
            verification.failures
        );
    }
}
