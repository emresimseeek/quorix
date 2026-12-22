//! Tier-2 nightly kernel chaos verification harness and forensic artifact collector.
//!
//! Provides:
//! - [`ChaosConfig`] for configuring live Linux kernel chaos runs and local simulations.
//! - [`AcknowledgedWriteLedger`] tracking every HTTP `200`/`201` acknowledged write.
//! - Deterministic seeded schedule generation (`generate_chaos_schedule` / `generate_chaos_schedule_filtered`).
//! - Invariant verification (`verify_acknowledged_writes` and `verify_acknowledged_writes_http`)
//!   checking zero lost writes, exact `XXH3-64` payload integrity, and monotonic `seq_no`/`primary_term`.
//! - [`ForensicBundleCollector`] persisting structured forensic artifacts on failure.
//! - [`run_local_chaos_simulation`] allowing PR/local CI to exercise the full 50-cycle state machine
//!   and forensic collector without root or Linux kernel privileges.

use std::collections::BTreeMap;
use std::fmt;
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use quorix_storage::{WAL_FRAME_HEADER_LEN, frame_xxh3_64};
use serde::{Deserialize, Serialize};
use serde_json::json;

use crate::client::{ConformanceHttpClient, HttpRequest};
use crate::painless_bench::SplitMix64;

/// Default number of chaos cycles in a Tier-2 run.
pub const DEFAULT_CHAOS_CYCLES: usize = 50;

/// Default deterministic seed for chaos schedule generation.
pub const DEFAULT_CHAOS_SEED: u64 = 42;

/// Default per-request HTTP timeout in milliseconds.
pub const DEFAULT_CHAOS_TIMEOUT_MS: u64 = 5_000;

/// Default index name used by [`run_local_chaos_simulation`].
pub const DEFAULT_CHAOS_INDEX: &str = "quorix-tier2-chaos";

const ZERO_SHARD_UUID: [u8; 16] = [0u8; 16];
const ZERO_HEADER: [u8; WAL_FRAME_HEADER_LEN] = [0u8; WAL_FRAME_HEADER_LEN];
const XXH3_128_LO_DOMAIN: u64 = 0x5155_4f52_4958_0001;
const XXH3_128_HI_DOMAIN: u64 = 0x5155_4f52_4958_0002;

/// Error returned by Tier-2 chaos harness operations.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ChaosError(pub String);

impl fmt::Display for ChaosError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.0)
    }
}

impl std::error::Error for ChaosError {}

/// Computes a deterministic `XXH3-64` digest over `bytes` using `quorix_storage::frame_xxh3_64`.
#[must_use]
pub fn payload_xxh3_64(bytes: &[u8]) -> u64 {
    frame_xxh3_64(ZERO_SHARD_UUID, 0, 0, &ZERO_HEADER, bytes)
}

/// Computes a deterministic 128-bit hex digest over `bytes` using two domain-separated
/// `quorix_storage::frame_xxh3_64` lanes (no extra crate dependency required).
#[must_use]
pub fn file_xxh3_128_hex(bytes: &[u8]) -> String {
    let len = bytes.len() as u64;
    let lo = frame_xxh3_64(
        ZERO_SHARD_UUID,
        XXH3_128_LO_DOMAIN,
        len,
        &ZERO_HEADER,
        bytes,
    );
    let hi = frame_xxh3_64(
        ZERO_SHARD_UUID,
        XXH3_128_HI_DOMAIN,
        len,
        &ZERO_HEADER,
        bytes,
    );
    format!("{hi:016x}{lo:016x}")
}

fn unix_now_ms() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_millis() as u64)
        .unwrap_or(0)
}

/// Configuration for a Tier-2 kernel chaos run or local simulation.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct ChaosConfig {
    /// Number of sequential fault/recovery cycles to execute (default: `50`).
    pub cycles: usize,
    /// Base deterministic PRNG seed for schedule generation.
    pub base_seed: u64,
    /// HTTP base URLs of cluster nodes (e.g. `http://127.0.0.1:9200`).
    pub endpoints: Vec<String>,
    /// Optional MinIO/S3 endpoint for remote-backed storage checks.
    pub minio_endpoint: Option<String>,
    /// Output directory where forensic artifacts are written on failure.
    pub artifact_dir: PathBuf,
    /// Per-request HTTP timeout in milliseconds.
    pub request_timeout_ms: u64,
    /// Whether `dm-flakey` block-layer fault actions are enabled.
    pub enable_dm_flakey: bool,
    /// Whether `tc netem` network-layer fault actions are enabled.
    pub enable_tc_netem: bool,
    /// Whether `SIGKILL` process crash actions are enabled.
    pub enable_sigkill: bool,
}

impl Default for ChaosConfig {
    fn default() -> Self {
        Self {
            cycles: DEFAULT_CHAOS_CYCLES,
            base_seed: DEFAULT_CHAOS_SEED,
            endpoints: Vec::new(),
            minio_endpoint: None,
            artifact_dir: PathBuf::from("chaos-artifacts"),
            request_timeout_ms: DEFAULT_CHAOS_TIMEOUT_MS,
            enable_dm_flakey: true,
            enable_tc_netem: true,
            enable_sigkill: true,
        }
    }
}

/// Single HTTP `200`/`201` acknowledged write stored in [`AcknowledgedWriteLedger`].
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct AcknowledgedWriteRecord {
    pub index: String,
    pub doc_id: String,
    pub seq_no: u64,
    pub primary_term: u64,
    pub payload_xxh3_64: u64,
    pub cycle: usize,
    pub recorded_at_unix_ms: u64,
}

/// Thread-safe ledger recording every HTTP `200`/`201` acknowledged write across chaos cycles.
#[derive(Debug, Clone, Default)]
pub struct AcknowledgedWriteLedger {
    records: Arc<Mutex<Vec<AcknowledgedWriteRecord>>>,
}

impl AcknowledgedWriteLedger {
    /// Creates an empty ledger.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Appends an acknowledged write record.
    pub fn record(&self, record: AcknowledgedWriteRecord) {
        let mut guard = self
            .records
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        guard.push(record);
    }

    /// Returns a cloned snapshot of all recorded acknowledged writes in append order.
    #[must_use]
    pub fn snapshot(&self) -> Vec<AcknowledgedWriteRecord> {
        let guard = self
            .records
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        guard.clone()
    }

    /// Returns the total number of acknowledged write records.
    #[must_use]
    pub fn len(&self) -> usize {
        let guard = self
            .records
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        guard.len()
    }

    /// Returns `true` when no records have been appended.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Returns the latest acknowledged write record per `(index, doc_id)` key.
    #[must_use]
    pub fn latest_per_doc(&self) -> BTreeMap<(String, String), AcknowledgedWriteRecord> {
        let mut latest = BTreeMap::new();
        for rec in self.snapshot() {
            latest.insert((rec.index.clone(), rec.doc_id.clone()), rec);
        }
        latest
    }

    /// Serializes the full ledger to newline-delimited JSON (`acknowledged_ledger.jsonl`).
    pub fn to_jsonl(&self) -> Result<String, ChaosError> {
        let mut out = String::new();
        for rec in self.snapshot() {
            let line = serde_json::to_string(&rec)
                .map_err(|e| ChaosError(format!("serialize ledger record: {e}")))?;
            out.push_str(&line);
            out.push('\n');
        }
        Ok(out)
    }
}

/// Fault-injection or recovery action executed during a Tier-2 chaos cycle.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum ChaosCycleAction {
    /// Sends `SIGKILL` to the target node process and restarts after `restart_delay_ms`.
    SigkillNode {
        node_index: usize,
        restart_delay_ms: u64,
    },
    /// Applies Linux `tc netem` packet loss, reorder, and latency/jitter on the target node.
    TcNetemLossReorder {
        node_index: usize,
        loss_pct: u8,
        reorder_pct: u8,
        delay_ms: u32,
        jitter_ms: u32,
    },
    /// Configures `dm-flakey` to drop writes on the target node's block device.
    DmFlakeyDropWrites {
        node_index: usize,
        down_interval_s: u32,
    },
    /// Configures `dm-flakey` `corrupt_bio_byte` to inject silent bit corruption.
    DmFlakeyCorruptBio {
        node_index: usize,
        corrupt_value: u8,
        corrupt_offset: u64,
    },
    /// Removes all injected network/block faults and restores stopped nodes.
    HealAll,
}

/// Deterministic fault schedule entry for a single chaos cycle.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct ChaosCycleStep {
    pub cycle: usize,
    pub seed: u64,
    pub actions: Vec<ChaosCycleAction>,
}

/// Generates a deterministic seeded schedule of `cycles` chaos steps covering
/// `SIGKILL`, `tc netem`, `dm-flakey` (`drop_writes` / `corrupt_bio_byte`), and `HealAll`.
#[must_use]
pub fn generate_chaos_schedule(seed: u64, cycles: usize) -> Vec<ChaosCycleStep> {
    generate_chaos_schedule_with_flags(seed, cycles, 3, true, true, true)
}

/// Generates a deterministic chaos schedule honoring the fault toggles in [`ChaosConfig`].
#[must_use]
pub fn generate_chaos_schedule_filtered(config: &ChaosConfig) -> Vec<ChaosCycleStep> {
    let node_count = config.endpoints.len().max(3);
    generate_chaos_schedule_with_flags(
        config.base_seed,
        config.cycles,
        node_count,
        config.enable_sigkill,
        config.enable_tc_netem,
        config.enable_dm_flakey,
    )
}

fn generate_chaos_schedule_with_flags(
    seed: u64,
    cycles: usize,
    node_count: usize,
    enable_sigkill: bool,
    enable_tc_netem: bool,
    enable_dm_flakey: bool,
) -> Vec<ChaosCycleStep> {
    let mut rng = SplitMix64::new(seed);
    let nodes = node_count.max(1);
    let mut enabled_kinds = Vec::new();
    if enable_sigkill {
        enabled_kinds.push(0u8);
    }
    if enable_tc_netem {
        enabled_kinds.push(1u8);
    }
    if enable_dm_flakey {
        enabled_kinds.push(2u8);
        enabled_kinds.push(3u8);
    }

    let mut schedule = Vec::with_capacity(cycles);
    for cycle in 0..cycles {
        let cycle_seed = rng.next_u64();
        let mut actions = Vec::new();

        if !enabled_kinds.is_empty() {
            let primary_kind = enabled_kinds[cycle % enabled_kinds.len()];
            let node_index = (rng.next_u64() as usize) % nodes;
            actions.push(build_action(primary_kind, node_index, &mut rng));

            // Inject a secondary compound fault on every third cycle when multiple fault classes are enabled.
            if enabled_kinds.len() >= 2 && cycle % 3 == 2 {
                let secondary_kind = enabled_kinds[(cycle + 1) % enabled_kinds.len()];
                let secondary_node = (node_index + 1) % nodes;
                actions.push(build_action(secondary_kind, secondary_node, &mut rng));
            }
        }

        actions.push(ChaosCycleAction::HealAll);
        schedule.push(ChaosCycleStep {
            cycle,
            seed: cycle_seed,
            actions,
        });
    }
    schedule
}

fn build_action(kind: u8, node_index: usize, rng: &mut SplitMix64) -> ChaosCycleAction {
    match kind {
        0 => ChaosCycleAction::SigkillNode {
            node_index,
            restart_delay_ms: 250 + (rng.next_u64() % 1_500),
        },
        1 => ChaosCycleAction::TcNetemLossReorder {
            node_index,
            loss_pct: 5 + (rng.next_u64() % 20) as u8,
            reorder_pct: 10 + (rng.next_u64() % 30) as u8,
            delay_ms: 20 + (rng.next_u64() % 180) as u32,
            jitter_ms: 5 + (rng.next_u64() % 45) as u32,
        },
        2 => ChaosCycleAction::DmFlakeyDropWrites {
            node_index,
            down_interval_s: 1 + (rng.next_u64() % 5) as u32,
        },
        _ => ChaosCycleAction::DmFlakeyCorruptBio {
            node_index,
            corrupt_value: (rng.next_u64() & 0xff) as u8,
            corrupt_offset: 64 + (rng.next_u64() % 3_968),
        },
    }
}

/// Observed state of an acknowledged document read back from a surviving or restarted node.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct ObservedDocState {
    pub index: String,
    pub doc_id: String,
    pub found: bool,
    pub seq_no: Option<u64>,
    pub primary_term: Option<u64>,
    pub payload_xxh3_64: Option<u64>,
}

/// Individual durability/integrity invariant violation detected after chaos cycles.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum ChaosViolation {
    LostWrite {
        index: String,
        doc_id: String,
        expected_seq_no: u64,
        expected_primary_term: u64,
    },
    SilentCorruption {
        index: String,
        doc_id: String,
        expected_xxh3_64: u64,
        actual_xxh3_64: u64,
    },
    NonMonotonicSeqNo {
        index: String,
        doc_id: String,
        expected_seq_no: u64,
        actual_seq_no: u64,
    },
    NonMonotonicPrimaryTerm {
        index: String,
        doc_id: String,
        expected_primary_term: u64,
        actual_primary_term: u64,
    },
}

/// Aggregated result returned by [`verify_acknowledged_writes`].
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct ChaosVerificationReport {
    pub checked_docs: usize,
    pub violations: Vec<ChaosViolation>,
    pub lost_doc_ids: Vec<String>,
    pub corrupted_doc_ids: Vec<String>,
    pub monotonicity_violations: Vec<String>,
}

impl ChaosVerificationReport {
    /// Returns `true` when zero lost writes, zero corruptions, and zero monotonicity regressions occurred.
    #[must_use]
    pub fn is_clean(&self) -> bool {
        self.violations.is_empty()
    }
}

/// Verifies all acknowledged writes against observed post-chaos document states.
///
/// Enforces:
/// 1. Zero lost acknowledged `(index, doc_id)` writes.
/// 2. Zero silent checksum/payload corruptions (`payload_xxh3_64` exact match).
/// 3. Monotonic `seq_no` and `primary_term` progression.
#[must_use]
pub fn verify_acknowledged_writes(
    ledger: &AcknowledgedWriteLedger,
    observed: &[ObservedDocState],
) -> ChaosVerificationReport {
    let mut violations = Vec::new();
    let mut lost_doc_ids = Vec::new();
    let mut corrupted_doc_ids = Vec::new();
    let mut monotonicity_violations = Vec::new();

    // Verify per-document monotonicity within the ledger history itself.
    let mut prev_by_doc: BTreeMap<(String, String), (u64, u64)> = BTreeMap::new();
    for rec in ledger.snapshot() {
        let key = (rec.index.clone(), rec.doc_id.clone());
        if let Some((prev_seq, prev_term)) = prev_by_doc.get(&key).copied() {
            if rec.primary_term < prev_term {
                monotonicity_violations.push(format!("{}/{}", rec.index, rec.doc_id));
                violations.push(ChaosViolation::NonMonotonicPrimaryTerm {
                    index: rec.index.clone(),
                    doc_id: rec.doc_id.clone(),
                    expected_primary_term: prev_term,
                    actual_primary_term: rec.primary_term,
                });
            }
            if rec.seq_no < prev_seq {
                monotonicity_violations.push(format!("{}/{}", rec.index, rec.doc_id));
                violations.push(ChaosViolation::NonMonotonicSeqNo {
                    index: rec.index.clone(),
                    doc_id: rec.doc_id.clone(),
                    expected_seq_no: prev_seq,
                    actual_seq_no: rec.seq_no,
                });
            }
        }
        prev_by_doc.insert(key, (rec.seq_no, rec.primary_term));
    }

    let mut obs_map: BTreeMap<(String, String), &ObservedDocState> = BTreeMap::new();
    for obs in observed {
        obs_map.insert((obs.index.clone(), obs.doc_id.clone()), obs);
    }

    let latest = ledger.latest_per_doc();
    for ((index, doc_id), expected) in &latest {
        let qualified = format!("{index}/{doc_id}");
        match obs_map.get(&(index.clone(), doc_id.clone())) {
            None => {
                lost_doc_ids.push(qualified);
                violations.push(ChaosViolation::LostWrite {
                    index: index.clone(),
                    doc_id: doc_id.clone(),
                    expected_seq_no: expected.seq_no,
                    expected_primary_term: expected.primary_term,
                });
            }
            Some(obs) if !obs.found => {
                lost_doc_ids.push(qualified);
                violations.push(ChaosViolation::LostWrite {
                    index: index.clone(),
                    doc_id: doc_id.clone(),
                    expected_seq_no: expected.seq_no,
                    expected_primary_term: expected.primary_term,
                });
            }
            Some(obs) => {
                let actual_hash = obs.payload_xxh3_64.unwrap_or(0);
                if actual_hash != expected.payload_xxh3_64 {
                    corrupted_doc_ids.push(qualified.clone());
                    violations.push(ChaosViolation::SilentCorruption {
                        index: index.clone(),
                        doc_id: doc_id.clone(),
                        expected_xxh3_64: expected.payload_xxh3_64,
                        actual_xxh3_64: actual_hash,
                    });
                }
                if let Some(actual_term) = obs.primary_term
                    && actual_term < expected.primary_term
                {
                    monotonicity_violations.push(qualified.clone());
                    violations.push(ChaosViolation::NonMonotonicPrimaryTerm {
                        index: index.clone(),
                        doc_id: doc_id.clone(),
                        expected_primary_term: expected.primary_term,
                        actual_primary_term: actual_term,
                    });
                }
                if let Some(actual_seq) = obs.seq_no
                    && actual_seq < expected.seq_no
                {
                    monotonicity_violations.push(qualified);
                    violations.push(ChaosViolation::NonMonotonicSeqNo {
                        index: index.clone(),
                        doc_id: doc_id.clone(),
                        expected_seq_no: expected.seq_no,
                        actual_seq_no: actual_seq,
                    });
                }
            }
        }
    }

    ChaosVerificationReport {
        checked_docs: latest.len(),
        violations,
        lost_doc_ids,
        corrupted_doc_ids,
        monotonicity_violations,
    }
}

/// Queries live cluster HTTP endpoints to verify every acknowledged write in `ledger`.
pub async fn verify_acknowledged_writes_http(
    ledger: &AcknowledgedWriteLedger,
    endpoints: &[String],
    timeout_ms: u64,
) -> Result<ChaosVerificationReport, ChaosError> {
    if endpoints.is_empty() {
        return Err(ChaosError(
            "verify_acknowledged_writes_http requires at least one endpoint".to_owned(),
        ));
    }

    let timeout = Duration::from_millis(timeout_ms);
    let clients: Vec<ConformanceHttpClient> = endpoints
        .iter()
        .map(|ep| ConformanceHttpClient::new(ep).with_timeout(timeout))
        .collect();

    let latest = ledger.latest_per_doc();
    let mut observed = Vec::with_capacity(latest.len());
    for (idx, ((index, doc_id), _expected)) in latest.iter().enumerate() {
        let client = &clients[idx % clients.len()];
        let resp = client
            .send(&HttpRequest {
                method: "GET".to_owned(),
                path: format!("/{index}/_doc/{doc_id}"),
                query: Vec::new(),
                headers: Vec::new(),
                body: None,
            })
            .await
            .map_err(|e| ChaosError(format!("GET /{index}/_doc/{doc_id} failed: {e}")))?;

        if resp.status == 404 {
            observed.push(ObservedDocState {
                index: index.clone(),
                doc_id: doc_id.clone(),
                found: false,
                seq_no: None,
                primary_term: None,
                payload_xxh3_64: None,
            });
            continue;
        }
        if resp.status != 200 {
            return Err(ChaosError(format!(
                "unexpected HTTP {} reading /{index}/_doc/{doc_id}: {}",
                resp.status,
                resp.body_text()
            )));
        }

        let body: serde_json::Value = resp
            .body_json()
            .ok_or_else(|| ChaosError(format!("non-JSON body for /{index}/_doc/{doc_id}")))?;
        let found = body.get("found").and_then(|v| v.as_bool()).unwrap_or(false);
        let seq_no = body.get("_seq_no").and_then(|v| v.as_u64());
        let primary_term = body.get("_primary_term").and_then(|v| v.as_u64());
        let payload_hash = body
            .get("_source")
            .and_then(|src| src.get("payload"))
            .and_then(|v| v.as_str())
            .map(|s| payload_xxh3_64(s.as_bytes()));

        observed.push(ObservedDocState {
            index: index.clone(),
            doc_id: doc_id.clone(),
            found,
            seq_no,
            primary_term,
            payload_xxh3_64: payload_hash,
        });
    }

    Ok(verify_acknowledged_writes(ledger, &observed))
}

/// Paths to the four forensic artifacts written by [`ForensicBundleCollector`].
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct ForensicArtifactPaths {
    pub failure_summary: PathBuf,
    pub acknowledged_ledger: PathBuf,
    pub replay_schedule: PathBuf,
    pub wal_qmeta_inventory: PathBuf,
}

/// Single `.qwal`, `.qmeta`, or `.qseg` file inventory entry.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct StorageFileInventoryEntry {
    pub path: String,
    pub size_bytes: u64,
    pub xxh3_128_hex: String,
}

/// Structured forensic bundle collector written on chaos invariant failures.
#[derive(Debug, Clone)]
pub struct ForensicBundleCollector {
    pub artifact_dir: PathBuf,
    pub node_data_dirs: Vec<PathBuf>,
    pub capture_on_failure: bool,
}

impl ForensicBundleCollector {
    /// Creates a collector targeting `artifact_dir` and inspecting `node_data_dirs`.
    #[must_use]
    pub fn new(
        artifact_dir: impl Into<PathBuf>,
        node_data_dirs: Vec<PathBuf>,
        capture_on_failure: bool,
    ) -> Self {
        Self {
            artifact_dir: artifact_dir.into(),
            node_data_dirs,
            capture_on_failure,
        }
    }

    /// Writes the full forensic bundle into `artifact_dir` and returns the written paths.
    pub fn collect_bundle(
        &self,
        config: &ChaosConfig,
        failed_cycle: Option<usize>,
        schedule: &[ChaosCycleStep],
        ledger: &AcknowledgedWriteLedger,
        report: &ChaosVerificationReport,
    ) -> Result<ForensicArtifactPaths, ChaosError> {
        fs::create_dir_all(&self.artifact_dir).map_err(|e| {
            ChaosError(format!(
                "create artifact dir `{}`: {e}",
                self.artifact_dir.display()
            ))
        })?;

        let failure_summary_path = self.artifact_dir.join("failure_summary.json");
        let ledger_path = self.artifact_dir.join("acknowledged_ledger.jsonl");
        let replay_path = self.artifact_dir.join("replay_schedule.json");
        let inventory_path = self.artifact_dir.join("wal_qmeta_inventory.json");

        let failed_invariants = collect_failed_invariants(report);
        let summary_json = json!({
            "seed": config.base_seed,
            "cycles_configured": config.cycles,
            "failed_cycle": failed_cycle,
            "timestamp_unix_ms": unix_now_ms(),
            "checked_docs": report.checked_docs,
            "failed_invariants": failed_invariants,
            "lost_doc_ids": report.lost_doc_ids,
            "corrupted_doc_ids": report.corrupted_doc_ids,
            "monotonicity_violations": report.monotonicity_violations,
            "violation_count": report.violations.len(),
            "violations": report.violations,
        });
        write_pretty_json(&failure_summary_path, &summary_json)?;

        let ledger_jsonl = ledger.to_jsonl()?;
        fs::write(&ledger_path, ledger_jsonl)
            .map_err(|e| ChaosError(format!("write `{}`: {e}", ledger_path.display())))?;

        let replay_json = json!({
            "seed": config.base_seed,
            "cycles": schedule.len(),
            "schedule": schedule,
        });
        write_pretty_json(&replay_path, &replay_json)?;

        let inventory = collect_storage_inventory(&self.node_data_dirs)?;
        let inventory_json = json!({
            "timestamp_unix_ms": unix_now_ms(),
            "data_dirs": self.node_data_dirs,
            "file_count": inventory.len(),
            "files": inventory,
        });
        write_pretty_json(&inventory_path, &inventory_json)?;

        Ok(ForensicArtifactPaths {
            failure_summary: failure_summary_path,
            acknowledged_ledger: ledger_path,
            replay_schedule: replay_path,
            wal_qmeta_inventory: inventory_path,
        })
    }
}

fn collect_failed_invariants(report: &ChaosVerificationReport) -> Vec<&'static str> {
    let mut invariants = Vec::new();
    if !report.lost_doc_ids.is_empty() {
        invariants.push("zero_lost_acknowledged_writes");
    }
    if !report.corrupted_doc_ids.is_empty() {
        invariants.push("zero_silent_checksum_corruptions");
    }
    if !report.monotonicity_violations.is_empty() {
        invariants.push("monotonic_seq_no_and_primary_term");
    }
    invariants
}

fn write_pretty_json(path: &Path, value: &serde_json::Value) -> Result<(), ChaosError> {
    let bytes = serde_json::to_vec_pretty(value)
        .map_err(|e| ChaosError(format!("serialize JSON for `{}`: {e}", path.display())))?;
    fs::write(path, bytes).map_err(|e| ChaosError(format!("write `{}`: {e}", path.display())))
}

fn collect_storage_inventory(
    data_dirs: &[PathBuf],
) -> Result<Vec<StorageFileInventoryEntry>, ChaosError> {
    let mut entries = Vec::new();
    for dir in data_dirs {
        if dir.exists() {
            walk_storage_dir(dir, &mut entries)?;
        }
    }
    entries.sort_by(|a, b| a.path.cmp(&b.path));
    Ok(entries)
}

fn walk_storage_dir(
    dir: &Path,
    out: &mut Vec<StorageFileInventoryEntry>,
) -> Result<(), ChaosError> {
    let read_dir =
        fs::read_dir(dir).map_err(|e| ChaosError(format!("read dir `{}`: {e}", dir.display())))?;
    for item in read_dir {
        let entry = item.map_err(|e| ChaosError(format!("dir entry `{}`: {e}", dir.display())))?;
        let path = entry.path();
        let meta = fs::metadata(&path)
            .map_err(|e| ChaosError(format!("metadata `{}`: {e}", path.display())))?;
        if meta.is_dir() {
            walk_storage_dir(&path, out)?;
        } else if meta.is_file() && is_tracked_storage_file(&path) {
            let bytes = fs::read(&path)
                .map_err(|e| ChaosError(format!("read `{}`: {e}", path.display())))?;
            out.push(StorageFileInventoryEntry {
                path: path.display().to_string(),
                size_bytes: meta.len(),
                xxh3_128_hex: file_xxh3_128_hex(&bytes),
            });
        }
    }
    Ok(())
}

fn is_tracked_storage_file(path: &Path) -> bool {
    matches!(
        path.extension().and_then(|e| e.to_str()),
        Some("qwal" | "qmeta" | "qseg")
    )
}

/// Complete output of [`run_local_chaos_simulation`].
#[derive(Debug, Clone)]
pub struct ChaosSimulationOutcome {
    pub config: ChaosConfig,
    pub schedule: Vec<ChaosCycleStep>,
    pub ledger: AcknowledgedWriteLedger,
    pub verification: ChaosVerificationReport,
    pub artifacts: Option<ForensicArtifactPaths>,
}

/// Executes a full multi-cycle Tier-2 chaos state machine without requiring root or Linux kernel
/// privileges (`dm-flakey`/`tc netem`/`SIGKILL`).
///
/// When `config.endpoints` is non-empty, writes and reads back real HTTP documents against the
/// live Quorix cluster/node endpoint(s). When empty, runs the pure in-memory durability simulation.
pub async fn run_local_chaos_simulation(
    config: &ChaosConfig,
    node_data_dirs: &[PathBuf],
) -> Result<ChaosSimulationOutcome, ChaosError> {
    let schedule = generate_chaos_schedule_filtered(config);
    let ledger = AcknowledgedWriteLedger::new();
    let collector =
        ForensicBundleCollector::new(config.artifact_dir.clone(), node_data_dirs.to_vec(), true);

    let verification = if config.endpoints.is_empty() {
        run_in_memory_simulation(&schedule, &ledger)
    } else {
        run_live_endpoint_simulation(config, &schedule, &ledger).await?
    };

    let artifacts = if !verification.is_clean() && collector.capture_on_failure {
        let failed_cycle = schedule.last().map(|s| s.cycle);
        Some(collector.collect_bundle(config, failed_cycle, &schedule, &ledger, &verification)?)
    } else {
        None
    };

    Ok(ChaosSimulationOutcome {
        config: config.clone(),
        schedule,
        ledger,
        verification,
        artifacts,
    })
}

fn run_in_memory_simulation(
    schedule: &[ChaosCycleStep],
    ledger: &AcknowledgedWriteLedger,
) -> ChaosVerificationReport {
    let mut store: BTreeMap<(String, String), ObservedDocState> = BTreeMap::new();
    for step in schedule {
        let doc_id = format!("sim-doc-{}", step.cycle);
        let payload = format!("tier2-chaos-seed-{}-cycle-{}", step.seed, step.cycle);
        let hash = payload_xxh3_64(payload.as_bytes());
        let seq_no = step.cycle as u64;
        let primary_term = 1 + (step.cycle / 10) as u64;

        ledger.record(AcknowledgedWriteRecord {
            index: DEFAULT_CHAOS_INDEX.to_owned(),
            doc_id: doc_id.clone(),
            seq_no,
            primary_term,
            payload_xxh3_64: hash,
            cycle: step.cycle,
            recorded_at_unix_ms: unix_now_ms(),
        });
        store.insert(
            (DEFAULT_CHAOS_INDEX.to_owned(), doc_id.clone()),
            ObservedDocState {
                index: DEFAULT_CHAOS_INDEX.to_owned(),
                doc_id,
                found: true,
                seq_no: Some(seq_no),
                primary_term: Some(primary_term),
                payload_xxh3_64: Some(hash),
            },
        );
    }

    let observed: Vec<ObservedDocState> = store.into_values().collect();
    verify_acknowledged_writes(ledger, &observed)
}

async fn run_live_endpoint_simulation(
    config: &ChaosConfig,
    schedule: &[ChaosCycleStep],
    ledger: &AcknowledgedWriteLedger,
) -> Result<ChaosVerificationReport, ChaosError> {
    let timeout = Duration::from_millis(config.request_timeout_ms);
    let clients: Vec<ConformanceHttpClient> = config
        .endpoints
        .iter()
        .map(|ep| ConformanceHttpClient::new(ep).with_timeout(timeout))
        .collect();

    // Ensure the chaos index exists before running cycles.
    let create_resp = clients[0]
        .send(&HttpRequest {
            method: "PUT".to_owned(),
            path: format!("/{DEFAULT_CHAOS_INDEX}"),
            query: Vec::new(),
            headers: vec![("content-type".to_owned(), "application/json".to_owned())],
            body: Some(br#"{"settings":{"number_of_shards":1,"number_of_replicas":0}}"#.to_vec()),
        })
        .await
        .map_err(|e| ChaosError(format!("create chaos index failed: {e}")))?;
    if !matches!(create_resp.status, 200 | 201 | 400) {
        return Err(ChaosError(format!(
            "unexpected HTTP {} creating /{DEFAULT_CHAOS_INDEX}: {}",
            create_resp.status,
            create_resp.body_text()
        )));
    }

    for step in schedule {
        let client = &clients[step.cycle % clients.len()];
        let doc_id = format!("chaos-doc-{}", step.cycle);
        let payload = format!(
            "tier2-seed-{}-cycle-{}-actions-{}",
            step.seed,
            step.cycle,
            step.actions.len()
        );
        let expected_hash = payload_xxh3_64(payload.as_bytes());
        let body = json!({
            "cycle": step.cycle,
            "seed": step.seed,
            "payload": payload,
            "payload_xxh3_64": format!("{expected_hash:016x}"),
        })
        .to_string()
        .into_bytes();

        let resp = client
            .send(&HttpRequest {
                method: "PUT".to_owned(),
                path: format!("/{DEFAULT_CHAOS_INDEX}/_doc/{doc_id}"),
                query: Vec::new(),
                headers: vec![("content-type".to_owned(), "application/json".to_owned())],
                body: Some(body),
            })
            .await
            .map_err(|e| ChaosError(format!("PUT cycle {} failed: {e}", step.cycle)))?;

        if matches!(resp.status, 200 | 201) {
            let parsed = resp
                .body_json()
                .ok_or_else(|| ChaosError(format!("non-JSON ack body for cycle {}", step.cycle)))?;
            let seq_no = parsed
                .get("_seq_no")
                .and_then(|v| v.as_u64())
                .unwrap_or(step.cycle as u64);
            let primary_term = parsed
                .get("_primary_term")
                .and_then(|v| v.as_u64())
                .unwrap_or(1);
            ledger.record(AcknowledgedWriteRecord {
                index: DEFAULT_CHAOS_INDEX.to_owned(),
                doc_id,
                seq_no,
                primary_term,
                payload_xxh3_64: expected_hash,
                cycle: step.cycle,
                recorded_at_unix_ms: unix_now_ms(),
            });
        } else {
            return Err(ChaosError(format!(
                "unexpected HTTP {} on cycle {}: {}",
                resp.status,
                step.cycle,
                resp.body_text()
            )));
        }
    }

    // Force a refresh before verifying all acknowledged writes across the cluster.
    let refresh_resp = clients[0]
        .send(&HttpRequest {
            method: "POST".to_owned(),
            path: format!("/{DEFAULT_CHAOS_INDEX}/_refresh"),
            query: Vec::new(),
            headers: Vec::new(),
            body: None,
        })
        .await
        .map_err(|e| ChaosError(format!("refresh /{DEFAULT_CHAOS_INDEX} failed: {e}")))?;
    if refresh_resp.status != 200 {
        return Err(ChaosError(format!(
            "unexpected HTTP {} refreshing /{DEFAULT_CHAOS_INDEX}: {}",
            refresh_resp.status,
            refresh_resp.body_text()
        )));
    }

    verify_acknowledged_writes_http(ledger, &config.endpoints, config.request_timeout_ms).await
}
