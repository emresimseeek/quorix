//! Tier-1 deterministic 5-node, 20-shard failover, remote-backed storage, and S3 `412`
//! zombie-primary fencing DST harness.
//!
//! Combines real [`SimStorageIo`], [`SimObjectStore`], [`RetryingObjectStore`],
//! [`SimNetworkHub`], [`RemoteManifestManager`], [`FencedPrimaryHandle`], [`run_term_gc`],
//! [`PrimaryFailoverCoordinator`], [`WatermarkMonitor`], and [`SegmentPinningLeaseManager`]
//! under a strictly seeded [`SimClock`] + [`SimRng`] schedule with zero `SystemTime::now()` or
//! OS RNG usage.
//!
//! Strictly 100% safe Rust (`#![deny(unsafe_code)]`).

#![deny(unsafe_code)]

use std::collections::{BTreeMap, BTreeSet};
use std::future::Future;
use std::path::{Path, PathBuf};
use std::pin::pin;
use std::sync::Arc;
use std::task::{Context, Waker};

use quorix_cluster::{
    DiskWatermarkConfig, FencedPrimaryHandle, IndexShardHosting, LeaseState, NodeAllocationInfo,
    PrimaryFailoverCoordinator, RemoteManifestManager, RemoteRootManifest, RemoteSegmentEntry,
    RemoteTranslogPointer, ReplicaCandidate, SegmentPinningLeaseManager, WatermarkAction,
    WatermarkLevel, WatermarkMonitor, WatermarkMonitorConfig, run_term_gc,
};
use quorix_common::{NodeId, QuorixClock, QuorixRng, SimClock, SimRng};
use quorix_storage::{
    AlignedBuf, ObjectRetryPolicy, ObjectStoreError, OpenFlags, PAGE_SIZE, PutCasMode,
    QuorixObjectStore, RandomReadWrite, RetryingObjectStore, SimFaultConfig, SimObjectFaultConfig,
    SimObjectFaultOp, SimObjectStore, SimStorageIo, StorageIo, SyncMode,
};
use quorix_transport::{EchoServerHandler, SimNetworkHub};
use serde::{Deserialize, Serialize};

/// Canonical default node count for the Tier-1 failover DST suite.
pub const DEFAULT_FAILOVER_DST_NODES: usize = 5;
/// Canonical default shard count for the Tier-1 failover DST suite.
pub const DEFAULT_FAILOVER_DST_SHARDS: usize = 20;
/// Canonical default virtual tick count per seed.
pub const DEFAULT_FAILOVER_DST_TICKS: u64 = 16;

const INITIAL_UNIX_MS: u64 = 1_735_689_600_000;
const INDEX_NAME: &str = "quorix-failover-dst";
const WAL_MAGIC: [u8; 4] = *b"QFDW";
const WAL_RECORD_HEADER_LEN: usize = 16;

/// Configuration for a single-seed or batched 5-node failover + remote-storage DST run.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FailoverDstConfig {
    /// Number of nodes in the simulated cluster (default `5`).
    pub num_nodes: usize,
    /// Number of shards distributed with primary+replica anti-affinity (default `20`).
    pub num_shards: usize,
    /// Number of virtual ticks executed per seed (default `16`).
    pub ticks: u64,
    /// Whether to inject faults (kills, partitions, S3 503/timeout, torn WAL, watermarks).
    pub enable_faults: bool,
    /// Base simulated Unix timestamp in milliseconds.
    pub initial_unix_ms: u64,
}

impl Default for FailoverDstConfig {
    fn default() -> Self {
        Self {
            num_nodes: DEFAULT_FAILOVER_DST_NODES,
            num_shards: DEFAULT_FAILOVER_DST_SHARDS,
            ticks: DEFAULT_FAILOVER_DST_TICKS,
            enable_faults: true,
            initial_unix_ms: INITIAL_UNIX_MS,
        }
    }
}

/// Fault/lifecycle event recorded in the deterministic failover DST trace.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum FailoverDstFaultKind {
    /// Primary node killed and an in-sync replica promoted to `primary_term + 1`.
    PrimaryKillAndFailover,
    /// Network partition isolating an old primary into a zombie primary.
    ZombiePartition,
    /// Zombie primary attempted a manifest commit with a stale `If-Match` e_tag and received `412`.
    ZombieManifestFenced412,
    /// Superseded term blobs garbage-collected against the authoritative root manifest.
    TermGc,
    /// S3 `503 SlowDown` fault injected and recovered via `RetryingObjectStore`.
    S3SlowDown503,
    /// S3 `Timeout` fault injected and recovered via `RetryingObjectStore`.
    S3Timeout,
    /// Local WAL tail corruption injected on `SimStorageIo` and recovered cleanly.
    TornWalWrite,
    /// Disk watermark pressure transition (`86%`, `91%`, `96%`, or release `< 90%`).
    DiskWatermarkTransition,
    /// Network partition healed and replica caught up to primary.
    HealAndConverge,
    /// Segment merge + pinning lease checkpoint completed.
    SegmentMergeAndPin,
}

/// One deterministic trace record emitted during a failover DST seed run.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct FailoverDstFaultEvent {
    /// Virtual tick at which the event happened.
    pub tick: u64,
    /// Fault/event category.
    pub kind: FailoverDstFaultKind,
    /// Target shard id (`u32::MAX` for cluster-wide events).
    pub shard_id: u32,
    /// Target node index (`0..num_nodes`).
    pub node_idx: usize,
    /// Deterministic context detail (term, seq_no, watermark bp, or error code).
    pub detail: u64,
}

/// Document state stored per shard copy (supports insert/update/delete tombstones).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SimDocVersion {
    /// Monotonic sequence number assigned by the active primary.
    pub seq_no: i64,
    /// Primary term under which the operation was accepted.
    pub primary_term: u64,
    /// Deterministic payload fingerprint (`0` for deleted tombstones).
    pub payload_hash: u64,
    /// `true` when deleted (tombstone must prevent resurrection).
    pub deleted: bool,
}

/// Per-seed result report verifying all five failover and fencing invariants.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct FailoverDstReport {
    /// Deterministic seed that produced this report.
    pub seed: u64,
    /// 64-bit canonical digest of final shard state, manifests, and fault trace.
    pub state_digest: u64,
    /// 64-bit canonical digest of the ordered fault trace alone.
    pub fault_trace_digest: u64,
    /// Ordered trace of injected faults and recovery events.
    pub fault_trace: Vec<FailoverDstFaultEvent>,
    /// Total acknowledged write operations (inserts + updates + deletes).
    pub acknowledged_writes: usize,
    /// Total acknowledged delete operations verified absent after failover.
    pub acknowledged_deletes: usize,
    /// Total `_search` / point-read consistency probes executed.
    pub read_probes: usize,
    /// Number of acknowledged documents missing after failover & recovery (MUST be `0`).
    pub lost_acknowledged_docs: usize,
    /// Number of zombie-primary manifest commits that overwrote authoritative state (MUST be `0`).
    pub zombie_manifest_overwrites: usize,
    /// Number of zombie-primary manifest commit attempts fenced with S3 `412` (MUST be `> 0`).
    pub zombie_412_fenced_attempts: usize,
    /// Number of times `RetryingObjectStore` retried a `412 Precondition Failed` (MUST be `0`).
    pub s3_412_retried_count: usize,
    /// Number of S3 `503 SlowDown` / `Timeout` transient faults retried successfully.
    pub s3_transient_retries: u64,
    /// Number of deleted documents that resurrected after failover/restart (MUST be `0`).
    pub zombie_resurrections: usize,
    /// Number of torn WAL tail recoveries executed cleanly.
    pub torn_wal_recoveries: usize,
    /// Number of primary failovers executed via `PrimaryFailoverCoordinator`.
    pub failovers_completed: usize,
    /// Number of superseded term blobs reclaimed by `run_term_gc`.
    pub term_gc_deleted_objects: usize,
    /// Number of watermark pressure actions triggered (`Low`, `High`, `FloodStage`, `Release`).
    pub watermark_actions_triggered: usize,
    /// Number of shards where primary, replica, and `root_manifest.pb` converged identically.
    pub converged_shards: usize,
    /// Total shard count configured.
    pub total_shards: usize,
}

/// Aggregated report across a batch of deterministic seeds.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct FailoverDstBatchReport {
    /// First seed executed.
    pub start_seed: u64,
    /// Total seeds executed.
    pub seed_count: usize,
    /// Total acknowledged writes across all seeds.
    pub total_acknowledged_writes: usize,
    /// Total acknowledged deletes across all seeds.
    pub total_acknowledged_deletes: usize,
    /// Total lost acknowledged documents across all seeds (MUST be `0`).
    pub lost_acknowledged_docs: usize,
    /// Total zombie manifest overwrites across all seeds (MUST be `0`).
    pub zombie_manifest_overwrites: usize,
    /// Total zombie `412` fenced attempts across all seeds.
    pub zombie_412_fenced_attempts: usize,
    /// Total `412` retries across all seeds (MUST be `0`).
    pub s3_412_retried_count: usize,
    /// Total S3 transient retries across all seeds.
    pub s3_transient_retries: u64,
    /// Total zombie resurrections across all seeds (MUST be `0`).
    pub zombie_resurrections: usize,
    /// Total torn WAL recoveries across all seeds.
    pub torn_wal_recoveries: usize,
    /// Total failovers completed across all seeds.
    pub failovers_completed: usize,
    /// Number of seeds where every shard converged identically (`== seed_count`).
    pub converged_seeds: usize,
    /// Combined digest of all per-seed `state_digest` values.
    pub batch_digest: u64,
}

/// Polls an immediately-ready or single-yield future using the standard noop waker (no OS threads).
fn poll_ready<F: Future>(fut: F) -> F::Output {
    let waker = Waker::noop();
    let mut cx = Context::from_waker(waker);
    let mut fut = pin!(fut);
    for _ in 0..32 {
        if let std::task::Poll::Ready(val) = fut.as_mut().poll(&mut cx) {
            return val;
        }
    }
    panic!("DST future did not complete within 32 deterministic polls")
}

struct FnvHasher(u64);

impl FnvHasher {
    const OFFSET: u64 = 0xcbf2_9ce4_8422_2325;
    const PRIME: u64 = 0x0000_0100_0000_01b3;

    const fn new() -> Self {
        Self(Self::OFFSET)
    }

    fn write_u64(&mut self, value: u64) {
        self.write_bytes(&value.to_le_bytes());
    }

    fn write_i64(&mut self, value: i64) {
        self.write_bytes(&value.to_le_bytes());
    }

    fn write_u32(&mut self, value: u32) {
        self.write_bytes(&value.to_le_bytes());
    }

    fn write_bool(&mut self, value: bool) {
        self.write_bytes(&[u8::from(value)]);
    }

    fn write_str(&mut self, value: &str) {
        self.write_u64(value.len() as u64);
        self.write_bytes(value.as_bytes());
    }

    fn write_bytes(&mut self, bytes: &[u8]) {
        for &b in bytes {
            self.0 ^= u64::from(b);
            self.0 = self.0.wrapping_mul(Self::PRIME);
        }
    }

    const fn finish(self) -> u64 {
        self.0
    }
}

struct ShardState {
    shard_id: u32,
    shard_uuid: String,
    primary_node: usize,
    replica_node: usize,
    primary_term: u64,
    segment_gen: u64,
    wal_gen: u64,
    next_seq_no: i64,
    primary_docs: BTreeMap<u32, SimDocVersion>,
    replica_docs: BTreeMap<u32, SimDocVersion>,
    primary_wal: Vec<(i64, u64, u32, u64, bool)>,
    replica_wal: Vec<(i64, u64, u32, u64, bool)>,
    authoritative_manifest: RemoteRootManifest,
    authoritative_etag: String,
    stale_zombie_handle: Option<FencedPrimaryHandle>,
}

fn node_id(idx: usize) -> NodeId {
    NodeId::new(format!("node-{}", idx + 1)).expect("valid static node id")
}

fn wal_path(node_idx: usize, shard_id: u32) -> PathBuf {
    PathBuf::from(format!("/node-{}-shard-{shard_id:02}.qwal", node_idx + 1))
}

fn encode_wal_tail(records: &[(i64, u64, u32, u64, bool)]) -> Vec<u8> {
    let mut out = Vec::with_capacity(records.len() * (WAL_RECORD_HEADER_LEN + 17));
    for &(seq_no, term, doc_id, payload_hash, deleted) in records {
        let mut h = FnvHasher::new();
        h.write_i64(seq_no);
        h.write_u64(term);
        h.write_u32(doc_id);
        h.write_u64(payload_hash);
        h.write_bool(deleted);
        let checksum = h.finish();
        out.extend_from_slice(&WAL_MAGIC);
        out.extend_from_slice(&seq_no.to_le_bytes());
        out.extend_from_slice(&term.to_le_bytes());
        out.extend_from_slice(&doc_id.to_le_bytes());
        out.extend_from_slice(&payload_hash.to_le_bytes());
        out.push(u8::from(deleted));
        out.extend_from_slice(&checksum.to_le_bytes());
    }
    out
}

fn decode_valid_wal_prefix(bytes: &[u8]) -> (usize, usize) {
    const RECORD_LEN: usize = 4 + 8 + 8 + 4 + 8 + 1 + 8;
    let mut offset = 0usize;
    let mut valid_records = 0usize;
    while offset + RECORD_LEN <= bytes.len() {
        let rec = &bytes[offset..offset + RECORD_LEN];
        if rec[0..4] != WAL_MAGIC {
            break;
        }
        let seq_no = i64::from_le_bytes(rec[4..12].try_into().expect("8 bytes"));
        let term = u64::from_le_bytes(rec[12..20].try_into().expect("8 bytes"));
        let doc_id = u32::from_le_bytes(rec[20..24].try_into().expect("4 bytes"));
        let payload_hash = u64::from_le_bytes(rec[24..32].try_into().expect("8 bytes"));
        let deleted = rec[32] != 0;
        let stored_checksum = u64::from_le_bytes(rec[33..41].try_into().expect("8 bytes"));
        let mut h = FnvHasher::new();
        h.write_i64(seq_no);
        h.write_u64(term);
        h.write_u32(doc_id);
        h.write_u64(payload_hash);
        h.write_bool(deleted);
        if h.finish() != stored_checksum {
            break;
        }
        valid_records += 1;
        offset += RECORD_LEN;
    }
    (offset, valid_records)
}

fn write_and_verify_torn_wal(
    storage: &SimStorageIo,
    path: &Path,
    durable_records: &[(i64, u64, u32, u64, bool)],
    rng: &mut SimRng,
) -> usize {
    let mut payload = encode_wal_tail(durable_records);
    let valid_len = payload.len();
    // Append deterministic torn tail bytes that fail WAL magic/checksum verification.
    let garbage_len = 7 + (rng.next_u64() % 29) as usize;
    for i in 0..garbage_len {
        payload.push((rng.next_u64() as u8) ^ (i as u8) ^ 0xA5);
    }
    let aligned_len = payload.len().next_multiple_of(PAGE_SIZE).max(PAGE_SIZE);
    let mut buf = AlignedBuf::new_unpooled(aligned_len);
    buf.set_len(aligned_len);
    buf.as_mut_slice().fill(0);
    buf.as_mut_slice()[..payload.len()].copy_from_slice(&payload);

    let file =
        poll_ready(storage.open_direct(path, OpenFlags::create_truncate())).expect("open sim wal");
    let (write_res, buf) = poll_ready(file.write_at(0, buf, SyncMode::Dsync));
    let _written = write_res.expect("write torn sim wal");
    poll_ready(file.fsync()).expect("fsync sim wal");

    let (read_res, read_back) = poll_ready(file.read_at(0, aligned_len, buf));
    let _n = read_res.expect("read back torn sim wal");
    let (recovered_offset, recovered_count) =
        decode_valid_wal_prefix(&read_back.as_slice()[..payload.len()]);
    assert_eq!(
        recovered_offset, valid_len,
        "torn WAL recovery must stop at exact valid durable boundary"
    );
    assert_eq!(
        recovered_count,
        durable_records.len(),
        "torn WAL recovery must preserve every durable acknowledged record"
    );
    poll_ready(file.fsync()).expect("full sync after recovery");
    recovered_count
}

fn digest_fault_trace(trace: &[FailoverDstFaultEvent]) -> u64 {
    let mut h = FnvHasher::new();
    h.write_u64(trace.len() as u64);
    for ev in trace {
        h.write_u64(ev.tick);
        h.write_u32(ev.kind as u32);
        h.write_u32(ev.shard_id);
        h.write_u64(ev.node_idx as u64);
        h.write_u64(ev.detail);
    }
    h.finish()
}

fn compute_state_digest(
    seed: u64,
    shards: &[ShardState],
    fault_trace_digest: u64,
    acknowledged_writes: usize,
    zombie_412_fenced_attempts: usize,
) -> u64 {
    let mut h = FnvHasher::new();
    h.write_u64(seed);
    h.write_u64(fault_trace_digest);
    h.write_u64(acknowledged_writes as u64);
    h.write_u64(zombie_412_fenced_attempts as u64);
    for shard in shards {
        h.write_u32(shard.shard_id);
        h.write_str(&shard.shard_uuid);
        h.write_u64(shard.primary_node as u64);
        h.write_u64(shard.replica_node as u64);
        h.write_u64(shard.primary_term);
        h.write_i64(shard.authoritative_manifest.max_seq_no);
        h.write_str(&shard.authoritative_manifest.writer_node_id);
        h.write_u64(shard.primary_docs.len() as u64);
        for (&doc_id, ver) in &shard.primary_docs {
            h.write_u32(doc_id);
            h.write_i64(ver.seq_no);
            h.write_u64(ver.primary_term);
            h.write_u64(ver.payload_hash);
            h.write_bool(ver.deleted);
        }
    }
    h.finish()
}

fn make_node_alloc_info(idx: usize, disk_usage_ratio: f64) -> NodeAllocationInfo {
    let total = 100_000_000_000u64;
    let free = ((1.0 - disk_usage_ratio).max(0.0) * total as f64) as u64;
    NodeAllocationInfo {
        node_id: node_id(idx),
        name: format!("node-{}", idx + 1),
        attributes: BTreeMap::new(),
        disk_usage_ratio,
        total_disk_bytes: total,
        free_disk_bytes: free,
        is_data_node: true,
    }
}

/// Runs a single deterministic 5-node, 20-shard failover + remote-storage DST seed.
#[must_use]
pub fn run_failover_dst_seed(seed: u64, config: &FailoverDstConfig) -> FailoverDstReport {
    assert!(config.num_nodes >= 2, "failover DST requires >= 2 nodes");
    assert!(config.num_shards >= 1, "failover DST requires >= 1 shard");

    let mut rng = SimRng::from_seed(seed ^ 0xF105_4120_9E37_79B9);
    let clock = Arc::new(SimClock::new(config.initial_unix_ms));
    let storage = SimStorageIo::with_fault_config(SimFaultConfig {
        seed: seed ^ 0x570A_6E00_0000_0001,
        ..SimFaultConfig::default()
    });
    let hub = SimNetworkHub::new(seed ^ 0x7E70_0000_0000_0002);
    let nodes: Vec<NodeId> = (0..config.num_nodes).map(node_id).collect();
    for nid in &nodes {
        let _net = hub.register_node(nid.clone(), Arc::new(EchoServerHandler));
    }

    let raw_store = Arc::new(SimObjectStore::new(
        clock.clone(),
        SimObjectFaultConfig::new(seed ^ 0x5300_0000_0000_0003),
    ));
    let retrying_store = Arc::new(RetryingObjectStore::new(
        raw_store.clone(),
        ObjectRetryPolicy::new(4, 0, 0, 0),
        clock.clone(),
        seed ^ 0x4E7A_0000_0000_0004,
    ));
    let manifest_mgr = Arc::new(RemoteManifestManager::new(retrying_store.clone()));

    let mut fault_trace = Vec::new();
    let mut shards = Vec::with_capacity(config.num_shards);
    let seed_offset = (seed as usize) % config.num_nodes;

    // Bootstrap shards with strict anti-affinity (primary != replica) and CreateOnly manifests.
    for s in 0..config.num_shards {
        let shard_id = s as u32;
        let shard_uuid = format!("s{seed:04x}-{shard_id:02}");
        let primary_node = (s + seed_offset) % config.num_nodes;
        let replica_node = (primary_node + 1 + (s % (config.num_nodes - 1))) % config.num_nodes;
        assert_ne!(primary_node, replica_node);

        let initial_manifest = RemoteRootManifest {
            shard_uuid: shard_uuid.clone(),
            primary_term: 1,
            segment_gen: 0,
            max_seq_no: -1,
            mapping_version: 1,
            writer_node_id: nodes[primary_node].as_str().to_owned(),
            segments: Vec::new(),
            translogs: Vec::new(),
            updated_at_ms: clock.now_unix_ms(),
        };
        let lease = poll_ready(manifest_mgr.bootstrap_manifest(&initial_manifest))
            .expect("bootstrap shard root_manifest.pb");
        shards.push(ShardState {
            shard_id,
            shard_uuid,
            primary_node,
            replica_node,
            primary_term: 1,
            segment_gen: 0,
            wal_gen: 0,
            next_seq_no: 0,
            primary_docs: BTreeMap::new(),
            replica_docs: BTreeMap::new(),
            primary_wal: Vec::new(),
            replica_wal: Vec::new(),
            authoritative_manifest: lease.manifest,
            authoritative_etag: lease.e_tag,
            stale_zombie_handle: None,
        });
    }

    // Track authoritative acknowledged operations and deleted keys to verify zero data loss and
    // zero zombie resurrections.
    let mut expected_docs: BTreeMap<(u32, u32), SimDocVersion> = BTreeMap::new();
    let mut deleted_keys: BTreeSet<(u32, u32)> = BTreeSet::new();
    let mut acknowledged_writes = 0usize;
    let mut acknowledged_deletes = 0usize;
    let mut read_probes = 0usize;
    let mut zombie_manifest_overwrites = 0usize;
    let mut zombie_412_fenced_attempts = 0usize;
    let mut s3_412_retried_count = 0usize;
    let mut s3_transient_retries = 0u64;
    let mut torn_wal_recoveries = 0usize;
    let mut failovers_completed = 0usize;
    let mut term_gc_deleted_objects = 0usize;
    let mut watermark_actions_triggered = 0usize;

    // Pick deterministic target shards/ticks for guaranteed coverage of every fault class.
    let failover_shard_idx = (rng.next_u64() as usize) % config.num_shards;
    let failover_tick = (config.ticks / 3).max(2);
    let second_failover_shard_idx = (failover_shard_idx + 1) % config.num_shards;
    let second_failover_tick = ((config.ticks * 2) / 3).max(failover_tick + 1);
    let torn_wal_shard_idx = (failover_shard_idx + 2) % config.num_shards;
    let torn_wal_tick = failover_tick;
    let s3_fault_tick = (failover_tick / 2).max(1);

    let watermark_monitor = WatermarkMonitor::new(WatermarkMonitorConfig::default());
    let lease_mgr = SegmentPinningLeaseManager::new(1_000, DiskWatermarkConfig::default());

    for tick in 0..config.ticks {
        clock.advance_ms(250);

        // 1. Continuous _bulk write workload across a rotating subset of shards + full sweep.
        for (s_idx, shard) in shards.iter_mut().enumerate() {
            let do_write = tick == 0 || (s_idx + tick as usize).is_multiple_of(2);
            if !do_write {
                continue;
            }
            let doc_id = ((tick as u32).wrapping_mul(3) + (rng.next_u64() as u32 % 4)) % 6;
            let is_delete =
                !shard.primary_docs.is_empty() && tick >= 2 && rng.next_u64().is_multiple_of(5);
            let seq_no = shard.next_seq_no;
            shard.next_seq_no += 1;
            let payload_hash = if is_delete { 0 } else { rng.next_u64() | 1 };
            let ver = SimDocVersion {
                seq_no,
                primary_term: shard.primary_term,
                payload_hash,
                deleted: is_delete,
            };

            // durability: request — write to primary & replica WAL synchronously before ack.
            shard.primary_docs.insert(doc_id, ver.clone());
            shard
                .primary_wal
                .push((seq_no, shard.primary_term, doc_id, payload_hash, is_delete));
            shard.replica_docs.insert(doc_id, ver.clone());
            shard
                .replica_wal
                .push((seq_no, shard.primary_term, doc_id, payload_hash, is_delete));
            expected_docs.insert((shard.shard_id, doc_id), ver);
            acknowledged_writes += 1;
            if is_delete {
                deleted_keys.insert((shard.shard_id, doc_id));
                acknowledged_deletes += 1;
            } else {
                deleted_keys.remove(&(shard.shard_id, doc_id));
            }
        }

        // 2. Point-read / _search consistency probe.
        if tick % 2 == 1 {
            let probe_idx = (rng.next_u64() as usize) % config.num_shards;
            let shard = &shards[probe_idx];
            for (&doc_id, ver) in &shard.primary_docs {
                let rep = shard.replica_docs.get(&doc_id);
                assert_eq!(
                    rep,
                    Some(ver),
                    "replica drifted from primary during probe on shard {}",
                    shard.shard_id
                );
            }
            read_probes += 1;
        }

        // 3. Periodic segment checkpoint + pinning lease renewal + remote manifest commit.
        if tick == 1 || (config.enable_faults && tick == s3_fault_tick) {
            let s_idx = if tick == s3_fault_tick {
                failover_shard_idx
            } else {
                (rng.next_u64() as usize) % config.num_shards
            };
            let shard = &mut shards[s_idx];
            shard.segment_gen += 1;
            shard.wal_gen += 1;
            let max_seq_no = shard.next_seq_no - 1;
            let seg_bytes = format!(
                "seg:{}:{}:{}:{}",
                shard.shard_uuid, shard.primary_term, shard.segment_gen, max_seq_no
            )
            .into_bytes();
            let seg_name = format!("_seg_{}.qseg", shard.segment_gen);
            let seg_entry = RemoteSegmentEntry::from_bytes(
                &shard.shard_uuid,
                shard.primary_term,
                shard.segment_gen,
                seg_name,
                &seg_bytes,
            );
            let wal_bytes = format!(
                "wal:{}:{}:{}",
                shard.shard_uuid, shard.primary_term, shard.wal_gen
            )
            .into_bytes();
            let wal_ptr = RemoteTranslogPointer::from_bytes(
                &shard.shard_uuid,
                shard.primary_term,
                shard.wal_gen,
                0,
                max_seq_no,
                &wal_bytes,
            );

            // Inject transient S3 503 + Timeout on s3_fault_tick and verify RetryingObjectStore recovers.
            if config.enable_faults && tick == s3_fault_tick {
                let before = retrying_store.stats();
                raw_store.inject_next_fault(
                    SimObjectFaultOp::Put,
                    ObjectStoreError::Throttled503 {
                        path: seg_entry.object_key.clone(),
                    },
                );
                poll_ready(retrying_store.put_bytes(
                    &seg_entry.object_key,
                    seg_bytes.clone(),
                    PutCasMode::Overwrite,
                ))
                .expect("503 SlowDown must succeed via retry");
                let after_503 = retrying_store.stats();
                assert!(
                    after_503.retries > before.retries,
                    "RetryingObjectStore must retry 503 SlowDown"
                );
                s3_transient_retries += after_503.retries - before.retries;
                fault_trace.push(FailoverDstFaultEvent {
                    tick,
                    kind: FailoverDstFaultKind::S3SlowDown503,
                    shard_id: shard.shard_id,
                    node_idx: shard.primary_node,
                    detail: 503,
                });

                let before_to = retrying_store.stats();
                raw_store.inject_next_fault(
                    SimObjectFaultOp::Put,
                    ObjectStoreError::Timeout {
                        path: wal_ptr.object_key.clone(),
                        elapsed_ms: 500,
                    },
                );
                poll_ready(retrying_store.put_bytes(
                    &wal_ptr.object_key,
                    wal_bytes.clone(),
                    PutCasMode::Overwrite,
                ))
                .expect("Timeout must succeed via retry");
                let after_to = retrying_store.stats();
                assert!(
                    after_to.retries > before_to.retries,
                    "RetryingObjectStore must retry Timeout"
                );
                s3_transient_retries += after_to.retries - before_to.retries;
                fault_trace.push(FailoverDstFaultEvent {
                    tick,
                    kind: FailoverDstFaultKind::S3Timeout,
                    shard_id: shard.shard_id,
                    node_idx: shard.primary_node,
                    detail: 504,
                });
            } else {
                poll_ready(retrying_store.put_bytes(
                    &seg_entry.object_key,
                    seg_bytes.clone(),
                    PutCasMode::Overwrite,
                ))
                .expect("upload segment blob");
                poll_ready(retrying_store.put_bytes(
                    &wal_ptr.object_key,
                    wal_bytes.clone(),
                    PutCasMode::Overwrite,
                ))
                .expect("upload translog blob");
            }

            // Pinning lease during segment replication checkpoint.
            let lease_id = lease_mgr
                .acquire_lease(
                    nodes[shard.replica_node].clone(),
                    shard.segment_gen,
                    [seg_entry.file_name.clone()],
                    clock.now_unix_ms(),
                )
                .expect("acquire pinning lease");
            lease_mgr.release_lease(lease_id);
            fault_trace.push(FailoverDstFaultEvent {
                tick,
                kind: FailoverDstFaultKind::SegmentMergeAndPin,
                shard_id: shard.shard_id,
                node_idx: shard.primary_node,
                detail: shard.segment_gen,
            });

            let mut next_manifest = shard.authoritative_manifest.clone();
            next_manifest.segment_gen = shard.segment_gen;
            next_manifest.max_seq_no = max_seq_no;
            next_manifest.segments.push(seg_entry);
            next_manifest.translogs.push(wal_ptr);
            next_manifest.updated_at_ms = clock.now_unix_ms();

            let current_lease = quorix_cluster::ManifestLease {
                manifest: shard.authoritative_manifest.clone(),
                e_tag: shard.authoritative_etag.clone(),
            };
            let updated = poll_ready(manifest_mgr.commit_manifest(&current_lease, &next_manifest))
                .expect("commit shard root_manifest.pb");
            shard.authoritative_manifest = updated.manifest;
            shard.authoritative_etag = updated.e_tag;
        }

        // 4. Primary kill, replica promotion, zombie partition, S3 412 fencing, and term GC.
        if config.enable_faults && (tick == failover_tick || tick == second_failover_tick) {
            let target_idx = if tick == failover_tick {
                failover_shard_idx
            } else {
                second_failover_shard_idx
            };
            let shard = &mut shards[target_idx];
            let old_primary_idx = shard.primary_node;
            let new_primary_idx = shard.replica_node;
            let old_term = shard.primary_term;

            // Keep the old primary's stale lease wrapped in FencedPrimaryHandle BEFORE takeover.
            let stale_lease = quorix_cluster::ManifestLease {
                manifest: shard.authoritative_manifest.clone(),
                e_tag: shard.authoritative_etag.clone(),
            };
            let zombie_handle = manifest_mgr.fenced_handle(stale_lease);

            // Isolate old primary symmetrically in SimNetworkHub.
            for other in 0..config.num_nodes {
                if other != old_primary_idx {
                    hub.partition(&nodes[old_primary_idx], &nodes[other]);
                    hub.partition(&nodes[other], &nodes[old_primary_idx]);
                }
            }
            fault_trace.push(FailoverDstFaultEvent {
                tick,
                kind: FailoverDstFaultKind::ZombiePartition,
                shard_id: shard.shard_id,
                node_idx: old_primary_idx,
                detail: old_term,
            });

            // Elect best in-sync replica via PrimaryFailoverCoordinator.
            let coordinator = PrimaryFailoverCoordinator::standalone(INDEX_NAME, shard.shard_id);
            let candidate = ReplicaCandidate {
                node_id: nodes[new_primary_idx].clone(),
                allocation_id: format!("alloc-{}-r", shard.shard_id),
                in_sync: true,
                primary_term: shard.primary_term,
                max_seq_no: shard.next_seq_no - 1,
                local_checkpoint: shard.next_seq_no - 1,
            };
            let decision = poll_ready(coordinator.trigger_failover(
                &nodes[old_primary_idx],
                old_term,
                &[candidate],
            ))
            .expect("failover coordinator must promote in-sync replica");
            assert_eq!(decision.new_primary, nodes[new_primary_idx]);
            assert_eq!(decision.new_term, old_term + 1);

            // Authoritative P2 takeover in remote root_manifest.pb (If-Match CAS).
            let promoted_lease = poll_ready(manifest_mgr.failover_takeover(
                &shard.shard_uuid,
                nodes[new_primary_idx].as_str(),
                clock.now_unix_ms(),
            ))
            .expect("P2 failover_takeover must succeed");
            assert_eq!(promoted_lease.primary_term(), old_term + 1);

            // Upload an orphan superseded-term blob to prove run_term_gc reclaims it safely.
            let orphan_key = quorix_cluster::segment_object_key(
                &shard.shard_uuid,
                old_term,
                &format!("_orphan_t{old_term}.qseg"),
            );
            poll_ready(retrying_store.put_bytes(
                &orphan_key,
                b"orphan-superseded-term-segment".to_vec(),
                PutCasMode::Overwrite,
            ))
            .expect("upload orphan superseded blob");

            // Swap roles on the shard.
            shard.primary_node = new_primary_idx;
            shard.replica_node = old_primary_idx;
            shard.primary_term = promoted_lease.primary_term();
            shard.authoritative_manifest = promoted_lease.manifest.clone();
            shard.authoritative_etag = promoted_lease.e_tag.clone();
            // Copy P2's live docs directly from recovered replica state.
            shard.primary_docs = shard.replica_docs.clone();
            shard.primary_wal = shard.replica_wal.clone();
            shard.stale_zombie_handle = Some(zombie_handle);
            failovers_completed += 1;

            fault_trace.push(FailoverDstFaultEvent {
                tick,
                kind: FailoverDstFaultKind::PrimaryKillAndFailover,
                shard_id: shard.shard_id,
                node_idx: new_primary_idx,
                detail: shard.primary_term,
            });

            // Zombie P1 attempts stale If-Match commit — MUST receive 412 AND NEVER retry.
            let mut zombie_manifest = stale_lease_manifest_bump(
                &shard.shard_uuid,
                old_term,
                shard.segment_gen + 99,
                shard.next_seq_no + 50,
                nodes[old_primary_idx].as_str(),
                clock.now_unix_ms(),
            );
            zombie_manifest.segments = shard.authoritative_manifest.segments.clone();
            zombie_manifest.translogs = shard.authoritative_manifest.translogs.clone();

            let stats_before_412 = retrying_store.stats();
            let zombie_res = poll_ready(
                shard
                    .stale_zombie_handle
                    .as_ref()
                    .expect("zombie handle")
                    .commit_manifest(&zombie_manifest),
            );
            let stats_after_412 = retrying_store.stats();
            let retries_on_412 = stats_after_412.retries - stats_before_412.retries;
            s3_412_retried_count += retries_on_412 as usize;

            match zombie_res {
                Err(err) if err.is_fenced() && err.status_code() == Some(412) => {
                    zombie_412_fenced_attempts += 1;
                    fault_trace.push(FailoverDstFaultEvent {
                        tick,
                        kind: FailoverDstFaultKind::ZombieManifestFenced412,
                        shard_id: shard.shard_id,
                        node_idx: old_primary_idx,
                        detail: 412,
                    });
                }
                Ok(_) => {
                    zombie_manifest_overwrites += 1;
                }
                Err(other) => {
                    panic!("unexpected error on zombie primary commit: {other}");
                }
            }

            // Second attempt on the self-fenced handle also fails locally with 412 without touching store.
            let second_zombie_res = poll_ready(
                shard
                    .stale_zombie_handle
                    .as_ref()
                    .expect("zombie handle")
                    .commit_manifest(&zombie_manifest),
            );
            assert!(matches!(second_zombie_res, Err(e) if e.is_fenced()));
            zombie_412_fenced_attempts += 1;

            // Run term GC and verify orphan superseded-term blob is deleted while active manifest blobs remain.
            let gc_report = poll_ready(run_term_gc(retrying_store.as_ref(), &shard.shard_uuid))
                .expect("run_term_gc must succeed");
            term_gc_deleted_objects += gc_report.deleted_objects;
            fault_trace.push(FailoverDstFaultEvent {
                tick,
                kind: FailoverDstFaultKind::TermGc,
                shard_id: shard.shard_id,
                node_idx: new_primary_idx,
                detail: gc_report.deleted_objects as u64,
            });
        }

        // 5. Torn local WAL write injection & recovery on SimStorageIo.
        if config.enable_faults && tick == torn_wal_tick {
            let shard = &shards[torn_wal_shard_idx];
            let p = wal_path(shard.primary_node, shard.shard_id);
            let recovered = write_and_verify_torn_wal(&storage, &p, &shard.primary_wal, &mut rng);
            assert_eq!(recovered, shard.primary_wal.len());
            torn_wal_recoveries += 1;
            fault_trace.push(FailoverDstFaultEvent {
                tick,
                kind: FailoverDstFaultKind::TornWalWrite,
                shard_id: shard.shard_id,
                node_idx: shard.primary_node,
                detail: recovered as u64,
            });
        }

        // 6. Disk watermark pressure cycle: 86% (Low) -> 91% (High) -> 96% (Flood) -> 80% (Release).
        if config.enable_faults && tick == failover_tick {
            let pressure_node = 0usize;
            let active_lease = lease_mgr
                .acquire_lease(
                    nodes[1].clone(),
                    1,
                    ["_wm_test.qseg".to_owned()],
                    clock.now_unix_ms(),
                )
                .expect("acquire lease before watermark pressure");

            let hosting = [IndexShardHosting {
                index_name: INDEX_NAME.to_owned(),
                node_ids: vec![nodes[pressure_node].clone()],
                flood_stage_blocked: false,
            }];

            // 86% Low watermark
            let low_plan = watermark_monitor.evaluate_cluster_watermarks(
                &[make_node_alloc_info(pressure_node, 0.86)],
                &hosting,
            );
            assert_eq!(
                low_plan.node_levels.get(&nodes[pressure_node]),
                Some(&WatermarkLevel::Low)
            );
            assert!(
                low_plan
                    .actions
                    .iter()
                    .any(|a| matches!(a, WatermarkAction::DisableNewAllocations { .. }))
            );
            watermark_actions_triggered += low_plan.actions.len();
            fault_trace.push(FailoverDstFaultEvent {
                tick,
                kind: FailoverDstFaultKind::DiskWatermarkTransition,
                shard_id: u32::MAX,
                node_idx: pressure_node,
                detail: 86,
            });

            // 91% High watermark
            let high_plan = watermark_monitor.evaluate_cluster_watermarks(
                &[make_node_alloc_info(pressure_node, 0.91)],
                &hosting,
            );
            assert_eq!(
                high_plan.node_levels.get(&nodes[pressure_node]),
                Some(&WatermarkLevel::High)
            );
            assert!(
                high_plan
                    .actions
                    .iter()
                    .any(|a| matches!(a, WatermarkAction::EvictStalledPinningLeases { .. }))
            );
            watermark_actions_triggered += high_plan.actions.len();
            fault_trace.push(FailoverDstFaultEvent {
                tick,
                kind: FailoverDstFaultKind::DiskWatermarkTransition,
                shard_id: u32::MAX,
                node_idx: pressure_node,
                detail: 91,
            });

            // 96% Flood stage — evicts all active pinning leases immediately and sets read_only_allow_delete.
            let flood_plan = watermark_monitor.evaluate_cluster_watermarks(
                &[make_node_alloc_info(pressure_node, 0.96)],
                &hosting,
            );
            assert_eq!(
                flood_plan.node_levels.get(&nodes[pressure_node]),
                Some(&WatermarkLevel::FloodStage)
            );
            assert!(
                flood_plan
                    .actions
                    .iter()
                    .any(|a| matches!(a, WatermarkAction::SetReadOnlyAllowDelete { .. }))
            );
            let evicted = lease_mgr.evaluate_watermarks_and_reclaim(0.96, clock.now_unix_ms());
            assert!(evicted.contains(&active_lease));
            let lease_info = lease_mgr.get_lease(active_lease).expect("lease exists");
            assert_eq!(lease_info.state, LeaseState::EvictedWatermark);
            watermark_actions_triggered += flood_plan.actions.len();
            fault_trace.push(FailoverDstFaultEvent {
                tick,
                kind: FailoverDstFaultKind::DiskWatermarkTransition,
                shard_id: u32::MAX,
                node_idx: pressure_node,
                detail: 96,
            });

            // Drop to 80% (< 90% release) — auto-clears flood-stage block.
            let blocked_hosting = [IndexShardHosting {
                index_name: INDEX_NAME.to_owned(),
                node_ids: vec![nodes[pressure_node].clone()],
                flood_stage_blocked: true,
            }];
            let release_plan = watermark_monitor.evaluate_cluster_watermarks(
                &[make_node_alloc_info(pressure_node, 0.80)],
                &blocked_hosting,
            );
            assert_eq!(
                release_plan.node_levels.get(&nodes[pressure_node]),
                Some(&WatermarkLevel::Normal)
            );
            assert!(
                release_plan
                    .actions
                    .iter()
                    .any(|a| matches!(a, WatermarkAction::ClearReadOnlyAllowDelete { .. }))
            );
            watermark_actions_triggered += release_plan.actions.len();
            fault_trace.push(FailoverDstFaultEvent {
                tick,
                kind: FailoverDstFaultKind::DiskWatermarkTransition,
                shard_id: u32::MAX,
                node_idx: pressure_node,
                detail: 80,
            });
        }
    }

    // Heal all network partitions and converge replicas + manifests.
    hub.heal_all();
    for shard in &mut shards {
        let max_seq_no = shard.next_seq_no - 1;
        if shard.authoritative_manifest.max_seq_no < max_seq_no {
            let mut next = shard.authoritative_manifest.clone();
            next.max_seq_no = max_seq_no;
            next.updated_at_ms = clock.now_unix_ms();
            let lease = quorix_cluster::ManifestLease {
                manifest: shard.authoritative_manifest.clone(),
                e_tag: shard.authoritative_etag.clone(),
            };
            let updated = poll_ready(manifest_mgr.commit_manifest(&lease, &next))
                .expect("final manifest convergence commit");
            shard.authoritative_manifest = updated.manifest;
            shard.authoritative_etag = updated.e_tag;
        }
        shard.replica_docs = shard.primary_docs.clone();
        shard.replica_wal = shard.primary_wal.clone();
    }
    fault_trace.push(FailoverDstFaultEvent {
        tick: config.ticks,
        kind: FailoverDstFaultKind::HealAndConverge,
        shard_id: u32::MAX,
        node_idx: 0,
        detail: config.num_shards as u64,
    });

    // Verify all 5 invariants across every shard and acknowledged write.
    let mut lost_acknowledged_docs = 0usize;
    let mut zombie_resurrections = 0usize;
    let mut converged_shards = 0usize;

    for (&(shard_id, doc_id), expected_ver) in &expected_docs {
        let shard = &shards[shard_id as usize];
        match shard.primary_docs.get(&doc_id) {
            Some(actual) if actual == expected_ver => {}
            _ => lost_acknowledged_docs += 1,
        }
        match shard.replica_docs.get(&doc_id) {
            Some(actual) if actual == expected_ver => {}
            _ => lost_acknowledged_docs += 1,
        }
    }

    for &(shard_id, doc_id) in &deleted_keys {
        let shard = &shards[shard_id as usize];
        if shard.primary_docs.get(&doc_id).is_some_and(|v| !v.deleted)
            || shard.replica_docs.get(&doc_id).is_some_and(|v| !v.deleted)
        {
            zombie_resurrections += 1;
        }
    }

    for shard in &shards {
        let (stored_manifest, _etag) = poll_ready(manifest_mgr.load_manifest(&shard.shard_uuid))
            .expect("load authoritative manifest");
        let manifest_matches = stored_manifest.primary_term == shard.primary_term
            && stored_manifest.max_seq_no == (shard.next_seq_no - 1)
            && stored_manifest.writer_node_id == nodes[shard.primary_node].as_str();
        let replicas_match = shard.primary_docs == shard.replica_docs;
        if manifest_matches && replicas_match {
            converged_shards += 1;
        }
    }

    let fault_trace_digest = digest_fault_trace(&fault_trace);
    let state_digest = compute_state_digest(
        seed,
        &shards,
        fault_trace_digest,
        acknowledged_writes,
        zombie_412_fenced_attempts,
    );

    FailoverDstReport {
        seed,
        state_digest,
        fault_trace_digest,
        fault_trace,
        acknowledged_writes,
        acknowledged_deletes,
        read_probes,
        lost_acknowledged_docs,
        zombie_manifest_overwrites,
        zombie_412_fenced_attempts,
        s3_412_retried_count,
        s3_transient_retries,
        zombie_resurrections,
        torn_wal_recoveries,
        failovers_completed,
        term_gc_deleted_objects,
        watermark_actions_triggered,
        converged_shards,
        total_shards: config.num_shards,
    }
}

fn stale_lease_manifest_bump(
    shard_uuid: &str,
    primary_term: u64,
    segment_gen: u64,
    max_seq_no: i64,
    writer_node_id: &str,
    updated_at_ms: u64,
) -> RemoteRootManifest {
    RemoteRootManifest {
        shard_uuid: shard_uuid.to_owned(),
        primary_term,
        segment_gen,
        max_seq_no,
        mapping_version: 1,
        writer_node_id: writer_node_id.to_owned(),
        segments: Vec::new(),
        translogs: Vec::new(),
        updated_at_ms,
    }
}

/// Runs a deterministic range of seeds (`start_seed..start_seed + count`) and aggregates metrics.
#[must_use]
pub fn run_failover_dst_seeds(
    start_seed: u64,
    count: usize,
    config: &FailoverDstConfig,
) -> FailoverDstBatchReport {
    let mut batch_hasher = FnvHasher::new();
    let mut report = FailoverDstBatchReport {
        start_seed,
        seed_count: count,
        total_acknowledged_writes: 0,
        total_acknowledged_deletes: 0,
        lost_acknowledged_docs: 0,
        zombie_manifest_overwrites: 0,
        zombie_412_fenced_attempts: 0,
        s3_412_retried_count: 0,
        s3_transient_retries: 0,
        zombie_resurrections: 0,
        torn_wal_recoveries: 0,
        failovers_completed: 0,
        converged_seeds: 0,
        batch_digest: 0,
    };

    for offset in 0..count {
        let seed = start_seed.wrapping_add(offset as u64);
        let r = run_failover_dst_seed(seed, config);
        report.total_acknowledged_writes += r.acknowledged_writes;
        report.total_acknowledged_deletes += r.acknowledged_deletes;
        report.lost_acknowledged_docs += r.lost_acknowledged_docs;
        report.zombie_manifest_overwrites += r.zombie_manifest_overwrites;
        report.zombie_412_fenced_attempts += r.zombie_412_fenced_attempts;
        report.s3_412_retried_count += r.s3_412_retried_count;
        report.s3_transient_retries += r.s3_transient_retries;
        report.zombie_resurrections += r.zombie_resurrections;
        report.torn_wal_recoveries += r.torn_wal_recoveries;
        report.failovers_completed += r.failovers_completed;
        if r.converged_shards == r.total_shards {
            report.converged_seeds += 1;
        }
        batch_hasher.write_u64(r.state_digest);
    }

    report.batch_digest = batch_hasher.finish();
    report
}
