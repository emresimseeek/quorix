//! Replication mode, shard checkpoints, parallel local WAL `fsync` + Plane 2 WAL quorum ACK.
//!
//! Strictly 100% safe Rust (`#![deny(unsafe_code)]`). Never `mmap`s mutable WAL files; all durable
//! writes go through [`WalWriter`] on [`StorageIo`]. Zero hot-path JSON DOM allocations.

use std::collections::{BTreeMap, BTreeSet};
use std::fmt;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use quorix_common::{NodeId, PrimaryTerm, QuorixError, QuorixResult, SeqNo, ShardId};
use quorix_raft::MappingVersionBarrier;
use quorix_storage::{SOURCE_CODEC_RAW_UTF8, StorageIo, WalOpType, WalRecord, WalWriter};
use quorix_transport::{
    BulkWalBatch, BulkWalOp, BulkWalOpKind, FLAG_IS_RESPONSE, QuorixNetwork, RpcOpcode,
    TransportFrame,
};
use serde::{Deserialize, Serialize};
use tokio::task::JoinSet;

use crate::doc_repl::ReplicaDocApplier;

/// Magic prefix identifying binary-encoded [`ReplicaWalAck`] payloads inside Plane 2 frames.
const WAL_ACK_MAGIC: [u8; 4] = *b"QACK";
const WAL_ACK_VERSION: u16 = 1;
const DEFAULT_REPLICA_TIMEOUT: Duration = Duration::from_secs(30);
const DEFAULT_MAPPING_BARRIER_TIMEOUT: Duration = Duration::from_secs(30);

/// Index replication mode matching OpenSearch `index.replication.type`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Hash, Serialize, Deserialize)]
#[serde(rename_all = "SCREAMING_SNAKE_CASE")]
pub enum ReplicationType {
    /// Default: primary indexes and publishes immutable segments; replicas persist WAL durably
    /// (`replica_indexing_ops == 0`) and pull segments via `ReplicaPullCoordinator`.
    #[default]
    Segment,
    /// Optional: replicas persist WAL durably AND index replicated operations into their own
    /// local DWPT / index for read-after-refresh parity.
    Document,
}

impl ReplicationType {
    /// Returns the canonical OpenSearch `index.replication.type` setting string.
    #[must_use]
    pub const fn as_setting_str(self) -> &'static str {
        match self {
            Self::Segment => "SEGMENT",
            Self::Document => "DOCUMENT",
        }
    }

    /// Parses an `index.replication.type` setting string (case-insensitive, trimmed).
    pub fn from_setting_str(raw: &str) -> QuorixResult<Self> {
        match raw.trim().to_ascii_uppercase().as_str() {
            "SEGMENT" => Ok(Self::Segment),
            "DOCUMENT" => Ok(Self::Document),
            other => Err(QuorixError::IllegalArgument {
                reason: format!(
                    "invalid index.replication.type '{other}': expected 'SEGMENT' or 'DOCUMENT'"
                ),
            }),
        }
    }

    /// Validates an `index.replication.type` setting value.
    pub fn validate_setting(raw: &str) -> QuorixResult<()> {
        let _ = Self::from_setting_str(raw)?;
        Ok(())
    }
}

impl fmt::Display for ReplicationType {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_setting_str())
    }
}

/// OpenSearch `wait_for_active_shards` write availability precondition.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum WaitForActiveShards {
    /// All shard copies (`1 + number_of_replicas`) must be active and in-sync.
    All,
    /// At least `count` shard copies must be active and in-sync (default: `1`, primary only).
    Count(u32),
}

impl Default for WaitForActiveShards {
    fn default() -> Self {
        Self::Count(1)
    }
}

impl WaitForActiveShards {
    /// Parses a `wait_for_active_shards` setting string (`"all"` or non-negative integer).
    pub fn from_setting_str(raw: &str) -> QuorixResult<Self> {
        let trimmed = raw.trim();
        if trimmed.eq_ignore_ascii_case("all") {
            return Ok(Self::All);
        }
        let parsed = trimmed
            .parse::<u32>()
            .map_err(|_| QuorixError::IllegalArgument {
                reason: format!(
                    "invalid wait_for_active_shards '{trimmed}': expected 'all' or integer >= 1"
                ),
            })?;
        if parsed == 0 {
            return Err(QuorixError::IllegalArgument {
                reason: "invalid wait_for_active_shards '0': must be >= 1 or 'all'".to_owned(),
            });
        }
        Ok(Self::Count(parsed))
    }

    /// Computes the required active shard count given `total_copies = 1 + number_of_replicas`.
    #[must_use]
    pub const fn required_shards(self, total_copies: u32) -> u32 {
        match self {
            Self::All => total_copies,
            Self::Count(n) => n,
        }
    }

    /// Validates that `active_copies` satisfies this precondition, failing fast with
    /// [`QuorixError::UnavailableShards`] otherwise.
    pub fn validate_active(
        self,
        index_name: &str,
        shard_id: u32,
        total_copies: u32,
        active_copies: u32,
    ) -> QuorixResult<()> {
        let required = self.required_shards(total_copies);
        if active_copies < required {
            return Err(QuorixError::UnavailableShards {
                index: index_name.to_owned(),
                index_uuid: None,
                shard: Some(ShardId::new(shard_id)),
                reason: format!(
                    "not enough active copies for shard [{index_name}][{shard_id}] to meet write consistency of [{self}] (have {active_copies} active, need {required} of {total_copies} total)"
                ),
            });
        }
        Ok(())
    }
}

impl fmt::Display for WaitForActiveShards {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::All => f.write_str("all"),
            Self::Count(n) => write!(f, "{n}"),
        }
    }
}

/// Per-shard replication checkpoints tracking `primary_term`, `max_seq_no`,
/// contiguous `local_checkpoint` (with out-of-order completion set), and monotonic
/// `global_checkpoint`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ShardCheckpoints {
    primary_term: u64,
    max_seq_no: i64,
    local_checkpoint: i64,
    global_checkpoint: i64,
    completed_out_of_order: BTreeSet<i64>,
    replica_local_checkpoints: BTreeMap<NodeId, i64>,
}

impl ShardCheckpoints {
    /// Creates an empty checkpoint tracker initialized at `primary_term` (`max_seq_no = -1`,
    /// `local_checkpoint = -1`, `global_checkpoint = -1`).
    #[must_use]
    pub fn new(primary_term: u64) -> Self {
        Self {
            primary_term,
            max_seq_no: -1,
            local_checkpoint: -1,
            global_checkpoint: -1,
            completed_out_of_order: BTreeSet::new(),
            replica_local_checkpoints: BTreeMap::new(),
        }
    }

    /// Reconstructs a checkpoint tracker from WAL replay recovery state.
    #[must_use]
    pub fn from_recovery(
        primary_term: u64,
        max_seq_no: i64,
        local_checkpoint: i64,
        global_checkpoint: i64,
    ) -> Self {
        Self {
            primary_term,
            max_seq_no,
            local_checkpoint: local_checkpoint.min(max_seq_no),
            global_checkpoint: global_checkpoint.min(local_checkpoint.min(max_seq_no)),
            completed_out_of_order: BTreeSet::new(),
            replica_local_checkpoints: BTreeMap::new(),
        }
    }

    /// Returns the active primary term.
    #[must_use]
    pub const fn primary_term(&self) -> u64 {
        self.primary_term
    }

    /// Returns the highest assigned sequence number (`-1` when empty).
    #[must_use]
    pub const fn max_seq_no(&self) -> i64 {
        self.max_seq_no
    }

    /// Returns the highest contiguous durably completed sequence number (`-1` when empty).
    #[must_use]
    pub const fn local_checkpoint(&self) -> i64 {
        self.local_checkpoint
    }

    /// Returns the monotonic cluster-wide safe sequence number (`-1` when empty).
    #[must_use]
    pub const fn global_checkpoint(&self) -> i64 {
        self.global_checkpoint
    }

    /// Returns the number of completed sequence numbers waiting behind a gap.
    #[must_use]
    pub fn pending_out_of_order_len(&self) -> usize {
        self.completed_out_of_order.len()
    }

    /// Returns the last acknowledged `local_checkpoint` for `node_id` (`-1` if unknown).
    #[must_use]
    pub fn replica_checkpoint(&self, node_id: &NodeId) -> i64 {
        self.replica_local_checkpoints
            .get(node_id)
            .copied()
            .unwrap_or(-1)
    }

    /// Advances `primary_term` monotonically. Returns `true` when updated.
    pub fn advance_term(&mut self, new_term: u64) -> bool {
        if new_term > self.primary_term {
            self.primary_term = new_term;
            true
        } else {
            false
        }
    }

    /// Assigns the next monotonic sequence number under the current `primary_term`.
    pub fn assign_seq_no(&mut self) -> (u64, i64) {
        self.max_seq_no = self.max_seq_no.saturating_add(1);
        (self.primary_term, self.max_seq_no)
    }

    /// Records an externally assigned sequence number (used on replicas).
    pub fn record_assigned_seq_no(&mut self, seq_no: i64) {
        if seq_no > self.max_seq_no {
            self.max_seq_no = seq_no;
        }
    }

    /// Marks `seq_no` as durably completed and advances `local_checkpoint` across any contiguous
    /// run of completed sequence numbers (handling out-of-order completions safely).
    pub fn mark_completed(&mut self, seq_no: i64) {
        if seq_no < 0 || seq_no <= self.local_checkpoint {
            return;
        }
        self.record_assigned_seq_no(seq_no);
        if seq_no == self.local_checkpoint.saturating_add(1) {
            self.local_checkpoint = seq_no;
            while let Some(&next) = self.completed_out_of_order.first() {
                if next == self.local_checkpoint.saturating_add(1) {
                    self.completed_out_of_order.remove(&next);
                    self.local_checkpoint = next;
                } else {
                    break;
                }
            }
        } else {
            self.completed_out_of_order.insert(seq_no);
        }
    }

    /// Monotonically records an acknowledged `local_checkpoint` for replica `node_id`.
    pub fn record_replica_checkpoint(&mut self, node_id: NodeId, local_checkpoint: i64) {
        let entry = self.replica_local_checkpoints.entry(node_id).or_insert(-1);
        if local_checkpoint > *entry {
            *entry = local_checkpoint;
        }
    }

    /// Removes a replica from checkpoint tracking (e.g. after out-of-sync eviction).
    pub fn remove_replica(&mut self, node_id: &NodeId) {
        self.replica_local_checkpoints.remove(node_id);
    }

    /// Recomputes `global_checkpoint = min(primary_local_checkpoint, min(replica_local_checkpoint))`
    /// across `in_sync_replicas`, guaranteeing monotonic non-decreasing progress.
    pub fn recompute_global_checkpoint(&mut self, in_sync_replicas: &[NodeId]) -> i64 {
        let mut min_cp = self.local_checkpoint;
        for replica in in_sync_replicas {
            let replica_cp = self
                .replica_local_checkpoints
                .get(replica)
                .copied()
                .unwrap_or(-1);
            if replica_cp < min_cp {
                min_cp = replica_cp;
            }
        }
        if min_cp > self.global_checkpoint {
            self.global_checkpoint = min_cp;
        }
        self.global_checkpoint
    }

    /// Monotonically adopts a primary-announced `global_checkpoint` watermark on a replica.
    pub fn adopt_global_checkpoint(&mut self, candidate: i64) -> i64 {
        if candidate > self.global_checkpoint {
            self.global_checkpoint = candidate;
        }
        self.global_checkpoint
    }
}

/// Eviction action emitted when an in-sync replica fails or times out during Plane 2 WAL sync.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "SCREAMING_SNAKE_CASE")]
pub enum ReplicaEvictionKind {
    /// Remove the replica from `in_sync_allocation` and schedule peer recovery.
    MarkOutOfSync,
}

/// Action recorded for a failed or timed-out replica during primary-to-replica WAL replication.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct FailedReplicaAction {
    /// Failed replica node identifier.
    pub node_id: NodeId,
    /// Target index name.
    pub index: String,
    /// Target shard identifier.
    pub shard_id: u32,
    /// Primary term during which replication failed.
    pub primary_term: u64,
    /// Highest sequence number in the batch that failed to replicate.
    pub failed_seq_no: i64,
    /// Human-readable diagnostic failure reason.
    pub reason: String,
    /// Eviction action requested for this replica.
    pub action: ReplicaEvictionKind,
}

/// Result returned by [`PrimaryWriteCoordinator`] once local WAL durability and all in-sync
/// replica WAL ACKs (or failure evictions) have completed.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct WriteQuorumAck {
    /// Active primary term.
    pub primary_term: u64,
    /// Highest sequence number acknowledged in this batch.
    pub seq_no: i64,
    /// Primary's contiguous `local_checkpoint` after this batch.
    pub local_checkpoint: i64,
    /// Monotonic cluster-wide `global_checkpoint` after this batch.
    pub global_checkpoint: i64,
    /// Number of shard copies (primary + in-sync replicas) that durably acknowledged the batch.
    pub successful_shards: u32,
    /// Number of in-sync replicas that failed or timed out and were queued for eviction.
    pub failed_shards: u32,
    /// Eviction actions generated for failed replicas.
    pub failed_replicas: Vec<FailedReplicaAction>,
}

/// Compact binary ACK returned by [`ReplicaWalReceiver`] inside a Plane 2 `BulkWal` response
/// frame after the replica's local WAL `fsync` (and optional `DOCUMENT` indexing) completes.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ReplicaWalAck {
    /// Target index name.
    pub index: String,
    /// Target shard identifier.
    pub shard_id: u32,
    /// Primary term acknowledged.
    pub primary_term: u64,
    /// Highest sequence number durably persisted on the replica.
    pub acked_seq_no: i64,
    /// Replica's contiguous `local_checkpoint` after persisting the batch.
    pub local_checkpoint: i64,
    /// Replica's adopted `global_checkpoint`.
    pub global_checkpoint: i64,
    /// Cumulative document indexing operations executed on the replica (`0` in `SEGMENT` mode).
    pub replica_indexing_ops: u64,
}

impl ReplicaWalAck {
    /// Encodes this ACK into a compact little-endian byte buffer (zero JSON DOM allocation).
    pub fn encode_bytes(&self) -> QuorixResult<Vec<u8>> {
        let index_bytes = self.index.as_bytes();
        let index_len =
            u32::try_from(index_bytes.len()).map_err(|_| QuorixError::IllegalArgument {
                reason: "ReplicaWalAck index name length exceeds u32::MAX".to_owned(),
            })?;
        let mut buf = Vec::with_capacity(4 + 2 + 4 + index_bytes.len() + 4 + 8 * 5);
        buf.extend_from_slice(&WAL_ACK_MAGIC);
        buf.extend_from_slice(&WAL_ACK_VERSION.to_le_bytes());
        buf.extend_from_slice(&index_len.to_le_bytes());
        buf.extend_from_slice(index_bytes);
        buf.extend_from_slice(&self.shard_id.to_le_bytes());
        buf.extend_from_slice(&self.primary_term.to_le_bytes());
        buf.extend_from_slice(&self.acked_seq_no.to_le_bytes());
        buf.extend_from_slice(&self.local_checkpoint.to_le_bytes());
        buf.extend_from_slice(&self.global_checkpoint.to_le_bytes());
        buf.extend_from_slice(&self.replica_indexing_ops.to_le_bytes());
        Ok(buf)
    }

    /// Decodes a binary-encoded [`ReplicaWalAck`] payload.
    pub fn decode_bytes(bytes: &[u8]) -> QuorixResult<Self> {
        let min_header = 4 + 2 + 4;
        if bytes.len() < min_header {
            return Err(QuorixError::StorageCorruption {
                reason: format!(
                    "truncated ReplicaWalAck payload: expected at least {min_header} bytes, got {}",
                    bytes.len()
                ),
                caused_by: None,
            });
        }
        if bytes[0..4] != WAL_ACK_MAGIC {
            return Err(QuorixError::StorageCorruption {
                reason: "invalid ReplicaWalAck magic prefix".to_owned(),
                caused_by: None,
            });
        }
        let version = u16::from_le_bytes([bytes[4], bytes[5]]);
        if version != WAL_ACK_VERSION {
            return Err(QuorixError::StorageCorruption {
                reason: format!(
                    "unsupported ReplicaWalAck version {version}, expected {WAL_ACK_VERSION}"
                ),
                caused_by: None,
            });
        }
        let index_len = u32::from_le_bytes([bytes[6], bytes[7], bytes[8], bytes[9]]) as usize;
        let expected_len = min_header + index_len + 4 + 8 * 5;
        if bytes.len() != expected_len {
            return Err(QuorixError::StorageCorruption {
                reason: format!(
                    "invalid ReplicaWalAck length: expected {expected_len} bytes, got {}",
                    bytes.len()
                ),
                caused_by: None,
            });
        }
        let mut cursor = min_header;
        let index = std::str::from_utf8(&bytes[cursor..cursor + index_len])
            .map_err(|err| QuorixError::StorageCorruption {
                reason: format!("invalid UTF-8 index name in ReplicaWalAck: {err}"),
                caused_by: None,
            })?
            .to_owned();
        cursor += index_len;

        let read_u32 = |c: &mut usize| {
            let v = u32::from_le_bytes([bytes[*c], bytes[*c + 1], bytes[*c + 2], bytes[*c + 3]]);
            *c += 4;
            v
        };
        let read_u64 = |c: &mut usize| {
            let mut arr = [0u8; 8];
            arr.copy_from_slice(&bytes[*c..*c + 8]);
            *c += 8;
            u64::from_le_bytes(arr)
        };
        let read_i64 = |c: &mut usize| {
            let mut arr = [0u8; 8];
            arr.copy_from_slice(&bytes[*c..*c + 8]);
            *c += 8;
            i64::from_le_bytes(arr)
        };

        let shard_id = read_u32(&mut cursor);
        let primary_term = read_u64(&mut cursor);
        let acked_seq_no = read_i64(&mut cursor);
        let local_checkpoint = read_i64(&mut cursor);
        let global_checkpoint = read_i64(&mut cursor);
        let replica_indexing_ops = read_u64(&mut cursor);

        Ok(Self {
            index,
            shard_id,
            primary_term,
            acked_seq_no,
            local_checkpoint,
            global_checkpoint,
            replica_indexing_ops,
        })
    }

    /// Wraps this ACK in a Plane 2 `BulkWal` response [`TransportFrame`].
    pub fn to_response_frame(&self) -> QuorixResult<TransportFrame> {
        let payload = self.encode_bytes()?;
        let mut frame = TransportFrame::new(RpcOpcode::BulkWal, payload);
        frame.header.set_flag(FLAG_IS_RESPONSE);
        Ok(frame)
    }

    /// Extracts a [`ReplicaWalAck`] from a Plane 2 `BulkWal` response [`TransportFrame`].
    pub fn from_response_frame(frame: &TransportFrame) -> QuorixResult<Self> {
        Self::decode_bytes(&frame.payload)
    }
}

/// Logical write operation submitted to [`PrimaryWriteCoordinator`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BulkWalOpInput {
    /// Operation kind.
    pub kind: BulkWalOpKind,
    /// Document identifier (`_id`).
    pub doc_id: String,
    /// Raw UTF-8 JSON `_source` bytes (empty for deletes).
    pub source: Vec<u8>,
}

impl BulkWalOpInput {
    /// Constructs an `Index` operation.
    #[must_use]
    pub fn index(doc_id: impl Into<String>, source: Vec<u8>) -> Self {
        Self {
            kind: BulkWalOpKind::Index,
            doc_id: doc_id.into(),
            source,
        }
    }

    /// Constructs a `Create` operation.
    #[must_use]
    pub fn create(doc_id: impl Into<String>, source: Vec<u8>) -> Self {
        Self {
            kind: BulkWalOpKind::Create,
            doc_id: doc_id.into(),
            source,
        }
    }

    /// Constructs an `Update` operation.
    #[must_use]
    pub fn update(doc_id: impl Into<String>, source: Vec<u8>) -> Self {
        Self {
            kind: BulkWalOpKind::Update,
            doc_id: doc_id.into(),
            source,
        }
    }

    /// Constructs a `Delete` operation.
    #[must_use]
    pub fn delete(doc_id: impl Into<String>) -> Self {
        Self {
            kind: BulkWalOpKind::Delete,
            doc_id: doc_id.into(),
            source: Vec::new(),
        }
    }
}

/// Configuration for [`PrimaryWriteCoordinator`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PrimaryWriteConfig {
    /// Target index name.
    pub index_name: String,
    /// Target shard identifier.
    pub shard_id: u32,
    /// Initial primary term.
    pub primary_term: u64,
    /// Configured `index.number_of_replicas`.
    pub number_of_replicas: u32,
    /// Replication mode (`SEGMENT` [default] or `DOCUMENT`).
    pub replication_type: ReplicationType,
    /// Default `wait_for_active_shards` precondition.
    pub wait_for_active_shards: WaitForActiveShards,
    /// Per-replica Plane 2 WAL replication timeout.
    pub replica_timeout: Duration,
}

impl PrimaryWriteConfig {
    /// Creates defaults for `(index_name, shard_id)` with `Segment` replication and
    /// `wait_for_active_shards = Count(1)`.
    #[must_use]
    pub fn new(index_name: impl Into<String>, shard_id: u32) -> Self {
        Self {
            index_name: index_name.into(),
            shard_id,
            primary_term: 1,
            number_of_replicas: 0,
            replication_type: ReplicationType::Segment,
            wait_for_active_shards: WaitForActiveShards::Count(1),
            replica_timeout: DEFAULT_REPLICA_TIMEOUT,
        }
    }
}

/// Primary write coordinator executing local WAL `fsync` and Plane 2 `send_bulk_wal` replica
/// fan-out **in parallel**, waiting for both before returning [`WriteQuorumAck`].
pub struct PrimaryWriteCoordinator<S: StorageIo> {
    config: PrimaryWriteConfig,
    wal: Arc<tokio::sync::Mutex<WalWriter<S>>>,
    network: Arc<dyn QuorixNetwork>,
    checkpoints: Arc<Mutex<ShardCheckpoints>>,
    in_sync_allocation: Arc<Mutex<BTreeSet<NodeId>>>,
    eviction_log: Arc<Mutex<Vec<FailedReplicaAction>>>,
    mapping_version: AtomicU64,
}

impl<S: StorageIo> PrimaryWriteCoordinator<S> {
    /// Creates a new [`PrimaryWriteCoordinator`].
    #[must_use]
    pub fn new(
        config: PrimaryWriteConfig,
        wal: Arc<tokio::sync::Mutex<WalWriter<S>>>,
        network: Arc<dyn QuorixNetwork>,
        initial_in_sync_replicas: impl IntoIterator<Item = NodeId>,
    ) -> Self {
        let initial_term = config.primary_term;
        let in_sync: BTreeSet<NodeId> = initial_in_sync_replicas.into_iter().collect();
        Self {
            config,
            wal,
            network,
            checkpoints: Arc::new(Mutex::new(ShardCheckpoints::new(initial_term))),
            in_sync_allocation: Arc::new(Mutex::new(in_sync)),
            eviction_log: Arc::new(Mutex::new(Vec::new())),
            mapping_version: AtomicU64::new(0),
        }
    }

    /// Returns the configured [`ReplicationType`].
    #[must_use]
    pub const fn replication_type(&self) -> ReplicationType {
        self.config.replication_type
    }

    /// Returns the configured default [`WaitForActiveShards`].
    #[must_use]
    pub const fn wait_for_active_shards(&self) -> WaitForActiveShards {
        self.config.wait_for_active_shards
    }

    /// Returns the configured `number_of_replicas`.
    #[must_use]
    pub const fn number_of_replicas(&self) -> u32 {
        self.config.number_of_replicas
    }

    /// Sets the current committed `mapping_version` associated with outgoing writes.
    pub fn set_mapping_version(&self, version: u64) {
        self.mapping_version.fetch_max(version, Ordering::AcqRel);
    }

    /// Returns the latest `mapping_version` recorded on the primary.
    #[must_use]
    pub fn current_mapping_version(&self) -> u64 {
        self.mapping_version.load(Ordering::Acquire)
    }

    /// Returns a snapshot of the primary's [`ShardCheckpoints`].
    #[must_use]
    pub fn checkpoints(&self) -> ShardCheckpoints {
        self.checkpoints
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .clone()
    }

    /// Returns the current active primary term.
    #[must_use]
    pub fn primary_term(&self) -> u64 {
        self.checkpoints
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .primary_term()
    }

    /// Advances the primary term monotonically.
    pub fn advance_term(&self, new_term: u64) {
        self.checkpoints
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .advance_term(new_term);
    }

    /// Replaces the coordinator's [`ShardCheckpoints`] from WAL replay recovery.
    pub fn restore_checkpoints(&self, checkpoints: ShardCheckpoints) {
        *self
            .checkpoints
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner) = checkpoints;
    }

    /// Rejects any incoming message or write carrying a stale `incoming_term < primary_term`.
    pub fn check_term_fence(&self, incoming_term: u64) -> QuorixResult<()> {
        let active_term = self.primary_term();
        if incoming_term < active_term {
            return Err(QuorixError::VersionConflict {
                index: self.config.index_name.clone(),
                index_uuid: None,
                shard: Some(ShardId::new(self.config.shard_id)),
                reason: format!(
                    "stale primary_term {incoming_term} fenced by active primary at term {active_term}"
                ),
            });
        }
        Ok(())
    }

    /// Returns a snapshot of currently in-sync replica node IDs.
    #[must_use]
    pub fn in_sync_replicas(&self) -> Vec<NodeId> {
        self.in_sync_allocation
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .iter()
            .cloned()
            .collect()
    }

    /// Adds a recovered replica to `in_sync_allocation`.
    pub fn add_in_sync_replica(&self, node_id: NodeId) {
        self.in_sync_allocation
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .insert(node_id);
    }

    /// Removes a replica from `in_sync_allocation` and checkpoint tracking.
    pub fn remove_in_sync_replica(&self, node_id: &NodeId) {
        self.in_sync_allocation
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .remove(node_id);
        self.checkpoints
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .remove_replica(node_id);
    }

    /// Drains all recorded [`FailedReplicaAction`] eviction requests.
    pub fn drain_eviction_actions(&self) -> Vec<FailedReplicaAction> {
        let mut guard = self
            .eviction_log
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        std::mem::take(&mut *guard)
    }

    /// Executes a bulk batch using the coordinator's default `wait_for_active_shards`.
    pub async fn write_batch(&self, ops: Vec<BulkWalOpInput>) -> QuorixResult<WriteQuorumAck> {
        self.write_batch_with_wait(ops, self.config.wait_for_active_shards)
            .await
    }

    /// Executes a bulk batch with an explicit `wait_for_active_shards` override.
    ///
    /// Local primary WAL append + `fsync` and Plane 2 `send_bulk_wal` replication to every
    /// `in_sync_allocation` replica run **in parallel**. Both must finish before returning
    /// [`WriteQuorumAck`].
    pub async fn write_batch_with_wait(
        &self,
        ops: Vec<BulkWalOpInput>,
        wait: WaitForActiveShards,
    ) -> QuorixResult<WriteQuorumAck> {
        if ops.is_empty() {
            return Err(QuorixError::IllegalArgument {
                reason: "bulk WAL batch must contain at least one operation".to_owned(),
            });
        }

        // 1. Validate wait_for_active_shards against in_sync_allocation (fail fast).
        let in_sync_snapshot = self.in_sync_replicas();
        let total_copies = 1u32.saturating_add(self.config.number_of_replicas);
        let active_copies =
            1u32.saturating_add(u32::try_from(in_sync_snapshot.len()).unwrap_or(u32::MAX));
        wait.validate_active(
            &self.config.index_name,
            self.config.shard_id,
            total_copies,
            active_copies,
        )?;

        // 2. Assign monotonic seq_no values under the current primary_term.
        let (term, assigned_seq_nos) = {
            let mut cp = self
                .checkpoints
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            let mut seqs = Vec::with_capacity(ops.len());
            let mut term = cp.primary_term();
            for _ in &ops {
                let (t, s) = cp.assign_seq_no();
                term = t;
                seqs.push(s);
            }
            (term, seqs)
        };

        let first_seq_no = assigned_seq_nos[0];
        let last_seq_no = *assigned_seq_nos.last().unwrap_or(&first_seq_no);

        // Build primary WalRecord list and Plane 2 BulkWalBatch.
        let mut wal_records = Vec::with_capacity(ops.len());
        let mut wire_ops = Vec::with_capacity(ops.len());
        for (op, &seq_no) in ops.into_iter().zip(&assigned_seq_nos) {
            let wal_op_type = match op.kind {
                BulkWalOpKind::Index | BulkWalOpKind::Update => WalOpType::Index,
                BulkWalOpKind::Create => WalOpType::Create,
                BulkWalOpKind::Delete => WalOpType::Delete,
            };
            let seq_u64 = u64::try_from(seq_no).unwrap_or(0);
            wal_records.push(WalRecord {
                op_type: wal_op_type,
                seq_no: SeqNo::new(seq_u64)?,
                primary_term: PrimaryTerm::new(term),
                version: 1,
                routing: None,
                id: op.doc_id.clone(),
                source_codec: SOURCE_CODEC_RAW_UTF8,
                source: op.source.clone().into(),
            });
            wire_ops.push(BulkWalOp {
                kind: op.kind,
                doc_id: op.doc_id,
                routing: None,
                source: op.source,
                seq_no: seq_u64,
                primary_term: term,
            });
        }

        let batch = BulkWalBatch {
            index: self.config.index_name.clone(),
            shard_id: self.config.shard_id,
            primary_term: term,
            seq_no_start: u64::try_from(first_seq_no).unwrap_or(0),
            operations: wire_ops,
        };

        // 3. Execute local primary WAL append+fsync and Plane 2 replica fan-out IN PARALLEL.
        let replica_timeout = self.config.replica_timeout;
        let local_wal_fut = async {
            let mut wal_guard = self.wal.lock().await;
            wal_guard.append_records(term, &wal_records).await
        };

        let replicas_fut = async {
            let mut join_set = JoinSet::new();
            for replica_id in in_sync_snapshot.iter().cloned() {
                let network = Arc::clone(&self.network);
                let replica_batch = batch.clone();
                join_set.spawn(async move {
                    let res = tokio::time::timeout(
                        replica_timeout,
                        network.send_bulk_wal(replica_id.clone(), replica_batch),
                    )
                    .await;
                    (replica_id, res)
                });
            }

            let mut results = Vec::with_capacity(in_sync_snapshot.len());
            while let Some(joined) = join_set.join_next().await {
                match joined {
                    Ok(item) => results.push(item),
                    Err(join_err) => {
                        return Err(QuorixError::Internal {
                            reason: format!("replica WAL replication task failed: {join_err}"),
                            caused_by: None,
                        });
                    }
                }
            }
            Ok(results)
        };

        let (wal_res, replica_join_res) = tokio::join!(local_wal_fut, replicas_fut);

        // 4. Primary WAL durability is mandatory before acknowledging any write.
        wal_res?;
        let replica_results = replica_join_res?;

        // 5. Mark primary sequence numbers completed and process replica ACKs / evictions.
        let mut successful_shards = 1u32;
        let mut failed_replicas = Vec::new();
        let mut evicted_ids = Vec::new();

        {
            let mut cp = self
                .checkpoints
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            for &seq_no in &assigned_seq_nos {
                cp.mark_completed(seq_no);
            }

            for (replica_id, outcome) in replica_results {
                match outcome {
                    Ok(Ok(frame)) => match ReplicaWalAck::from_response_frame(&frame) {
                        Ok(ack)
                            if ack.index == self.config.index_name
                                && ack.shard_id == self.config.shard_id
                                && ack.primary_term == term
                                && ack.acked_seq_no >= last_seq_no =>
                        {
                            cp.record_replica_checkpoint(replica_id, ack.local_checkpoint);
                            successful_shards = successful_shards.saturating_add(1);
                        }
                        Ok(ack) => {
                            let reason = format!(
                                "invalid WAL ACK from replica {replica_id}: term={} (expected {term}), acked_seq_no={} (expected >= {last_seq_no})",
                                ack.primary_term, ack.acked_seq_no
                            );
                            evicted_ids.push(replica_id.clone());
                            failed_replicas.push(FailedReplicaAction {
                                node_id: replica_id,
                                index: self.config.index_name.clone(),
                                shard_id: self.config.shard_id,
                                primary_term: term,
                                failed_seq_no: last_seq_no,
                                reason,
                                action: ReplicaEvictionKind::MarkOutOfSync,
                            });
                        }
                        Err(err) => {
                            evicted_ids.push(replica_id.clone());
                            failed_replicas.push(FailedReplicaAction {
                                node_id: replica_id,
                                index: self.config.index_name.clone(),
                                shard_id: self.config.shard_id,
                                primary_term: term,
                                failed_seq_no: last_seq_no,
                                reason: format!("failed to decode WAL ACK: {err}"),
                                action: ReplicaEvictionKind::MarkOutOfSync,
                            });
                        }
                    },
                    Ok(Err(err)) => {
                        evicted_ids.push(replica_id.clone());
                        failed_replicas.push(FailedReplicaAction {
                            node_id: replica_id,
                            index: self.config.index_name.clone(),
                            shard_id: self.config.shard_id,
                            primary_term: term,
                            failed_seq_no: last_seq_no,
                            reason: format!("replica WAL replication error: {err}"),
                            action: ReplicaEvictionKind::MarkOutOfSync,
                        });
                    }
                    Err(_elapsed) => {
                        evicted_ids.push(replica_id.clone());
                        failed_replicas.push(FailedReplicaAction {
                            node_id: replica_id,
                            index: self.config.index_name.clone(),
                            shard_id: self.config.shard_id,
                            primary_term: term,
                            failed_seq_no: last_seq_no,
                            reason: format!(
                                "replica WAL replication timed out after {replica_timeout:?}"
                            ),
                            action: ReplicaEvictionKind::MarkOutOfSync,
                        });
                    }
                }
            }
        }

        // Evict failed replicas from in_sync_allocation and record actions.
        let remaining_in_sync = if evicted_ids.is_empty() {
            in_sync_snapshot
        } else {
            let mut in_sync = self
                .in_sync_allocation
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            for id in &evicted_ids {
                in_sync.remove(id);
            }
            let remaining: Vec<NodeId> = in_sync.iter().cloned().collect();
            drop(in_sync);

            let mut log = self
                .eviction_log
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            log.extend(failed_replicas.iter().cloned());
            remaining
        };

        let (local_checkpoint, global_checkpoint) = {
            let mut cp = self
                .checkpoints
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            for id in &evicted_ids {
                cp.remove_replica(id);
            }
            let gcp = cp.recompute_global_checkpoint(&remaining_in_sync);
            (cp.local_checkpoint(), gcp)
        };

        let failed_shards = u32::try_from(failed_replicas.len()).unwrap_or(u32::MAX);
        Ok(WriteQuorumAck {
            primary_term: term,
            seq_no: last_seq_no,
            local_checkpoint,
            global_checkpoint,
            successful_shards,
            failed_shards,
            failed_replicas,
        })
    }
}

/// Configuration for [`ReplicaWalReceiver`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ReplicaWalReceiverConfig {
    /// Target index name.
    pub index_name: String,
    /// Target shard identifier.
    pub shard_id: u32,
    /// Initial known primary term.
    pub initial_term: u64,
    /// Replication mode (`SEGMENT` or `DOCUMENT`).
    pub replication_type: ReplicationType,
    /// Maximum time to wait for `MappingVersionBarrier` before failing the WAL batch.
    pub mapping_barrier_timeout: Duration,
}

impl ReplicaWalReceiverConfig {
    /// Creates defaults for `(index_name, shard_id)` in `SEGMENT` replication mode.
    #[must_use]
    pub fn new(index_name: impl Into<String>, shard_id: u32) -> Self {
        Self {
            index_name: index_name.into(),
            shard_id,
            initial_term: 1,
            replication_type: ReplicationType::Segment,
            mapping_barrier_timeout: DEFAULT_MAPPING_BARRIER_TIMEOUT,
        }
    }
}

/// Replica-side Plane 2 WAL receiver enforcing primary term fencing,
/// [`MappingVersionBarrier`], durable local WAL `fsync`, and optional `DOCUMENT` mode local
/// indexing.
pub struct ReplicaWalReceiver<S: StorageIo> {
    config: ReplicaWalReceiverConfig,
    current_term: AtomicU64,
    mapping_barrier: MappingVersionBarrier,
    wal: Arc<tokio::sync::Mutex<WalWriter<S>>>,
    checkpoints: Arc<Mutex<ShardCheckpoints>>,
    replica_indexing_ops: AtomicU64,
    doc_applier: Option<Arc<dyn ReplicaDocApplier>>,
}

impl<S: StorageIo> ReplicaWalReceiver<S> {
    /// Creates a new [`ReplicaWalReceiver`].
    ///
    /// Returns [`QuorixError::IllegalArgument`] if `replication_type` is
    /// [`ReplicationType::Document`] and `doc_applier` is `None`.
    pub fn new(
        config: ReplicaWalReceiverConfig,
        wal: Arc<tokio::sync::Mutex<WalWriter<S>>>,
        mapping_barrier: MappingVersionBarrier,
        doc_applier: Option<Arc<dyn ReplicaDocApplier>>,
    ) -> QuorixResult<Self> {
        if config.replication_type == ReplicationType::Document && doc_applier.is_none() {
            return Err(QuorixError::IllegalArgument {
                reason: "DOCUMENT replication mode requires a ReplicaDocApplier".to_owned(),
            });
        }
        let initial_term = config.initial_term;
        Ok(Self {
            config,
            current_term: AtomicU64::new(initial_term),
            mapping_barrier,
            wal,
            checkpoints: Arc::new(Mutex::new(ShardCheckpoints::new(initial_term))),
            replica_indexing_ops: AtomicU64::new(0),
            doc_applier,
        })
    }

    /// Returns the configured [`ReplicationType`].
    #[must_use]
    pub const fn replication_type(&self) -> ReplicationType {
        self.config.replication_type
    }

    /// Returns the replica's current fenced primary term.
    #[must_use]
    pub fn current_term(&self) -> u64 {
        self.current_term.load(Ordering::Acquire)
    }

    /// Advances the replica's known primary term monotonically.
    pub fn advance_term(&self, new_term: u64) {
        self.current_term.fetch_max(new_term, Ordering::AcqRel);
        self.checkpoints
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .advance_term(new_term);
    }

    /// Returns the total document indexing operations executed on this replica
    /// (strictly `0` in `SEGMENT` mode).
    #[must_use]
    pub fn replica_indexing_ops(&self) -> u64 {
        self.replica_indexing_ops.load(Ordering::Acquire)
    }

    /// Returns a snapshot of the replica's [`ShardCheckpoints`].
    #[must_use]
    pub fn checkpoints(&self) -> ShardCheckpoints {
        self.checkpoints
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .clone()
    }

    /// Refreshes the local document store in `DOCUMENT` mode (no-op in `SEGMENT` mode).
    pub fn refresh_local(&self) -> QuorixResult<()> {
        if self.config.replication_type == ReplicationType::Document
            && let Some(applier) = &self.doc_applier
        {
            applier.refresh()?;
        }
        Ok(())
    }

    /// Receives a Plane 2 `BulkWalBatch` when the caller does not carry an updated primary
    /// `global_checkpoint`.
    pub async fn receive_bulk_wal(
        &self,
        mapping_version: u64,
        batch: BulkWalBatch,
    ) -> QuorixResult<TransportFrame> {
        self.receive_batch(mapping_version, -1, batch).await
    }

    /// Receives a Plane 2 `BulkWalBatch`, enforces term fencing and [`MappingVersionBarrier`],
    /// persists durably to the replica's local WAL (`fsync`), optionally indexes in `DOCUMENT`
    /// mode, advances checkpoints, and returns a binary [`ReplicaWalAck`] response frame.
    pub async fn receive_batch(
        &self,
        mapping_version: u64,
        primary_global_checkpoint: i64,
        batch: BulkWalBatch,
    ) -> QuorixResult<TransportFrame> {
        // 1. Verify target shard identity.
        if batch.index != self.config.index_name || batch.shard_id != self.config.shard_id {
            return Err(QuorixError::IllegalArgument {
                reason: format!(
                    "BulkWalBatch target {}[{}] does not match replica {}[{}]",
                    batch.index, batch.shard_id, self.config.index_name, self.config.shard_id
                ),
            });
        }

        // 2. Reject stale primary_term.
        let local_term = self.current_term.load(Ordering::Acquire);
        if batch.primary_term < local_term {
            return Err(QuorixError::VersionConflict {
                index: self.config.index_name.clone(),
                index_uuid: None,
                shard: Some(ShardId::new(self.config.shard_id)),
                reason: format!(
                    "stale primary_term {} rejected by replica at term {local_term}",
                    batch.primary_term
                ),
            });
        }
        if batch.primary_term > local_term {
            self.advance_term(batch.primary_term);
        }

        // 3. Enforce MappingVersionBarrier before persisting/applying any operations.
        if mapping_version > 0 {
            let _ = self
                .mapping_barrier
                .wait_for_version(
                    &batch.index,
                    mapping_version,
                    self.config.mapping_barrier_timeout,
                )
                .await?;
        }

        // 4. Persist incoming batch durably to local replica WAL (fsync before ACK).
        let mut wal_records = Vec::with_capacity(batch.operations.len());
        let mut max_seq_no = -1i64;
        for op in &batch.operations {
            let seq_i64 = i64::try_from(op.seq_no).unwrap_or(0);
            if seq_i64 > max_seq_no {
                max_seq_no = seq_i64;
            }
            let op_type = match op.kind {
                BulkWalOpKind::Index | BulkWalOpKind::Update => WalOpType::Index,
                BulkWalOpKind::Create => WalOpType::Create,
                BulkWalOpKind::Delete => WalOpType::Delete,
            };
            wal_records.push(WalRecord {
                op_type,
                seq_no: SeqNo::new(op.seq_no)?,
                primary_term: PrimaryTerm::new(op.primary_term),
                version: 1,
                routing: None,
                id: op.doc_id.clone(),
                source_codec: SOURCE_CODEC_RAW_UTF8,
                source: op.source.clone().into(),
            });
        }

        if !wal_records.is_empty() {
            let mut wal_guard = self.wal.lock().await;
            wal_guard
                .append_records(batch.primary_term, &wal_records)
                .await?;
        }

        // 5. In DOCUMENT mode, also apply replicated ops into the replica's local index/DWPT.
        if self.config.replication_type == ReplicationType::Document
            && let Some(applier) = &self.doc_applier
        {
            for op in &batch.operations {
                applier.apply_op(op, mapping_version)?;
                self.replica_indexing_ops.fetch_add(1, Ordering::Release);
            }
        }

        // 6. Advance replica local_checkpoint and adopt primary's global_checkpoint.
        let (local_checkpoint, global_checkpoint) = {
            let mut cp = self
                .checkpoints
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            for op in &batch.operations {
                let seq_i64 = i64::try_from(op.seq_no).unwrap_or(0);
                cp.mark_completed(seq_i64);
            }
            let gcp = cp.adopt_global_checkpoint(primary_global_checkpoint);
            (cp.local_checkpoint(), gcp)
        };

        let ack = ReplicaWalAck {
            index: self.config.index_name.clone(),
            shard_id: self.config.shard_id,
            primary_term: batch.primary_term,
            acked_seq_no: max_seq_no,
            local_checkpoint,
            global_checkpoint,
            replica_indexing_ops: self.replica_indexing_ops.load(Ordering::Acquire),
        };
        ack.to_response_frame()
    }
}
