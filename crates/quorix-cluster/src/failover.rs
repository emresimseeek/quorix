//! Primary failover state machine, deterministic replica promotion, stale-term fencing, and
//! crash/failover WAL replay recovery.
//!
//! Strictly 100% safe Rust (`#![deny(unsafe_code)]`). WAL replay uses [`StorageIo`] and
//! [`AlignedBufPool`] via [`quorix_storage::replay_wal_dir`]; mutable WAL files are never `mmap`'d.

use std::collections::BTreeMap;
use std::path::Path;
use std::sync::{Arc, Mutex};

use quorix_common::{BoxFuture, MetadataStore, NodeId, QuorixError, QuorixResult, ShardId};
use quorix_raft::NodeFailureAction;
use quorix_storage::{
    AlignedBufPool, StorageIo, WalRecord, WalWriter, find_seq_hole, replay_options_for_commit,
    replay_wal_dir,
};
use quorix_transport::QuorixNetwork;
use serde::{Deserialize, Serialize};

use crate::wal_repl::{PrimaryWriteConfig, PrimaryWriteCoordinator, ShardCheckpoints};

/// Allocation lifecycle state of a shard copy during failover and peer recovery.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "SCREAMING_SNAKE_CASE")]
pub enum ShardAllocationState {
    /// Shard copy is allocated and recovering from primary or local WAL.
    Initializing,
    /// Shard copy is relocating to another node.
    Relocating,
    /// Shard copy is healthy, started, and serving requests.
    Started,
    /// Shard copy is not assigned to any node.
    Unassigned,
    /// Shard copy failed integrity verification and is quarantined awaiting full recovery.
    Quarantined,
}

/// Snapshot of a replica shard candidate evaluated during primary failover election.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ReplicaCandidate {
    /// Candidate node identifier.
    pub node_id: NodeId,
    /// Allocation identifier assigned to this shard copy.
    pub allocation_id: String,
    /// Whether this replica is currently in the primary's `in_sync_allocation`.
    pub in_sync: bool,
    /// Highest primary term observed by this replica.
    pub primary_term: u64,
    /// Highest sequence number durably written to this replica's WAL (`-1` if empty).
    pub max_seq_no: i64,
    /// Highest contiguous durable sequence number on this replica (`-1` if empty).
    pub local_checkpoint: i64,
}

/// Committed decision emitted by [`PrimaryFailoverCoordinator`] when promoting a replica.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct FailoverDecision {
    /// Former primary node identifier that failed or disconnected.
    pub old_primary: NodeId,
    /// Elected new primary node identifier.
    pub new_primary: NodeId,
    /// Allocation identifier of the promoted shard copy.
    pub allocation_id: String,
    /// Primary term active before failover.
    pub old_term: u64,
    /// New monotonically incremented primary term (`old_term + 1` or higher).
    pub new_term: u64,
    /// Minimum sequence number the promoted replica must recover via WAL replay.
    pub expected_min_seq_no: i64,
}

/// Summary report returned after promoting a replica and replaying its local WAL.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PrimaryPromotionReport {
    /// Active primary term after promotion.
    pub new_term: u64,
    /// Number of idempotent WAL operations replayed above `flushed_checkpoint`.
    pub replayed_ops: usize,
    /// First replayed sequence number (`-1` if no ops were replayed).
    pub start_seq_no: i64,
    /// Last replayed sequence number (or `flushed_checkpoint` if no ops were replayed).
    pub end_seq_no: i64,
    /// Rebuilt contiguous `local_checkpoint` on the new primary.
    pub local_checkpoint: i64,
    /// Rebuilt `global_checkpoint` on the new primary.
    pub global_checkpoint: i64,
    /// Previous primary term now fenced against writes/replication (`< new_term`).
    pub fenced_old_term: u64,
}

/// Hook for committing shard primary term bumps and promotion metadata updates.
pub trait FailoverMetadataHook: Send + Sync + 'static {
    /// Persists the committed [`FailoverDecision`] for `(index_name, shard_id)`.
    fn commit_primary_promotion<'a>(
        &'a self,
        index_name: &'a str,
        shard_id: u32,
        decision: &'a FailoverDecision,
    ) -> BoxFuture<'a, QuorixResult<()>>;
}

/// Standalone in-memory [`FailoverMetadataHook`] recording committed failover decisions.
#[derive(Debug, Default)]
pub struct StandaloneFailoverMetadataHook {
    committed: Mutex<BTreeMap<(String, u32), FailoverDecision>>,
}

impl StandaloneFailoverMetadataHook {
    /// Creates an empty standalone failover metadata hook.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Returns the last committed [`FailoverDecision`] for `(index_name, shard_id)`, if any.
    #[must_use]
    pub fn last_decision(&self, index_name: &str, shard_id: u32) -> Option<FailoverDecision> {
        self.committed
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .get(&(index_name.to_owned(), shard_id))
            .cloned()
    }
}

impl FailoverMetadataHook for StandaloneFailoverMetadataHook {
    fn commit_primary_promotion<'a>(
        &'a self,
        index_name: &'a str,
        shard_id: u32,
        decision: &'a FailoverDecision,
    ) -> BoxFuture<'a, QuorixResult<()>> {
        let index_key = index_name.to_owned();
        let decision_clone = decision.clone();
        Box::pin(async move {
            self.committed
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .insert((index_key, shard_id), decision_clone);
            Ok(())
        })
    }
}

/// Validates that `incoming_term` is not stale relative to `active_term`.
///
/// Returns [`QuorixError::VersionConflict`] if `incoming_term < active_term`.
pub fn fence_stale_term(
    index_name: &str,
    shard_id: u32,
    incoming_term: u64,
    active_term: u64,
) -> QuorixResult<()> {
    if incoming_term < active_term {
        return Err(QuorixError::VersionConflict {
            index: index_name.to_owned(),
            index_uuid: None,
            shard: Some(ShardId::new(shard_id)),
            reason: format!(
                "stale primary_term {incoming_term} fenced by active term {active_term}"
            ),
        });
    }
    Ok(())
}

/// Coordinator that elects a deterministic in-sync replica upon primary loss, bumps
/// `primary_term`, and commits the promotion via a [`FailoverMetadataHook`] (optionally backed
/// by a [`MetadataStore`] snapshot check).
pub struct PrimaryFailoverCoordinator {
    index_name: String,
    shard_id: u32,
    metadata_hook: Arc<dyn FailoverMetadataHook>,
    metadata_store: Option<Arc<dyn MetadataStore>>,
}

impl std::fmt::Debug for PrimaryFailoverCoordinator {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("PrimaryFailoverCoordinator")
            .field("index_name", &self.index_name)
            .field("shard_id", &self.shard_id)
            .field("has_metadata_store", &self.metadata_store.is_some())
            .finish()
    }
}

impl PrimaryFailoverCoordinator {
    /// Creates a new [`PrimaryFailoverCoordinator`] with an explicit [`FailoverMetadataHook`].
    #[must_use]
    pub fn new(
        index_name: impl Into<String>,
        shard_id: u32,
        metadata_hook: Arc<dyn FailoverMetadataHook>,
    ) -> Self {
        Self {
            index_name: index_name.into(),
            shard_id,
            metadata_hook,
            metadata_store: None,
        }
    }

    /// Creates a standalone coordinator backed by [`StandaloneFailoverMetadataHook`].
    #[must_use]
    pub fn standalone(index_name: impl Into<String>, shard_id: u32) -> Self {
        Self::new(
            index_name,
            shard_id,
            Arc::new(StandaloneFailoverMetadataHook::new()),
        )
    }

    /// Attaches a [`MetadataStore`] (e.g. `OpenRaftMetadataStore`) so failover verifies current
    /// committed cluster state before promoting a replica.
    #[must_use]
    pub fn with_metadata_store(mut self, store: Arc<dyn MetadataStore>) -> Self {
        self.metadata_store = Some(store);
        self
    }

    /// Reacts to a [`NodeFailureAction`] emitted by `quorix_raft::ClusterLivenessTracker`.
    ///
    /// Returns `Ok(Some(decision))` when `action` is [`NodeFailureAction::TriggerPrimaryFailover`]
    /// matching `current_primary_numeric_id`; otherwise returns `Ok(None)`.
    pub async fn handle_node_failure_action(
        &self,
        action: &NodeFailureAction,
        current_primary: &NodeId,
        current_primary_numeric_id: u64,
        old_term: u64,
        candidates: &[ReplicaCandidate],
    ) -> QuorixResult<Option<FailoverDecision>> {
        match *action {
            NodeFailureAction::TriggerPrimaryFailover { failed_node_id }
                if failed_node_id == current_primary_numeric_id =>
            {
                let decision = self
                    .trigger_failover(current_primary, old_term, candidates)
                    .await?;
                Ok(Some(decision))
            }
            _ => Ok(None),
        }
    }

    /// Selects the best `in_sync` replica deterministically, bumps `primary_term`, commits the
    /// promotion metadata update, and returns the resulting [`FailoverDecision`].
    ///
    /// # Deterministic Ranking
    /// 1. Only replicas with `in_sync == true` and `node_id != *failed_primary` are eligible.
    /// 2. Highest `(primary_term, max_seq_no, local_checkpoint)` wins.
    /// 3. Ties break deterministically by lexicographically smallest `node_id` so every cluster
    ///    manager observer agrees on the same winner without extra coordination.
    pub async fn trigger_failover(
        &self,
        failed_primary: &NodeId,
        old_term: u64,
        candidates: &[ReplicaCandidate],
    ) -> QuorixResult<FailoverDecision> {
        if let Some(store) = &self.metadata_store {
            let state = store.current_state();
            if state.index_by_name(&self.index_name).is_none() {
                return Err(QuorixError::UnavailableShards {
                    index: self.index_name.clone(),
                    index_uuid: None,
                    shard: Some(ShardId::new(self.shard_id)),
                    reason: format!(
                        "index '{}' not present in committed cluster metadata during failover",
                        self.index_name
                    ),
                });
            }
        }

        let winner = select_best_in_sync_candidate(failed_primary, candidates).ok_or_else(|| {
            QuorixError::UnavailableShards {
                index: self.index_name.clone(),
                index_uuid: None,
                shard: Some(ShardId::new(self.shard_id)),
                reason: format!(
                    "no in-sync replica available to promote after failure of primary '{failed_primary}'"
                ),
            }
        })?;

        let new_term = old_term.max(winner.primary_term).saturating_add(1);
        let decision = FailoverDecision {
            old_primary: failed_primary.clone(),
            new_primary: winner.node_id.clone(),
            allocation_id: winner.allocation_id.clone(),
            old_term,
            new_term,
            expected_min_seq_no: winner.max_seq_no,
        };

        self.metadata_hook
            .commit_primary_promotion(&self.index_name, self.shard_id, &decision)
            .await?;

        Ok(decision)
    }
}

/// Pure deterministic candidate selection helper.
#[must_use]
pub fn select_best_in_sync_candidate<'a>(
    failed_primary: &NodeId,
    candidates: &'a [ReplicaCandidate],
) -> Option<&'a ReplicaCandidate> {
    candidates
        .iter()
        .filter(|c| c.in_sync && c.node_id != *failed_primary)
        .max_by(|a, b| {
            let rank_a = (a.primary_term, a.max_seq_no, a.local_checkpoint);
            let rank_b = (b.primary_term, b.max_seq_no, b.local_checkpoint);
            rank_a
                .cmp(&rank_b)
                .then_with(|| b.node_id.as_str().cmp(a.node_id.as_str()))
        })
}

/// Parameters required to promote a replica shard to primary and replay its local WAL.
pub struct PromoteReplicaParams<'a, S: StorageIo> {
    /// Target index name.
    pub index_name: String,
    /// Target shard ID.
    pub shard_id: u32,
    /// 16-byte shard UUID matching WAL frame checksums.
    pub shard_uuid: [u8; 16],
    /// Committed failover decision from [`PrimaryFailoverCoordinator`].
    pub decision: &'a FailoverDecision,
    /// Highest sequence number already durably flushed in the local commit point (`-1` if none).
    pub flushed_checkpoint: i64,
    /// Minimum WAL generation to replay (`0` replays all active segments).
    pub min_wal_gen: u64,
    /// Directory containing the promoted replica's `.qwal` files.
    pub wal_dir: &'a Path,
    /// Storage backend used to read `.qwal` files (never `mmap`'d).
    pub io: Arc<S>,
    /// Shared 4KB-aligned buffer pool for WAL reads.
    pub buf_pool: Arc<AlignedBufPool>,
    /// Active writable WAL handle for the promoted primary.
    pub wal: Arc<tokio::sync::Mutex<WalWriter<S>>>,
    /// Transport handle for Plane 2 replication to remaining replicas.
    pub network: Arc<dyn QuorixNetwork>,
    /// Base write coordinator config (its `primary_term` will be overridden to `decision.new_term`).
    pub write_config: PrimaryWriteConfig,
    /// Remaining in-sync replica node IDs (excluding the promoted primary itself).
    pub in_sync_replicas: Vec<NodeId>,
}

/// Replays the promoted replica's local WAL above `flushed_checkpoint` up to `max_seq_no`
/// (idempotently ordered by `seq_no`, skipping stale/divergent term records), rebuilds a
/// [`PrimaryWriteCoordinator`] at `decision.new_term` with `next_seq_no = max_seq_no + 1`, and
/// returns both the coordinator and a [`PrimaryPromotionReport`].
pub async fn promote_replica_to_primary<S, F>(
    params: PromoteReplicaParams<'_, S>,
    mut apply_op: F,
) -> QuorixResult<(PrimaryWriteCoordinator<S>, PrimaryPromotionReport)>
where
    S: StorageIo,
    F: FnMut(&WalRecord) -> QuorixResult<()>,
{
    let replay_result = replay_wal_dir(
        params.io.as_ref(),
        &params.buf_pool,
        params.wal_dir,
        params.shard_uuid,
        params.min_wal_gen,
        replay_options_for_commit(params.min_wal_gen),
    )
    .await?;
    if let Some(ref trunc) = replay_result.truncation
        && trunc.is_interior_corruption
    {
        return Err(QuorixError::StorageCorruption {
            reason: format!(
                "WAL corruption during failover replay file [wal_{:016x}.qwal] offset [{}] lsn_range [{:?}..{:?}]: {}",
                trunc.wal_gen,
                trunc.offset,
                trunc.last_valid_lsn,
                trunc.next_valid_lsn,
                trunc.reason
            ),
            caused_by: None,
        });
    }

    // Deduplicate idempotently by seq_no, keeping the highest valid term <= decision.old_term.
    // Records from divergent future terms (> decision.old_term) are skipped.
    let mut by_seq_no: BTreeMap<i64, &WalRecord> = BTreeMap::new();
    for rec in replay_result.records() {
        let seq = rec.seq_no.as_i64();
        let term = rec.primary_term.as_u64();
        if seq <= params.flushed_checkpoint {
            continue;
        }
        if term > params.decision.old_term {
            continue;
        }
        match by_seq_no.get(&seq) {
            Some(existing) if existing.primary_term.as_u64() >= term => {}
            _ => {
                by_seq_no.insert(seq, rec);
            }
        }
    }

    if let Some((missing_lo, missing_hi)) =
        find_seq_hole(params.flushed_checkpoint, by_seq_no.keys().copied())
    {
        return Err(QuorixError::StorageCorruption {
            reason: format!(
                "failover WAL gap after flushed checkpoint {}: missing seq_no [{missing_lo}..={missing_hi}]",
                params.flushed_checkpoint
            ),
            caused_by: None,
        });
    }

    let mut replayed_ops = 0usize;
    let mut start_seq_no = -1i64;
    let mut end_seq_no = params.flushed_checkpoint;

    for (seq, rec) in by_seq_no {
        apply_op(rec)?;
        if start_seq_no == -1 {
            start_seq_no = seq;
        }
        end_seq_no = seq;
        replayed_ops = replayed_ops.saturating_add(1);
    }

    if end_seq_no < params.decision.expected_min_seq_no {
        return Err(QuorixError::StorageCorruption {
            reason: format!(
                "failover WAL ended at seq_no {end_seq_no}, below expected_min_seq_no {}: missing seq_no [{}..={}]",
                params.decision.expected_min_seq_no,
                end_seq_no.saturating_add(1),
                params.decision.expected_min_seq_no
            ),
            caused_by: None,
        });
    }

    let max_seq_no = end_seq_no;
    let local_checkpoint = max_seq_no;
    let global_checkpoint = max_seq_no;

    let mut write_config = params.write_config;
    write_config.index_name = params.index_name;
    write_config.shard_id = params.shard_id;
    write_config.primary_term = params.decision.new_term;

    let remaining_replicas: Vec<NodeId> = params
        .in_sync_replicas
        .into_iter()
        .filter(|id| id != &params.decision.new_primary && id != &params.decision.old_primary)
        .collect();

    let coordinator =
        PrimaryWriteCoordinator::new(write_config, params.wal, params.network, remaining_replicas);
    coordinator.restore_checkpoints(ShardCheckpoints::from_recovery(
        params.decision.new_term,
        max_seq_no,
        local_checkpoint,
        global_checkpoint,
    ));

    let report = PrimaryPromotionReport {
        new_term: params.decision.new_term,
        replayed_ops,
        start_seq_no,
        end_seq_no,
        local_checkpoint,
        global_checkpoint,
        fenced_old_term: params.decision.old_term,
    };

    Ok((coordinator, report))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn node(id: &str) -> NodeId {
        NodeId::new(id).expect("valid node id")
    }

    #[test]
    fn selects_highest_term_seq_checkpoint_with_deterministic_tie_break() {
        let primary = node("n1");
        let candidates = vec![
            ReplicaCandidate {
                node_id: node("n3"),
                allocation_id: "alloc-3".to_owned(),
                in_sync: true,
                primary_term: 2,
                max_seq_no: 100,
                local_checkpoint: 99,
            },
            ReplicaCandidate {
                node_id: node("n2"),
                allocation_id: "alloc-2".to_owned(),
                in_sync: true,
                primary_term: 2,
                max_seq_no: 100,
                local_checkpoint: 99,
            },
            ReplicaCandidate {
                node_id: node("n4"),
                allocation_id: "alloc-4".to_owned(),
                in_sync: false,
                primary_term: 99,
                max_seq_no: 999,
                local_checkpoint: 999,
            },
        ];

        let winner = select_best_in_sync_candidate(&primary, &candidates).expect("winner");
        assert_eq!(winner.node_id, node("n2"));
    }

    #[test]
    fn fence_stale_term_returns_version_conflict() {
        let err = fence_stale_term("logs", 0, 1, 2).expect_err("stale term must fail");
        assert!(matches!(err, QuorixError::VersionConflict { .. }));
        assert!(fence_stale_term("logs", 0, 2, 2).is_ok());
        assert!(fence_stale_term("logs", 0, 3, 2).is_ok());
    }
}
