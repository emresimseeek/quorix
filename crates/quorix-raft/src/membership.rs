//! Learner-first Voter promotion, Joint Consensus removal, and graceful leader `step_down()`.
//!
//! Direct un-caught-up Voter additions are rejected: every new Cluster Manager node must first
//! join as a non-voting Learner (`add_learner(..., blocking = true)`), catch up via log
//! replication or streaming index-chunk snapshots within `max_catchup_lag_entries`, and only then
//! be promoted to Voter via OpenRaft Joint Consensus (`change_membership(..., retain = true)`).

use std::collections::BTreeSet;
use std::time::{Duration, Instant};

use openraft::ChangeMembers;
use openraft::type_config::async_runtime::WatchReceiver;
use quorix_common::{QuorixError, QuorixResult};
use quorix_storage::StorageIo;

use crate::metadata_store::OpenRaftMetadataStore;
use crate::types::QuorixRaftNode;

/// Default maximum log-entry lag allowed before promoting a Learner to Voter.
pub const DEFAULT_MAX_CATCHUP_LAG_ENTRIES: u64 = 64;
/// Default polling interval while waiting for Learner catch-up.
pub const DEFAULT_CATCHUP_POLL_INTERVAL: Duration = Duration::from_millis(15);

/// Longest wait of a membership change for the first applied entry of a new leader.
const OWN_TERM_WAIT: Duration = Duration::from_secs(5);

/// Policy controlling Learner-first Voter promotion thresholds.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MembershipPolicy {
    /// Maximum acceptable lag (`leader_last_log_index - learner_matched_index`) before promotion.
    pub max_catchup_lag_entries: u64,
    /// Interval between replication-progress checks during catch-up.
    pub poll_interval: Duration,
}

impl Default for MembershipPolicy {
    fn default() -> Self {
        Self {
            max_catchup_lag_entries: DEFAULT_MAX_CATCHUP_LAG_ENTRIES,
            poll_interval: DEFAULT_CATCHUP_POLL_INTERVAL,
        }
    }
}

/// Summary returned after a successful Learner-first Cluster Manager join.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MembershipJoinOutcome {
    /// Node ID that joined the cluster.
    pub node_id: u64,
    /// `true` when the node was promoted from Learner to Voter (`false` if already a Voter).
    pub promoted_to_voter: bool,
    /// Observed log-entry lag immediately prior to promotion.
    pub catchup_lag_entries: u64,
    /// Elapsed time spent waiting for Learner catch-up.
    pub catchup_duration: Duration,
    /// Resulting voter set after Joint Consensus committed.
    pub final_voters: BTreeSet<u64>,
}

/// Summary returned after a graceful leader handoff.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct StepDownOutcome {
    /// Node ID that stepped down.
    pub previous_leader_id: u64,
    /// Peer node ID that assumed leadership.
    pub new_leader_id: u64,
    /// Measured wall-clock latency from transfer initiation to new leader observation.
    pub handoff_latency: Duration,
}

/// Cluster Manager membership management operations backed by OpenRaft Joint Consensus.
pub trait ClusterManagerMembership {
    /// Enforces Learner-first join: adds `node_id` as a blocking Learner, waits until its
    /// replication lag is within `policy.max_catchup_lag_entries`, and promotes it to Voter via
    /// Joint Consensus (`retain = true`).
    fn join_cluster_manager(
        &self,
        node_id: u64,
        node_info: QuorixRaftNode,
        catchup_timeout: Duration,
    ) -> impl std::future::Future<Output = QuorixResult<MembershipJoinOutcome>> + Send;

    /// Safely demotes/removes a Voter via Joint Consensus while refusing to remove the last voter.
    fn demote_or_remove_voter(
        &self,
        node_id: u64,
    ) -> impl std::future::Future<Output = QuorixResult<BTreeSet<u64>>> + Send;

    /// Transfers leadership away from this leader cleanly and waits until a healthy peer takes
    /// over leadership, returning the measured handoff latency.
    fn graceful_step_down(
        &self,
        timeout: Duration,
    ) -> impl std::future::Future<Output = QuorixResult<StepDownOutcome>> + Send;
}

impl<S: StorageIo> OpenRaftMetadataStore<S> {
    /// Enforces the strict Learner-first workflow using the default [`MembershipPolicy`].
    pub async fn join_cluster_manager(
        &self,
        node_id: u64,
        node_info: QuorixRaftNode,
        catchup_timeout: Duration,
    ) -> QuorixResult<MembershipJoinOutcome> {
        self.join_cluster_manager_with_policy(
            node_id,
            node_info,
            catchup_timeout,
            MembershipPolicy::default(),
        )
        .await
    }

    /// Enforces the strict Learner-first workflow with an explicit [`MembershipPolicy`]:
    ///
    /// 1. If `node_id` is already a Voter, returns immediately.
    /// 2. Calls `raft.add_learner(node_id, node_info, /* blocking = */ true)` so the node
    ///    receives logs or a streaming snapshot before gaining voting rights.
    /// 3. Waits until replication lag is `<= policy.max_catchup_lag_entries`.
    /// 4. Promotes `node_id` to Voter via Joint Consensus (`change_membership(..., retain = true)`).
    pub async fn join_cluster_manager_with_policy(
        &self,
        node_id: u64,
        node_info: QuorixRaftNode,
        catchup_timeout: Duration,
        policy: MembershipPolicy,
    ) -> QuorixResult<MembershipJoinOutcome> {
        let initial_metrics = self.raft().metrics().borrow_watched().clone();
        let current_voters: BTreeSet<u64> = initial_metrics
            .membership_config
            .membership()
            .voter_ids()
            .collect();
        if current_voters.contains(&node_id) {
            return Ok(MembershipJoinOutcome {
                node_id,
                promoted_to_voter: false,
                catchup_lag_entries: 0,
                catchup_duration: Duration::ZERO,
                final_voters: current_voters,
            });
        }

        let start = Instant::now();
        let deadline = start + catchup_timeout;

        self.wait_for_own_term(catchup_timeout).await;

        // Step 1: Add as non-voting Learner with blocking catch-up enabled.
        self.raft()
            .add_learner(node_id, node_info, true)
            .await
            .map_err(|err| {
                self.membership_error(
                    err,
                    format!("failed to add learner {node_id} on node {}", self.node_id()),
                )
            })?;

        // Step 2: Wait until replication progress catches up within max_catchup_lag_entries.
        let lag = loop {
            let metrics = self.raft().metrics().borrow_watched().clone();
            let leader_last_log = metrics.last_log_index.unwrap_or(0);
            let matched = metrics
                .replication
                .as_ref()
                .and_then(|map| map.get(&node_id))
                .and_then(|opt| opt.as_ref())
                .map_or(0, |log_id| log_id.index);
            let current_lag = leader_last_log.saturating_sub(matched);

            if current_lag <= policy.max_catchup_lag_entries {
                break current_lag;
            }
            if Instant::now() >= deadline {
                return Err(QuorixError::ServiceUnavailable {
                    reason: format!(
                        "learner {node_id} did not catch up within {catchup_timeout:?} \
                         (lag={current_lag}, threshold={}, leader_last_log={leader_last_log}, matched={matched}); \
                         refusing Voter promotion",
                        policy.max_catchup_lag_entries
                    ),
                });
            }
            tokio::time::sleep(policy.poll_interval).await;
        };
        let catchup_duration = start.elapsed();

        // Step 3: Promote Learner to Voter via OpenRaft Joint Consensus (retain = true).
        let mut new_voters: BTreeSet<u64> = self
            .raft()
            .metrics()
            .borrow_watched()
            .membership_config
            .membership()
            .voter_ids()
            .collect();
        new_voters.insert(node_id);

        self.raft()
            .change_membership(ChangeMembers::AddVoterIds(BTreeSet::from([node_id])), true)
            .await
            .map_err(|err| {
                self.membership_error(
                    err,
                    format!("failed to promote caught-up learner {node_id} to voter"),
                )
            })?;

        let final_voters: BTreeSet<u64> = self
            .raft()
            .metrics()
            .borrow_watched()
            .membership_config
            .membership()
            .voter_ids()
            .collect();

        Ok(MembershipJoinOutcome {
            node_id,
            promoted_to_voter: true,
            catchup_lag_entries: lag,
            catchup_duration,
            final_voters,
        })
    }

    /// Waits until this leader has applied the first entry of its own term. Raft refuses membership
    /// changes before that, which is a matter of milliseconds after an election. Returns `true`
    /// only when an entry of this term is applied while this node is still the leader.
    pub async fn wait_for_own_term(&self, timeout: Duration) -> bool {
        let me = self.node_id();
        self.raft()
            .wait(Some(timeout))
            .metrics(
                |m| {
                    m.current_leader != Some(me)
                        || m.last_applied
                            .as_ref()
                            .is_some_and(|id| id.committed_leader_id().term == m.current_term)
                },
                "the leader applied an entry of its own term",
            )
            .await
            .is_ok_and(|m| m.current_leader == Some(me))
    }

    /// Adds `node_id` as a non-voting learner (a node that is not a cluster manager still needs
    /// the log to follow the cluster state). Safe to repeat.
    pub async fn add_learner_only(
        &self,
        node_id: u64,
        node_info: QuorixRaftNode,
    ) -> QuorixResult<()> {
        self.wait_for_own_term(OWN_TERM_WAIT).await;
        self.raft()
            .add_learner(node_id, node_info, true)
            .await
            .map(|_| ())
            .map_err(|err| self.membership_error(err, format!("failed to add learner {node_id}")))
    }

    /// Removes a voter or learner from the Raft group. Removing an unknown node is a no-op,
    /// removing the last voter is refused.
    pub async fn remove_member(&self, node_id: u64) -> QuorixResult<()> {
        let metrics = self.raft().metrics().borrow_watched().clone();
        let membership = metrics.membership_config.membership();
        if membership.voter_ids().any(|id| id == node_id) {
            return self.demote_or_remove_voter(node_id).await.map(|_| ());
        }
        if !membership.nodes().any(|(id, _)| *id == node_id) {
            return Ok(());
        }
        self.wait_for_own_term(OWN_TERM_WAIT).await;
        self.raft()
            .change_membership(ChangeMembers::RemoveNodes(BTreeSet::from([node_id])), false)
            .await
            .map(|_| ())
            .map_err(|err| {
                self.membership_error(err, format!("failed to remove learner {node_id}"))
            })
    }

    /// Rejects direct Voter promotion if `node_id` is not already a Learner or if its replication
    /// lag exceeds `max_catchup_lag_entries`.
    pub async fn promote_voter_strict(
        &self,
        node_id: u64,
        max_catchup_lag_entries: u64,
    ) -> QuorixResult<BTreeSet<u64>> {
        let metrics = self.raft().metrics().borrow_watched().clone();
        let learners: BTreeSet<u64> = metrics
            .membership_config
            .membership()
            .non_write_voter_ids()
            .collect();
        let voters: BTreeSet<u64> = metrics.membership_config.membership().voter_ids().collect();

        if voters.contains(&node_id) {
            return Ok(voters);
        }
        if !learners.contains(&node_id) {
            return Err(QuorixError::IllegalArgument {
                reason: format!(
                    "direct Voter addition rejected for node {node_id}: node must join and catch up as a Learner first"
                ),
            });
        }

        let leader_last_log = metrics.last_log_index.unwrap_or(0);
        let matched = metrics
            .replication
            .as_ref()
            .and_then(|map| map.get(&node_id))
            .and_then(|opt| opt.as_ref())
            .map_or(0, |log_id| log_id.index);
        let lag = leader_last_log.saturating_sub(matched);
        if lag > max_catchup_lag_entries {
            return Err(QuorixError::IllegalArgument {
                reason: format!(
                    "un-caught-up Voter promotion rejected for learner {node_id}: lag={lag} > max_catchup_lag_entries={max_catchup_lag_entries}"
                ),
            });
        }

        self.raft()
            .change_membership(ChangeMembers::AddVoterIds(BTreeSet::from([node_id])), true)
            .await
            .map_err(|err| {
                self.membership_error(err, format!("failed to promote learner {node_id} to voter"))
            })?;

        Ok(self
            .raft()
            .metrics()
            .borrow_watched()
            .membership_config
            .membership()
            .voter_ids()
            .collect())
    }

    /// Safely removes a Voter via Joint Consensus.
    ///
    /// Refuses to remove the last remaining Voter to prevent permanently wedging quorum.
    pub async fn demote_or_remove_voter(&self, node_id: u64) -> QuorixResult<BTreeSet<u64>> {
        let voters: BTreeSet<u64> = self
            .raft()
            .metrics()
            .borrow_watched()
            .membership_config
            .membership()
            .voter_ids()
            .collect();

        if !voters.contains(&node_id) {
            return Err(QuorixError::IllegalArgument {
                reason: format!("node {node_id} is not currently a Voter"),
            });
        }
        if voters.len() <= 1 {
            return Err(QuorixError::IllegalArgument {
                reason: format!("cannot remove the last remaining Voter (node {node_id})"),
            });
        }

        self.wait_for_own_term(OWN_TERM_WAIT).await;
        self.raft()
            .change_membership(
                ChangeMembers::RemoveVoters(BTreeSet::from([node_id])),
                false,
            )
            .await
            .map_err(|err| {
                self.membership_error(err, format!("failed to remove voter {node_id}"))
            })?;

        Ok(self
            .raft()
            .metrics()
            .borrow_watched()
            .membership_config
            .membership()
            .voter_ids()
            .collect())
    }

    /// Gracefully transfers leadership from this node to the most caught-up healthy peer voter
    /// and waits until leadership handoff completes.
    pub async fn graceful_step_down(&self, timeout: Duration) -> QuorixResult<StepDownOutcome> {
        let metrics = self.raft().metrics().borrow_watched().clone();
        if metrics.current_leader != Some(self.node_id()) {
            return Err(QuorixError::IllegalArgument {
                reason: format!(
                    "node {} cannot step down because it is not the current leader (current_leader={:?})",
                    self.node_id(),
                    metrics.current_leader
                ),
            });
        }

        let candidates: Vec<u64> = metrics
            .membership_config
            .membership()
            .voter_ids()
            .filter(|&id| id != self.node_id())
            .collect();
        if candidates.is_empty() {
            return Err(QuorixError::IllegalArgument {
                reason: "cannot step down: no peer voters available to take leadership".to_owned(),
            });
        }

        // Prefer the peer voter with the highest matched replication log index.
        let target_id = candidates
            .iter()
            .copied()
            .max_by_key(|id| {
                metrics
                    .replication
                    .as_ref()
                    .and_then(|map| map.get(id))
                    .and_then(|opt| opt.as_ref())
                    .map_or(0, |log_id| log_id.index)
            })
            .expect("candidates is non-empty");

        let start = Instant::now();
        let deadline = start + timeout;

        self.raft()
            .trigger()
            .transfer_leader(target_id)
            .await
            .map_err(|err| QuorixError::ServiceUnavailable {
                reason: format!(
                    "failed to trigger leader transfer from node {} to node {target_id}: {err}",
                    self.node_id()
                ),
            })?;

        loop {
            let current = self.raft().metrics().borrow_watched().current_leader;
            if let Some(new_leader_id) = current
                && new_leader_id != self.node_id()
            {
                return Ok(StepDownOutcome {
                    previous_leader_id: self.node_id(),
                    new_leader_id,
                    handoff_latency: start.elapsed(),
                });
            }
            if Instant::now() >= deadline {
                return Err(QuorixError::ServiceUnavailable {
                    reason: format!(
                        "graceful_step_down from node {} to {target_id} timed out after {timeout:?}",
                        self.node_id()
                    ),
                });
            }
            tokio::time::sleep(Duration::from_millis(5)).await;
        }
    }
}

impl<S: StorageIo> ClusterManagerMembership for OpenRaftMetadataStore<S> {
    async fn join_cluster_manager(
        &self,
        node_id: u64,
        node_info: QuorixRaftNode,
        catchup_timeout: Duration,
    ) -> QuorixResult<MembershipJoinOutcome> {
        Self::join_cluster_manager(self, node_id, node_info, catchup_timeout).await
    }

    async fn demote_or_remove_voter(&self, node_id: u64) -> QuorixResult<BTreeSet<u64>> {
        Self::demote_or_remove_voter(self, node_id).await
    }

    async fn graceful_step_down(&self, timeout: Duration) -> QuorixResult<StepDownOutcome> {
        Self::graceful_step_down(self, timeout).await
    }
}
