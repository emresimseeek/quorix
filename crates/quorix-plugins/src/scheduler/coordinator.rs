//! Virtual bucket lease coordinator: minimal-movement rebalancing, graceful
//! `Draining -> Owned` handoff, `SIGTERM` shutdown, and abrupt-crash failover.

#![deny(unsafe_code)]

use std::collections::HashMap;
use std::fmt;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Condvar, Mutex};

use quorix_common::{NodeId, QuorixClock, QuorixError, QuorixResult};

use super::bucket_lease::{
    BucketLeaseConfig, BucketLeaseState, BucketLeaseStore, BucketLeaseTransition,
    desired_bucket_owners, rendezvous_owner,
};

/// Tracks in-flight job executions per virtual bucket so graceful drain can await completion.
#[derive(Debug, Default)]
pub struct InFlightTracker {
    counts: Mutex<HashMap<u16, usize>>,
    drained: Condvar,
}

impl InFlightTracker {
    /// Creates an empty tracker.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Registers an in-flight execution for `bucket_id`, returning an RAII guard that decrements
    /// the counter and notifies drain waiters on drop.
    #[must_use]
    pub fn enter(self: &Arc<Self>, bucket_id: u16) -> InFlightGuard {
        let mut counts = self
            .counts
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        *counts.entry(bucket_id).or_insert(0) += 1;
        InFlightGuard {
            tracker: Arc::clone(self),
            bucket_id,
        }
    }

    /// Returns the number of currently executing jobs for `bucket_id`.
    #[must_use]
    pub fn in_flight(&self, bucket_id: u16) -> usize {
        let counts = self
            .counts
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        counts.get(&bucket_id).copied().unwrap_or(0)
    }

    /// Blocks until all in-flight executions for `bucket_id` have completed.
    pub fn wait_until_drained(&self, bucket_id: u16) {
        let mut counts = self
            .counts
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        while counts.get(&bucket_id).copied().unwrap_or(0) > 0 {
            counts = self
                .drained
                .wait(counts)
                .unwrap_or_else(std::sync::PoisonError::into_inner);
        }
    }
}

/// RAII guard for one in-flight bucket execution.
#[derive(Debug)]
pub struct InFlightGuard {
    tracker: Arc<InFlightTracker>,
    bucket_id: u16,
}

impl Drop for InFlightGuard {
    fn drop(&mut self) {
        let mut counts = self
            .tracker
            .counts
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if let Some(count) = counts.get_mut(&self.bucket_id) {
            *count = count.saturating_sub(1);
            if *count == 0 {
                counts.remove(&self.bucket_id);
            }
        }
        drop(counts);
        self.tracker.drained.notify_all();
    }
}

/// Outcome of a membership reconciliation pass.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RebalanceOutcome {
    /// Sorted, deduplicated active membership used for rendezvous assignment.
    pub active_nodes: Vec<NodeId>,
    /// Whether the initial bucket map was installed in one bulk bootstrap update.
    pub bootstrap_applied: bool,
    /// Number of buckets installed by the bulk bootstrap.
    pub bootstrap_buckets: usize,
    /// Per-bucket `Owned -> Draining` / `Unassigned -> Owned` transitions applied.
    pub transitions: Vec<BucketLeaseTransition>,
    /// Buckets currently waiting for an old owner drain ACK.
    pub draining_buckets: Vec<u16>,
    /// Buckets whose owner is no longer active and must wait out the crash failover window.
    pub pending_crash_buckets: Vec<u16>,
}

/// Outcome of draining buckets currently owned by the coordinator's node.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DrainOutcome {
    /// Buckets drained and acknowledged back to their new owner.
    pub acknowledged: Vec<u16>,
    /// Number of draining buckets skipped due to state mismatch or CAS conflict.
    pub skipped: usize,
}

/// Outcome of a graceful `SIGTERM` node shutdown.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ShutdownOutcome {
    /// Node that shut down.
    pub node_id: NodeId,
    /// Number of `Owned -> Draining` transitions initiated by shutdown.
    pub draining_started: usize,
    /// Buckets drained and acknowledged to their new owners.
    pub acknowledged_buckets: Vec<u16>,
    /// Buckets released to `Unassigned` when no replacement nodes remained.
    pub released_buckets: usize,
}

/// Error returned by [`BucketCoordinator::ack_drain`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum DrainAckError {
    /// Bucket id is outside `0..num_buckets`.
    InvalidBucket(u16),
    /// Only the old owner being drained may acknowledge its own drain.
    NotOldOwner {
        /// Coordinator's local node id.
        local_node_id: NodeId,
        /// Old owner supplied to `ack_drain`.
        supplied_old_owner: NodeId,
    },
    /// In-flight executions for the bucket have not completed yet.
    InFlightPending {
        /// Bucket being drained.
        bucket_id: u16,
        /// Remaining in-flight count.
        in_flight: usize,
    },
    /// Bucket is not currently in [`BucketLeaseState::Draining`].
    NotDraining {
        /// Bucket id.
        bucket_id: u16,
        /// Current lease state.
        state: BucketLeaseState,
    },
    /// Draining state records a different old owner.
    OldOwnerMismatch {
        /// Bucket id.
        bucket_id: u16,
        /// Old owner recorded in lease state.
        expected: NodeId,
        /// Old owner supplied to `ack_drain`.
        actual: NodeId,
    },
    /// Draining state records a different bucket epoch.
    EpochMismatch {
        /// Bucket id.
        bucket_id: u16,
        /// Epoch recorded in lease state.
        expected: u64,
        /// Epoch supplied to `ack_drain`.
        actual: u64,
    },
    /// Epoch counter overflowed `u64::MAX`.
    EpochOverflow {
        /// Bucket id.
        bucket_id: u16,
        /// Current epoch.
        bucket_epoch: u64,
    },
    /// Concurrent lease transition lost the CAS race.
    CasConflict {
        /// Bucket id.
        bucket_id: u16,
    },
}

impl fmt::Display for DrainAckError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{self:?}")
    }
}

impl std::error::Error for DrainAckError {}

/// Error returned by [`BucketCoordinator::try_claim_crashed_bucket`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum CrashFailoverError {
    /// Bucket id is outside `0..num_buckets`.
    InvalidBucket(u16),
    /// Bucket state does not require crash failover.
    NotAwaitingFailover {
        /// Bucket id.
        bucket_id: u16,
        /// Current lease state.
        state: BucketLeaseState,
    },
    /// Current graceful drain targets a different new owner.
    NotFailoverTarget {
        /// Bucket id.
        bucket_id: u16,
        /// New owner recorded in the draining lease.
        expected_new_owner: NodeId,
    },
    /// Old owner has not been marked unavailable/crashed yet.
    OwnerStillActive {
        /// Node that still needs to be marked unavailable.
        owner_node_id: NodeId,
    },
    /// The mandatory lease TTL + clock-skew safety window has not elapsed yet.
    WaitingForLeaseExpiry {
        /// Bucket id.
        bucket_id: u16,
        /// Earliest timestamp when takeover is permitted.
        eligible_at_ms: u64,
        /// Current clock timestamp.
        now_ms: u64,
    },
    /// Epoch counter overflowed `u64::MAX`.
    EpochOverflow {
        /// Bucket id.
        bucket_id: u16,
        /// Current epoch.
        bucket_epoch: u64,
    },
    /// Concurrent lease transition lost the CAS race.
    CasConflict {
        /// Bucket id.
        bucket_id: u16,
    },
}

impl fmt::Display for CrashFailoverError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{self:?}")
    }
}

impl std::error::Error for CrashFailoverError {}

/// Per-node coordinator managing virtual bucket leases and in-flight drain tracking.
pub struct BucketCoordinator {
    node_id: NodeId,
    config: BucketLeaseConfig,
    clock: Arc<dyn QuorixClock>,
    lease_store: Arc<dyn BucketLeaseStore>,
    in_flight: Arc<InFlightTracker>,
    graceful_drains_completed: AtomicU64,
    crash_failovers_completed: AtomicU64,
    unavailable_since_ms: Mutex<HashMap<NodeId, u64>>,
}

impl fmt::Debug for BucketCoordinator {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("BucketCoordinator")
            .field("node_id", &self.node_id)
            .field("num_buckets", &self.config.num_buckets)
            .finish()
    }
}

impl BucketCoordinator {
    /// Creates a coordinator for `node_id` sharing `lease_store` and `clock`.
    #[must_use]
    pub fn new(
        node_id: NodeId,
        config: BucketLeaseConfig,
        clock: Arc<dyn QuorixClock>,
        lease_store: Arc<dyn BucketLeaseStore>,
    ) -> Self {
        Self {
            node_id,
            config,
            clock,
            lease_store,
            in_flight: Arc::new(InFlightTracker::new()),
            graceful_drains_completed: AtomicU64::new(0),
            crash_failovers_completed: AtomicU64::new(0),
            unavailable_since_ms: Mutex::new(HashMap::new()),
        }
    }

    /// Local node identifier.
    #[must_use]
    pub fn node_id(&self) -> &NodeId {
        &self.node_id
    }

    /// Validated bucket lease configuration.
    #[must_use]
    pub fn config(&self) -> BucketLeaseConfig {
        self.config
    }

    /// Shared in-flight execution tracker.
    #[must_use]
    pub fn in_flight_tracker(&self) -> Arc<InFlightTracker> {
        Arc::clone(&self.in_flight)
    }

    /// Shared underlying lease store.
    #[must_use]
    pub fn lease_store(&self) -> Arc<dyn BucketLeaseStore> {
        Arc::clone(&self.lease_store)
    }

    /// Completed graceful drain acknowledgements by this coordinator.
    #[must_use]
    pub fn graceful_drains_completed(&self) -> u64 {
        self.graceful_drains_completed.load(Ordering::SeqCst)
    }

    /// Completed abrupt crash failover takeovers by this coordinator.
    #[must_use]
    pub fn crash_failovers_completed(&self) -> u64 {
        self.crash_failovers_completed.load(Ordering::SeqCst)
    }

    /// Returns the owned bucket epoch when this node actively owns `bucket_id` and its lease has
    /// not expired at `now_ms`.
    #[must_use]
    pub fn owned_epoch_at(&self, bucket_id: u16, now_ms: u64) -> Option<u64> {
        if bucket_id >= self.config.num_buckets {
            return None;
        }
        match self.lease_store.get(bucket_id) {
            BucketLeaseState::Owned {
                owner_node_id,
                bucket_epoch,
                lease_expires_at_ms,
            } if owner_node_id == self.node_id && now_ms < lease_expires_at_ms => {
                Some(bucket_epoch)
            }
            _ => None,
        }
    }

    /// Returns `true` when this node owns `bucket_id` at the current clock time.
    #[must_use]
    pub fn owns_bucket(&self, bucket_id: u16) -> bool {
        self.owned_epoch_at(bucket_id, self.clock.now_unix_ms())
            .is_some()
    }

    /// Reconciles virtual bucket ownership against `active_nodes` using rendezvous hashing.
    ///
    /// Initial assignment is installed as a single bulk bootstrap update. Subsequent membership
    /// changes emit at most one transition per moved bucket (at most `num_buckets <= 256` total),
    /// never one per job. Active owners transition to `Draining`; missing owners are marked
    /// unavailable and await the crash failover window.
    ///
    /// # Errors
    ///
    /// Returns [`QuorixError::IllegalArgument`] when `active_nodes` is empty.
    pub fn reconcile_membership(&self, active_nodes: &[NodeId]) -> QuorixResult<RebalanceOutcome> {
        let mut nodes: Vec<NodeId> = active_nodes.to_vec();
        nodes.sort();
        nodes.dedup();
        if nodes.is_empty() {
            return Err(QuorixError::IllegalArgument {
                reason: "active_nodes must contain at least one node".to_owned(),
            });
        }

        let now_ms = self.clock.now_unix_ms();
        let lease_ttl_ms = self.config.lease_ttl_ms;
        let snapshot = self.lease_store.snapshot();
        let desired = desired_bucket_owners(self.config.num_buckets, &nodes);

        let mut outcome = RebalanceOutcome {
            active_nodes: nodes.clone(),
            bootstrap_applied: false,
            bootstrap_buckets: 0,
            transitions: Vec::new(),
            draining_buckets: Vec::new(),
            pending_crash_buckets: Vec::new(),
        };

        let all_unassigned = snapshot
            .iter()
            .all(|state| matches!(state, BucketLeaseState::Unassigned));
        if all_unassigned {
            let bootstrap_states: Vec<BucketLeaseState> = desired
                .iter()
                .map(|owner| match owner {
                    Some(owner_node_id) => BucketLeaseState::Owned {
                        owner_node_id: owner_node_id.clone(),
                        bucket_epoch: 1,
                        lease_expires_at_ms: now_ms.saturating_add(lease_ttl_ms),
                    },
                    None => BucketLeaseState::Unassigned,
                })
                .collect();
            if self.lease_store.bootstrap(bootstrap_states) {
                outcome.bootstrap_applied = true;
                outcome.bootstrap_buckets = usize::from(self.config.num_buckets);
                return Ok(outcome);
            }
        }

        for (bucket_index, desired_owner) in desired.into_iter().enumerate() {
            let bucket_id = bucket_index as u16;
            let Some(desired_owner) = desired_owner else {
                continue;
            };
            let state = self.lease_store.get(bucket_id);
            match state {
                BucketLeaseState::Unassigned => {
                    let new_state = BucketLeaseState::Owned {
                        owner_node_id: desired_owner,
                        bucket_epoch: 1,
                        lease_expires_at_ms: now_ms.saturating_add(lease_ttl_ms),
                    };
                    if self
                        .lease_store
                        .compare_and_swap(bucket_id, &state, new_state.clone())
                    {
                        outcome.transitions.push(BucketLeaseTransition {
                            bucket_id,
                            from: state,
                            to: new_state,
                        });
                    }
                }
                BucketLeaseState::Owned {
                    ref owner_node_id,
                    bucket_epoch,
                    ..
                } if *owner_node_id != desired_owner => {
                    if nodes.contains(owner_node_id) {
                        let new_state = BucketLeaseState::Draining {
                            old_owner_node_id: owner_node_id.clone(),
                            new_owner_node_id: desired_owner,
                            bucket_epoch,
                            drain_started_at_ms: now_ms,
                        };
                        if self
                            .lease_store
                            .compare_and_swap(bucket_id, &state, new_state.clone())
                        {
                            outcome.draining_buckets.push(bucket_id);
                            outcome.transitions.push(BucketLeaseTransition {
                                bucket_id,
                                from: state,
                                to: new_state,
                            });
                        }
                    } else {
                        self.mark_unavailable_at(owner_node_id, now_ms);
                        outcome.pending_crash_buckets.push(bucket_id);
                    }
                }
                BucketLeaseState::Owned { .. } | BucketLeaseState::Draining { .. } => {}
            }
        }

        // Report all buckets currently draining so callers can drive drain completion.
        for (bucket_index, state) in self.lease_store.snapshot().into_iter().enumerate() {
            if matches!(state, BucketLeaseState::Draining { .. }) {
                let bucket_id = bucket_index as u16;
                if !outcome.draining_buckets.contains(&bucket_id) {
                    outcome.draining_buckets.push(bucket_id);
                }
            }
        }
        outcome.draining_buckets.sort_unstable();
        Ok(outcome)
    }

    /// Initiates a graceful `Owned -> Draining` transition for `bucket_id` toward `new_owner`.
    ///
    /// Returns `true` when the CAS transition succeeded.
    pub fn initiate_graceful_drain(&self, bucket_id: u16, new_owner: &NodeId) -> bool {
        if bucket_id >= self.config.num_buckets || new_owner == &self.node_id {
            return false;
        }
        let state = self.lease_store.get(bucket_id);
        let BucketLeaseState::Owned {
            ref owner_node_id,
            bucket_epoch,
            ..
        } = state
        else {
            return false;
        };
        if *owner_node_id != self.node_id {
            return false;
        }
        let draining = BucketLeaseState::Draining {
            old_owner_node_id: self.node_id.clone(),
            new_owner_node_id: new_owner.clone(),
            bucket_epoch,
            drain_started_at_ms: self.clock.now_unix_ms(),
        };
        self.lease_store
            .compare_and_swap(bucket_id, &state, draining)
    }

    /// Acknowledges that the old owner finished draining `bucket_id`.
    ///
    /// The caller must be the old owner and must have zero in-flight executions for the bucket.
    /// Only after a successful ACK does the bucket transition to
    /// `Owned { owner: new_owner, bucket_epoch: bucket_epoch + 1 }`.
    ///
    /// # Errors
    ///
    /// Returns [`DrainAckError`] when the caller is not the old owner, in-flight work remains, the
    /// lease is not draining with the supplied owner/epoch, or the CAS loses a race.
    pub fn ack_drain(
        &self,
        bucket_id: u16,
        old_owner: &NodeId,
        bucket_epoch: u64,
    ) -> Result<BucketLeaseState, DrainAckError> {
        if bucket_id >= self.config.num_buckets {
            return Err(DrainAckError::InvalidBucket(bucket_id));
        }
        if old_owner != &self.node_id {
            return Err(DrainAckError::NotOldOwner {
                local_node_id: self.node_id.clone(),
                supplied_old_owner: old_owner.clone(),
            });
        }
        let remaining = self.in_flight.in_flight(bucket_id);
        if remaining > 0 {
            return Err(DrainAckError::InFlightPending {
                bucket_id,
                in_flight: remaining,
            });
        }
        let state = self.lease_store.get(bucket_id);
        let BucketLeaseState::Draining {
            old_owner_node_id,
            new_owner_node_id,
            bucket_epoch: current_epoch,
            ..
        } = state.clone()
        else {
            return Err(DrainAckError::NotDraining { bucket_id, state });
        };
        if old_owner_node_id != *old_owner {
            return Err(DrainAckError::OldOwnerMismatch {
                bucket_id,
                expected: old_owner_node_id,
                actual: old_owner.clone(),
            });
        }
        if current_epoch != bucket_epoch {
            return Err(DrainAckError::EpochMismatch {
                bucket_id,
                expected: current_epoch,
                actual: bucket_epoch,
            });
        }
        let next_epoch = current_epoch
            .checked_add(1)
            .ok_or(DrainAckError::EpochOverflow {
                bucket_id,
                bucket_epoch: current_epoch,
            })?;
        let now_ms = self.clock.now_unix_ms();
        let new_state = BucketLeaseState::Owned {
            owner_node_id: new_owner_node_id,
            bucket_epoch: next_epoch,
            lease_expires_at_ms: now_ms.saturating_add(self.config.lease_ttl_ms),
        };
        if !self
            .lease_store
            .compare_and_swap(bucket_id, &state, new_state.clone())
        {
            return Err(DrainAckError::CasConflict { bucket_id });
        }
        self.graceful_drains_completed
            .fetch_add(1, Ordering::SeqCst);
        Ok(new_state)
    }

    /// Waits for in-flight executions to finish and acknowledges all buckets currently draining
    /// from this coordinator's node.
    #[must_use]
    pub fn process_draining_buckets(&self) -> DrainOutcome {
        let mut acknowledged = Vec::new();
        let mut skipped = 0usize;
        for (bucket_index, state) in self.lease_store.snapshot().into_iter().enumerate() {
            let bucket_id = bucket_index as u16;
            let BucketLeaseState::Draining {
                old_owner_node_id,
                bucket_epoch,
                ..
            } = state
            else {
                continue;
            };
            if old_owner_node_id != self.node_id {
                continue;
            }
            self.in_flight.wait_until_drained(bucket_id);
            match self.ack_drain(bucket_id, &self.node_id, bucket_epoch) {
                Ok(_) => acknowledged.push(bucket_id),
                Err(_) => skipped += 1,
            }
        }
        DrainOutcome {
            acknowledged,
            skipped,
        }
    }

    /// Graceful `SIGTERM` shutdown for this coordinator's node.
    ///
    /// Every bucket owned by this node transitions to `Draining` toward its rendezvous-assigned
    /// replacement among `remaining_active_nodes` (filtered to exclude this node), all in-flight
    /// executions drain, every drain is acknowledged, and all leases are released from this node
    /// before the function returns.
    #[must_use]
    pub fn graceful_shutdown(&self, remaining_active_nodes: &[NodeId]) -> ShutdownOutcome {
        let mut remaining: Vec<NodeId> = remaining_active_nodes
            .iter()
            .filter(|node| *node != &self.node_id)
            .cloned()
            .collect();
        remaining.sort();
        remaining.dedup();

        let owned_buckets: Vec<u16> = self
            .lease_store
            .snapshot()
            .into_iter()
            .enumerate()
            .filter_map(|(bucket_index, state)| {
                if state.is_owned_by(&self.node_id) {
                    Some(bucket_index as u16)
                } else {
                    None
                }
            })
            .collect();

        if remaining.is_empty() {
            let mut released_buckets = 0usize;
            for bucket_id in owned_buckets {
                self.in_flight.wait_until_drained(bucket_id);
                let state = self.lease_store.get(bucket_id);
                if matches!(state, BucketLeaseState::Owned { .. })
                    && self.lease_store.compare_and_swap(
                        bucket_id,
                        &state,
                        BucketLeaseState::Unassigned,
                    )
                {
                    released_buckets += 1;
                }
            }
            return ShutdownOutcome {
                node_id: self.node_id.clone(),
                draining_started: 0,
                acknowledged_buckets: Vec::new(),
                released_buckets,
            };
        }

        let mut draining_started = 0usize;
        for bucket_id in owned_buckets {
            if let Some(new_owner) = rendezvous_owner(bucket_id, &remaining)
                && self.initiate_graceful_drain(bucket_id, &new_owner)
            {
                draining_started += 1;
            }
        }

        let mut acknowledged_buckets = Vec::new();
        for (bucket_index, state) in self.lease_store.snapshot().into_iter().enumerate() {
            let bucket_id = bucket_index as u16;
            let BucketLeaseState::Draining {
                old_owner_node_id,
                bucket_epoch,
                ..
            } = state
            else {
                continue;
            };
            if old_owner_node_id != self.node_id {
                continue;
            }
            self.in_flight.wait_until_drained(bucket_id);
            if self
                .ack_drain(bucket_id, &self.node_id, bucket_epoch)
                .is_ok()
            {
                acknowledged_buckets.push(bucket_id);
            }
        }

        ShutdownOutcome {
            node_id: self.node_id.clone(),
            draining_started,
            acknowledged_buckets,
            released_buckets: 0,
        }
    }

    /// Marks `node_id` unavailable/crashed at the current clock time.
    ///
    /// The first detection timestamp is retained so failover eligibility cannot be reset.
    pub fn mark_node_unavailable(&self, node_id: &NodeId) {
        let now_ms = self.clock.now_unix_ms();
        self.mark_unavailable_at(node_id, now_ms);
    }

    fn mark_unavailable_at(&self, node_id: &NodeId, now_ms: u64) {
        let mut unavailable = self
            .unavailable_since_ms
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        unavailable.entry(node_id.clone()).or_insert(now_ms);
    }

    fn unavailable_since_ms(&self, node_id: &NodeId) -> Option<u64> {
        let unavailable = self
            .unavailable_since_ms
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        unavailable.get(node_id).copied()
    }

    /// Returns the earliest timestamp at which `node_id`'s buckets may be taken over abruptly:
    /// `unavailable_detected_at + lease_ttl_ms + max_clock_skew_ms`.
    #[must_use]
    pub fn failover_eligible_at_ms(&self, node_id: &NodeId) -> Option<u64> {
        self.unavailable_since_ms(node_id)
            .map(|since| since.saturating_add(self.config.failover_delay_ms()))
    }

    /// Attempts abrupt crash takeover of `bucket_id` by this node.
    ///
    /// If the previous owner has not been marked unavailable, returns
    /// [`CrashFailoverError::OwnerStillActive`]. Until at least
    /// `lease_ttl_ms + max_clock_skew_ms` has elapsed since crash detection, returns
    /// [`CrashFailoverError::WaitingForLeaseExpiry`]. Once eligible, atomically claims `Owned`
    /// with `bucket_epoch + 1`.
    ///
    /// # Errors
    ///
    /// Returns [`CrashFailoverError`] when the bucket is not failover-eligible yet, the previous
    /// owner is still considered active, the draining bucket targets another new owner, or the
    /// CAS loses a race.
    pub fn try_claim_crashed_bucket(
        &self,
        bucket_id: u16,
    ) -> Result<BucketLeaseState, CrashFailoverError> {
        if bucket_id >= self.config.num_buckets {
            return Err(CrashFailoverError::InvalidBucket(bucket_id));
        }
        let now_ms = self.clock.now_unix_ms();
        let state = self.lease_store.get(bucket_id);
        match state.clone() {
            BucketLeaseState::Owned {
                owner_node_id,
                bucket_epoch,
                lease_expires_at_ms,
            } if owner_node_id != self.node_id => {
                let Some(unavailable_at_ms) = self.unavailable_since_ms(&owner_node_id) else {
                    return Err(CrashFailoverError::OwnerStillActive { owner_node_id });
                };
                let delay_eligible =
                    unavailable_at_ms.saturating_add(self.config.failover_delay_ms());
                let lease_eligible =
                    lease_expires_at_ms.saturating_add(self.config.max_clock_skew_ms);
                let eligible_at_ms = delay_eligible.max(lease_eligible);
                if now_ms < eligible_at_ms {
                    return Err(CrashFailoverError::WaitingForLeaseExpiry {
                        bucket_id,
                        eligible_at_ms,
                        now_ms,
                    });
                }
                let next_epoch =
                    bucket_epoch
                        .checked_add(1)
                        .ok_or(CrashFailoverError::EpochOverflow {
                            bucket_id,
                            bucket_epoch,
                        })?;
                let new_state = BucketLeaseState::Owned {
                    owner_node_id: self.node_id.clone(),
                    bucket_epoch: next_epoch,
                    lease_expires_at_ms: now_ms.saturating_add(self.config.lease_ttl_ms),
                };
                if !self
                    .lease_store
                    .compare_and_swap(bucket_id, &state, new_state.clone())
                {
                    return Err(CrashFailoverError::CasConflict { bucket_id });
                }
                self.crash_failovers_completed
                    .fetch_add(1, Ordering::SeqCst);
                Ok(new_state)
            }
            BucketLeaseState::Draining {
                old_owner_node_id,
                new_owner_node_id,
                bucket_epoch,
                ..
            } => {
                if new_owner_node_id != self.node_id {
                    return Err(CrashFailoverError::NotFailoverTarget {
                        bucket_id,
                        expected_new_owner: new_owner_node_id,
                    });
                }
                let Some(unavailable_at_ms) = self.unavailable_since_ms(&old_owner_node_id) else {
                    return Err(CrashFailoverError::OwnerStillActive {
                        owner_node_id: old_owner_node_id,
                    });
                };
                let eligible_at_ms =
                    unavailable_at_ms.saturating_add(self.config.failover_delay_ms());
                if now_ms < eligible_at_ms {
                    return Err(CrashFailoverError::WaitingForLeaseExpiry {
                        bucket_id,
                        eligible_at_ms,
                        now_ms,
                    });
                }
                let next_epoch =
                    bucket_epoch
                        .checked_add(1)
                        .ok_or(CrashFailoverError::EpochOverflow {
                            bucket_id,
                            bucket_epoch,
                        })?;
                let new_state = BucketLeaseState::Owned {
                    owner_node_id: self.node_id.clone(),
                    bucket_epoch: next_epoch,
                    lease_expires_at_ms: now_ms.saturating_add(self.config.lease_ttl_ms),
                };
                if !self
                    .lease_store
                    .compare_and_swap(bucket_id, &state, new_state.clone())
                {
                    return Err(CrashFailoverError::CasConflict { bucket_id });
                }
                self.crash_failovers_completed
                    .fetch_add(1, Ordering::SeqCst);
                Ok(new_state)
            }
            _ => Err(CrashFailoverError::NotAwaitingFailover { bucket_id, state }),
        }
    }
}
