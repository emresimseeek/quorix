//! Cluster node liveness tracker with hard-enforced OpenRaft voter safety invariant.
//!
//! Tracks per-node [`PhiAccrualDetector`] state, role sets ([`NodeRoleSet`]), and delayed replica
//! reallocation deadlines (`index.unassigned.node_left.delayed_timeout`, default `60_000 ms`).
//!
//! # Voter Safety Invariant
//!
//! Phi-Accrual liveness **never** emits voter eviction or demotion actions and never calls
//! `remove_voter` / `change_membership`. If an OpenRaft Cluster Manager voter stops sending
//! heartbeats, the tracker emits [`NodeFailureAction::VoterUnreachableObserved`] strictly for
//! observability and metrics.

use std::collections::BTreeMap;
use std::time::Instant;

use crate::phi_accrual::{PhiAccrualConfig, PhiAccrualDetector};

/// Default value for `index.unassigned.node_left.delayed_timeout` (`60_000 ms` / `1m`).
pub const DEFAULT_DELAYED_TIMEOUT_MS: u64 = 60_000;
/// Default fraction of `phi_threshold` at which a node transitions from `Healthy` to `Suspected`.
pub const DEFAULT_SUSPECT_PHI_FACTOR: f64 = 0.5;

/// Roles assigned to a cluster node.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct NodeRoleSet {
    /// OpenRaft Cluster Manager voting member.
    ///
    /// **Safety invariant:** liveness detection never evicts or demotes a voter.
    pub is_cluster_manager_voter: bool,
    /// Data node hosting primary/replica shards.
    pub is_data: bool,
    /// Ingest pipeline node.
    pub is_ingest: bool,
    /// Machine learning / inference node.
    pub is_ml: bool,
}

impl NodeRoleSet {
    /// Role set for a dedicated Cluster Manager voting node.
    #[must_use]
    pub const fn voter_only() -> Self {
        Self {
            is_cluster_manager_voter: true,
            is_data: false,
            is_ingest: false,
            is_ml: false,
        }
    }

    /// Role set for a dedicated Data node.
    #[must_use]
    pub const fn data_only() -> Self {
        Self {
            is_cluster_manager_voter: false,
            is_data: true,
            is_ingest: false,
            is_ml: false,
        }
    }

    /// Role set for a combined Data + Ingest node.
    #[must_use]
    pub const fn data_and_ingest() -> Self {
        Self {
            is_cluster_manager_voter: false,
            is_data: true,
            is_ingest: true,
            is_ml: false,
        }
    }

    /// Role set for a dedicated Ingest node.
    #[must_use]
    pub const fn ingest_only() -> Self {
        Self {
            is_cluster_manager_voter: false,
            is_data: false,
            is_ingest: true,
            is_ml: false,
        }
    }

    /// Role set for a dedicated ML node.
    #[must_use]
    pub const fn ml_only() -> Self {
        Self {
            is_cluster_manager_voter: false,
            is_data: false,
            is_ingest: false,
            is_ml: true,
        }
    }
}

/// Liveness state of a tracked node.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum NodeLivenessState {
    /// Node heartbeats are arriving within normal bounds.
    Healthy,
    /// Suspicion level is elevated but below the unreachable threshold.
    Suspected {
        /// Latest evaluated Phi suspicion value.
        phi: f64,
    },
    /// Node crossed `phi_threshold`.
    ///
    /// For Cluster Manager voters, this state is strictly observational and never triggers
    /// automatic voter removal or demotion.
    Unreachable {
        /// Timestamp (ms) at which the node was first marked unreachable.
        detected_at_ms: u64,
        /// Optional deadline (ms) for delayed replica reallocation on Data nodes.
        delayed_allocation_deadline_ms: Option<u64>,
    },
}

/// Actions emitted by [`ClusterLivenessTracker`] on state transitions.
///
/// By construction, this enum has **no** voter-eviction or voter-demotion variant.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum NodeFailureAction {
    /// Trigger immediate primary-shard failover for shards hosted on a dead Data node.
    TriggerPrimaryFailover {
        /// Node ID whose Data role became unreachable.
        failed_node_id: u64,
    },
    /// Schedule replica reallocation after `delayed_timeout_ms`
    /// (`index.unassigned.node_left.delayed_timeout`).
    ScheduleDelayedReplicaReallocation {
        /// Node ID whose Data role became unreachable.
        failed_node_id: u64,
        /// Delay before reallocating unassigned replicas, in milliseconds.
        delayed_timeout_ms: u64,
    },
    /// Cancel a pending delayed replica reallocation because the node recovered in time.
    CancelDelayedReallocation {
        /// Node ID that resumed heartbeats before the delayed timeout expired.
        recovered_node_id: u64,
    },
    /// Execute a previously scheduled delayed replica reallocation whose deadline elapsed.
    ExecuteDelayedReplicaReallocation {
        /// Node ID that remained unreachable past `delayed_timeout_ms`.
        failed_node_id: u64,
    },
    /// Purely observational event emitted when a Cluster Manager voter stops sending heartbeats.
    ///
    /// Consumers may record metrics or emit alerts, but MUST NOT remove or demote the voter.
    VoterUnreachableObserved {
        /// Unreachable OpenRaft voter node ID.
        voter_node_id: u64,
        /// Observed Phi suspicion value at detection time.
        phi: f64,
        /// Timestamp (ms) when unreachability was observed.
        detected_at_ms: u64,
    },
}

/// Configuration for [`ClusterLivenessTracker`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LivenessConfig {
    /// Per-node Phi-Accrual detector configuration.
    pub phi: PhiAccrualConfig,
    /// Fraction of `phi.phi_threshold` that triggers `NodeLivenessState::Suspected`.
    pub suspect_phi_factor: f64,
    /// Grace period matching `index.unassigned.node_left.delayed_timeout` in milliseconds.
    pub delayed_timeout_ms: u64,
}

impl Default for LivenessConfig {
    fn default() -> Self {
        Self {
            phi: PhiAccrualConfig::default(),
            suspect_phi_factor: DEFAULT_SUSPECT_PHI_FACTOR,
            delayed_timeout_ms: DEFAULT_DELAYED_TIMEOUT_MS,
        }
    }
}

impl LivenessConfig {
    /// Returns a normalized configuration with safe bounded parameters.
    #[must_use]
    pub fn sanitized(mut self) -> Self {
        self.phi = self.phi.sanitized();
        if !self.suspect_phi_factor.is_finite()
            || self.suspect_phi_factor <= 0.0
            || self.suspect_phi_factor >= 1.0
        {
            self.suspect_phi_factor = DEFAULT_SUSPECT_PHI_FACTOR;
        }
        self
    }

    /// Returns the suspicion threshold at which a `Healthy` node enters `Suspected`.
    #[must_use]
    pub fn suspect_threshold(&self) -> f64 {
        self.phi.phi_threshold * self.suspect_phi_factor
    }
}

#[derive(Debug, Clone)]
struct TrackedNode {
    roles: NodeRoleSet,
    detector: PhiAccrualDetector,
    state: NodeLivenessState,
}

/// Deterministic cluster node liveness tracker using injectable `now_ms: u64` timestamps.
///
/// Uses a `BTreeMap` internally so evaluation order and emitted action sequences are strictly
/// deterministic across runs and DST seeds.
#[derive(Debug, Clone)]
pub struct ClusterLivenessTracker {
    config: LivenessConfig,
    nodes: BTreeMap<u64, TrackedNode>,
    voter_unreachable_observations: u64,
}

impl ClusterLivenessTracker {
    /// Creates an empty tracker with the given [`LivenessConfig`].
    #[must_use]
    pub fn new(config: LivenessConfig) -> Self {
        Self {
            config: config.sanitized(),
            nodes: BTreeMap::new(),
            voter_unreachable_observations: 0,
        }
    }

    /// Returns the sanitized [`LivenessConfig`].
    #[must_use]
    pub const fn config(&self) -> LivenessConfig {
        self.config
    }

    /// Registers (or replaces) a tracked node and records its initial heartbeat timestamp.
    pub fn register_node(&mut self, node_id: u64, roles: NodeRoleSet, initial_heartbeat_ms: u64) {
        let mut detector = PhiAccrualDetector::new(self.config.phi);
        detector.record_heartbeat(initial_heartbeat_ms);
        self.nodes.insert(
            node_id,
            TrackedNode {
                roles,
                detector,
                state: NodeLivenessState::Healthy,
            },
        );
    }

    /// Stops tracking `node_id`. Returns `true` if the node was previously tracked.
    pub fn unregister_node(&mut self, node_id: u64) -> bool {
        self.nodes.remove(&node_id).is_some()
    }

    /// Updates the role set for an existing tracked node. Returns `true` if found.
    pub fn update_roles(&mut self, node_id: u64, roles: NodeRoleSet) -> bool {
        if let Some(entry) = self.nodes.get_mut(&node_id) {
            entry.roles = roles;
            true
        } else {
            false
        }
    }

    /// Records a heartbeat for `node_id` at `timestamp_ms`.
    ///
    /// If the node was previously `Unreachable` with a pending delayed replica reallocation, emits
    /// [`NodeFailureAction::CancelDelayedReallocation`] and restores its state to `Healthy`.
    pub fn record_heartbeat(&mut self, node_id: u64, timestamp_ms: u64) -> Vec<NodeFailureAction> {
        let Some(entry) = self.nodes.get_mut(&node_id) else {
            return Vec::new();
        };

        entry.detector.record_heartbeat(timestamp_ms);

        let mut actions = Vec::new();
        if let NodeLivenessState::Unreachable {
            delayed_allocation_deadline_ms: Some(_),
            ..
        } = entry.state
        {
            actions.push(NodeFailureAction::CancelDelayedReallocation {
                recovered_node_id: node_id,
            });
        }
        entry.state = NodeLivenessState::Healthy;
        actions
    }

    /// Evaluates all tracked nodes deterministically at `now_ms` and returns any emitted actions.
    pub fn evaluate_at(&mut self, now_ms: u64) -> Vec<NodeFailureAction> {
        let threshold = self.config.phi.phi_threshold;
        let suspect_threshold = self.config.suspect_threshold();
        let delayed_timeout_ms = self.config.delayed_timeout_ms;
        let mut actions = Vec::new();

        for (&node_id, entry) in &mut self.nodes {
            let phi = entry.detector.phi(now_ms);
            match entry.state {
                NodeLivenessState::Healthy | NodeLivenessState::Suspected { .. } => {
                    if phi >= threshold {
                        if entry.roles.is_cluster_manager_voter {
                            self.voter_unreachable_observations =
                                self.voter_unreachable_observations.saturating_add(1);
                            actions.push(NodeFailureAction::VoterUnreachableObserved {
                                voter_node_id: node_id,
                                phi,
                                detected_at_ms: now_ms,
                            });
                        }

                        let deadline = if entry.roles.is_data {
                            actions.push(NodeFailureAction::TriggerPrimaryFailover {
                                failed_node_id: node_id,
                            });
                            actions.push(NodeFailureAction::ScheduleDelayedReplicaReallocation {
                                failed_node_id: node_id,
                                delayed_timeout_ms,
                            });
                            Some(now_ms.saturating_add(delayed_timeout_ms))
                        } else {
                            None
                        };

                        entry.state = NodeLivenessState::Unreachable {
                            detected_at_ms: now_ms,
                            delayed_allocation_deadline_ms: deadline,
                        };
                    } else if phi >= suspect_threshold {
                        entry.state = NodeLivenessState::Suspected { phi };
                    } else {
                        entry.state = NodeLivenessState::Healthy;
                    }
                }
                NodeLivenessState::Unreachable {
                    detected_at_ms,
                    delayed_allocation_deadline_ms: Some(deadline_ms),
                } if now_ms >= deadline_ms => {
                    actions.push(NodeFailureAction::ExecuteDelayedReplicaReallocation {
                        failed_node_id: node_id,
                    });
                    entry.state = NodeLivenessState::Unreachable {
                        detected_at_ms,
                        delayed_allocation_deadline_ms: None,
                    };
                }
                NodeLivenessState::Unreachable { .. } => {}
            }
        }

        actions
    }

    /// Returns the current [`NodeLivenessState`] for `node_id`.
    #[must_use]
    pub fn node_state(&self, node_id: u64) -> Option<NodeLivenessState> {
        self.nodes.get(&node_id).map(|entry| entry.state)
    }

    /// Returns the latest `phi(now_ms)` for `node_id`.
    #[must_use]
    pub fn node_phi(&self, node_id: u64, now_ms: u64) -> Option<f64> {
        self.nodes
            .get(&node_id)
            .map(|entry| entry.detector.phi(now_ms))
    }

    /// Returns the configured [`NodeRoleSet`] for `node_id`.
    #[must_use]
    pub fn node_roles(&self, node_id: u64) -> Option<NodeRoleSet> {
        self.nodes.get(&node_id).map(|entry| entry.roles)
    }

    /// Returns the cumulative number of `VoterUnreachableObserved` events emitted.
    #[must_use]
    pub const fn voter_unreachable_count(&self) -> u64 {
        self.voter_unreachable_observations
    }

    /// Returns all currently tracked node IDs in ascending order.
    #[must_use]
    pub fn tracked_node_ids(&self) -> Vec<u64> {
        self.nodes.keys().copied().collect()
    }
}

/// Live monotonic-clock wrapper around [`ClusterLivenessTracker`].
#[derive(Debug, Clone)]
pub struct MonotonicLivenessTracker {
    origin: Instant,
    inner: ClusterLivenessTracker,
}

impl MonotonicLivenessTracker {
    /// Creates a new monotonic-clock tracker anchored at `Instant::now()`.
    #[must_use]
    pub fn new(config: LivenessConfig) -> Self {
        Self {
            origin: Instant::now(),
            inner: ClusterLivenessTracker::new(config),
        }
    }

    /// Returns elapsed milliseconds since tracker creation.
    #[must_use]
    pub fn now_ms(&self) -> u64 {
        let elapsed = self.origin.elapsed().as_millis();
        u64::try_from(elapsed).unwrap_or(u64::MAX)
    }

    /// Registers a node using the current monotonic timestamp as its initial heartbeat.
    pub fn register_node(&mut self, node_id: u64, roles: NodeRoleSet) {
        let now_ms = self.now_ms();
        self.inner.register_node(node_id, roles, now_ms);
    }

    /// Records a heartbeat for `node_id` at the current monotonic timestamp.
    pub fn record_heartbeat(&mut self, node_id: u64) -> Vec<NodeFailureAction> {
        let now_ms = self.now_ms();
        self.inner.record_heartbeat(node_id, now_ms)
    }

    /// Evaluates all tracked nodes at the current monotonic timestamp.
    pub fn evaluate(&mut self) -> Vec<NodeFailureAction> {
        let now_ms = self.now_ms();
        self.inner.evaluate_at(now_ms)
    }

    /// Returns the current [`NodeLivenessState`] for `node_id`.
    #[must_use]
    pub fn node_state(&self, node_id: u64) -> Option<NodeLivenessState> {
        self.inner.node_state(node_id)
    }

    /// Returns the current Phi value for `node_id`.
    #[must_use]
    pub fn node_phi(&self, node_id: u64) -> Option<f64> {
        let now_ms = self.now_ms();
        self.inner.node_phi(node_id, now_ms)
    }

    /// Returns a shared reference to the underlying deterministic [`ClusterLivenessTracker`].
    #[must_use]
    pub const fn inner(&self) -> &ClusterLivenessTracker {
        &self.inner
    }

    /// Returns a mutable reference to the underlying deterministic [`ClusterLivenessTracker`].
    pub fn inner_mut(&mut self) -> &mut ClusterLivenessTracker {
        &mut self.inner
    }
}
