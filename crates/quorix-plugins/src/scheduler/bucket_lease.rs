//! Virtual bucket lease state machine (`64..=256` buckets) and minimal-movement
//! rendezvous (HRW) rebalancer.
//!
//! Jobs are never individually leased through Raft. Instead, each job is deterministically
//! mapped to a virtual bucket via `hash(job_id) % num_buckets`, and only the bucket leases are
//! replicated. Membership changes use rendezvous hashing so adding or removing a node moves only
//! `~1/N` of the buckets and emits at most `num_buckets` (`<= 256`) lease transitions regardless
//! of how many jobs are registered.

#![deny(unsafe_code)]

use std::sync::Mutex;
use std::sync::atomic::{AtomicU64, Ordering};

use quorix_common::{NodeId, QuorixError, QuorixResult, murmurhash3_x86_32};

/// Minimum supported virtual bucket count.
pub const MIN_VIRTUAL_BUCKETS: u16 = 64;
/// Maximum supported virtual bucket count.
pub const MAX_VIRTUAL_BUCKETS: u16 = 256;
/// Default virtual bucket count.
pub const DEFAULT_VIRTUAL_BUCKETS: u16 = 128;
/// Default bucket lease TTL in milliseconds.
pub const DEFAULT_LEASE_TTL_MS: u64 = 30_000;
/// Default clock-skew safety margin in milliseconds.
pub const DEFAULT_MAX_CLOCK_SKEW_MS: u64 = 5_000;

/// Validated virtual bucket scheduler configuration.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct BucketLeaseConfig {
    /// Number of virtual buckets, strictly within `64..=256`.
    pub num_buckets: u16,
    /// Lease TTL in milliseconds.
    pub lease_ttl_ms: u64,
    /// Additional clock-skew safety window in milliseconds.
    pub max_clock_skew_ms: u64,
}

impl BucketLeaseConfig {
    /// Validates and constructs a [`BucketLeaseConfig`].
    ///
    /// # Errors
    ///
    /// Returns [`QuorixError::IllegalArgument`] when `num_buckets` is outside `64..=256` or when
    /// `lease_ttl_ms` is zero.
    pub fn new(num_buckets: u16, lease_ttl_ms: u64, max_clock_skew_ms: u64) -> QuorixResult<Self> {
        if !(MIN_VIRTUAL_BUCKETS..=MAX_VIRTUAL_BUCKETS).contains(&num_buckets) {
            return Err(QuorixError::IllegalArgument {
                reason: format!(
                    "num_buckets ({num_buckets}) must be within {MIN_VIRTUAL_BUCKETS}..={MAX_VIRTUAL_BUCKETS}"
                ),
            });
        }
        if lease_ttl_ms == 0 {
            return Err(QuorixError::IllegalArgument {
                reason: "lease_ttl_ms must be greater than zero".to_owned(),
            });
        }
        Ok(Self {
            num_buckets,
            lease_ttl_ms,
            max_clock_skew_ms,
        })
    }

    /// Creates a configuration using the default TTL and clock-skew margin.
    ///
    /// # Errors
    ///
    /// Returns [`QuorixError::IllegalArgument`] when `num_buckets` is outside `64..=256`.
    pub fn with_defaults(num_buckets: u16) -> QuorixResult<Self> {
        Self::new(num_buckets, DEFAULT_LEASE_TTL_MS, DEFAULT_MAX_CLOCK_SKEW_MS)
    }

    /// Deterministically maps `job_id` to one of the configured virtual buckets.
    #[must_use]
    pub fn bucket_for_job(&self, job_id: &str) -> u16 {
        assign_job_bucket(job_id, self.num_buckets)
    }

    /// Minimum failover wait after abrupt crash detection: `lease_ttl_ms + max_clock_skew_ms`.
    #[must_use]
    pub const fn failover_delay_ms(&self) -> u64 {
        self.lease_ttl_ms.saturating_add(self.max_clock_skew_ms)
    }
}

impl Default for BucketLeaseConfig {
    fn default() -> Self {
        Self {
            num_buckets: DEFAULT_VIRTUAL_BUCKETS,
            lease_ttl_ms: DEFAULT_LEASE_TTL_MS,
            max_clock_skew_ms: DEFAULT_MAX_CLOCK_SKEW_MS,
        }
    }
}

/// Deterministically maps a job identifier to a virtual bucket:
/// `bucket_id = hash(job_id) % num_buckets`.
///
/// All cluster nodes compute the exact same bucket for a given job id.
#[must_use]
pub fn assign_job_bucket(job_id: &str, num_buckets: u16) -> u16 {
    debug_assert!(
        (MIN_VIRTUAL_BUCKETS..=MAX_VIRTUAL_BUCKETS).contains(&num_buckets),
        "num_buckets must be within 64..=256"
    );
    let hash = murmurhash3_x86_32(job_id.as_bytes(), 0) as u32;
    (hash % u32::from(num_buckets)) as u16
}

/// Computes the rendezvous (highest-random-weight) owner for a single bucket.
///
/// Each active node receives a deterministic score `hash(node_id, bucket_id)`. The highest score
/// wins with node-id lexicographic tie-breaking. Adding or removing a node only moves the buckets
/// that node newly wins or previously owned, i.e. approximately `1/N` of the bucket space.
#[must_use]
pub fn rendezvous_owner(bucket_id: u16, active_nodes: &[NodeId]) -> Option<NodeId> {
    let mut best: Option<(u64, &NodeId)> = None;
    for node in active_nodes {
        let score =
            u64::from(murmurhash3_x86_32(node.as_str().as_bytes(), u32::from(bucket_id)) as u32);
        let replace = match best {
            None => true,
            Some((best_score, best_node)) => {
                score > best_score || (score == best_score && node.as_str() < best_node.as_str())
            }
        };
        if replace {
            best = Some((score, node));
        }
    }
    best.map(|(_, node)| node.clone())
}

/// Computes the desired owner for every virtual bucket under `active_nodes`.
#[must_use]
pub fn desired_bucket_owners(num_buckets: u16, active_nodes: &[NodeId]) -> Vec<Option<NodeId>> {
    (0..num_buckets)
        .map(|bucket_id| rendezvous_owner(bucket_id, active_nodes))
        .collect()
}

/// Lease state for a single virtual bucket.
///
/// `bucket_epoch` strictly increments on every ownership transfer (`Owned -> Draining -> Owned`)
/// and on every abrupt crash takeover.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum BucketLeaseState {
    /// No node owns the bucket yet (fresh store or released after draining).
    Unassigned,
    /// A node holds an active time-bounded lease on the bucket.
    Owned {
        /// Current owning node.
        owner_node_id: NodeId,
        /// Monotonic ownership epoch.
        bucket_epoch: u64,
        /// Unix epoch milliseconds when the lease expires unless renewed.
        lease_expires_at_ms: u64,
    },
    /// Graceful ownership transfer in progress: the old owner must stop firing, drain in-flight
    /// jobs, and acknowledge the drain before the new owner may claim `Owned`.
    Draining {
        /// Node that must stop firing and acknowledge in-flight completion.
        old_owner_node_id: NodeId,
        /// Node that will take ownership after the drain ACK.
        new_owner_node_id: NodeId,
        /// Epoch of the old owner's lease being drained.
        bucket_epoch: u64,
        /// Unix epoch milliseconds when draining started.
        drain_started_at_ms: u64,
    },
}

impl BucketLeaseState {
    /// Returns the lease epoch when the bucket has been assigned at least once.
    #[must_use]
    pub fn epoch(&self) -> Option<u64> {
        match self {
            Self::Unassigned => None,
            Self::Owned { bucket_epoch, .. } | Self::Draining { bucket_epoch, .. } => {
                Some(*bucket_epoch)
            }
        }
    }

    /// Returns `true` when the bucket is actively owned by `node_id`.
    #[must_use]
    pub fn is_owned_by(&self, node_id: &NodeId) -> bool {
        matches!(
            self,
            Self::Owned { owner_node_id, .. } if owner_node_id == node_id
        )
    }
}

/// One Raft-replicated bucket lease transition.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BucketLeaseTransition {
    /// Virtual bucket that changed state.
    pub bucket_id: u16,
    /// Previous lease state.
    pub from: BucketLeaseState,
    /// New lease state.
    pub to: BucketLeaseState,
}

/// Replicated store abstraction for virtual bucket leases.
///
/// Implementations model an OpenRaft metadata state-machine map: each successful
/// [`Self::compare_and_swap`] corresponds to one replicated log apply entry, while
/// [`Self::bootstrap`] installs the initial lease map in a single bulk snapshot/log entry.
pub trait BucketLeaseStore: Send + Sync {
    /// Configured number of virtual buckets.
    fn bucket_count(&self) -> u16;

    /// Returns the current state for `bucket_id` (`Unassigned` when out of range).
    fn get(&self, bucket_id: u16) -> BucketLeaseState;

    /// Returns a snapshot of all bucket lease states ordered by bucket id.
    fn snapshot(&self) -> Vec<BucketLeaseState>;

    /// Atomically transitions `bucket_id` from `expected` to `new_state`.
    ///
    /// Returns `true` when the transition was applied and counted as one Raft lease update.
    fn compare_and_swap(
        &self,
        bucket_id: u16,
        expected: &BucketLeaseState,
        new_state: BucketLeaseState,
    ) -> bool;

    /// Installs the initial lease map in one bulk Raft update.
    ///
    /// Only succeeds when all buckets are currently [`BucketLeaseState::Unassigned`] and the
    /// supplied state vector length matches [`Self::bucket_count`].
    fn bootstrap(&self, states: Vec<BucketLeaseState>) -> bool;

    /// Total number of replicated lease updates applied (bootstrap counts as one bulk update).
    fn raft_lease_updates(&self) -> u64;
}

/// In-memory, thread-safe OpenRaft-compatible implementation of [`BucketLeaseStore`].
#[derive(Debug)]
pub struct InMemoryBucketLeaseStore {
    config: BucketLeaseConfig,
    states: Mutex<Vec<BucketLeaseState>>,
    raft_lease_updates: AtomicU64,
}

/// Alias documenting use as an OpenRaft metadata-store-compatible bucket lease store.
pub type OpenRaftBucketLeaseStore = InMemoryBucketLeaseStore;

impl InMemoryBucketLeaseStore {
    /// Creates a store for `config` with every bucket [`BucketLeaseState::Unassigned`].
    #[must_use]
    pub fn new(config: BucketLeaseConfig) -> Self {
        Self {
            config,
            states: Mutex::new(vec![
                BucketLeaseState::Unassigned;
                usize::from(config.num_buckets)
            ]),
            raft_lease_updates: AtomicU64::new(0),
        }
    }

    /// Returns the validated lease configuration.
    #[must_use]
    pub fn config(&self) -> BucketLeaseConfig {
        self.config
    }
}

impl BucketLeaseStore for InMemoryBucketLeaseStore {
    fn bucket_count(&self) -> u16 {
        self.config.num_buckets
    }

    fn get(&self, bucket_id: u16) -> BucketLeaseState {
        if bucket_id >= self.config.num_buckets {
            return BucketLeaseState::Unassigned;
        }
        let states = self
            .states
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        states[usize::from(bucket_id)].clone()
    }

    fn snapshot(&self) -> Vec<BucketLeaseState> {
        let states = self
            .states
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        states.clone()
    }

    fn compare_and_swap(
        &self,
        bucket_id: u16,
        expected: &BucketLeaseState,
        new_state: BucketLeaseState,
    ) -> bool {
        if bucket_id >= self.config.num_buckets {
            return false;
        }
        let mut states = self
            .states
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let slot = &mut states[usize::from(bucket_id)];
        if slot != expected {
            return false;
        }
        *slot = new_state;
        drop(states);
        self.raft_lease_updates.fetch_add(1, Ordering::SeqCst);
        true
    }

    fn bootstrap(&self, new_states: Vec<BucketLeaseState>) -> bool {
        if new_states.len() != usize::from(self.config.num_buckets) {
            return false;
        }
        let mut states = self
            .states
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if states
            .iter()
            .any(|state| !matches!(state, BucketLeaseState::Unassigned))
        {
            return false;
        }
        *states = new_states;
        drop(states);
        self.raft_lease_updates.fetch_add(1, Ordering::SeqCst);
        true
    }

    fn raft_lease_updates(&self) -> u64 {
        self.raft_lease_updates.load(Ordering::SeqCst)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn node(id: &str) -> NodeId {
        NodeId::new(id).expect("valid node id")
    }

    #[test]
    fn bucket_count_is_strictly_validated() {
        assert!(BucketLeaseConfig::new(63, 1_000, 100).is_err());
        assert!(BucketLeaseConfig::new(257, 1_000, 100).is_err());
        assert!(BucketLeaseConfig::new(0, 1_000, 100).is_err());
        assert!(BucketLeaseConfig::new(64, 0, 100).is_err());
        assert!(BucketLeaseConfig::new(64, 1_000, 100).is_ok());
        assert!(BucketLeaseConfig::new(256, 1_000, 100).is_ok());
        assert_eq!(BucketLeaseConfig::default().num_buckets, 128);
    }

    #[test]
    fn job_assignment_is_deterministic_and_in_range() {
        for buckets in [64u16, 128, 256] {
            for i in 0..1_000 {
                let id = format!("job-{i}");
                let a = assign_job_bucket(&id, buckets);
                let b = assign_job_bucket(&id, buckets);
                assert_eq!(a, b);
                assert!(a < buckets);
            }
        }
    }

    #[test]
    fn rendezvous_moves_minimal_fraction_of_buckets() {
        let nodes4: Vec<NodeId> = (1..=4).map(|i| node(&format!("n{i}"))).collect();
        let mut nodes5 = nodes4.clone();
        nodes5.push(node("n5"));
        let before = desired_bucket_owners(256, &nodes4);
        let after = desired_bucket_owners(256, &nodes5);
        let moved = before.iter().zip(&after).filter(|(a, b)| a != b).count();
        // Adding a fifth node moves roughly 256/5 buckets; allow comfortable statistical slack.
        assert!(moved > 0 && moved <= 256);
        assert!(moved <= 100, "moved too many buckets: {moved}");
    }

    #[test]
    fn in_memory_store_cas_and_bootstrap_accounting() {
        let config = BucketLeaseConfig::new(64, 1_000, 50).expect("valid config");
        let store = InMemoryBucketLeaseStore::new(config);
        let n1 = node("n1");
        let initial = vec![
            BucketLeaseState::Owned {
                owner_node_id: n1.clone(),
                bucket_epoch: 1,
                lease_expires_at_ms: 1_000,
            };
            64
        ];
        assert!(store.bootstrap(initial.clone()));
        assert!(!store.bootstrap(initial.clone()));
        assert_eq!(store.raft_lease_updates(), 1);

        let owned = store.get(0);
        let draining = BucketLeaseState::Draining {
            old_owner_node_id: n1.clone(),
            new_owner_node_id: node("n2"),
            bucket_epoch: 1,
            drain_started_at_ms: 1_100,
        };
        assert!(store.compare_and_swap(0, &owned, draining.clone()));
        assert!(!store.compare_and_swap(0, &owned, draining));
        assert_eq!(store.raft_lease_updates(), 2);
    }
}
