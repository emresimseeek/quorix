//! Mandatory pre-side-effect CAS fencing for scheduled job slots.
//!
//! Models the job-lock system index with `op_type=create` / `if_seq_no` compare-and-swap
//! semantics: every `(job_id, scheduled_slot_ms)` slot can be acquired at most once, and a node
//! presenting a stale `bucket_epoch` is rejected before any side-effecting executor callback runs.

#![deny(unsafe_code)]

use std::collections::HashMap;
use std::fmt;
use std::sync::{Arc, Mutex};

use quorix_common::{NodeId, QuorixClock, SystemClock};

/// Immutable record persisted for an acquired `(job_id, scheduled_slot_ms)` slot.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SlotLockRecord {
    /// Node that won the CAS fence for this slot.
    pub owner_node_id: NodeId,
    /// Bucket epoch asserted when acquiring the slot.
    pub bucket_epoch: u64,
    /// Sequential version (`if_seq_no` analogue) assigned by the lock store.
    pub seq_no: u64,
    /// Unix epoch milliseconds when the slot was acquired.
    pub executed_at_ms: u64,
}

/// Guard returned when a scheduled slot has been exclusively fenced for execution.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SlotFenceGuard {
    /// Scheduled job identifier.
    pub job_id: String,
    /// Slot timestamp (milliseconds) that was fenced.
    pub scheduled_slot_ms: u64,
    /// Node that acquired the slot fence.
    pub owner_node_id: NodeId,
    /// Bucket epoch asserted when acquiring the slot fence.
    pub bucket_epoch: u64,
    /// Sequential version assigned by the lock store.
    pub seq_no: u64,
    /// Unix epoch milliseconds when the slot was acquired.
    pub executed_at_ms: u64,
}

impl SlotFenceGuard {
    /// Returns the persisted lock record represented by this guard.
    #[must_use]
    pub fn record(&self) -> SlotLockRecord {
        SlotLockRecord {
            owner_node_id: self.owner_node_id.clone(),
            bucket_epoch: self.bucket_epoch,
            seq_no: self.seq_no,
            executed_at_ms: self.executed_at_ms,
        }
    }
}

/// Reason a CAS slot fence acquisition was rejected.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum FenceRejected {
    /// The `(job_id, scheduled_slot_ms)` slot was already fenced and executed.
    AlreadyExecuted {
        /// Scheduled job identifier.
        job_id: String,
        /// Slot timestamp (milliseconds) that was already executed.
        scheduled_slot_ms: u64,
        /// Node that originally executed the slot.
        existing_owner_node_id: NodeId,
        /// Bucket epoch of the original execution.
        existing_bucket_epoch: u64,
    },
    /// The asserted `bucket_epoch` is older than the maximum epoch already fenced for this job.
    StaleEpoch {
        /// Scheduled job identifier.
        job_id: String,
        /// Epoch presented by the caller.
        attempted_epoch: u64,
        /// Highest epoch previously observed for this job.
        stored_max_epoch: u64,
    },
}

impl fmt::Display for FenceRejected {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::AlreadyExecuted {
                job_id,
                scheduled_slot_ms,
                existing_owner_node_id,
                existing_bucket_epoch,
            } => write!(
                f,
                "slot ({job_id}, {scheduled_slot_ms}) already executed by {existing_owner_node_id} at epoch {existing_bucket_epoch}"
            ),
            Self::StaleEpoch {
                job_id,
                attempted_epoch,
                stored_max_epoch,
            } => write!(
                f,
                "stale bucket epoch {attempted_epoch} for job {job_id}; stored max epoch is {stored_max_epoch}"
            ),
        }
    }
}

impl std::error::Error for FenceRejected {}

/// CAS-fenced job-lock store preventing duplicate side effects across lease races.
pub trait JobLockStore: Send + Sync {
    /// Attempts to exclusively acquire `(job_id, scheduled_slot_ms)` for `owner_node_id`.
    ///
    /// # Errors
    ///
    /// Returns [`FenceRejected::AlreadyExecuted`] when the slot already exists, or
    /// [`FenceRejected::StaleEpoch`] when `bucket_epoch` is older than the highest epoch fenced
    /// for `job_id`.
    fn try_acquire_slot(
        &self,
        job_id: &str,
        scheduled_slot_ms: u64,
        owner_node_id: &NodeId,
        bucket_epoch: u64,
    ) -> Result<SlotFenceGuard, FenceRejected>;

    /// Returns the persisted record for `(job_id, scheduled_slot_ms)` when present.
    fn get_slot(&self, job_id: &str, scheduled_slot_ms: u64) -> Option<SlotLockRecord>;

    /// Returns the highest bucket epoch fenced for `job_id`.
    fn max_epoch_for_job(&self, job_id: &str) -> Option<u64>;

    /// Total number of recorded job-slot executions across all jobs.
    fn recorded_slots(&self) -> usize;
}

struct JobLockEntry {
    max_epoch: u64,
    next_seq_no: u64,
    slots: HashMap<u64, SlotLockRecord>,
}

/// In-memory, thread-safe [`JobLockStore`] modeling the OpenSearch job-lock system index.
#[derive(Clone)]
pub struct InMemoryJobLockStore {
    clock: Arc<dyn QuorixClock>,
    jobs: Arc<Mutex<HashMap<String, JobLockEntry>>>,
}

impl fmt::Debug for InMemoryJobLockStore {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("InMemoryJobLockStore")
            .field("recorded_slots", &self.recorded_slots())
            .finish()
    }
}

impl InMemoryJobLockStore {
    /// Creates an empty job-lock store using `clock` for `executed_at_ms` timestamps.
    #[must_use]
    pub fn new(clock: Arc<dyn QuorixClock>) -> Self {
        Self {
            clock,
            jobs: Arc::new(Mutex::new(HashMap::new())),
        }
    }
}

impl Default for InMemoryJobLockStore {
    fn default() -> Self {
        Self::new(Arc::new(SystemClock::new()))
    }
}

impl JobLockStore for InMemoryJobLockStore {
    fn try_acquire_slot(
        &self,
        job_id: &str,
        scheduled_slot_ms: u64,
        owner_node_id: &NodeId,
        bucket_epoch: u64,
    ) -> Result<SlotFenceGuard, FenceRejected> {
        let mut jobs = self
            .jobs
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);

        if let Some(entry) = jobs.get(job_id) {
            if let Some(existing) = entry.slots.get(&scheduled_slot_ms) {
                return Err(FenceRejected::AlreadyExecuted {
                    job_id: job_id.to_owned(),
                    scheduled_slot_ms,
                    existing_owner_node_id: existing.owner_node_id.clone(),
                    existing_bucket_epoch: existing.bucket_epoch,
                });
            }
            if bucket_epoch < entry.max_epoch {
                return Err(FenceRejected::StaleEpoch {
                    job_id: job_id.to_owned(),
                    attempted_epoch: bucket_epoch,
                    stored_max_epoch: entry.max_epoch,
                });
            }
        }

        let executed_at_ms = self.clock.now_unix_ms();
        let entry = jobs
            .entry(job_id.to_owned())
            .or_insert_with(|| JobLockEntry {
                max_epoch: 0,
                next_seq_no: 0,
                slots: HashMap::new(),
            });
        entry.next_seq_no = entry.next_seq_no.saturating_add(1);
        let seq_no = entry.next_seq_no;
        entry.max_epoch = entry.max_epoch.max(bucket_epoch);
        let record = SlotLockRecord {
            owner_node_id: owner_node_id.clone(),
            bucket_epoch,
            seq_no,
            executed_at_ms,
        };
        entry.slots.insert(scheduled_slot_ms, record);

        Ok(SlotFenceGuard {
            job_id: job_id.to_owned(),
            scheduled_slot_ms,
            owner_node_id: owner_node_id.clone(),
            bucket_epoch,
            seq_no,
            executed_at_ms,
        })
    }

    fn get_slot(&self, job_id: &str, scheduled_slot_ms: u64) -> Option<SlotLockRecord> {
        let jobs = self
            .jobs
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        jobs.get(job_id)
            .and_then(|entry| entry.slots.get(&scheduled_slot_ms))
            .cloned()
    }

    fn max_epoch_for_job(&self, job_id: &str) -> Option<u64> {
        let jobs = self
            .jobs
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        jobs.get(job_id).map(|entry| entry.max_epoch)
    }

    fn recorded_slots(&self) -> usize {
        let jobs = self
            .jobs
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        jobs.values().map(|entry| entry.slots.len()).sum()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use quorix_common::SimClock;

    fn node(id: &str) -> NodeId {
        NodeId::new(id).expect("valid node id")
    }

    #[test]
    fn duplicate_slot_and_stale_epoch_are_rejected() {
        let clock = Arc::new(SimClock::new(1_700_000_000_000));
        let store = InMemoryJobLockStore::new(clock);
        let n1 = node("n1");
        let n2 = node("n2");

        let guard = store
            .try_acquire_slot("job-a", 1_000, &n1, 1)
            .expect("first acquisition succeeds");
        assert_eq!(guard.seq_no, 1);
        assert_eq!(guard.executed_at_ms, 1_700_000_000_000);

        let duplicate = store
            .try_acquire_slot("job-a", 1_000, &n2, 2)
            .expect_err("duplicate slot rejected");
        assert!(matches!(
            duplicate,
            FenceRejected::AlreadyExecuted {
                scheduled_slot_ms: 1_000,
                ..
            }
        ));

        let stale = store
            .try_acquire_slot("job-a", 2_000, &n1, 0)
            .expect_err("stale epoch rejected");
        assert!(matches!(
            stale,
            FenceRejected::StaleEpoch {
                attempted_epoch: 0,
                stored_max_epoch: 1,
                ..
            }
        ));

        let newer = store
            .try_acquire_slot("job-a", 2_000, &n2, 2)
            .expect("newer epoch succeeds");
        assert_eq!(newer.seq_no, 2);
        assert_eq!(store.max_epoch_for_job("job-a"), Some(2));
        assert_eq!(store.recorded_slots(), 2);
        assert_eq!(
            store
                .get_slot("job-a", 2_000)
                .expect("slot exists")
                .owner_node_id,
            n2
        );
    }
}
