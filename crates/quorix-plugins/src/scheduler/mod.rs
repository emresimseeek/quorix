//! High-scale distributed plugin job scheduler backed by `64..=256` virtual bucket leases,
//! graceful `Draining -> Owned` handoff, abrupt crash failover, and mandatory CAS fencing.

#![deny(unsafe_code)]

pub mod bucket_lease;
pub mod cas_fence;
pub mod coordinator;

use std::collections::{BTreeMap, HashMap};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, RwLock};

use quorix_common::{NodeId, QuorixClock, QuorixError, QuorixResult};

pub use bucket_lease::{
    BucketLeaseConfig, BucketLeaseState, BucketLeaseStore, BucketLeaseTransition,
    DEFAULT_LEASE_TTL_MS, DEFAULT_MAX_CLOCK_SKEW_MS, DEFAULT_VIRTUAL_BUCKETS,
    InMemoryBucketLeaseStore, MAX_VIRTUAL_BUCKETS, MIN_VIRTUAL_BUCKETS, OpenRaftBucketLeaseStore,
    assign_job_bucket, desired_bucket_owners, rendezvous_owner,
};
pub use cas_fence::{
    FenceRejected, InMemoryJobLockStore, JobLockStore, SlotFenceGuard, SlotLockRecord,
};
pub use coordinator::{
    BucketCoordinator, CrashFailoverError, DrainAckError, DrainOutcome, InFlightGuard,
    InFlightTracker, RebalanceOutcome, ShutdownOutcome,
};

/// Registered scheduled job specification.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct JobSpec {
    /// Stable unique job identifier.
    pub job_id: String,
    /// Owning plugin identifier.
    pub plugin: String,
    /// Execution interval in milliseconds (`> 0`).
    pub interval_ms: u64,
    /// Whether the job is enabled for scheduling.
    pub enabled: bool,
    /// Deterministic jitter window in milliseconds applied within each interval.
    pub jitter_ms: u64,
}

impl JobSpec {
    /// Creates an enabled job with zero jitter.
    #[must_use]
    pub fn new(job_id: impl Into<String>, plugin: impl Into<String>, interval_ms: u64) -> Self {
        Self {
            job_id: job_id.into(),
            plugin: plugin.into(),
            interval_ms,
            enabled: true,
            jitter_ms: 0,
        }
    }
}

/// Side-effecting job executor callback invoked only after the mandatory CAS fence succeeds.
pub trait JobExecutor: Send + Sync {
    /// Executes one scheduled slot of `job`.
    fn execute(&self, job: &JobSpec, scheduled_slot_ms: u64);
}

impl<F> JobExecutor for F
where
    F: Fn(&JobSpec, u64) + Send + Sync,
{
    fn execute(&self, job: &JobSpec, scheduled_slot_ms: u64) {
        self(job, scheduled_slot_ms);
    }
}

/// Result of attempting to execute one scheduled job slot.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum SlotAttemptOutcome {
    /// CAS fence succeeded and the executor ran exactly once.
    Executed(SlotFenceGuard),
    /// CAS fence rejected the attempt before any side effect.
    Blocked(FenceRejected),
    /// The job is unknown to this scheduler.
    UnknownJob,
    /// The owning node does not currently hold a valid bucket lease.
    SkippedNotOwned,
}

/// Summary of one scheduler tick.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct TickReport {
    /// Timestamp (milliseconds) used for the tick.
    pub now_ms: u64,
    /// Number of buckets actively owned by this node during the tick.
    pub buckets_owned: usize,
    /// Number of ownership-eligible jobs evaluated.
    pub jobs_considered: usize,
    /// Number of job slots executed.
    pub executed: usize,
    /// Number of attempts blocked by duplicate slot fences.
    pub blocked_duplicate: usize,
    /// Number of attempts blocked by stale bucket epochs.
    pub blocked_stale_epoch: usize,
    /// Number of jobs skipped because their bucket was not owned by this node.
    pub skipped_not_owned: usize,
}

/// Cluster-wide and per-node scheduler telemetry.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct SchedulerStats {
    /// Number of jobs registered on this scheduler.
    pub jobs_registered: usize,
    /// Replicated bucket lease updates observed in the shared lease store.
    pub raft_lease_updates: u64,
    /// Total job slots successfully executed by this scheduler.
    pub slots_executed: u64,
    /// Total duplicate-slot fence rejections observed by this scheduler.
    pub duplicate_fences_blocked: u64,
    /// Total stale-epoch fence rejections observed by this scheduler.
    pub stale_epoch_fences_blocked: u64,
    /// Graceful drains acknowledged by this scheduler's coordinator.
    pub graceful_drains_completed: u64,
    /// Abrupt crash failovers completed by this scheduler's coordinator.
    pub crash_failovers_completed: u64,
}

#[derive(Default)]
struct JobRegistry {
    by_bucket: BTreeMap<u16, Vec<Arc<JobSpec>>>,
    bucket_by_job: HashMap<String, u16>,
}

impl JobRegistry {
    fn find_job(&self, job_id: &str) -> Option<Arc<JobSpec>> {
        let bucket = *self.bucket_by_job.get(job_id)?;
        self.by_bucket
            .get(&bucket)?
            .iter()
            .find(|job| job.job_id == job_id)
            .cloned()
    }
}

/// Distributed job scheduler executing only buckets actively owned by its local node and gating
/// every job slot behind a mandatory CAS fence.
pub struct DistributedJobScheduler {
    coordinator: Arc<BucketCoordinator>,
    config: BucketLeaseConfig,
    clock: Arc<dyn QuorixClock>,
    lease_store: Arc<dyn BucketLeaseStore>,
    lock_store: Arc<dyn JobLockStore>,
    executor: Arc<dyn JobExecutor>,
    jobs: RwLock<JobRegistry>,
    last_attempted_slot: Mutex<HashMap<String, u64>>,
    slots_executed: AtomicU64,
    duplicate_fences_blocked: AtomicU64,
    stale_epoch_fences_blocked: AtomicU64,
}

impl std::fmt::Debug for DistributedJobScheduler {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("DistributedJobScheduler")
            .field("node_id", self.coordinator.node_id())
            .field("config", &self.config)
            .finish()
    }
}

impl DistributedJobScheduler {
    /// Creates a scheduler for `node_id` backed by shared lease store, job-lock store, and clock.
    ///
    /// `lease_store.bucket_count()` should match `config.num_buckets`.
    #[must_use]
    pub fn new(
        node_id: NodeId,
        config: BucketLeaseConfig,
        clock: Arc<dyn QuorixClock>,
        lease_store: Arc<dyn BucketLeaseStore>,
        lock_store: Arc<dyn JobLockStore>,
        executor: Arc<dyn JobExecutor>,
    ) -> Self {
        let coordinator = Arc::new(BucketCoordinator::new(
            node_id,
            config,
            Arc::clone(&clock),
            Arc::clone(&lease_store),
        ));
        Self {
            coordinator,
            config,
            clock,
            lease_store,
            lock_store,
            executor,
            jobs: RwLock::new(JobRegistry::default()),
            last_attempted_slot: Mutex::new(HashMap::new()),
            slots_executed: AtomicU64::new(0),
            duplicate_fences_blocked: AtomicU64::new(0),
            stale_epoch_fences_blocked: AtomicU64::new(0),
        }
    }

    /// Returns the local node id.
    #[must_use]
    pub fn node_id(&self) -> &NodeId {
        self.coordinator.node_id()
    }

    /// Returns the bucket lease configuration.
    #[must_use]
    pub fn config(&self) -> BucketLeaseConfig {
        self.config
    }

    /// Returns the underlying bucket coordinator.
    #[must_use]
    pub fn coordinator(&self) -> &BucketCoordinator {
        &self.coordinator
    }

    /// Returns the shared bucket lease store.
    #[must_use]
    pub fn lease_store(&self) -> Arc<dyn BucketLeaseStore> {
        self.coordinator.lease_store()
    }

    /// Returns the job lock store.
    #[must_use]
    pub fn lock_store(&self) -> Arc<dyn JobLockStore> {
        Arc::clone(&self.lock_store)
    }

    /// Registers a scheduled job and returns its deterministic virtual bucket id.
    ///
    /// # Errors
    ///
    /// Returns [`QuorixError::IllegalArgument`] when the job id/plugin is empty, `interval_ms` is
    /// zero, or a job with the same id is already registered.
    pub fn register_job(&self, spec: JobSpec) -> QuorixResult<u16> {
        if spec.job_id.trim().is_empty() {
            return Err(QuorixError::IllegalArgument {
                reason: "job_id cannot be empty or whitespace-only".to_owned(),
            });
        }
        if spec.plugin.trim().is_empty() {
            return Err(QuorixError::IllegalArgument {
                reason: format!("job `{}` must specify a plugin", spec.job_id),
            });
        }
        if spec.interval_ms == 0 {
            return Err(QuorixError::IllegalArgument {
                reason: format!(
                    "job `{}` interval_ms must be greater than zero",
                    spec.job_id
                ),
            });
        }
        let bucket_id = assign_job_bucket(&spec.job_id, self.config.num_buckets);
        let mut jobs = self
            .jobs
            .write()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if jobs.bucket_by_job.contains_key(&spec.job_id) {
            return Err(QuorixError::IllegalArgument {
                reason: format!("job `{}` is already registered", spec.job_id),
            });
        }
        jobs.bucket_by_job.insert(spec.job_id.clone(), bucket_id);
        jobs.by_bucket
            .entry(bucket_id)
            .or_default()
            .push(Arc::new(spec));
        Ok(bucket_id)
    }

    /// Returns the virtual bucket for `job_id` when registered.
    #[must_use]
    pub fn job_bucket(&self, job_id: &str) -> Option<u16> {
        let jobs = self
            .jobs
            .read()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        jobs.bucket_by_job.get(job_id).copied()
    }

    /// Returns all jobs registered in `bucket_id`.
    #[must_use]
    pub fn jobs_in_bucket(&self, bucket_id: u16) -> Vec<JobSpec> {
        let jobs = self
            .jobs
            .read()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        jobs.by_bucket
            .get(&bucket_id)
            .map(|specs| specs.iter().map(|spec| (**spec).clone()).collect())
            .unwrap_or_default()
    }

    /// Returns current scheduler telemetry.
    #[must_use]
    pub fn stats(&self) -> SchedulerStats {
        let jobs_registered = self
            .jobs
            .read()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .bucket_by_job
            .len();
        SchedulerStats {
            jobs_registered,
            raft_lease_updates: self.lease_store.raft_lease_updates(),
            slots_executed: self.slots_executed.load(Ordering::SeqCst),
            duplicate_fences_blocked: self.duplicate_fences_blocked.load(Ordering::SeqCst),
            stale_epoch_fences_blocked: self.stale_epoch_fences_blocked.load(Ordering::SeqCst),
            graceful_drains_completed: self.coordinator.graceful_drains_completed(),
            crash_failovers_completed: self.coordinator.crash_failovers_completed(),
        }
    }

    /// Returns a bucket's current lease state.
    #[must_use]
    pub fn bucket_state(&self, bucket_id: u16) -> BucketLeaseState {
        self.lease_store.get(bucket_id)
    }

    /// Executes a job slot through the mandatory CAS fence using `bucket_epoch` and runs the
    /// executor callback only when the fence is acquired.
    ///
    /// This method intentionally bypasses the local lease-ownership check so partitioned zombie
    /// nodes can be tested against the CAS fence; normal scheduling uses [`Self::execute_slot`]
    /// and [`Self::tick_at`].
    #[must_use]
    pub fn attempt_slot_execution(
        &self,
        job_id: &str,
        scheduled_slot_ms: u64,
        bucket_epoch: u64,
    ) -> SlotAttemptOutcome {
        let job = {
            let jobs = self
                .jobs
                .read()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            jobs.find_job(job_id)
        };
        let Some(job) = job else {
            return SlotAttemptOutcome::UnknownJob;
        };
        self.attempt_with_spec(&job, scheduled_slot_ms, bucket_epoch)
    }

    fn attempt_with_spec(
        &self,
        job: &Arc<JobSpec>,
        scheduled_slot_ms: u64,
        bucket_epoch: u64,
    ) -> SlotAttemptOutcome {
        let bucket_id = assign_job_bucket(&job.job_id, self.config.num_buckets);
        match self.lock_store.try_acquire_slot(
            &job.job_id,
            scheduled_slot_ms,
            self.coordinator.node_id(),
            bucket_epoch,
        ) {
            Ok(guard) => {
                let _in_flight = self.coordinator.in_flight_tracker().enter(bucket_id);
                self.executor.execute(job, scheduled_slot_ms);
                self.slots_executed.fetch_add(1, Ordering::SeqCst);
                SlotAttemptOutcome::Executed(guard)
            }
            Err(rejected @ FenceRejected::AlreadyExecuted { .. }) => {
                self.duplicate_fences_blocked.fetch_add(1, Ordering::SeqCst);
                SlotAttemptOutcome::Blocked(rejected)
            }
            Err(rejected @ FenceRejected::StaleEpoch { .. }) => {
                self.stale_epoch_fences_blocked
                    .fetch_add(1, Ordering::SeqCst);
                SlotAttemptOutcome::Blocked(rejected)
            }
        }
    }

    /// Attempts to execute `scheduled_slot_ms` for `job_id` if this node currently owns the job's
    /// bucket with an unexpired lease, gated by the mandatory CAS fence.
    #[must_use]
    pub fn execute_slot(&self, job_id: &str, scheduled_slot_ms: u64) -> SlotAttemptOutcome {
        let job = {
            let jobs = self
                .jobs
                .read()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            jobs.find_job(job_id)
        };
        let Some(job) = job else {
            return SlotAttemptOutcome::UnknownJob;
        };
        let bucket_id = assign_job_bucket(&job.job_id, self.config.num_buckets);
        let now_ms = self.clock.now_unix_ms();
        let Some(bucket_epoch) = self.coordinator.owned_epoch_at(bucket_id, now_ms) else {
            return SlotAttemptOutcome::SkippedNotOwned;
        };
        self.attempt_with_spec(&job, scheduled_slot_ms, bucket_epoch)
    }

    /// Runs one tick at the current clock timestamp.
    #[must_use]
    pub fn tick(&self) -> TickReport {
        self.tick_at(self.clock.now_unix_ms())
    }

    /// Runs one tick at `now_ms`, firing due slots only for buckets currently `Owned` by this node.
    #[must_use]
    pub fn tick_at(&self, now_ms: u64) -> TickReport {
        let owned_jobs: Vec<(u16, u64, Vec<Arc<JobSpec>>)> = {
            let jobs = self
                .jobs
                .read()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            let mut buckets = Vec::new();
            for (&bucket_id, specs) in &jobs.by_bucket {
                if let Some(epoch) = self.coordinator.owned_epoch_at(bucket_id, now_ms) {
                    buckets.push((bucket_id, epoch, specs.clone()));
                }
            }
            buckets
        };

        let mut report = TickReport {
            now_ms,
            buckets_owned: owned_jobs.len(),
            ..TickReport::default()
        };
        let total_jobs = self
            .jobs
            .read()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .bucket_by_job
            .len();
        let owned_job_count: usize = owned_jobs.iter().map(|(_, _, specs)| specs.len()).sum();
        report.skipped_not_owned = total_jobs.saturating_sub(owned_job_count);

        for (_, bucket_epoch, specs) in owned_jobs {
            for job in &specs {
                if !job.enabled {
                    continue;
                }
                let Some((slot_ms, fire_at_ms)) = job_slot_and_fire_time(job, now_ms) else {
                    continue;
                };
                if now_ms < fire_at_ms {
                    continue;
                }
                {
                    let mut last_slots = self
                        .last_attempted_slot
                        .lock()
                        .unwrap_or_else(std::sync::PoisonError::into_inner);
                    if last_slots
                        .get(&job.job_id)
                        .is_some_and(|previous| *previous >= slot_ms)
                    {
                        continue;
                    }
                    last_slots.insert(job.job_id.clone(), slot_ms);
                }
                report.jobs_considered += 1;
                match self.attempt_with_spec(job, slot_ms, bucket_epoch) {
                    SlotAttemptOutcome::Executed(_) => report.executed += 1,
                    SlotAttemptOutcome::Blocked(FenceRejected::AlreadyExecuted { .. }) => {
                        report.blocked_duplicate += 1;
                    }
                    SlotAttemptOutcome::Blocked(FenceRejected::StaleEpoch { .. }) => {
                        report.blocked_stale_epoch += 1;
                    }
                    SlotAttemptOutcome::SkippedNotOwned | SlotAttemptOutcome::UnknownJob => {}
                }
            }
        }
        report
    }

    /// Reconciles virtual bucket ownership against `active_nodes` via rendezvous hashing.
    ///
    /// # Errors
    ///
    /// Returns [`QuorixError::IllegalArgument`] when `active_nodes` is empty.
    pub fn reconcile_membership(&self, active_nodes: &[NodeId]) -> QuorixResult<RebalanceOutcome> {
        self.coordinator.reconcile_membership(active_nodes)
    }

    /// Initiates graceful drain of one owned bucket toward `new_owner`.
    pub fn initiate_graceful_drain(&self, bucket_id: u16, new_owner: &NodeId) -> bool {
        self.coordinator
            .initiate_graceful_drain(bucket_id, new_owner)
    }

    /// Waits for in-flight work and acknowledges all buckets draining from this node.
    #[must_use]
    pub fn process_draining_buckets(&self) -> DrainOutcome {
        self.coordinator.process_draining_buckets()
    }

    /// Acknowledges a drained bucket after in-flight work completes.
    ///
    /// # Errors
    ///
    /// Returns [`DrainAckError`] when the drain cannot be acknowledged.
    pub fn ack_drain(
        &self,
        bucket_id: u16,
        old_owner: &NodeId,
        bucket_epoch: u64,
    ) -> Result<BucketLeaseState, DrainAckError> {
        self.coordinator
            .ack_drain(bucket_id, old_owner, bucket_epoch)
    }

    /// Graceful `SIGTERM` shutdown: drains all owned buckets, acknowledges every drain, and
    /// releases all leases before returning.
    #[must_use]
    pub fn graceful_shutdown(&self, remaining_active_nodes: &[NodeId]) -> ShutdownOutcome {
        self.coordinator.graceful_shutdown(remaining_active_nodes)
    }

    /// Marks a node unavailable/crashed at the current clock time.
    pub fn mark_node_unavailable(&self, node_id: &NodeId) {
        self.coordinator.mark_node_unavailable(node_id);
    }

    /// Earliest timestamp at which an unavailable node's buckets may be taken over.
    #[must_use]
    pub fn failover_eligible_at_ms(&self, node_id: &NodeId) -> Option<u64> {
        self.coordinator.failover_eligible_at_ms(node_id)
    }

    /// Attempts abrupt crash takeover of `bucket_id` after the mandatory TTL + clock-skew window.
    ///
    /// # Errors
    ///
    /// Returns [`CrashFailoverError`] when takeover is not yet permitted or loses a CAS race.
    pub fn try_claim_crashed_bucket(
        &self,
        bucket_id: u16,
    ) -> Result<BucketLeaseState, CrashFailoverError> {
        self.coordinator.try_claim_crashed_bucket(bucket_id)
    }
}

fn job_slot_and_fire_time(job: &JobSpec, now_ms: u64) -> Option<(u64, u64)> {
    if !job.enabled || job.interval_ms == 0 {
        return None;
    }
    let slot_ms = (now_ms / job.interval_ms) * job.interval_ms;
    let max_jitter = job.jitter_ms.min(job.interval_ms.saturating_sub(1));
    let jitter_ms = if max_jitter == 0 {
        0
    } else {
        u64::from(quorix_common::murmurhash3_x86_32(job.job_id.as_bytes(), 1) as u32)
            % (max_jitter + 1)
    };
    Some((slot_ms, slot_ms.saturating_add(jitter_ms)))
}
