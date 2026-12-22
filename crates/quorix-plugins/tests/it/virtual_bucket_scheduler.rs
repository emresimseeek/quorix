//! Integration tests for virtual bucket scheduler, graceful handoff, crash failover,
//! and mandatory CAS fencing.

use std::collections::HashMap;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::thread;
use std::time::{Duration, Instant};

use quorix_common::{NodeId, QuorixClock, SimClock};
use quorix_plugins::scheduler::{
    BucketLeaseConfig, BucketLeaseState, BucketLeaseStore, CrashFailoverError,
    DistributedJobScheduler, DrainAckError, FenceRejected, InMemoryBucketLeaseStore,
    InMemoryJobLockStore, JobExecutor, JobLockStore, JobSpec, SlotAttemptOutcome,
};

fn node(id: &str) -> NodeId {
    NodeId::new(id).expect("valid node id")
}

fn lock<T>(mutex: &Mutex<T>) -> std::sync::MutexGuard<'_, T> {
    mutex
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
}

fn wait_until(mut predicate: impl FnMut() -> bool) {
    let deadline = Instant::now() + Duration::from_secs(30);
    while !predicate() {
        assert!(
            Instant::now() < deadline,
            "condition was not met within timeout"
        );
        thread::sleep(Duration::from_millis(1));
    }
}

#[derive(Default)]
struct RecordingExecutor {
    counts: Mutex<HashMap<(String, u64), usize>>,
    total: AtomicU64,
}

impl RecordingExecutor {
    fn new() -> Arc<Self> {
        Arc::new(Self::default())
    }

    fn total(&self) -> u64 {
        self.total.load(Ordering::SeqCst)
    }

    fn count(&self, job_id: &str, slot_ms: u64) -> usize {
        lock(&self.counts)
            .get(&(job_id.to_owned(), slot_ms))
            .copied()
            .unwrap_or(0)
    }

    fn duplicate_keys(&self) -> usize {
        lock(&self.counts)
            .values()
            .filter(|&&count| count > 1)
            .count()
    }

    fn distinct_keys(&self) -> usize {
        lock(&self.counts).len()
    }
}

impl JobExecutor for RecordingExecutor {
    fn execute(&self, job: &JobSpec, scheduled_slot_ms: u64) {
        self.total.fetch_add(1, Ordering::SeqCst);
        let mut counts = lock(&self.counts);
        *counts
            .entry((job.job_id.clone(), scheduled_slot_ms))
            .or_insert(0) += 1;
    }
}

#[derive(Default)]
struct BlockingFirstExecutor {
    counts: Mutex<HashMap<(String, u64), usize>>,
    total: AtomicU64,
    block_next: AtomicBool,
    started: Mutex<u64>,
    started_cv: Condvar,
    released: Mutex<bool>,
    released_cv: Condvar,
}

impl BlockingFirstExecutor {
    fn new() -> Arc<Self> {
        let executor = Self::default();
        executor.block_next.store(true, Ordering::SeqCst);
        Arc::new(executor)
    }

    fn total(&self) -> u64 {
        self.total.load(Ordering::SeqCst)
    }

    fn count(&self, job_id: &str, slot_ms: u64) -> usize {
        lock(&self.counts)
            .get(&(job_id.to_owned(), slot_ms))
            .copied()
            .unwrap_or(0)
    }

    fn duplicate_keys(&self) -> usize {
        lock(&self.counts)
            .values()
            .filter(|&&count| count > 1)
            .count()
    }

    fn wait_started(&self) {
        let deadline = Instant::now() + Duration::from_secs(30);
        let mut started = lock(&self.started);
        while *started == 0 {
            let now = Instant::now();
            assert!(now < deadline, "executor did not start in time");
            let (guard, _) = self
                .started_cv
                .wait_timeout(started, deadline.saturating_duration_since(now))
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            started = guard;
        }
    }

    fn release(&self) {
        let mut released = lock(&self.released);
        *released = true;
        self.released_cv.notify_all();
    }
}

impl JobExecutor for BlockingFirstExecutor {
    fn execute(&self, job: &JobSpec, scheduled_slot_ms: u64) {
        self.total.fetch_add(1, Ordering::SeqCst);
        {
            let mut counts = lock(&self.counts);
            *counts
                .entry((job.job_id.clone(), scheduled_slot_ms))
                .or_insert(0) += 1;
        }
        let should_block = self
            .block_next
            .compare_exchange(true, false, Ordering::SeqCst, Ordering::SeqCst)
            .is_ok();
        if !should_block {
            return;
        }
        {
            let mut started = lock(&self.started);
            *started += 1;
            self.started_cv.notify_all();
        }
        let mut released = lock(&self.released);
        while !*released {
            released = self
                .released_cv
                .wait(released)
                .unwrap_or_else(std::sync::PoisonError::into_inner);
        }
    }
}

fn make_scheduler(
    node_id: &NodeId,
    config: BucketLeaseConfig,
    clock: &Arc<SimClock>,
    lease_store: &Arc<InMemoryBucketLeaseStore>,
    lock_store: &Arc<InMemoryJobLockStore>,
    executor: &Arc<dyn JobExecutor>,
) -> DistributedJobScheduler {
    DistributedJobScheduler::new(
        node_id.clone(),
        config,
        Arc::clone(clock) as Arc<dyn QuorixClock>,
        Arc::clone(lease_store) as Arc<dyn BucketLeaseStore>,
        Arc::clone(lock_store) as Arc<dyn JobLockStore>,
        Arc::clone(executor),
    )
}

#[test]
fn ten_thousand_jobs_five_node_rebalance_bounded_raft_updates_and_exactly_once() {
    const JOB_COUNT: usize = 10_000;
    let base_ms = 1_700_000_000_000u64;

    for num_buckets in [128u16, 256u16] {
        let clock = Arc::new(SimClock::new(base_ms));
        let config = BucketLeaseConfig::new(num_buckets, 300_000, 5_000).expect("valid config");
        let lease_store = Arc::new(InMemoryBucketLeaseStore::new(config));
        let lock_store = Arc::new(InMemoryJobLockStore::new(
            Arc::clone(&clock) as Arc<dyn QuorixClock>
        ));
        let recorder = RecordingExecutor::new();
        let executor: Arc<dyn JobExecutor> = Arc::clone(&recorder) as Arc<dyn JobExecutor>;
        let nodes: Vec<NodeId> = (1..=5).map(|i| node(&format!("node-{i}"))).collect();
        let schedulers: Vec<DistributedJobScheduler> = nodes
            .iter()
            .map(|node_id| {
                make_scheduler(
                    node_id,
                    config,
                    &clock,
                    &lease_store,
                    &lock_store,
                    &executor,
                )
            })
            .collect();

        for i in 0..JOB_COUNT {
            let spec = JobSpec::new(format!("job-{i:05}"), "ism", 1_000);
            let expected_bucket = config.bucket_for_job(&spec.job_id);
            for scheduler in &schedulers {
                assert_eq!(
                    scheduler.register_job(spec.clone()).expect("register job"),
                    expected_bucket
                );
            }
        }

        let initial_active = nodes[..4].to_vec();
        let bootstrap = schedulers[0]
            .reconcile_membership(&initial_active)
            .expect("initial bootstrap");
        assert!(bootstrap.bootstrap_applied);
        assert_eq!(bootstrap.bootstrap_buckets, usize::from(num_buckets));
        assert_eq!(lease_store.raft_lease_updates(), 1);

        // Node 5 joins: rendezvous moves only ~1/5 of the buckets.
        let active_five = nodes.clone();
        let join = schedulers[0]
            .reconcile_membership(&active_five)
            .expect("rebalance after join");
        assert!(!join.bootstrap_applied);
        assert!(!join.draining_buckets.is_empty());
        assert!(join.transitions.len() <= usize::from(num_buckets));

        let mut acknowledged = 0usize;
        for scheduler in &schedulers[..4] {
            let drained = scheduler.process_draining_buckets();
            assert_eq!(drained.skipped, 0);
            acknowledged += drained.acknowledged.len();
        }
        assert_eq!(acknowledged, join.draining_buckets.len());
        let node5_owned = (0..num_buckets)
            .filter(|&bucket| lease_store.get(bucket).is_owned_by(&nodes[4]))
            .count();
        assert!(node5_owned > 0, "node 5 should own buckets after join");

        // Node 3 leaves gracefully (SIGTERM-style drain/ack).
        let remaining = vec![
            nodes[0].clone(),
            nodes[1].clone(),
            nodes[3].clone(),
            nodes[4].clone(),
        ];
        let shutdown = schedulers[2].graceful_shutdown(&remaining);
        assert_eq!(shutdown.node_id, nodes[2]);
        assert_eq!(
            shutdown.draining_started,
            shutdown.acknowledged_buckets.len()
        );
        assert!(shutdown.draining_started > 0);
        assert_eq!(shutdown.released_buckets, 0);

        let after_leave = schedulers[0]
            .reconcile_membership(&remaining)
            .expect("rebalance after leave");
        assert!(after_leave.transitions.is_empty());
        assert!(after_leave.draining_buckets.is_empty());

        for (bucket_id, state) in lease_store.snapshot().iter().enumerate() {
            match state {
                BucketLeaseState::Owned { owner_node_id, .. } => {
                    assert!(
                        remaining.contains(owner_node_id),
                        "bucket {bucket_id} owned by departed node {owner_node_id}"
                    );
                }
                other => panic!("bucket {bucket_id} is not Owned after rebalance: {other:?}"),
            }
        }

        let raft_updates = lease_store.raft_lease_updates();
        assert!(
            raft_updates <= 256,
            "num_buckets={num_buckets}: raft_lease_updates={raft_updates} exceeded 256"
        );
        assert!(
            raft_updates <= u64::from(num_buckets),
            "num_buckets={num_buckets}: raft_lease_updates={raft_updates} exceeded bucket count"
        );

        // Execute one scheduled slot across every node.
        let now_ms = base_ms + 1_000;
        let mut executed = 0usize;
        for scheduler in &schedulers {
            let report = scheduler.tick_at(now_ms);
            executed += report.executed;
            assert_eq!(report.blocked_duplicate, 0);
            assert_eq!(report.blocked_stale_epoch, 0);
        }
        assert_eq!(executed, JOB_COUNT);
        assert_eq!(
            recorder.total(),
            u64::try_from(JOB_COUNT).expect("fits u64")
        );
        assert_eq!(recorder.distinct_keys(), JOB_COUNT);
        assert_eq!(recorder.duplicate_keys(), 0);

        let total_slots: u64 = schedulers
            .iter()
            .map(|scheduler| scheduler.stats().slots_executed)
            .sum();
        assert_eq!(total_slots, u64::try_from(JOB_COUNT).expect("fits u64"));
        let duplicate_fences: u64 = schedulers
            .iter()
            .map(|scheduler| scheduler.stats().duplicate_fences_blocked)
            .sum();
        let stale_fences: u64 = schedulers
            .iter()
            .map(|scheduler| scheduler.stats().stale_epoch_fences_blocked)
            .sum();
        assert_eq!(duplicate_fences, 0);
        assert_eq!(stale_fences, 0);
        for scheduler in &schedulers {
            let stats = scheduler.stats();
            assert_eq!(stats.jobs_registered, JOB_COUNT);
            assert_eq!(stats.raft_lease_updates, raft_updates);
        }

        // Re-ticking the same slot must not produce any additional side effects.
        let repeat_executed: usize = schedulers
            .iter()
            .map(|scheduler| scheduler.tick_at(now_ms).executed)
            .sum();
        assert_eq!(repeat_executed, 0);
        assert_eq!(
            recorder.total(),
            u64::try_from(JOB_COUNT).expect("fits u64")
        );
    }
}

#[test]
fn graceful_draining_to_owned_sigterm_shutdown_finishes_inflight_without_duplicates() {
    let base_ms = 1_700_000_000_000u64;
    let clock = Arc::new(SimClock::new(base_ms));
    let config = BucketLeaseConfig::new(64, 60_000, 5_000).expect("valid config");
    let lease_store = Arc::new(InMemoryBucketLeaseStore::new(config));
    let lock_store = Arc::new(InMemoryJobLockStore::new(
        Arc::clone(&clock) as Arc<dyn QuorixClock>
    ));
    let blocker = BlockingFirstExecutor::new();
    let executor: Arc<dyn JobExecutor> = Arc::clone(&blocker) as Arc<dyn JobExecutor>;
    let node1 = node("node-1");
    let node2 = node("node-2");
    let scheduler1 = Arc::new(make_scheduler(
        &node1,
        config,
        &clock,
        &lease_store,
        &lock_store,
        &executor,
    ));
    let scheduler2 = Arc::new(make_scheduler(
        &node2,
        config,
        &clock,
        &lease_store,
        &lock_store,
        &executor,
    ));
    let job_id = "job-graceful";
    let spec = JobSpec::new(job_id, "ism", 1_000);
    scheduler1.register_job(spec.clone()).expect("register job");
    scheduler2.register_job(spec).expect("register job");
    let bucket_id = scheduler1.job_bucket(job_id).expect("job bucket");

    let bootstrap = scheduler1
        .reconcile_membership(std::slice::from_ref(&node1))
        .expect("bootstrap");
    assert!(bootstrap.bootstrap_applied);
    assert!(lease_store.get(bucket_id).is_owned_by(&node1));
    assert_eq!(lease_store.get(bucket_id).epoch(), Some(1));

    // Start an in-flight job execution on node 1 at slot `base_ms`.
    let tick_scheduler = Arc::clone(&scheduler1);
    let tick_thread = thread::spawn(move || tick_scheduler.tick_at(base_ms));
    blocker.wait_started();
    assert_eq!(blocker.total(), 1);

    // SIGTERM graceful shutdown transitions every owned bucket to Draining before waiting.
    let shutdown_scheduler = Arc::clone(&scheduler1);
    let remaining = vec![node2.clone()];
    let shutdown_thread = thread::spawn(move || shutdown_scheduler.graceful_shutdown(&remaining));
    wait_until(|| {
        matches!(
            lease_store.get(bucket_id),
            BucketLeaseState::Draining { .. }
        )
    });

    match lease_store.get(bucket_id) {
        BucketLeaseState::Draining {
            old_owner_node_id,
            new_owner_node_id,
            bucket_epoch,
            ..
        } => {
            assert_eq!(old_owner_node_id, node1);
            assert_eq!(new_owner_node_id, node2);
            assert_eq!(bucket_epoch, 1);
        }
        other => panic!("expected Draining, got {other:?}"),
    }

    // Old owner halts new firings immediately while Draining.
    assert!(matches!(
        scheduler1.execute_slot(job_id, base_ms + 1_000),
        SlotAttemptOutcome::SkippedNotOwned
    ));
    let halted_tick = scheduler1.tick_at(base_ms + 1_000);
    assert_eq!(halted_tick.executed, 0);
    assert_eq!(blocker.total(), 1);

    // ACK is rejected while in-flight work is still running.
    match scheduler1.ack_drain(bucket_id, &node1, 1) {
        Err(DrainAckError::InFlightPending {
            bucket_id: b,
            in_flight,
        }) => {
            assert_eq!(b, bucket_id);
            assert_eq!(in_flight, 1);
        }
        other => panic!("expected InFlightPending, got {other:?}"),
    }

    // Let the in-flight job finish; graceful shutdown drains, ACKs, and releases all leases.
    blocker.release();
    let tick_report = tick_thread.join().expect("tick thread joined");
    assert_eq!(tick_report.executed, 1);
    let shutdown = shutdown_thread.join().expect("shutdown thread joined");
    assert_eq!(shutdown.node_id, node1);
    assert_eq!(shutdown.draining_started, 64);
    assert_eq!(shutdown.acknowledged_buckets.len(), 64);
    assert_eq!(shutdown.released_buckets, 0);
    assert_eq!(scheduler1.stats().graceful_drains_completed, 64);

    // Ownership handed to node 2 with bucket_epoch incremented.
    let snapshot = lease_store.snapshot();
    for (bucket, state) in snapshot.iter().enumerate() {
        match state {
            BucketLeaseState::Owned {
                owner_node_id,
                bucket_epoch,
                ..
            } => {
                assert_eq!(owner_node_id, &node2, "bucket {bucket} owner mismatch");
                assert_eq!(*bucket_epoch, 2, "bucket {bucket} epoch mismatch");
            }
            other => panic!("bucket {bucket} expected Owned, got {other:?}"),
        }
    }
    assert_eq!(blocker.total(), 1);
    assert_eq!(blocker.count(job_id, base_ms), 1);
    assert_eq!(blocker.duplicate_keys(), 0);

    // New owner attempting the already-executed slot is fenced by CAS: zero duplicate side effects.
    let duplicate_tick = scheduler2.tick_at(base_ms);
    assert_eq!(duplicate_tick.executed, 0);
    assert_eq!(duplicate_tick.blocked_duplicate, 1);
    assert_eq!(blocker.total(), 1);
    assert_eq!(blocker.count(job_id, base_ms), 1);
    assert_eq!(scheduler2.stats().duplicate_fences_blocked, 1);

    // New owner can execute the next slot once with the incremented epoch.
    let next_slot = base_ms + 1_000;
    let next_tick = scheduler2.tick_at(next_slot);
    assert_eq!(next_tick.executed, 1);
    assert_eq!(blocker.total(), 2);
    assert_eq!(blocker.count(job_id, base_ms), 1);
    assert_eq!(blocker.count(job_id, next_slot), 1);
    assert_eq!(blocker.duplicate_keys(), 0);
    let next_record = lock_store
        .get_slot(job_id, next_slot)
        .expect("next slot record");
    assert_eq!(next_record.owner_node_id, node2);
    assert_eq!(next_record.bucket_epoch, 2);
}

#[test]
fn abrupt_crash_failover_waits_ttl_plus_skew_and_fences_zombie_old_owner() {
    let base_ms = 1_700_000_000_000u64;
    let clock = Arc::new(SimClock::new(base_ms));
    let ttl_ms = 30_000u64;
    let skew_ms = 5_000u64;
    let config = BucketLeaseConfig::new(64, ttl_ms, skew_ms).expect("valid config");
    let lease_store = Arc::new(InMemoryBucketLeaseStore::new(config));
    let lock_store = Arc::new(InMemoryJobLockStore::new(
        Arc::clone(&clock) as Arc<dyn QuorixClock>
    ));
    let recorder = RecordingExecutor::new();
    let executor: Arc<dyn JobExecutor> = Arc::clone(&recorder) as Arc<dyn JobExecutor>;
    let node1 = node("node-1");
    let node2 = node("node-2");
    let scheduler1 = make_scheduler(&node1, config, &clock, &lease_store, &lock_store, &executor);
    let scheduler2 = make_scheduler(&node2, config, &clock, &lease_store, &lock_store, &executor);
    let job_id = "job-crash";
    let spec = JobSpec::new(job_id, "ism", 1_000);
    scheduler1.register_job(spec.clone()).expect("register job");
    scheduler2.register_job(spec).expect("register job");
    let bucket_id = scheduler1.job_bucket(job_id).expect("job bucket");

    scheduler1
        .reconcile_membership(std::slice::from_ref(&node1))
        .expect("bootstrap");
    assert_eq!(lease_store.get(bucket_id).epoch(), Some(1));

    // Node 1 executes the first slot before crashing.
    let first_tick = scheduler1.tick_at(base_ms);
    assert_eq!(first_tick.executed, 1);
    assert_eq!(recorder.count(job_id, base_ms), 1);

    // Abrupt crash detected at `base_ms`; node 2 must wait lease_ttl + max_clock_skew.
    scheduler2.mark_node_unavailable(&node1);
    let eligible_at_ms = base_ms + ttl_ms + skew_ms;
    assert_eq!(
        scheduler2.failover_eligible_at_ms(&node1),
        Some(eligible_at_ms)
    );

    clock.advance_ms(ttl_ms + skew_ms - 1);
    match scheduler2.try_claim_crashed_bucket(bucket_id) {
        Err(CrashFailoverError::WaitingForLeaseExpiry {
            bucket_id: b,
            eligible_at_ms: eligible,
            now_ms,
        }) => {
            assert_eq!(b, bucket_id);
            assert_eq!(eligible, eligible_at_ms);
            assert_eq!(now_ms, eligible_at_ms - 1);
        }
        other => panic!("expected WaitingForLeaseExpiry, got {other:?}"),
    }
    assert!(lease_store.get(bucket_id).is_owned_by(&node1));
    assert_eq!(
        scheduler2.tick_at(eligible_at_ms - 1).executed,
        0,
        "new owner must not fire before failover window elapses"
    );

    // Once the full TTL + clock-skew window elapses, node 2 claims epoch + 1.
    clock.advance_ms(1);
    let claimed = scheduler2
        .try_claim_crashed_bucket(bucket_id)
        .expect("failover claim succeeds");
    match claimed {
        BucketLeaseState::Owned {
            owner_node_id,
            bucket_epoch,
            lease_expires_at_ms,
        } => {
            assert_eq!(owner_node_id, node2);
            assert_eq!(bucket_epoch, 2);
            assert_eq!(lease_expires_at_ms, eligible_at_ms + ttl_ms);
        }
        other => panic!("expected Owned after failover, got {other:?}"),
    }
    assert_eq!(scheduler2.stats().crash_failovers_completed, 1);

    // New owner fires the next slot with epoch 2.
    let second_slot = eligible_at_ms;
    let second_tick = scheduler2.tick_at(second_slot);
    assert_eq!(second_tick.executed, 1);
    assert_eq!(recorder.count(job_id, second_slot), 1);
    let second_record = lock_store
        .get_slot(job_id, second_slot)
        .expect("second slot record");
    assert_eq!(second_record.owner_node_id, node2);
    assert_eq!(second_record.bucket_epoch, 2);
    assert_eq!(recorder.total(), 2);

    // Partitioned zombie old owner attempts the same slot with stale epoch 1: CAS rejects duplicate.
    match scheduler1.attempt_slot_execution(job_id, second_slot, 1) {
        SlotAttemptOutcome::Blocked(FenceRejected::AlreadyExecuted {
            scheduled_slot_ms,
            existing_owner_node_id,
            existing_bucket_epoch,
            ..
        }) => {
            assert_eq!(scheduled_slot_ms, second_slot);
            assert_eq!(existing_owner_node_id, node2);
            assert_eq!(existing_bucket_epoch, 2);
        }
        other => panic!("expected AlreadyExecuted rejection, got {other:?}"),
    }
    assert_eq!(recorder.total(), 2);
    assert_eq!(recorder.count(job_id, second_slot), 1);
    assert_eq!(scheduler1.stats().duplicate_fences_blocked, 1);

    // Zombie old owner attempts a fresh slot with stale epoch 1: CAS rejects StaleEpoch.
    let third_slot = second_slot + 1_000;
    match scheduler1.attempt_slot_execution(job_id, third_slot, 1) {
        SlotAttemptOutcome::Blocked(FenceRejected::StaleEpoch {
            attempted_epoch,
            stored_max_epoch,
            ..
        }) => {
            assert_eq!(attempted_epoch, 1);
            assert_eq!(stored_max_epoch, 2);
        }
        other => panic!("expected StaleEpoch rejection, got {other:?}"),
    }
    assert_eq!(recorder.total(), 2);
    assert_eq!(recorder.count(job_id, third_slot), 0);
    assert_eq!(scheduler1.stats().stale_epoch_fences_blocked, 1);
    assert!(matches!(
        scheduler1.execute_slot(job_id, third_slot),
        SlotAttemptOutcome::SkippedNotOwned
    ));

    // New owner executes the third slot; still zero duplicate side effects.
    let third_tick = scheduler2.tick_at(third_slot);
    assert_eq!(third_tick.executed, 1);
    assert_eq!(recorder.total(), 3);
    assert_eq!(recorder.count(job_id, third_slot), 1);
    assert_eq!(recorder.duplicate_keys(), 0);
}

#[test]
fn crash_during_graceful_draining_without_ack_fails_over_after_window() {
    let base_ms = 1_700_000_000_000u64;
    let clock = Arc::new(SimClock::new(base_ms));
    let ttl_ms = 10_000u64;
    let skew_ms = 2_000u64;
    let config = BucketLeaseConfig::new(64, ttl_ms, skew_ms).expect("valid config");
    let lease_store = Arc::new(InMemoryBucketLeaseStore::new(config));
    let lock_store = Arc::new(InMemoryJobLockStore::new(
        Arc::clone(&clock) as Arc<dyn QuorixClock>
    ));
    let recorder = RecordingExecutor::new();
    let executor: Arc<dyn JobExecutor> = Arc::clone(&recorder) as Arc<dyn JobExecutor>;
    let node1 = node("node-1");
    let node2 = node("node-2");
    let scheduler1 = make_scheduler(&node1, config, &clock, &lease_store, &lock_store, &executor);
    let scheduler2 = make_scheduler(&node2, config, &clock, &lease_store, &lock_store, &executor);
    let job_id = "job-drain-crash";
    scheduler1
        .register_job(JobSpec::new(job_id, "alerting", 1_000))
        .expect("register job");
    scheduler2
        .register_job(JobSpec::new(job_id, "alerting", 1_000))
        .expect("register job");
    let bucket_id = scheduler1.job_bucket(job_id).expect("job bucket");

    scheduler1
        .reconcile_membership(std::slice::from_ref(&node1))
        .expect("bootstrap");
    assert!(scheduler1.initiate_graceful_drain(bucket_id, &node2));
    assert!(matches!(
        lease_store.get(bucket_id),
        BucketLeaseState::Draining { .. }
    ));

    // Old owner crashes before ACK; new owner waits TTL + skew from detection.
    scheduler2.mark_node_unavailable(&node1);
    clock.advance_ms(ttl_ms + skew_ms - 1);
    assert!(matches!(
        scheduler2.try_claim_crashed_bucket(bucket_id),
        Err(CrashFailoverError::WaitingForLeaseExpiry { .. })
    ));
    clock.advance_ms(1);
    let claimed = scheduler2
        .try_claim_crashed_bucket(bucket_id)
        .expect("crash takeover of draining bucket");
    match claimed {
        BucketLeaseState::Owned {
            owner_node_id,
            bucket_epoch,
            ..
        } => {
            assert_eq!(owner_node_id, node2);
            assert_eq!(bucket_epoch, 2);
        }
        other => panic!("expected Owned, got {other:?}"),
    }
    let tick = scheduler2.tick_at(base_ms + 3_000);
    assert_eq!(tick.executed, 1);
    assert_eq!(recorder.total(), 1);
    assert_eq!(recorder.duplicate_keys(), 0);
}
