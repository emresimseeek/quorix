//! Integration tests: coordinator fail-closed `last_leader_contact_ms` guard,
//! data-node `wait_for_security_epoch` barrier, and optional revocation quorum barrier.

#![deny(unsafe_code)]

use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::time::Duration;

use quorix_common::{
    ApplyOutcome, BoxFuture, ClusterState, ClusterStateDelta, IndexUuid, LocalWalMetadataStore,
    MetadataStore, QuorixResult, SimClock,
};
use quorix_security::{
    CoordinatorFreshnessGuard, DataNodeEpochBarrier, RevocationQuorumBarrier,
    SECURITY_EXCEPTION_TYPE, SECURITY_FAIL_CLOSED_STATUS, SecurityFreshnessConfig,
    SecurityFreshnessError, SecurityFreshnessStats,
};

/// Deterministic test [`MetadataStore`] delegating state & `wait_for_security_epoch` to
/// [`LocalWalMetadataStore`] while allowing tests to inject exact `last_leader_contact_ms` values.
struct SimMetadataStore {
    inner: LocalWalMetadataStore,
    last_leader_contact_ms: AtomicU64,
}

impl SimMetadataStore {
    fn new(node_name: &str, initial_contact_ms: u64) -> Self {
        Self {
            inner: LocalWalMetadataStore::in_memory(IndexUuid::from_bytes([7u8; 16]), node_name),
            last_leader_contact_ms: AtomicU64::new(initial_contact_ms),
        }
    }

    fn set_last_leader_contact_ms(&self, ms: u64) {
        self.last_leader_contact_ms.store(ms, Ordering::Release);
    }

    fn advance_epoch_to(&self, target_epoch: u64) -> u64 {
        let outcome = self
            .inner
            .apply_delta_sync(ClusterStateDelta::AdvanceSecurityEpoch {
                new_epoch: Some(target_epoch),
            })
            .expect("advance security_epoch");
        outcome.security_epoch
    }
}

impl MetadataStore for SimMetadataStore {
    fn current_state(&self) -> Arc<ClusterState> {
        self.inner.current_state()
    }

    fn last_leader_contact_ms(&self) -> u64 {
        self.last_leader_contact_ms.load(Ordering::Acquire)
    }

    fn wait_for_security_epoch(
        &self,
        epoch: u64,
        timeout: Duration,
    ) -> BoxFuture<'_, QuorixResult<()>> {
        self.inner.wait_for_security_epoch(epoch, timeout)
    }

    fn apply_delta(&self, delta: ClusterStateDelta) -> BoxFuture<'_, QuorixResult<ApplyOutcome>> {
        self.inner.apply_delta(delta)
    }
}

#[test]
fn partitioned_coordinator_fails_closed_and_recovers() {
    let clock = Arc::new(SimClock::new(10_000));
    let metadata = Arc::new(SimMetadataStore::new("coord-1", 0));
    let stats = Arc::new(SecurityFreshnessStats::new());
    let config = SecurityFreshnessConfig::default().with_max_staleness_ms(5_000);
    let guard = CoordinatorFreshnessGuard::new(
        Arc::clone(&metadata) as Arc<dyn MetadataStore>,
        Arc::clone(&clock) as Arc<dyn quorix_common::QuorixClock>,
        config,
    )
    .with_stats(Arc::clone(&stats));

    // No leader contact recorded (0) -> fail closed immediately.
    let err = guard.verify_fresh().expect_err("must fail closed when 0");
    assert_eq!(err.status_code(), SECURITY_FAIL_CLOSED_STATUS);
    assert_eq!(err.error_type(), SECURITY_EXCEPTION_TYPE);
    assert_eq!(err.to_error_envelope().status, 503);
    assert_eq!(
        err.to_error_envelope().error.root_cause[0].error_type,
        "security_exception"
    );

    // Leader contact arrives and security_epoch advances to 4.
    metadata.set_last_leader_contact_ms(10_000);
    metadata.advance_epoch_to(4);

    // Exactly at max_staleness_ms boundary -> still healthy.
    clock.advance_ms(5_000);
    let stamped = guard.verify_fresh().expect("boundary must succeed");
    assert_eq!(stamped.security_epoch, 4);
    assert_eq!(stamped.verified_at_ms, 15_000);

    // Partition cuts leader contact; clock advances 1 ms past max_staleness_ms -> fail closed.
    clock.advance_ms(1);
    let err = guard
        .verify_fresh()
        .expect_err("must fail closed past max_staleness_ms");
    match &err {
        SecurityFreshnessError::CoordinatorPartitioned {
            elapsed_ms,
            max_staleness_ms,
            last_leader_contact_ms,
            ..
        } => {
            assert_eq!(*elapsed_ms, 5_001);
            assert_eq!(*max_staleness_ms, 5_000);
            assert_eq!(*last_leader_contact_ms, 10_000);
        }
        other => panic!("unexpected error variant: {other:?}"),
    }
    let env = err.to_error_envelope();
    assert_eq!(env.status, 503);
    assert_eq!(env.error.error_type, "security_exception");

    // Leader contact resumes -> coordinator recovers cleanly.
    metadata.set_last_leader_contact_ms(15_001);
    let recovered = guard.verify_fresh().expect("must recover after contact");
    assert_eq!(recovered.security_epoch, 4);
    assert_eq!(recovered.verified_at_ms, 15_001);

    let snap = stats.snapshot();
    assert_eq!(snap.coordinator_checks, 4);
    assert_eq!(snap.coordinator_fail_closed, 2);
}

#[tokio::test]
async fn lagging_data_node_waits_for_security_epoch_catch_up() {
    let data_meta = Arc::new(SimMetadataStore::new("data-1", 1_000));
    data_meta.advance_epoch_to(3);

    let stats = Arc::new(SecurityFreshnessStats::new());
    let config = SecurityFreshnessConfig::default().with_epoch_wait_timeout_ms(2_000);
    let barrier =
        DataNodeEpochBarrier::new(Arc::clone(&data_meta) as Arc<dyn MetadataStore>, config)
            .with_stats(Arc::clone(&stats));

    // Fast path when already fresh.
    let fast_epoch = barrier.wait_until_fresh(3).await.expect("fast path");
    assert_eq!(fast_epoch, 3);

    // Background sync advances Data node from epoch 3 -> 5 after a short delay.
    let sync_meta = Arc::clone(&data_meta);
    let sync_task = tokio::spawn(async move {
        tokio::time::sleep(Duration::from_millis(60)).await;
        sync_meta.advance_epoch_to(5);
    });

    let reader_opened = Arc::new(AtomicBool::new(false));
    let opened_flag = Arc::clone(&reader_opened);
    let observed = barrier
        .execute_with_epoch_barrier(5, move |epoch| {
            opened_flag.store(true, Ordering::Release);
            epoch
        })
        .await
        .expect("barrier must succeed after catch-up");

    sync_task.await.expect("sync task join");
    assert_eq!(observed, 5);
    assert!(reader_opened.load(Ordering::Acquire));

    let snap = stats.snapshot();
    assert_eq!(snap.data_epoch_fast_hits, 1);
    assert_eq!(snap.data_epoch_waits, 1);
    assert_eq!(snap.data_epoch_timeouts, 0);
}

#[tokio::test]
async fn lagging_data_node_timeout_fails_closed_without_opening_reader() {
    let data_meta = Arc::new(SimMetadataStore::new("data-stuck", 1_000));
    data_meta.advance_epoch_to(3);

    let stats = Arc::new(SecurityFreshnessStats::new());
    let config = SecurityFreshnessConfig::default().with_epoch_wait_timeout_ms(60);
    let barrier =
        DataNodeEpochBarrier::new(Arc::clone(&data_meta) as Arc<dyn MetadataStore>, config)
            .with_stats(Arc::clone(&stats));

    let reader_opened = Arc::new(AtomicBool::new(false));
    let opened_flag = Arc::clone(&reader_opened);
    let err = barrier
        .execute_with_epoch_barrier(5, move |epoch| {
            opened_flag.store(true, Ordering::Release);
            epoch
        })
        .await
        .expect_err("must fail closed on epoch wait timeout");

    assert!(!reader_opened.load(Ordering::Acquire));
    match &err {
        SecurityFreshnessError::EpochWaitTimeout {
            required_epoch,
            observed_epoch,
            timeout_ms,
            ..
        } => {
            assert_eq!(*required_epoch, 5);
            assert_eq!(*observed_epoch, 3);
            assert_eq!(*timeout_ms, 60);
        }
        other => panic!("unexpected error variant: {other:?}"),
    }
    let env = err.to_error_envelope();
    assert_eq!(env.status, 503);
    assert_eq!(env.error.error_type, "security_exception");

    let snap = stats.snapshot();
    assert_eq!(snap.data_epoch_waits, 1);
    assert_eq!(snap.data_epoch_timeouts, 1);
}

#[tokio::test]
async fn revocation_quorum_barrier_succeeds_with_majority_and_fails_without_quorum() {
    let leader = Arc::new(SimMetadataStore::new("node-1", 1_000));
    let node_2 = Arc::new(SimMetadataStore::new("node-2", 1_000));
    let node_3 = Arc::new(SimMetadataStore::new("node-3", 1_000));

    let stats = Arc::new(SecurityFreshnessStats::new());
    let config = SecurityFreshnessConfig::default()
        .with_epoch_wait_timeout_ms(200)
        .with_require_quorum_ack_on_revocation(true);

    let barrier = RevocationQuorumBarrier::new(
        Arc::clone(&leader) as Arc<dyn MetadataStore>,
        vec![
            Arc::clone(&leader) as Arc<dyn MetadataStore>,
            Arc::clone(&node_2) as Arc<dyn MetadataStore>,
            Arc::clone(&node_3) as Arc<dyn MetadataStore>,
        ],
        config,
    )
    .with_stats(Arc::clone(&stats));

    // Advance only node-2 after a short delay while node-3 lags permanently -> 2/3 quorum succeeds.
    let n2 = Arc::clone(&node_2);
    let sync = tokio::spawn(async move {
        tokio::time::sleep(Duration::from_millis(40)).await;
        n2.advance_epoch_to(1);
    });

    let epoch = barrier
        .revoke_and_await_quorum(ClusterStateDelta::AdvanceSecurityEpoch { new_epoch: None })
        .await
        .expect("2/3 quorum must succeed");
    sync.await.expect("sync task join");
    assert_eq!(epoch, 1);

    // Second revocation: neither node-2 nor node-3 advances -> only 1/3 (leader) has epoch 2 -> fail closed.
    let err = barrier
        .revoke_and_await_quorum(ClusterStateDelta::AdvanceSecurityEpoch { new_epoch: None })
        .await
        .expect_err("1/3 must fail closed without quorum");
    match &err {
        SecurityFreshnessError::RevocationQuorumFailed {
            target_epoch,
            acked_nodes,
            required_quorum,
            total_nodes,
            ..
        } => {
            assert_eq!(*target_epoch, 2);
            assert_eq!(*acked_nodes, 1);
            assert_eq!(*required_quorum, 2);
            assert_eq!(*total_nodes, 3);
        }
        other => panic!("unexpected error variant: {other:?}"),
    }
    let env = err.to_error_envelope();
    assert_eq!(env.status, 503);
    assert_eq!(env.error.error_type, "security_exception");

    let snap = stats.snapshot();
    assert_eq!(snap.quorum_revocations, 2);
}
