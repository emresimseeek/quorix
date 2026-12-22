//! Integration tests for unified object store CAS parity, deterministic fault injection,
//! retry/backoff/deadline/cancellation behavior, and eventual-list consistency.
//!
//! Strictly 100% safe Rust (`#![deny(unsafe_code)]`).

#![deny(unsafe_code)]

use std::sync::Arc;

use quorix_common::SimClock;
use quorix_storage::{
    CloudObjectStore, ObjectCancelToken, ObjectMeta, ObjectRetryPolicy, ObjectStoreBackendConfig,
    ObjectStoreError, PutCasMode, QuorixObjectStore, RetryingObjectStore, SimObjectFaultConfig,
    SimObjectFaultOp, SimObjectStore,
};

async fn cas_parity_suite(store: Arc<dyn QuorixObjectStore>, prefix: &str) {
    let cas_key = format!("{prefix}/cas/object");
    let multipart_key = format!("{prefix}/multipart/big.bin");

    // 1. CreateOnly creates the object and exposes metadata.
    let created = store
        .put_bytes(&cas_key, b"v1".to_vec(), PutCasMode::CreateOnly)
        .await
        .expect("CreateOnly put succeeds");
    assert!(!created.e_tag.is_empty(), "e_tag must be populated");
    let head = store.head(&cas_key).await.expect("head created object");
    assert_eq!(head.size, 2);
    assert_eq!(head.e_tag.as_deref(), Some(created.e_tag.as_str()));

    // 2. CreateOnly collision -> 409 AlreadyExists, payload unchanged.
    let collision = store
        .put_bytes(&cas_key, b"clobber".to_vec(), PutCasMode::CreateOnly)
        .await
        .expect_err("CreateOnly collision must fail");
    assert!(matches!(collision, ObjectStoreError::AlreadyExists { .. }));
    assert_eq!(collision.status_code(), 409);
    let (payload, _) = store.get_bytes(&cas_key).await.expect("get v1");
    assert_eq!(payload, b"v1");

    // 3. IfMatch with stale e_tag -> 412 PreconditionFailed.
    let stale = store
        .put_bytes(
            &cas_key,
            b"stale".to_vec(),
            PutCasMode::IfMatch {
                e_tag: "0000-stale".to_string(),
            },
        )
        .await
        .expect_err("stale e_tag must fail");
    assert!(matches!(stale, ObjectStoreError::PreconditionFailed { .. }));
    assert_eq!(stale.status_code(), 412);

    // 4. IfMatch with matching e_tag succeeds and rotates e_tag.
    let rotated = store
        .put_bytes(
            &cas_key,
            b"v2-longer".to_vec(),
            PutCasMode::IfMatch {
                e_tag: created.e_tag.clone(),
            },
        )
        .await
        .expect("matching IfMatch succeeds");
    assert_ne!(rotated.e_tag, created.e_tag, "e_tag must rotate on CAS");
    let rotated_head = store.head(&cas_key).await.expect("head rotated object");
    assert_eq!(rotated_head.size, 9);
    assert_eq!(rotated_head.e_tag.as_deref(), Some(rotated.e_tag.as_str()));

    // 5. Old e_tag is now stale and rejected again.
    let old_etag = store
        .put_bytes(
            &cas_key,
            b"v3".to_vec(),
            PutCasMode::IfMatch {
                e_tag: created.e_tag.clone(),
            },
        )
        .await
        .expect_err("old e_tag must fail after rotation");
    assert!(matches!(
        old_etag,
        ObjectStoreError::PreconditionFailed { .. }
    ));

    let (current, meta): (Vec<u8>, ObjectMeta) = store.get_bytes(&cas_key).await.expect("get v2");
    assert_eq!(current, b"v2-longer");
    assert_eq!(meta.e_tag.as_deref(), Some(rotated.e_tag.as_str()));

    // 6. Concurrent If-Match CAS race allows exactly 1 winner.
    let mut set = tokio::task::JoinSet::new();
    for idx in 0..8usize {
        let store = Arc::clone(&store);
        let key = cas_key.clone();
        let expected = rotated.e_tag.clone();
        set.spawn(async move {
            let body = format!("winner-{idx}").into_bytes();
            store
                .put_bytes(&key, body, PutCasMode::IfMatch { e_tag: expected })
                .await
        });
    }
    let mut winners = 0usize;
    let mut preconditions = 0usize;
    while let Some(joined) = set.join_next().await {
        match joined.expect("CAS task panicked") {
            Ok(result) => {
                assert_ne!(result.e_tag, rotated.e_tag);
                winners += 1;
            }
            Err(ObjectStoreError::PreconditionFailed { .. }) => preconditions += 1,
            Err(other) => panic!("unexpected concurrent CAS error: {other:?}"),
        }
    }
    assert_eq!(winners, 1, "exactly one concurrent CAS writer must win");
    assert_eq!(preconditions, 7, "all losing writers must see 412");
    let (winner_payload, winner_meta) = store.get_bytes(&cas_key).await.expect("get race winner");
    assert!(winner_payload.starts_with(b"winner-"));
    assert_ne!(winner_meta.e_tag.as_deref(), Some(rotated.e_tag.as_str()));

    // 7. Multipart streaming upload round-trip + get_range.
    let mp = store
        .put_multipart(
            &multipart_key,
            vec![
                b"hello ".to_vec(),
                b"multipart ".to_vec(),
                b"world".to_vec(),
            ],
            PutCasMode::Overwrite,
        )
        .await
        .expect("multipart overwrite upload");
    assert!(!mp.e_tag.is_empty());
    let (mp_bytes, mp_meta) = store
        .get_bytes(&multipart_key)
        .await
        .expect("get multipart object");
    assert_eq!(mp_bytes, b"hello multipart world");
    assert_eq!(mp_meta.size, 21);
    assert_eq!(mp_meta.e_tag.as_deref(), Some(mp.e_tag.as_str()));

    let head_range = store
        .get_range(&multipart_key, 0..5)
        .await
        .expect("range 0..5");
    assert_eq!(head_range, b"hello");
    let mid_range = store
        .get_range(&multipart_key, 6..15)
        .await
        .expect("range 6..15");
    assert_eq!(mid_range, b"multipart");
    let tail_range = store
        .get_range(&multipart_key, 6..100)
        .await
        .expect("range clamped to object end");
    assert_eq!(tail_range, b"multipart world");

    // Multipart CreateOnly collision is rejected.
    let mp_collision = store
        .put_multipart(
            &multipart_key,
            vec![b"other".to_vec()],
            PutCasMode::CreateOnly,
        )
        .await
        .expect_err("multipart CreateOnly collision must fail");
    assert!(matches!(
        mp_collision,
        ObjectStoreError::AlreadyExists { .. }
    ));

    // 8. Listing sees descendants sorted by path; delete removes objects.
    let listed = store
        .list_prefix(&format!("{prefix}/"))
        .await
        .expect("list prefix");
    let listed_paths: Vec<&str> = listed.iter().map(|item| item.path.as_str()).collect();
    assert!(
        listed_paths.contains(&cas_key.as_str()),
        "list must contain CAS key: {listed_paths:?}"
    );
    assert!(
        listed_paths.contains(&multipart_key.as_str()),
        "list must contain multipart key: {listed_paths:?}"
    );
    let mut sorted_paths = listed_paths.clone();
    sorted_paths.sort_unstable();
    assert_eq!(listed_paths, sorted_paths, "list results must be sorted");

    store.delete(&cas_key).await.expect("delete CAS object");
    let missing = store
        .get_bytes(&cas_key)
        .await
        .expect_err("deleted object must be NotFound");
    assert!(matches!(missing, ObjectStoreError::NotFound { .. }));
    assert_eq!(missing.status_code(), 404);
    store
        .delete(&multipart_key)
        .await
        .expect("delete multipart object");
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn cas_and_multipart_parity_sim_inmemory_local() {
    let clock = Arc::new(SimClock::new(1_700_000_000_000));
    let sim: Arc<dyn QuorixObjectStore> =
        Arc::new(SimObjectStore::new(clock, SimObjectFaultConfig::new(7)));
    cas_parity_suite(sim, "parity/sim").await;

    let in_memory: Arc<dyn QuorixObjectStore> = Arc::new(
        CloudObjectStore::from_config(&ObjectStoreBackendConfig::InMemory)
            .expect("build in-memory object store"),
    );
    cas_parity_suite(in_memory, "parity/inmemory").await;

    #[cfg(not(miri))]
    {
        let dir = TempDir::new("cas-parity-local");
        let local: Arc<dyn QuorixObjectStore> = Arc::new(
            CloudObjectStore::from_config(&ObjectStoreBackendConfig::Local {
                root: dir.path().to_path_buf(),
            })
            .expect("build local object store"),
        );
        cas_parity_suite(local, "parity/local").await;
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn retry_503_timeout_succeeds_and_backoff_is_deterministic() {
    async fn run(seed: u64) -> (bool, u64, u64) {
        let clock = Arc::new(SimClock::new(1_700_000_000_000));
        let sim = Arc::new(SimObjectStore::new(
            clock.clone(),
            SimObjectFaultConfig::new(seed),
        ));
        let key = "retry/object";
        sim.inject_next_fault(
            SimObjectFaultOp::Put,
            ObjectStoreError::Throttled503 {
                path: key.to_string(),
            },
        );
        sim.inject_next_fault(
            SimObjectFaultOp::Put,
            ObjectStoreError::Throttled503 {
                path: key.to_string(),
            },
        );
        sim.inject_next_fault(
            SimObjectFaultOp::Put,
            ObjectStoreError::Timeout {
                path: key.to_string(),
                elapsed_ms: 0,
            },
        );
        let retry = RetryingObjectStore::new(
            sim.clone(),
            ObjectRetryPolicy::new(5, 1, 4, 1_000),
            clock,
            seed,
        );
        let result = retry
            .put_bytes(key, b"payload".to_vec(), PutCasMode::CreateOnly)
            .await;
        let sim_stats = sim.stats();
        let retry_stats = retry.stats();
        assert!(result.is_ok(), "fourth attempt must succeed: {result:?}");
        assert_eq!(retry_stats.last_attempts, 4);
        assert_eq!(retry_stats.attempts, 4);
        assert_eq!(retry_stats.retries, 3);
        assert_eq!(retry_stats.successes, 1);
        assert_eq!(sim_stats.puts, 4);
        assert_eq!(sim_stats.throttled_503, 2);
        assert_eq!(sim_stats.timeouts, 1);
        assert_eq!(sim_stats.retries, 3);
        assert!(retry_stats.total_backoff_ms > 0);
        (result.is_ok(), retry_stats.total_backoff_ms, sim_stats.puts)
    }

    let first = run(42).await;
    let second = run(42).await;
    assert_eq!(first, second, "same seed must produce identical backoff");
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn persistent_503_respects_total_deadline() {
    let clock = Arc::new(SimClock::new(1_700_000_000_000));
    let sim = Arc::new(SimObjectStore::new(
        clock.clone(),
        SimObjectFaultConfig::new(99).with_slowdown_503_prob(1.0),
    ));
    let retry = RetryingObjectStore::new(
        sim.clone(),
        ObjectRetryPolicy::new(100, 2, 8, 10),
        clock,
        99,
    );
    let err = retry
        .put_bytes("deadline/object", b"data".to_vec(), PutCasMode::Overwrite)
        .await
        .expect_err("persistent 503 must hit the deadline");
    assert!(matches!(err, ObjectStoreError::Timeout { .. }));
    let retry_stats = retry.stats();
    assert_eq!(retry_stats.deadline_exceeded, 1);
    assert_eq!(retry_stats.failures, 0);
    assert_eq!(retry_stats.last_attempts, retry_stats.attempts);
    assert!(retry_stats.attempts >= 1);
    assert!(retry_stats.attempts < 100);
    assert!(retry_stats.retries >= 1);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn cancellation_aborts_without_further_retries() {
    // Cancelled before call: store is never touched.
    let clock = Arc::new(SimClock::new(1_700_000_000_000));
    let sim = Arc::new(SimObjectStore::new(
        clock.clone(),
        SimObjectFaultConfig::new(5).with_slowdown_503_prob(1.0),
    ));
    let token = ObjectCancelToken::new();
    token.cancel();
    let retry = RetryingObjectStore::new(
        sim.clone(),
        ObjectRetryPolicy::new(10, 200, 200, 10_000),
        clock.clone(),
        5,
    )
    .with_cancel_token(token);
    let err = retry
        .put_bytes("cancel/pre", b"data".to_vec(), PutCasMode::Overwrite)
        .await
        .expect_err("pre-cancelled token must abort");
    assert!(matches!(err, ObjectStoreError::Cancelled { .. }));
    assert_eq!(sim.stats().puts, 0);
    assert_eq!(retry.stats().cancelled, 1);

    // Cancelled during backoff sleep: exactly one attempt, no further retries.
    let sim = Arc::new(SimObjectStore::new(
        clock.clone(),
        SimObjectFaultConfig::new(5).with_slowdown_503_prob(1.0),
    ));
    let token = ObjectCancelToken::new();
    let retry = Arc::new(
        RetryingObjectStore::new(
            sim.clone(),
            ObjectRetryPolicy::new(10, 200, 200, 10_000),
            clock,
            5,
        )
        .with_cancel_token(token.clone()),
    );
    let task_retry = Arc::clone(&retry);
    let task = tokio::spawn(async move {
        task_retry
            .put_bytes("cancel/mid", b"data".to_vec(), PutCasMode::Overwrite)
            .await
    });
    for i in 0..30_000 {
        if sim.stats().puts >= 1 {
            break;
        }
        if i < 32 {
            tokio::task::yield_now().await;
        } else {
            tokio::time::sleep(std::time::Duration::from_millis(1)).await;
        }
    }
    assert_eq!(sim.stats().puts, 1, "first attempt must have run");
    token.cancel();
    let err = task
        .await
        .expect("cancel task join")
        .expect_err("cancelled retry must abort");
    assert!(matches!(err, ObjectStoreError::Cancelled { .. }));
    assert_eq!(sim.stats().puts, 1, "no retry may run after cancellation");
    assert_eq!(retry.stats().cancelled, 1);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn precondition_failed_is_never_retried() {
    let clock = Arc::new(SimClock::new(1_700_000_000_000));
    let sim = Arc::new(SimObjectStore::new(
        clock.clone(),
        SimObjectFaultConfig::new(11),
    ));
    sim.put_bytes("cas/key", b"v1".to_vec(), PutCasMode::CreateOnly)
        .await
        .expect("seed CAS object");
    sim.reset_stats();

    let retry = RetryingObjectStore::new(
        sim.clone(),
        ObjectRetryPolicy::new(10, 1, 4, 1_000),
        clock,
        11,
    );
    let err = retry
        .put_bytes(
            "cas/key",
            b"v2".to_vec(),
            PutCasMode::IfMatch {
                e_tag: "stale-etag".to_string(),
            },
        )
        .await
        .expect_err("stale CAS must fail");
    assert!(matches!(err, ObjectStoreError::PreconditionFailed { .. }));
    assert_eq!(retry.stats().last_attempts, 1);
    assert_eq!(retry.stats().retries, 0);
    assert_eq!(sim.stats().puts, 1);
    assert_eq!(sim.stats().cas_conflicts, 1);

    let exists_err = retry
        .put_bytes("cas/key", b"v2".to_vec(), PutCasMode::CreateOnly)
        .await
        .expect_err("CreateOnly collision must fail");
    assert!(matches!(exists_err, ObjectStoreError::AlreadyExists { .. }));
    assert_eq!(retry.stats().last_attempts, 1);
    assert_eq!(sim.stats().puts, 2);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn partial_read_retries_and_eventual_list_lag_is_deterministic() {
    // 1. PartialRead on get_bytes/get_range retries and succeeds.
    let clock = Arc::new(SimClock::new(1_700_000_000_000));
    let sim = Arc::new(SimObjectStore::new(
        clock.clone(),
        SimObjectFaultConfig::new(21),
    ));
    sim.put_bytes("reads/object", b"abcdef".to_vec(), PutCasMode::Overwrite)
        .await
        .expect("seed read object");
    sim.reset_stats();
    for _ in 0..2 {
        sim.inject_next_fault(
            SimObjectFaultOp::Get,
            ObjectStoreError::PartialRead {
                path: "reads/object".to_string(),
                expected_len: 6,
                actual_len: 3,
            },
        );
    }
    sim.inject_next_fault(
        SimObjectFaultOp::GetRange,
        ObjectStoreError::PartialRead {
            path: "reads/object".to_string(),
            expected_len: 3,
            actual_len: 1,
        },
    );
    let retry = RetryingObjectStore::new(
        sim.clone(),
        ObjectRetryPolicy::new(5, 1, 2, 1_000),
        clock,
        21,
    );
    let (bytes, meta) = retry
        .get_bytes("reads/object")
        .await
        .expect("partial read retries succeed");
    assert_eq!(bytes, b"abcdef");
    assert_eq!(meta.size, 6);
    assert_eq!(retry.stats().last_attempts, 3);
    assert_eq!(sim.stats().partial_reads, 2);

    let range = retry
        .get_range("reads/object", 1..4)
        .await
        .expect("partial range retries succeed");
    assert_eq!(range, b"bcd");
    assert_eq!(retry.stats().last_attempts, 2);
    assert_eq!(sim.stats().partial_reads, 3);

    // 2. Eventual list lag hides new keys from list_prefix while get_bytes/head stay strong.
    let clock = Arc::new(SimClock::new(1_700_000_000_000));
    let config = SimObjectFaultConfig::new(33).with_eventual_list_lag_ops(5);
    let sim = SimObjectStore::new(clock, config);
    sim.put_bytes("lag/a", b"alpha".to_vec(), PutCasMode::CreateOnly)
        .await
        .expect("put lag key a");
    let (strong, _) = sim.get_bytes("lag/a").await.expect("strong get a");
    assert_eq!(strong, b"alpha");
    let strong_head = sim.head("lag/a").await.expect("strong head a");
    assert_eq!(strong_head.size, 5);

    let listed_early = sim.list_prefix("lag").await.expect("early list");
    assert!(listed_early.is_empty(), "key must lag in list_prefix");
    let listed_early2 = sim.list_prefix("lag").await.expect("early list 2");
    assert!(
        listed_early2.is_empty(),
        "lag must count operations deterministically"
    );
    let listed_now = sim.list_prefix("lag").await.expect("visible list");
    let visible_paths: Vec<&str> = listed_now.iter().map(|m| m.path.as_str()).collect();
    assert_eq!(visible_paths, vec!["lag/a"]);

    sim.put_bytes("lag/b", b"beta".to_vec(), PutCasMode::CreateOnly)
        .await
        .expect("put lag key b");
    let before_flush = sim.list_prefix("lag").await.expect("list before flush");
    assert_eq!(before_flush.len(), 1, "lag/b must still be hidden");
    sim.flush_eventual_list();
    let after_flush = sim.list_prefix("lag").await.expect("list after flush");
    let after_paths: Vec<&str> = after_flush.iter().map(|m| m.path.as_str()).collect();
    assert_eq!(after_paths, vec!["lag/a", "lag/b"]);
}

#[cfg(not(miri))]
struct TempDir {
    path: std::path::PathBuf,
}

#[cfg(not(miri))]
impl TempDir {
    fn new(label: &str) -> Self {
        use std::sync::atomic::{AtomicU64, Ordering};
        use std::time::{SystemTime, UNIX_EPOCH};

        static COUNTER: AtomicU64 = AtomicU64::new(1);
        let id = COUNTER.fetch_add(1, Ordering::Relaxed);
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|duration| duration.as_nanos())
            .unwrap_or(0);
        let path = std::env::temp_dir().join(format!(
            "quorix-object-store-{label}-{}-{nanos}-{id}",
            std::process::id()
        ));
        std::fs::create_dir_all(&path).expect("create temp object store dir");
        Self { path }
    }

    fn path(&self) -> &std::path::Path {
        &self.path
    }
}

#[cfg(not(miri))]
impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.path);
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
#[ignore = "requires QUORIX_TEST_S3_ENDPOINT and QUORIX_TEST_S3_BUCKET pointing at MinIO/S3"]
async fn minio_s3_live_cas_parity() {
    let endpoint = std::env::var("QUORIX_TEST_S3_ENDPOINT")
        .or_else(|_| std::env::var("AWS_ENDPOINT_URL_S3"))
        .expect("set QUORIX_TEST_S3_ENDPOINT (or AWS_ENDPOINT_URL_S3)");
    let bucket = std::env::var("QUORIX_TEST_S3_BUCKET")
        .or_else(|_| std::env::var("AWS_BUCKET_NAME"))
        .expect("set QUORIX_TEST_S3_BUCKET (or AWS_BUCKET_NAME)");
    let region = std::env::var("QUORIX_TEST_S3_REGION")
        .or_else(|_| std::env::var("AWS_REGION"))
        .unwrap_or_else(|_| "us-east-1".to_string());
    let access_key_id = std::env::var("QUORIX_TEST_S3_ACCESS_KEY_ID")
        .or_else(|_| std::env::var("AWS_ACCESS_KEY_ID"))
        .ok();
    let secret_access_key = std::env::var("QUORIX_TEST_S3_SECRET_ACCESS_KEY")
        .or_else(|_| std::env::var("AWS_SECRET_ACCESS_KEY"))
        .ok();
    let allow_http = endpoint.starts_with("http://");
    let config = ObjectStoreBackendConfig::S3 {
        bucket,
        region,
        endpoint: Some(endpoint),
        access_key_id,
        secret_access_key,
        allow_http,
        express_one_zone: false,
    };
    let store: Arc<dyn QuorixObjectStore> =
        Arc::new(CloudObjectStore::from_config(&config).expect("build MinIO/S3 object store"));
    let prefix = format!("quorix-live-test-{}", std::process::id());
    cas_parity_suite(store, &prefix).await;
}
