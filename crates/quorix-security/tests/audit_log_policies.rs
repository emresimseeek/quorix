//! Integration tests: audit log overflow policies (`drop_with_metric`, `block`,
//! `fail_closed`), sink durability, and synchronous admin-mutation persistence.

#![deny(unsafe_code)]

use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use quorix_security::{
    AUDIT_FAIL_CLOSED_STATUS, AUDIT_SECURITY_EXCEPTION_TYPE, AuditCategory, AuditError,
    AuditLogOutcome, AuditLogger, AuditLoggerConfig, AuditOverflowPolicy, AuditRecord, AuditSink,
    AuditSinkKind, ExternalOpenSearchAuditSink, FileAuditSink, InternalIndexAuditSink,
    SecurityConfigError, SecurityConfigStore, WebhookAuditSink,
};

struct TempDir(PathBuf);

impl TempDir {
    fn new(prefix: &str) -> Self {
        static COUNTER: AtomicU64 = AtomicU64::new(0);
        let pid = std::process::id();
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_nanos())
            .unwrap_or(0);
        let seq = COUNTER.fetch_add(1, Ordering::Relaxed);
        let path = std::env::temp_dir().join(format!("{prefix}_{pid}_{nanos}_{seq}"));
        std::fs::create_dir_all(&path).expect("create temp dir");
        Self(path)
    }

    fn path(&self) -> &Path {
        &self.0
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

/// Sink that blocks inside `write_event` until `release()` is called, simulating a stalled sink.
struct StalledSink {
    blocked: Mutex<bool>,
    released: Mutex<bool>,
    cv: Condvar,
    writes: AtomicUsize,
}

impl StalledSink {
    fn new() -> Self {
        Self {
            blocked: Mutex::new(false),
            released: Mutex::new(false),
            cv: Condvar::new(),
            writes: AtomicUsize::new(0),
        }
    }

    fn wait_until_blocked(&self, timeout: Duration) {
        let start = Instant::now();
        loop {
            if *self.blocked.lock().unwrap() {
                return;
            }
            assert!(
                start.elapsed() < timeout,
                "dispatcher never entered stalled sink"
            );
            std::thread::sleep(Duration::from_millis(1));
        }
    }

    fn release(&self) {
        *self.released.lock().unwrap() = true;
        self.cv.notify_all();
    }

    fn writes(&self) -> usize {
        self.writes.load(Ordering::SeqCst)
    }
}

impl AuditSink for StalledSink {
    fn write_event(&self, _event: &AuditRecord) -> Result<(), AuditError> {
        self.writes.fetch_add(1, Ordering::SeqCst);
        *self.blocked.lock().unwrap() = true;
        let mut released = self.released.lock().unwrap();
        while !*released {
            released = self.cv.wait(released).unwrap_or_else(|e| e.into_inner());
        }
        Ok(())
    }
}

struct FailingSink;

impl AuditSink for FailingSink {
    fn write_event(&self, _event: &AuditRecord) -> Result<(), AuditError> {
        Err(AuditError::Sink("simulated disk full".to_owned()))
    }
}

fn non_admin_event(n: usize) -> AuditRecord {
    AuditRecord::new(
        AuditCategory::IndexEvent,
        "alice",
        "POST",
        "index",
        format!("events-{n}"),
    )
    .with_security_epoch(n as u64)
}

fn admin_event(kind: &str) -> AuditRecord {
    AuditRecord::new(AuditCategory::AdminConfigChange, "admin", "PUT", kind, "*")
        .with_security_epoch(1)
}

#[tokio::test]
async fn stalled_sink_fail_closed_rejects_excess_requests_with_503_security_exception() {
    let sink = Arc::new(StalledSink::new());
    let sink_dyn: Arc<dyn AuditSink> = sink.clone();
    let config = AuditLoggerConfig::default()
        .with_queue_capacity(1)
        .with_overflow_policy(AuditOverflowPolicy::FailClosed);
    let logger = Arc::new(AuditLogger::with_config(sink_dyn, config));

    // First event is popped by the dispatcher and stalls inside the sink.
    let first = logger
        .log_event(non_admin_event(1))
        .await
        .expect("first event accepted");
    assert_eq!(first, AuditLogOutcome::Queued);
    sink.wait_until_blocked(Duration::from_secs(2));

    // Second event fills the capacity-1 queue.
    let second = logger
        .log_event(non_admin_event(2))
        .await
        .expect("second event queued");
    assert_eq!(second, AuditLogOutcome::Queued);
    assert_eq!(logger.stats().queue_depth, 1);

    // Third event overflows immediately under FailClosed.
    let start = Instant::now();
    let err = logger
        .log_event(non_admin_event(3))
        .await
        .expect_err("fail_closed must reject overflow");
    assert_eq!(err, AuditError::FailClosedOverflow);
    assert!(
        start.elapsed() < Duration::from_millis(200),
        "fail_closed must reject immediately"
    );
    assert_eq!(err.status_code(), AUDIT_FAIL_CLOSED_STATUS);
    assert_eq!(err.error_type(), AUDIT_SECURITY_EXCEPTION_TYPE);
    let envelope = err.to_error_envelope();
    assert_eq!(envelope.status, 503);
    assert_eq!(
        envelope.error.root_cause[0].error_type,
        "security_exception"
    );

    let stats = logger.stats();
    assert_eq!(stats.fail_closed_rejections, 1);
    assert_eq!(stats.dropped_overflow_events, 0);
    assert_eq!(stats.total_logged, 0);

    sink.release();
    logger.flush().await.expect("flush");
    let stats = logger.stats();
    assert_eq!(stats.fail_closed_rejections, 1);
    assert_eq!(stats.total_logged, 2);
    assert_eq!(stats.queue_depth, 0);
    assert_eq!(stats.sink_errors, 0);
    assert_eq!(sink.writes(), 2, "overflowed event must never reach sink");
}

#[tokio::test]
async fn stalled_sink_drop_with_metric_never_blocks_and_counts_drops() {
    let sink = Arc::new(StalledSink::new());
    let sink_dyn: Arc<dyn AuditSink> = sink.clone();
    let config = AuditLoggerConfig::default()
        .with_queue_capacity(1)
        .with_overflow_policy(AuditOverflowPolicy::DropWithMetric);
    let logger = Arc::new(AuditLogger::with_config(sink_dyn, config));

    logger.log_event(non_admin_event(1)).await.unwrap();
    sink.wait_until_blocked(Duration::from_secs(2));
    logger.log_event(non_admin_event(2)).await.unwrap();

    let start = Instant::now();
    let outcome = logger.log_event(non_admin_event(3)).await.unwrap();
    let elapsed = start.elapsed();
    assert_eq!(outcome, AuditLogOutcome::DroppedOverflow);
    assert!(
        elapsed < Duration::from_millis(200),
        "drop_with_metric must never block the caller (waited {elapsed:?})"
    );

    let stats = logger.stats();
    assert_eq!(stats.dropped_overflow_events, 1);
    assert_eq!(stats.fail_closed_rejections, 0);
    assert_eq!(logger.dropped_overflow_events(), 1);

    sink.release();
    logger.flush().await.expect("flush");
    let stats = logger.stats();
    assert_eq!(stats.total_logged, 2);
    assert_eq!(stats.queue_depth, 0);
    assert_eq!(sink.writes(), 2);
}

#[tokio::test]
async fn stalled_sink_block_waits_for_drain_or_times_out_cleanly() {
    // Part A: Block waits until the stalled sink drains and then accepts the event.
    let sink = Arc::new(StalledSink::new());
    let sink_dyn: Arc<dyn AuditSink> = sink.clone();
    let config = AuditLoggerConfig::default()
        .with_queue_capacity(1)
        .with_overflow_policy(AuditOverflowPolicy::Block)
        .with_block_timeout_ms(1_000);
    let logger = Arc::new(AuditLogger::with_config(sink_dyn, config));

    logger.log_event(non_admin_event(1)).await.unwrap();
    sink.wait_until_blocked(Duration::from_secs(2));
    logger.log_event(non_admin_event(2)).await.unwrap();

    let release_sink = Arc::clone(&sink);
    let releaser = std::thread::spawn(move || {
        std::thread::sleep(Duration::from_millis(40));
        release_sink.release();
    });
    let start = Instant::now();
    let outcome = logger.log_event(non_admin_event(3)).await.unwrap();
    let waited = start.elapsed();
    assert_eq!(outcome, AuditLogOutcome::Queued);
    assert!(
        waited >= Duration::from_millis(20),
        "block policy should have waited for capacity (waited {waited:?})"
    );
    releaser.join().expect("releaser thread");
    logger.flush().await.expect("flush");
    assert_eq!(logger.stats().total_logged, 3);
    assert_eq!(logger.stats().fail_closed_rejections, 0);

    // Part B: Block times out cleanly when the sink remains stalled.
    let stalled = Arc::new(StalledSink::new());
    let stalled_dyn: Arc<dyn AuditSink> = stalled.clone();
    let timeout_cfg = AuditLoggerConfig::default()
        .with_queue_capacity(1)
        .with_overflow_policy(AuditOverflowPolicy::Block)
        .with_block_timeout_ms(50);
    let timeout_logger = Arc::new(AuditLogger::with_config(stalled_dyn, timeout_cfg));

    timeout_logger.log_event(non_admin_event(10)).await.unwrap();
    stalled.wait_until_blocked(Duration::from_secs(2));
    timeout_logger.log_event(non_admin_event(11)).await.unwrap();

    let start = Instant::now();
    let err = timeout_logger
        .log_event(non_admin_event(12))
        .await
        .expect_err("block must time out when sink stays stalled");
    let elapsed = start.elapsed();
    assert_eq!(err, AuditError::BlockedTimeout);
    assert_eq!(err.status_code(), 503);
    assert_eq!(err.error_type(), "security_exception");
    assert!(
        elapsed >= Duration::from_millis(40),
        "block must wait up to block_timeout_ms (waited {elapsed:?})"
    );
    assert!(
        elapsed < Duration::from_millis(1_000),
        "block timeout should be bounded (waited {elapsed:?})"
    );
    assert_eq!(timeout_logger.stats().fail_closed_rejections, 0);

    stalled.release();
    timeout_logger.flush().await.expect("flush");
    assert_eq!(timeout_logger.stats().total_logged, 2);
}

#[test]
fn sync_block_policy_waits_and_times_out() {
    let sink = Arc::new(StalledSink::new());
    let sink_dyn: Arc<dyn AuditSink> = sink.clone();
    let config = AuditLoggerConfig::default()
        .with_queue_capacity(1)
        .with_overflow_policy(AuditOverflowPolicy::Block)
        .with_block_timeout_ms(40);
    let logger = Arc::new(AuditLogger::with_config(sink_dyn, config));

    assert_eq!(
        logger.log_event_sync(non_admin_event(1)).unwrap(),
        AuditLogOutcome::Queued
    );
    sink.wait_until_blocked(Duration::from_secs(2));
    assert_eq!(
        logger.log_event_sync(non_admin_event(2)).unwrap(),
        AuditLogOutcome::Queued
    );

    let start = Instant::now();
    let err = logger
        .log_event_sync(non_admin_event(3))
        .expect_err("sync block timeout");
    assert_eq!(err, AuditError::BlockedTimeout);
    assert!(start.elapsed() >= Duration::from_millis(30));

    sink.release();
    logger.flush_sync().expect("flush");
    assert_eq!(logger.stats().total_logged, 2);
}

#[test]
fn synchronous_admin_mutation_persists_to_file_sink_before_ok_and_fails_closed() {
    let temp = TempDir::new("quorix_audit_file");
    let path = temp.path().join("security-audit.jsonl");
    let sink = Arc::new(FileAuditSink::new(&path));
    let logger = Arc::new(AuditLogger::with_config(
        sink.clone(),
        AuditLoggerConfig::default().with_queue_capacity(4),
    ));
    let store = SecurityConfigStore::new().with_audit_logger(Arc::clone(&logger));
    assert!(store.audit_logger().is_some());

    assert_eq!(store.current_security_epoch(), 0);
    store
        .upsert_resource(
            "roles",
            "admin",
            serde_json::json!({"cluster_permissions": ["*"]}),
            "alice",
        )
        .expect("admin role mutation");
    // No async flush: durable persistence must already be on disk before Ok returned.
    let lines = std::fs::read_to_string(&path).expect("audit file exists immediately");
    assert_eq!(lines.lines().count(), 1);
    let persisted: AuditRecord = serde_json::from_str(lines.lines().next().unwrap()).unwrap();
    assert_eq!(persisted.resource_kind, "roles");
    assert_eq!(persisted.resource_id, "admin");
    assert_eq!(persisted.action, "PUT");
    assert_eq!(persisted.status, "CREATED");
    assert_eq!(persisted.principal, "alice");
    assert_eq!(persisted.security_epoch, 1);
    assert_eq!(persisted.category, AuditCategory::AdminConfigChange);
    assert_eq!(store.current_security_epoch(), 1);
    let stats = logger.stats();
    assert_eq!(stats.total_logged, 1);
    assert_eq!(stats.sync_admin_persisted, 1);
    assert_eq!(stats.queue_depth, 0);

    // Singleton config mutation is also synchronous.
    store
        .replace_singleton(
            "securityconfig",
            serde_json::json!({"dynamic": {"kibana": {"multitenancy_enabled": true}}}),
            "alice",
        )
        .expect("securityconfig mutation");
    let events = sink.read_events().expect("read persisted audit events");
    assert_eq!(events.len(), 2);
    assert_eq!(events[1].resource_kind, "securityconfig");
    assert_eq!(events[1].security_epoch, 2);
    assert_eq!(logger.stats().sync_admin_persisted, 2);

    // distinguishednames aliases nodesdn and is also a synchronous admin mutation.
    store
        .upsert_resource(
            "distinguishednames",
            "cluster1",
            serde_json::json!({"nodes_dn": ["CN=node"]}),
            "alice",
        )
        .expect("nodesdn mutation");
    let events = sink.read_events().expect("read persisted audit events");
    assert_eq!(events.len(), 3);
    assert_eq!(events[2].resource_kind, "distinguishednames");
    assert_eq!(logger.stats().sync_admin_persisted, 3);

    // Non-admin operation goes through the bounded async queue, not the admin sync path.
    store
        .record_operation("alice", "DELETE", "cache", "*", "OK")
        .expect("cache flush audit");
    logger.flush_sync().expect("flush async queue");
    let events = sink.read_events().expect("read persisted audit events");
    assert_eq!(events.len(), 4);
    assert_eq!(events[3].resource_kind, "cache");
    assert_eq!(logger.stats().sync_admin_persisted, 3);
    assert_eq!(logger.stats().total_logged, 4);

    // Direct sync admin API rejects on sink failure and maps to 503 security_exception.
    let failing_logger = Arc::new(AuditLogger::new(Arc::new(FailingSink)));
    let err = failing_logger
        .log_admin_mutation_sync(admin_event("roles"))
        .expect_err("sink failure must fail closed");
    assert!(matches!(err, AuditError::Sink(_)));
    assert_eq!(err.status_code(), 503);
    assert_eq!(err.error_type(), "security_exception");
    let envelope = err.to_error_envelope();
    assert_eq!(envelope.status, 503);
    assert_eq!(
        envelope.error.root_cause[0].error_type,
        "security_exception"
    );
    assert_eq!(failing_logger.stats().sink_errors, 1);
    assert_eq!(failing_logger.stats().sync_admin_persisted, 0);
    assert_eq!(failing_logger.stats().total_logged, 0);

    // Store mutation fails closed and leaves state/epoch/audit untouched when sink fails.
    let failing_store = SecurityConfigStore::new().with_audit_logger(Arc::clone(&failing_logger));
    let err = failing_store
        .upsert_resource("roles", "denied", serde_json::json!({}), "alice")
        .expect_err("admin mutation must fail closed when audit sink fails");
    assert!(matches!(
        err,
        SecurityConfigError::Audit(AuditError::Sink(_))
    ));
    assert_eq!(err.to_quorix_error().status_code(), 503);
    assert!(failing_store.get_resource("roles", "denied").is_none());
    assert_eq!(failing_store.current_security_epoch(), 0);
    assert!(failing_store.audit_events().is_empty());
    assert_eq!(failing_logger.stats().sink_errors, 2);
}

#[tokio::test]
async fn concrete_sinks_webhook_external_internal_and_config_parsing() {
    // Internal index sink with writer callback.
    let written = Arc::new(Mutex::new(Vec::new()));
    let written_cb = Arc::clone(&written);
    let internal = InternalIndexAuditSink::with_writer(
        "security-auditlog-2026",
        Arc::new(move |record: &AuditRecord| {
            written_cb.lock().unwrap().push(record.resource_id.clone());
            Ok(())
        }),
    );
    let record = non_admin_event(7);
    internal.write_event(&record).expect("internal sink write");
    assert_eq!(internal.len(), 1);
    assert!(!internal.is_empty());
    assert_eq!(internal.events()[0], record);
    assert_eq!(written.lock().unwrap().as_slice(), &["events-7"]);
    assert_eq!(
        internal.sink_kind(),
        AuditSinkKind::InternalOpenSearch {
            index_pattern: "security-auditlog-2026".to_owned()
        }
    );

    // Webhook sink callback.
    let webhook_seen = Arc::new(Mutex::new(Vec::new()));
    let webhook_seen_cb = Arc::clone(&webhook_seen);
    let webhook = WebhookAuditSink::new("https://alerts.example/audit", move |record| {
        webhook_seen_cb
            .lock()
            .unwrap()
            .push(record.resource_id.clone());
        Ok(())
    });
    webhook.write_event(&record).expect("webhook write");
    assert_eq!(webhook.url(), "https://alerts.example/audit");
    assert_eq!(webhook_seen.lock().unwrap().as_slice(), &["events-7"]);
    assert_eq!(
        webhook.sink_kind(),
        AuditSinkKind::Webhook {
            url: "https://alerts.example/audit".to_owned()
        }
    );

    // External OpenSearch bulk sink callback.
    let bulk_batches = Arc::new(Mutex::new(Vec::new()));
    let bulk_cb = Arc::clone(&bulk_batches);
    let external = ExternalOpenSearchAuditSink::new(
        vec![
            "https://os-a.example:9200".to_owned(),
            "https://os-b.example:9200".to_owned(),
        ],
        move |endpoints: &[String], events: &[AuditRecord]| {
            bulk_cb
                .lock()
                .unwrap()
                .push((endpoints.to_vec(), events.len()));
            Ok(())
        },
    );
    external.write_event(&record).expect("external write");
    external
        .send_bulk(&[record.clone(), non_admin_event(8)])
        .expect("external bulk");
    assert_eq!(external.endpoints().len(), 2);
    {
        let batches = bulk_batches.lock().unwrap();
        assert_eq!(batches.len(), 2);
        assert_eq!(batches[0].1, 1);
        assert_eq!(batches[1].1, 2);
        assert_eq!(batches[1].0, external.endpoints());
    }
    assert_eq!(
        external.sink_kind(),
        AuditSinkKind::ExternalOpenSearch {
            endpoints: vec![
                "https://os-a.example:9200".to_owned(),
                "https://os-b.example:9200".to_owned(),
            ],
        }
    );

    // File sink kind + JSONL generation.
    let temp = TempDir::new("quorix_audit_sinks");
    let path = temp.path().join("nested").join("audit.jsonl");
    let file_sink = FileAuditSink::new(&path);
    assert_eq!(file_sink.path(), path.as_path());
    file_sink
        .write_event(&admin_event("allowlist"))
        .expect("file write");
    assert_eq!(file_sink.read_events().unwrap().len(), 1);
    assert_eq!(
        file_sink.sink_kind(),
        AuditSinkKind::FileLog {
            path: path.display().to_string()
        }
    );

    // Config parsing for overflow_policy variants.
    let cfg = AuditLoggerConfig::from_audit_config(&serde_json::json!({
        "enabled": true,
        "overflow_policy": "fail_closed",
        "queue_capacity": 64,
        "block_timeout_ms": 25
    }))
    .expect("parse config");
    assert_eq!(cfg.overflow_policy, AuditOverflowPolicy::FailClosed);
    assert_eq!(cfg.queue_capacity, 64);
    assert_eq!(cfg.block_timeout_ms, 25);
    let nested = AuditLoggerConfig::from_audit_config(&serde_json::json!({
        "audit": {"overflow_policy": "block"}
    }))
    .expect("parse nested config");
    assert_eq!(nested.overflow_policy, AuditOverflowPolicy::Block);
    assert!(
        AuditLoggerConfig::from_audit_config(&serde_json::json!({
            "overflow_policy": "nonsense"
        }))
        .is_err()
    );

    // Flushable async dispatcher with default DropWithMetric policy.
    let in_memory = Arc::new(InternalIndexAuditSink::new("audit-default"));
    let logger = AuditLogger::new(in_memory.clone());
    assert_eq!(logger.config().queue_capacity, 4096);
    assert_eq!(
        logger.log_event(non_admin_event(1)).await.unwrap(),
        AuditLogOutcome::Queued
    );
    logger.flush().await.expect("async flush");
    assert_eq!(in_memory.len(), 1);
    assert_eq!(logger.stats().total_logged, 1);
    assert_eq!(logger.stats().queue_depth, 0);

    // Admin records routed through log_event still persist synchronously.
    let outcome = logger.log_event(admin_event("roles")).await.unwrap();
    assert_eq!(outcome, AuditLogOutcome::PersistedSync);
    assert_eq!(in_memory.len(), 2);
    assert_eq!(logger.stats().sync_admin_persisted, 1);
}
