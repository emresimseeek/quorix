//! Integration tests for `_plugins/_async_search` (8 ops parity), `wait_for_completion_timeout`,
//! incremental partial snapshots, bounded TTL storage, `TaskRegistry` cancellation,
//! cross-tenant `Forbidden` isolation, and `sonic_rs` JSON DTO round-tripping.

#![deny(unsafe_code)]

use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::time::Duration;

use bytes::Bytes;
use quorix_common::{
    BoxFuture, EffectiveLiveDocs, FieldId, InternalSystemPrivilege, PoolConfig, Principal,
    QuorixError, QuorixResult, SecurityContext, SegmentUlid, Tenant, ThreadPoolRegistry,
    ThreadPoolRegistryConfig,
};
use quorix_index::{
    FieldBm25Stats, FieldInfoEntry, FieldInfosProto, QsegReader, QsegSegmentReader, QsegWriter,
    ScopedBkdReader, ScopedDocValues, ScopedIdIndex, ScopedPositions, ScopedPostings,
    ScopedTermDict, ScopedVectorReader, SegmentReader,
};
use quorix_query::{AnalyzerRegistry, MatchAllQuery, Query};
use quorix_search::{
    AsyncSearchConfig, AsyncSearchDeleteResponse, AsyncSearchResponse, AsyncSearchService,
    AsyncSearchStatsResponse, AsyncSearchStatusResponse, AsyncSearchSubmitRequest,
    LocalSearchCoordinator, SearchRequest, TaskRegistry,
};

fn user_sec(name: &str, tenant: Tenant, roles: &[&str]) -> SecurityContext {
    SecurityContext::new(
        Principal::new(name).with_roles(roles.iter().map(|r| (*r).to_owned()).collect()),
        tenant,
        1,
    )
}

fn make_clock(initial_ms: u64) -> (Arc<AtomicU64>, Arc<dyn Fn() -> u64 + Send + Sync>) {
    let now = Arc::new(AtomicU64::new(initial_ms));
    let cloned = Arc::clone(&now);
    let clock: Arc<dyn Fn() -> u64 + Send + Sync> = Arc::new(move || cloned.load(Ordering::SeqCst));
    (now, clock)
}

fn make_pools(threads: usize) -> Arc<ThreadPoolRegistry> {
    let cfg = ThreadPoolRegistryConfig::default_for_cores(threads)
        .with_search(PoolConfig::new(threads, 64).expect("valid search pool config"));
    Arc::new(ThreadPoolRegistry::new(cfg).expect("pool registry"))
}

fn make_service(
    config: AsyncSearchConfig,
    clock: Arc<dyn Fn() -> u64 + Send + Sync>,
) -> Arc<AsyncSearchService> {
    let pools = make_pools(2);
    let coordinator = LocalSearchCoordinator::new(pools);
    let tasks = Arc::new(TaskRegistry::with_clock(
        "node-1",
        "quorix-node-1",
        vec!["data".to_owned()],
        Arc::clone(&clock),
    ));
    Arc::new(AsyncSearchService::with_clock(
        coordinator,
        tasks,
        config,
        clock,
    ))
}

fn build_segment(seed: u64, doc_count: u32) -> Arc<dyn SegmentReader> {
    let mut bytes = [0u8; 16];
    bytes[..8].copy_from_slice(&seed.to_be_bytes());
    bytes[8..].copy_from_slice(&seed.wrapping_mul(0x9E37_79B9_7F4A_7C15).to_be_bytes());
    let ulid = SegmentUlid::from_bytes(bytes);

    let mut qseg = QsegWriter::new(ulid, doc_count).expect("QsegWriter::new");
    let field_infos = FieldInfosProto {
        schema_version: 1,
        fields: vec![FieldInfoEntry {
            field_id: 1,
            name: "title".to_owned(),
            field_type: "text".to_owned(),
            multi_valued: false,
            indexed: true,
            doc_values: false,
            stored: false,
            norms: false,
            has_positions: false,
            has_offsets: false,
            analyzer: None,
            similarity: None,
        }],
    };
    qseg.add_field_infos(&field_infos).expect("field infos");

    let (qseg_bytes, _) = qseg.into_bytes().expect("into_bytes");
    let reader = QsegReader::open_bytes(qseg_bytes).expect("QsegReader::open_bytes");
    Arc::new(
        QsegSegmentReader::from_qseg(Arc::new(reader), None, None)
            .expect("QsegSegmentReader::from_qseg"),
    )
}

/// Deterministic barrier gate used to hold a segment in flight while verifying partial snapshots
/// and immediate `delete` cancellation.
struct SegmentGate {
    state: Mutex<(bool, bool)>, // (entered, released)
    cvar: Condvar,
}

impl SegmentGate {
    fn new() -> Arc<Self> {
        Arc::new(Self {
            state: Mutex::new((false, false)),
            cvar: Condvar::new(),
        })
    }

    fn enter_and_wait(&self) {
        let mut guard = self.state.lock().expect("gate lock");
        guard.0 = true;
        self.cvar.notify_all();
        let (mut guard, _) = self
            .cvar
            .wait_timeout_while(guard, Duration::from_secs(60), |s| !s.1)
            .expect("gate wait");
        guard.0 = true;
    }

    fn wait_until_entered(&self) {
        let guard = self.state.lock().expect("gate lock");
        let (_guard, timeout) = self
            .cvar
            .wait_timeout_while(guard, Duration::from_secs(60), |s| !s.0)
            .expect("entered wait");
        assert!(!timeout.timed_out(), "timed out waiting for segment gate");
    }

    fn release(&self) {
        let mut guard = self.state.lock().expect("gate lock");
        guard.1 = true;
        self.cvar.notify_all();
    }
}

struct GatedSegmentReader {
    inner: Arc<dyn SegmentReader>,
    gate: Arc<SegmentGate>,
}

impl SegmentReader for GatedSegmentReader {
    fn segment_ulid(&self) -> SegmentUlid {
        self.inner.segment_ulid()
    }

    fn effective_live_docs(&self, sec: &SecurityContext) -> EffectiveLiveDocs<'_> {
        self.gate.enter_and_wait();
        self.inner.effective_live_docs(sec)
    }

    fn doc_count_internal(&self, priv_tok: &InternalSystemPrivilege) -> u32 {
        self.inner.doc_count_internal(priv_tok)
    }

    fn id_primary_index(&self, sec: &SecurityContext) -> ScopedIdIndex<'_> {
        self.inner.id_primary_index(sec)
    }

    fn term_dict(&self, field_id: FieldId, sec: &SecurityContext) -> Option<ScopedTermDict<'_>> {
        self.inner.term_dict(field_id, sec)
    }

    fn postings(&self, field_id: FieldId, sec: &SecurityContext) -> Option<ScopedPostings<'_>> {
        self.inner.postings(field_id, sec)
    }

    fn positions_offsets(
        &self,
        field_id: FieldId,
        sec: &SecurityContext,
    ) -> Option<ScopedPositions<'_>> {
        self.inner.positions_offsets(field_id, sec)
    }

    fn doc_values(&self, field_id: FieldId, sec: &SecurityContext) -> Option<ScopedDocValues<'_>> {
        self.inner.doc_values(field_id, sec)
    }

    fn bkd_tree(&self, field_id: FieldId, sec: &SecurityContext) -> Option<ScopedBkdReader<'_>> {
        self.inner.bkd_tree(field_id, sec)
    }

    fn vector_index(
        &self,
        field_id: FieldId,
        sec: &SecurityContext,
    ) -> Option<ScopedVectorReader<'_>> {
        self.inner.vector_index(field_id, sec)
    }

    fn norms(&self, field_id: FieldId, sec: &SecurityContext) -> Option<&[u8]> {
        self.inner.norms(field_id, sec)
    }

    fn fetch_stored_sources<'a>(
        &'a self,
        doc_ids: &'a [u32],
        sec: &'a SecurityContext,
    ) -> BoxFuture<'a, QuorixResult<Vec<Option<Bytes>>>> {
        self.inner.fetch_stored_sources(doc_ids, sec)
    }

    fn field_info(&self, field_id: FieldId, sec: &SecurityContext) -> Option<&FieldInfoEntry> {
        self.inner.field_info(field_id, sec)
    }

    fn field_id_by_name(&self, field_name: &str, sec: &SecurityContext) -> Option<FieldId> {
        self.inner.field_id_by_name(field_name, sec)
    }

    fn field_bm25_stats(
        &self,
        field_id: FieldId,
        sec: &SecurityContext,
    ) -> Option<&FieldBm25Stats> {
        self.inner.field_bm25_stats(field_id, sec)
    }
}

#[test]
fn fast_query_inline_completion_with_and_without_persistence() {
    let (_now, clock) = make_clock(1_735_000_000_000);
    let svc = make_service(AsyncSearchConfig::default(), clock);
    let sec = user_sec("alice", Tenant::Global, &[]);
    let analyzers = Arc::new(AnalyzerRegistry::with_builtins());
    let segs = vec![build_segment(1, 5), build_segment(2, 7)];

    // keep_on_completion = false: completes inline, returns id = None, leaves 0 stored entries.
    let req_ephemeral = AsyncSearchSubmitRequest::new(SearchRequest::new(
        "logs",
        Query::MatchAll(MatchAllQuery::default()),
    ))
    .with_wait_for_completion_timeout_ms(60_000)
    .with_keep_on_completion(false);

    let resp = svc
        .submit(segs.clone(), req_ephemeral, Arc::clone(&analyzers), &sec)
        .expect("inline submit");
    assert!(resp.id.is_none());
    assert!(!resp.is_running);
    assert!(!resp.is_partial);
    assert!(resp.completion_time_in_millis.is_some());
    assert_eq!(svc.store().stored_count(), 0);
    let payload = resp.response.as_ref().expect("inline payload");
    assert_eq!(payload.shards.total, 2);
    assert_eq!(payload.shards.successful, 2);
    assert_eq!(payload.hits.total.value, 12);

    // keep_on_completion = true: persists and serves `get` + lightweight `status`.
    let req_persist = AsyncSearchSubmitRequest::new(SearchRequest::new(
        "logs",
        Query::MatchAll(MatchAllQuery::default()),
    ))
    .with_wait_for_completion_timeout_ms(60_000)
    .with_keep_on_completion(true)
    .with_keep_alive("1m")
    .expect("valid keep_alive");

    let persisted = svc
        .submit(segs, req_persist, analyzers, &sec)
        .expect("persisted submit");
    let id = persisted.id.clone().expect("persisted id");
    assert!(!persisted.is_running);
    assert!(!persisted.is_partial);
    assert_eq!(persisted.expiration_time_in_millis, 1_735_000_060_000);
    assert_eq!(svc.store().stored_count(), 1);

    let fetched = svc.get(&id, None, None, &sec).expect("get persisted");
    assert_eq!(fetched.id.as_deref(), Some(id.as_str()));
    assert!(!fetched.is_running);
    assert_eq!(fetched.response.unwrap().hits.total.value, 12);

    let st = svc.status(&id, &sec).expect("status persisted");
    assert_eq!(st.id, id);
    assert!(!st.is_running);
    assert!(!st.is_partial);
    assert_eq!(st.completion_status, Some(200));
    assert_eq!(st.shards.total, 2);
    assert_eq!(st.shards.successful, 2);
}

#[test]
fn slow_query_returns_partial_snapshot_then_completes_on_get() {
    let (_now, clock) = make_clock(2_000_000);
    let svc = make_service(AsyncSearchConfig::default(), clock);
    let sec = user_sec("alice", Tenant::Global, &[]);
    let analyzers = Arc::new(AnalyzerRegistry::with_builtins());

    let gate = SegmentGate::new();
    let seg1 = build_segment(10, 4);
    let seg2: Arc<dyn SegmentReader> = Arc::new(GatedSegmentReader {
        inner: build_segment(20, 6),
        gate: Arc::clone(&gate),
    });

    let req = AsyncSearchSubmitRequest::new(SearchRequest::new(
        "events",
        Query::MatchAll(MatchAllQuery::default()),
    ))
    .with_wait_for_completion_timeout_ms(10)
    .with_keep_partial(true)
    .with_batched_reduce_size(1);

    let initial = svc
        .submit(vec![seg1, seg2], req, analyzers, &sec)
        .expect("slow submit");
    let id = initial.id.clone().expect("running id");
    assert!(initial.is_running);
    assert!(initial.is_partial);

    // Wait deterministically until segment 2 enters the gate (segment 1 is already complete).
    gate.wait_until_entered();

    let status_mid = svc.status(&id, &sec).expect("mid status");
    assert!(status_mid.is_running);
    assert!(status_mid.is_partial);
    assert_eq!(status_mid.completion_status, None);
    assert_eq!(status_mid.shards.total, 2);
    assert_eq!(status_mid.shards.successful, 1);

    let partial = svc.get(&id, None, None, &sec).expect("partial get");
    assert!(partial.is_running);
    assert!(partial.is_partial);
    let partial_payload = partial.response.expect("partial response payload");
    assert_eq!(partial_payload.shards.successful, 1);
    assert_eq!(partial_payload.hits.total.value, 4);

    // Release gate and poll with wait_for_completion_timeout.
    gate.release();
    let completed = svc
        .get(&id, Some(60_000), None, &sec)
        .expect("completed get");
    assert!(!completed.is_running);
    assert!(!completed.is_partial);
    let final_payload = completed.response.expect("final payload");
    assert_eq!(final_payload.shards.total, 2);
    assert_eq!(final_payload.shards.successful, 2);
    assert_eq!(final_payload.hits.total.value, 10);

    let st_done = svc.status(&id, &sec).expect("done status");
    assert!(!st_done.is_running);
    assert!(!st_done.is_partial);
    assert_eq!(st_done.completion_status, Some(200));
}

#[test]
fn delete_inflight_cancels_task_and_removes_stored_entry() {
    let (_now, clock) = make_clock(3_000_000);
    let svc = make_service(AsyncSearchConfig::default(), clock);
    let sec = user_sec("alice", Tenant::Global, &[]);
    let analyzers = Arc::new(AnalyzerRegistry::with_builtins());

    let gate = SegmentGate::new();
    let seg: Arc<dyn SegmentReader> = Arc::new(GatedSegmentReader {
        inner: build_segment(30, 5),
        gate: Arc::clone(&gate),
    });

    let req = AsyncSearchSubmitRequest::new(SearchRequest::new(
        "logs",
        Query::MatchAll(MatchAllQuery::default()),
    ))
    .with_wait_for_completion_timeout_ms(10);

    let initial = svc.submit(vec![seg], req, analyzers, &sec).expect("submit");
    let id = initial.id.clone().expect("id");
    assert!(initial.is_running);

    gate.wait_until_entered();
    assert_eq!(svc.tasks().active_count(), 1);

    let deleted = svc.delete(&id, &sec).expect("delete in-flight");
    assert!(deleted.acknowledged);
    assert_eq!(svc.store().stored_count(), 0);
    assert_eq!(svc.store().stored_bytes(), 0);

    // Get must now return 404 ResourceNotFound.
    let err = svc.get(&id, None, None, &sec).unwrap_err();
    assert!(
        matches!(err, QuorixError::ResourceNotFound { .. }),
        "expected ResourceNotFound, got {err:?}"
    );

    // Unblock gate so worker thread exits cleanly and drops TaskGuard.
    gate.release();
    let deadline = std::time::Instant::now() + Duration::from_secs(60);
    while svc.tasks().active_count() > 0 && std::time::Instant::now() < deadline {
        std::thread::sleep(Duration::from_millis(5));
    }
    assert_eq!(svc.tasks().active_count(), 0);
    let stats = svc.stats();
    assert_eq!(stats.running_current, 0);
    assert_eq!(stats.stored_responses, 0);
    assert_eq!(stats.nodes["node-1"].cancelled_total, 1);
}

#[test]
fn ttl_sweep_max_stored_bytes_429_and_keep_alive_refresh() {
    let (now, clock) = make_clock(10_000);
    // Allow exactly one stored entry (~236 bytes for 3 hits).
    let cfg = AsyncSearchConfig::default()
        .with_max_stored_responses(10)
        .with_max_stored_bytes(300);
    let svc = make_service(cfg, clock);
    let sec = user_sec("alice", Tenant::Global, &[]);
    let analyzers = Arc::new(AnalyzerRegistry::with_builtins());
    let segs = vec![build_segment(40, 3)];

    let req1 = AsyncSearchSubmitRequest::new(SearchRequest::new(
        "idx",
        Query::MatchAll(MatchAllQuery::default()),
    ))
    .with_wait_for_completion_timeout_ms(60_000)
    .with_keep_on_completion(true)
    .with_keep_alive_ms(5_000);
    let r1 = svc
        .submit(segs.clone(), req1, Arc::clone(&analyzers), &sec)
        .expect("first stored response");
    let id1 = r1.id.expect("id1");
    assert_eq!(r1.expiration_time_in_millis, 15_000);

    // Second insert exceeds max_stored_bytes -> HTTP 429 CircuitBreaking.
    let req2 = AsyncSearchSubmitRequest::new(SearchRequest::new(
        "idx",
        Query::MatchAll(MatchAllQuery::default()),
    ))
    .with_wait_for_completion_timeout_ms(60_000)
    .with_keep_on_completion(true)
    .with_keep_alive_ms(5_000);
    let err = svc
        .submit(segs.clone(), req2, Arc::clone(&analyzers), &sec)
        .unwrap_err();
    assert!(
        matches!(err, QuorixError::CircuitBreaking { .. }),
        "expected CircuitBreaking 429, got {err:?}"
    );

    // Refresh TTL via `get` keep_alive override.
    now.store(12_000, Ordering::SeqCst);
    let refreshed = svc.get(&id1, None, Some("10s"), &sec).expect("refresh ttl");
    assert_eq!(refreshed.expiration_time_in_millis, 22_000);

    // At 16s it must still be alive because keep_alive was refreshed to 22s.
    let early_sweep = svc.store().sweep_expired(16_000);
    assert_eq!(early_sweep.evicted_entries, 0);

    // Advance past 22s -> sweep evicts it and frees bytes so a new submit succeeds.
    now.store(22_000, Ordering::SeqCst);
    let swept = svc.store().sweep_expired(22_000);
    assert_eq!(swept.evicted_entries, 1);
    assert!(swept.freed_bytes > 0);
    assert_eq!(svc.store().stored_count(), 0);
    assert_eq!(svc.store().stored_bytes(), 0);

    let req3 = AsyncSearchSubmitRequest::new(SearchRequest::new(
        "idx",
        Query::MatchAll(MatchAllQuery::default()),
    ))
    .with_wait_for_completion_timeout_ms(60_000)
    .with_keep_on_completion(true)
    .with_keep_alive_ms(5_000);
    let r3 = svc
        .submit(segs, req3, analyzers, &sec)
        .expect("after sweep");
    assert!(r3.id.is_some());
}

#[test]
fn cross_tenant_isolation_and_admin_override() {
    let (_now, clock) = make_clock(50_000);
    let svc = make_service(AsyncSearchConfig::default(), clock);
    let alice_t1 = user_sec("alice", Tenant::Custom("t1".to_owned()), &[]);
    let bob_t1 = user_sec("bob", Tenant::Custom("t1".to_owned()), &[]);
    let alice_t2 = user_sec("alice", Tenant::Custom("t2".to_owned()), &[]);
    let admin = user_sec("root", Tenant::Global, &["admin"]);
    let analyzers = Arc::new(AnalyzerRegistry::with_builtins());
    let segs = vec![build_segment(50, 2)];

    let req = AsyncSearchSubmitRequest::new(SearchRequest::new(
        "logs",
        Query::MatchAll(MatchAllQuery::default()),
    ))
    .with_wait_for_completion_timeout_ms(60_000)
    .with_keep_on_completion(true);
    let resp = svc.submit(segs, req, analyzers, &alice_t1).expect("submit");
    let id = resp.id.expect("id");

    // Different user same tenant -> Forbidden.
    assert!(matches!(
        svc.get(&id, None, None, &bob_t1),
        Err(QuorixError::Forbidden { .. })
    ));
    assert!(matches!(
        svc.status(&id, &bob_t1),
        Err(QuorixError::Forbidden { .. })
    ));
    assert!(matches!(
        svc.delete(&id, &bob_t1),
        Err(QuorixError::Forbidden { .. })
    ));

    // Same user different tenant -> Forbidden.
    assert!(matches!(
        svc.get(&id, None, None, &alice_t2),
        Err(QuorixError::Forbidden { .. })
    ));
    assert!(matches!(
        svc.status(&id, &alice_t2),
        Err(QuorixError::Forbidden { .. })
    ));
    assert!(matches!(
        svc.delete(&id, &alice_t2),
        Err(QuorixError::Forbidden { .. })
    ));

    // Admin allowed across tenants.
    assert!(svc.get(&id, None, None, &admin).is_ok());
    assert!(svc.status(&id, &admin).is_ok());
    assert!(svc.delete(&id, &admin).expect("admin delete").acknowledged);
    assert_eq!(svc.store().stored_count(), 0);
}

#[test]
fn dto_sonic_rs_round_trip_and_node_scoped_stats() {
    let (_now, clock) = make_clock(75_000);
    let svc = make_service(AsyncSearchConfig::default(), clock);
    let sec = user_sec("alice", Tenant::Global, &[]);
    let analyzers = Arc::new(AnalyzerRegistry::with_builtins());
    let segs = vec![build_segment(60, 4)];

    let req = AsyncSearchSubmitRequest::new(SearchRequest::new(
        "logs",
        Query::MatchAll(MatchAllQuery::default()),
    ))
    .with_wait_for_completion_timeout_ms(60_000)
    .with_keep_on_completion(true);
    let resp = svc.submit(segs, req, analyzers, &sec).expect("submit");
    let id = resp.id.clone().expect("id");

    // Round-trip AsyncSearchResponse via sonic_rs.
    let resp_json = sonic_rs::to_string(&resp).expect("serialize response");
    let resp_back: AsyncSearchResponse =
        sonic_rs::from_str(&resp_json).expect("deserialize response");
    assert_eq!(resp, resp_back);

    // Round-trip AsyncSearchStatusResponse.
    let st = svc.status(&id, &sec).expect("status");
    let st_json = sonic_rs::to_string(&st).expect("serialize status");
    assert!(!st_json.contains("\"hits\""));
    let st_back: AsyncSearchStatusResponse =
        sonic_rs::from_str(&st_json).expect("deserialize status");
    assert_eq!(st, st_back);

    // Round-trip AsyncSearchStatsResponse + node-scoped filtering.
    let stats_local = svc.stats_for_nodes(&["_local".to_owned()]);
    assert_eq!(stats_local.stored_responses, 1);
    assert_eq!(stats_local.persisted_responses, 1);
    assert!(stats_local.stored_bytes > 0);
    let stats_json = sonic_rs::to_string(&stats_local).expect("serialize stats");
    let stats_back: AsyncSearchStatsResponse =
        sonic_rs::from_str(&stats_json).expect("deserialize stats");
    assert_eq!(stats_local, stats_back);

    let stats_miss = svc.stats_for_nodes(&["other-node".to_owned()]);
    assert!(stats_miss.nodes.is_empty());
    assert_eq!(stats_miss.stored_responses, 0);

    // Round-trip AsyncSearchDeleteResponse.
    let del = svc.delete(&id, &sec).expect("delete");
    let del_json = sonic_rs::to_string(&del).expect("serialize delete");
    let del_back: AsyncSearchDeleteResponse =
        sonic_rs::from_str(&del_json).expect("deserialize delete");
    assert_eq!(del, del_back);
}
