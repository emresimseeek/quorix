//! Integration tests for node-local `_tasks` registry, `_cancel` propagation, `SecurityContext`
//! isolation, and live `LocalSearchCoordinator::search_tracked` cancellation.

#![deny(unsafe_code)]

use std::sync::Arc;
#[cfg(not(miri))]
use std::sync::{Condvar, Mutex};
#[cfg(not(miri))]
use std::thread;
#[cfg(not(miri))]
use std::time::Duration;

#[cfg(not(miri))]
use bytes::Bytes;

#[cfg(not(miri))]
use quorix_common::{BoxFuture, EffectiveLiveDocs, FieldId, InternalSystemPrivilege, QuorixResult};
use quorix_common::{
    BreakerKind, BreakerLimits, CircuitBreakerRegistry, PoolConfig, Principal, QuorixError,
    SecurityContext, SegmentUlid, Tenant, ThreadPoolRegistry, ThreadPoolRegistryConfig,
};
#[cfg(not(miri))]
use quorix_index::{
    FieldBm25Stats, ScopedBkdReader, ScopedDocValues, ScopedIdIndex, ScopedPositions,
    ScopedPostings, ScopedTermDict, ScopedVectorReader,
};
use quorix_index::{
    FieldInfoEntry, FieldInfosProto, QsegReader, QsegSegmentReader, QsegWriter, SegmentReader,
};
use quorix_query::{AnalyzerRegistry, Query, ScriptQuery, ScriptSpec};
use quorix_search::{
    ACTION_BULK, ACTION_SEARCH, CancelTasksRequest, CancelTasksResponse, GetTaskResponse,
    ListTasksRequest, ListTasksResponse, LocalSearchCoordinator, SearchRequest, TASK_TYPE_DIRECT,
    TASK_TYPE_TRANSPORT, TaskGroupBy, TaskRegistry, TaskRetries, TaskSpec, TaskStatus,
};

fn user_sec(name: &str, tenant: Tenant, roles: &[&str]) -> SecurityContext {
    SecurityContext::new(
        Principal::new(name).with_roles(roles.iter().map(|r| (*r).to_owned()).collect()),
        tenant,
        1,
    )
}

fn fixed_clock(ms: u64) -> Arc<dyn Fn() -> u64 + Send + Sync> {
    Arc::new(move || ms)
}

fn make_registry() -> Arc<TaskRegistry> {
    Arc::new(TaskRegistry::with_clock(
        "node-1",
        "quorix-node-1",
        vec!["data".to_owned(), "ingest".to_owned()],
        fixed_clock(1_735_000_000_000),
    ))
}

#[cfg(not(miri))]
fn build_large_empty_segment(seed: u64, doc_count: u32) -> Arc<dyn SegmentReader> {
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

/// Holds a segment in flight until the test lets go, so a cancel always lands mid-search.
#[cfg(not(miri))]
struct SegmentGate {
    state: Mutex<(bool, bool)>, // (entered, released)
    cvar: Condvar,
}

#[cfg(not(miri))]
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
        // The guard only protects against a hang.
        let _ = self
            .cvar
            .wait_timeout_while(guard, Duration::from_secs(60), |s| !s.1)
            .expect("gate wait");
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

#[cfg(not(miri))]
struct GatedSegmentReader {
    inner: Arc<dyn SegmentReader>,
    gate: Arc<SegmentGate>,
}

#[cfg(not(miri))]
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

#[cfg(not(miri))]
fn make_pools(search_threads: usize) -> Arc<ThreadPoolRegistry> {
    let cfg = ThreadPoolRegistryConfig::default_for_cores(search_threads)
        .with_search(PoolConfig::new(search_threads, 64).expect("valid pool config"));
    Arc::new(ThreadPoolRegistry::new(cfg).expect("pool registry"))
}

#[test]
fn list_get_cancel_and_json_round_trip() {
    let reg = make_registry();
    let sec = user_sec("alice", Tenant::Global, &[]);

    let status = TaskStatus {
        total: 1000,
        updated: 250,
        created: 0,
        deleted: 0,
        batches: 1,
        version_conflicts: 0,
        noops: 0,
        retries: TaskRetries { bulk: 0, search: 1 },
        throttled_millis: 0,
        requests_per_second: -1.0,
        throttled_until_millis: 0,
        message: Some("running".to_owned()),
    };

    let g_search = reg.register(
        TaskSpec::new(ACTION_SEARCH)
            .with_type(TASK_TYPE_TRANSPORT)
            .with_description("indices[logs], types[], search_type[QUERY_THEN_FETCH]")
            .with_header("X-Request-Id", "req-1")
            .with_status(status)
            .with_target_indices(vec!["logs".to_owned()]),
        &sec,
    );
    let g_bulk = reg.register(
        TaskSpec::new(ACTION_BULK)
            .with_type(TASK_TYPE_DIRECT)
            .with_description("requests[500]")
            .with_target_indices(vec!["events".to_owned()]),
        &sec,
    );
    let g_uncancellable = reg.register(
        TaskSpec::new("cluster:monitor/health")
            .with_cancellable(false)
            .with_description("health check"),
        &sec,
    );

    // 1. list_tasks with group_by = nodes (default), detailed = false omits description.
    let list_res = reg
        .list_tasks(
            &ListTasksRequest {
                nodes: vec!["_local".to_owned()],
                actions: vec!["indices:data/*".to_owned()],
                detailed: false,
                group_by: TaskGroupBy::Nodes,
                ..Default::default()
            },
            &sec,
        )
        .expect("list_tasks");
    let json = sonic_rs::to_string(&list_res).expect("serialize ListTasksResponse");
    assert!(json.contains("\"type\":\"transport\""));
    assert!(json.contains("\"type\":\"direct\""));
    assert!(!json.contains("search_type[QUERY_THEN_FETCH]"));
    assert!(!json.contains("\"description\""));
    let round_trip: ListTasksResponse =
        sonic_rs::from_str(&json).expect("deserialize ListTasksResponse");
    assert_eq!(round_trip, list_res);
    let node_tasks = &round_trip.nodes.as_ref().expect("nodes")["node-1"].tasks;
    assert_eq!(node_tasks.len(), 2);
    assert!(node_tasks.contains_key(g_search.task_id()));
    assert!(node_tasks.contains_key(g_bulk.task_id()));

    // Wildcard node mismatch returns empty map.
    let miss = reg
        .list_tasks(
            &ListTasksRequest {
                nodes: vec!["other-*".to_owned()],
                group_by: TaskGroupBy::Nodes,
                ..Default::default()
            },
            &sec,
        )
        .expect("list_tasks miss");
    assert!(miss.nodes.expect("nodes").is_empty());

    // 2. get_task with detailed = true round-trip.
    let get_res = reg
        .get_task(g_search.task_id(), true, &sec)
        .expect("get_task");
    assert!(!get_res.completed);
    assert_eq!(
        get_res.task.description.as_deref(),
        Some("indices[logs], types[], search_type[QUERY_THEN_FETCH]")
    );
    assert_eq!(
        get_res.task.headers.get("X-Request-Id").map(String::as_str),
        Some("req-1")
    );
    let get_json = sonic_rs::to_string(&get_res).expect("serialize GetTaskResponse");
    let get_rt: GetTaskResponse =
        sonic_rs::from_str(&get_json).expect("deserialize GetTaskResponse");
    assert_eq!(get_rt, get_res);

    // Non-cancellable task rejects cancel_task with IllegalArgument.
    assert!(matches!(
        reg.cancel_task(g_uncancellable.task_id(), &sec),
        Err(QuorixError::IllegalArgument { .. })
    ));
    // Missing or malformed task ids return proper errors.
    assert!(matches!(
        reg.get_task("node-1:9999", false, &sec),
        Err(QuorixError::ResourceNotFound { .. })
    ));
    assert!(matches!(
        reg.get_task("other-node:1", false, &sec),
        Err(QuorixError::ResourceNotFound { .. })
    ));
    assert!(matches!(
        reg.get_task("bad-id", false, &sec),
        Err(QuorixError::IllegalArgument { .. })
    ));

    // 3. cancel_task (single).
    let cancel_one = reg
        .cancel_task(g_search.task_id(), &sec)
        .expect("cancel_task");
    assert_eq!(cancel_one.cancelled_count(), 1);
    assert!(g_search.token().is_cancelled());
    assert!(!g_bulk.token().is_cancelled());
    let cancel_json = sonic_rs::to_string(&cancel_one).expect("serialize CancelTasksResponse");
    let cancel_rt: CancelTasksResponse =
        sonic_rs::from_str(&cancel_json).expect("deserialize CancelTasksResponse");
    assert_eq!(cancel_rt, cancel_one);

    // 4. cancel_tasks (wildcard match).
    let cancel_all = reg
        .cancel_tasks(
            &CancelTasksRequest {
                actions: vec!["indices:data/write/*".to_owned()],
                ..Default::default()
            },
            &sec,
        )
        .expect("cancel_tasks");
    assert_eq!(cancel_all.cancelled_count(), 1);
    assert!(g_bulk.token().is_cancelled());
    assert!(!g_uncancellable.token().is_cancelled());

    // RAII drop cleans up registry.
    drop(g_search);
    drop(g_bulk);
    drop(g_uncancellable);
    assert_eq!(reg.active_count(), 0);
}

#[test]
fn group_by_modes_and_parent_child_cancel_cascade() {
    let reg = make_registry();
    let sec = user_sec("alice", Tenant::Global, &[]);

    let root = reg.register(
        TaskSpec::new(ACTION_SEARCH).with_description("root query"),
        &sec,
    );
    let child_a = reg.register(
        TaskSpec::new("indices:data/read/search[phase/query]")
            .with_parent_task_id(Some(root.task_id().to_owned()))
            .with_description("shard 0"),
        &sec,
    );
    let grandchild = reg.register(
        TaskSpec::new("indices:data/read/search[phase/fetch/id]")
            .with_parent_task_id(Some(child_a.task_id().to_owned()))
            .with_description("fetch 0"),
        &sec,
    );
    let other_root = reg.register(TaskSpec::new(ACTION_BULK).with_description("bulk"), &sec);

    // group_by = none: flat map of all 4 tasks.
    let flat = reg
        .list_tasks(
            &ListTasksRequest {
                group_by: TaskGroupBy::None,
                ..Default::default()
            },
            &sec,
        )
        .expect("flat");
    assert_eq!(flat.tasks.expect("tasks").len(), 4);

    // group_by = parents: 2 top-level roots, with child_a -> grandchild nested inside root.
    let grouped = reg
        .list_tasks(
            &ListTasksRequest {
                group_by: TaskGroupBy::Parents,
                detailed: true,
                ..Default::default()
            },
            &sec,
        )
        .expect("parents");
    let roots = grouped.tasks.expect("tasks");
    assert_eq!(roots.len(), 2);
    let root_info = &roots[root.task_id()];
    assert_eq!(root_info.children.len(), 1);
    assert_eq!(root_info.children[0].task_id(), child_a.task_id());
    assert_eq!(root_info.children[0].children.len(), 1);
    assert_eq!(
        root_info.children[0].children[0].task_id(),
        grandchild.task_id()
    );

    // Filter by parent_task_id in cancel_tasks cancels child_a and cascades to grandchild.
    let cancelled = reg
        .cancel_tasks(
            &CancelTasksRequest {
                parent_task_id: Some(root.task_id().to_owned()),
                ..Default::default()
            },
            &sec,
        )
        .expect("cancel children");
    assert_eq!(cancelled.cancelled_count(), 2);
    assert!(!root.token().is_cancelled());
    assert!(child_a.token().is_cancelled());
    assert!(grandchild.token().is_cancelled());
    assert!(!other_root.token().is_cancelled());

    // Dropping guards removes all tasks cleanly.
    drop(grandchild);
    drop(child_a);
    drop(root);
    drop(other_root);
    assert_eq!(reg.active_count(), 0);
}

#[test]
fn cross_tenant_and_cross_principal_security_isolation() {
    let reg = make_registry();
    let alice_t1 = user_sec("alice", Tenant::Custom("tenant-a".to_owned()), &[]);
    let bob_t1 = user_sec("bob", Tenant::Custom("tenant-a".to_owned()), &[]);
    let alice_t2 = user_sec("alice", Tenant::Custom("tenant-b".to_owned()), &[]);
    let anon = SecurityContext::unrestricted();
    let admin = user_sec("ops-admin", Tenant::Global, &["admin"]);
    let super_admin = user_sec("security-admin", Tenant::Global, &["all_access"]);

    let g_alice_t1 = reg.register(
        TaskSpec::new(ACTION_SEARCH)
            .with_description("CONFIDENTIAL_TENANT_A_QUERY=ssn:123-45-6789")
            .with_target_indices(vec!["tenant-a-pii".to_owned()]),
        &alice_t1,
    );
    let g_bob_t1 = reg.register(
        TaskSpec::new(ACTION_SEARCH)
            .with_description("BOB_QUERY=orders")
            .with_target_indices(vec!["tenant-a-orders".to_owned()]),
        &bob_t1,
    );
    let g_alice_t2 = reg.register(
        TaskSpec::new(ACTION_SEARCH)
            .with_description("TENANT_B_SECRET_QUERY")
            .with_target_indices(vec!["tenant-b-logs".to_owned()]),
        &alice_t2,
    );

    // Same tenant, different principal: bob cannot see alice's task or description.
    let bob_view = reg
        .list_tasks(
            &ListTasksRequest {
                detailed: true,
                group_by: TaskGroupBy::None,
                ..Default::default()
            },
            &bob_t1,
        )
        .expect("bob list");
    let bob_json = sonic_rs::to_string(&bob_view).expect("serialize");
    assert!(!bob_json.contains("CONFIDENTIAL_TENANT_A_QUERY"));
    assert!(!bob_json.contains("TENANT_B_SECRET_QUERY"));
    assert_eq!(bob_view.tasks.expect("tasks").len(), 1);

    // Same principal, different tenant: alice in tenant-b cannot see alice in tenant-a.
    let alice_t2_view = reg
        .list_tasks(
            &ListTasksRequest {
                detailed: true,
                group_by: TaskGroupBy::None,
                ..Default::default()
            },
            &alice_t2,
        )
        .expect("alice_t2 list");
    let alice_t2_json = sonic_rs::to_string(&alice_t2_view).expect("serialize");
    assert!(!alice_t2_json.contains("CONFIDENTIAL_TENANT_A_QUERY"));
    assert!(alice_t2_json.contains("TENANT_B_SECRET_QUERY"));
    assert_eq!(alice_t2_view.tasks.expect("tasks").len(), 1);

    // Anonymous caller sees nothing.
    let anon_view = reg
        .list_tasks(
            &ListTasksRequest {
                detailed: true,
                group_by: TaskGroupBy::None,
                ..Default::default()
            },
            &anon,
        )
        .expect("anon list");
    assert!(anon_view.tasks.expect("tasks").is_empty());

    // Direct get_task and cancel_task are rejected with Forbidden across principal/tenant.
    assert!(matches!(
        reg.get_task(g_alice_t1.task_id(), true, &bob_t1),
        Err(QuorixError::Forbidden { .. })
    ));
    assert!(matches!(
        reg.cancel_task(g_alice_t1.task_id(), &bob_t1),
        Err(QuorixError::Forbidden { .. })
    ));
    assert!(matches!(
        reg.get_task(g_alice_t1.task_id(), true, &alice_t2),
        Err(QuorixError::Forbidden { .. })
    ));
    assert!(matches!(
        reg.cancel_task(g_alice_t1.task_id(), &alice_t2),
        Err(QuorixError::Forbidden { .. })
    ));

    // Bulk cancel by bob only cancels bob's own task.
    let bob_cancel = reg
        .cancel_tasks(&CancelTasksRequest::default(), &bob_t1)
        .expect("bob bulk cancel");
    assert_eq!(bob_cancel.cancelled_count(), 1);
    assert!(g_bob_t1.token().is_cancelled());
    assert!(!g_alice_t1.token().is_cancelled());
    assert!(!g_alice_t2.token().is_cancelled());

    // Admin and all_access roles see all 3 tasks with full descriptions.
    for privileged in [&admin, &super_admin] {
        let view = reg
            .list_tasks(
                &ListTasksRequest {
                    detailed: true,
                    group_by: TaskGroupBy::None,
                    ..Default::default()
                },
                privileged,
            )
            .expect("admin list");
        let tasks = view.tasks.expect("tasks");
        assert_eq!(tasks.len(), 3);
        assert_eq!(
            tasks[g_alice_t1.task_id()].description.as_deref(),
            Some("CONFIDENTIAL_TENANT_A_QUERY=ssn:123-45-6789")
        );
    }

    // Admin can cancel alice_t2's task across tenants.
    let admin_cancel = reg
        .cancel_task(g_alice_t2.task_id(), &admin)
        .expect("admin cancel");
    assert_eq!(admin_cancel.cancelled_count(), 1);
    assert!(g_alice_t2.token().is_cancelled());
}

#[test]
fn raii_guard_releases_circuit_breaker_memory_on_drop() {
    let reg = make_registry();
    let sec = user_sec("alice", Tenant::Global, &[]);
    let limits = BreakerLimits {
        parent: 1024 * 1024,
        request: 512 * 1024,
        fielddata: 256 * 1024,
        in_flight_requests: 256 * 1024,
        script: 128 * 1024,
        knn: 256 * 1024,
    };
    let breakers = CircuitBreakerRegistry::with_batch_size(limits, 0);
    let reservation = breakers
        .reserve(BreakerKind::Request, 65_536)
        .expect("reserve request memory");
    assert_eq!(breakers.estimated_bytes(BreakerKind::Request), 65_536);

    let mut guard = reg.register(TaskSpec::new(ACTION_SEARCH), &sec);
    guard.attach_memory_reservation(reservation);
    assert_eq!(reg.active_count(), 1);
    assert_eq!(breakers.estimated_bytes(BreakerKind::Request), 65_536);

    drop(guard);
    assert_eq!(reg.active_count(), 0);
    assert_eq!(breakers.estimated_bytes(BreakerKind::Request), 0);
}

#[cfg(not(miri))]
#[test]
fn live_concurrent_search_tracked_cancels_and_releases_memory() {
    // A per-document Painless predicate cannot be answered from segment metadata, so the search
    // really scans every 1024-doc micro-batch (a bare `match_all` is a constant-time count).
    let gate = SegmentGate::new();
    let seg: Arc<dyn SegmentReader> = Arc::new(GatedSegmentReader {
        inner: build_large_empty_segment(0xCACE_1100, 8_000_000),
        gate: Arc::clone(&gate),
    });
    let pools = make_pools(2);
    let coordinator = LocalSearchCoordinator::new(pools);
    let analyzers = AnalyzerRegistry::with_builtins();
    let tasks = make_registry();
    let sec = user_sec("search-user", Tenant::Custom("t-live".to_owned()), &[]);

    let limits = BreakerLimits {
        parent: 4 * 1024 * 1024,
        request: 2 * 1024 * 1024,
        fielddata: 1024 * 1024,
        in_flight_requests: 1024 * 1024,
        script: 512 * 1024,
        knn: 1024 * 1024,
    };
    let breakers = Arc::new(CircuitBreakerRegistry::with_batch_size(limits, 0));
    let reservation = breakers
        .reserve(BreakerKind::Request, 128 * 1024)
        .expect("reserve");
    assert_eq!(breakers.estimated_bytes(BreakerKind::Request), 128 * 1024);

    let scan_script = ScriptSpec::painless(
        "int acc = 0; for (int i = 0; i < 64; i++) { acc += i; } return acc >= 0;",
    );
    let mut req = SearchRequest::new("huge-index", Query::Script(ScriptQuery::new(scan_script)));
    req.size = 0;

    let tasks_worker = Arc::clone(&tasks);
    let seg_worker = Arc::clone(&seg);
    let sec_worker = sec.clone();
    let coord_worker = coordinator.clone();

    let worker = thread::spawn(move || {
        coord_worker.search_tracked(
            &[seg_worker],
            &req,
            &analyzers,
            &sec_worker,
            &tasks_worker,
            "script scan over 8M docs",
            None,
            Some(reservation),
        )
    });

    // The search is held inside the segment, so it is registered and cannot have ended.
    gate.wait_until_entered();
    let listed = tasks
        .list_tasks(
            &ListTasksRequest {
                actions: vec![ACTION_SEARCH.to_owned()],
                group_by: TaskGroupBy::None,
                ..Default::default()
            },
            &sec,
        )
        .expect("list_tasks");
    let task_id = listed
        .tasks
        .and_then(|m| m.into_keys().next())
        .expect("registered search task");

    let cancel_res = tasks.cancel_task(&task_id, &sec).expect("cancel_task");
    assert_eq!(cancel_res.cancelled_count(), 1);
    gate.release();

    let search_res = worker.join().expect("worker join");

    // Search must abort cleanly with TaskCancelled.
    assert!(
        matches!(search_res, Err(QuorixError::TaskCancelled { .. })),
        "expected TaskCancelled, got {search_res:?}"
    );
    // Registry entry and circuit-breaker reservation must be released immediately on drop.
    assert_eq!(tasks.active_count(), 0);
    assert_eq!(breakers.estimated_bytes(BreakerKind::Request), 0);
}
