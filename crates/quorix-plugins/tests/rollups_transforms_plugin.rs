//! Integration tests: OpenSearch Rollups (12 ops) and Continuous Transforms (8 ops)
//! on the Virtual Bucket Job Scheduler, including transparent rollup query rewrite, paginated
//! composite checkpoints across simulated restarts, previews, CAS fencing, and creator FGAC.

#![cfg(feature = "plugin-rollups")]
#![deny(unsafe_code)]

use std::collections::{BTreeMap, BTreeSet};
use std::future::Future;
use std::sync::Arc;
use std::task::{Context, Poll, Waker};

use quorix_common::{DlsFilter, NodeId, Principal, QuorixClock, SecurityContext, SimClock, Tenant};
use quorix_plugins::rollups::{JsonValue, parse_json};
use quorix_plugins::scheduler::{FenceRejected, InMemoryJobLockStore, JobLockStore};
use quorix_plugins::{
    DataDocument, InMemoryDataBackend, PluginRegistry, PluginRequest, PluginResponse, PluginRouter,
    ROLLUP_API_OPERATIONS, RollupEngine, RollupRunOutcome, RollupsTransformsPluginRouter,
    TRANSFORM_API_OPERATIONS, TransformEngine, TransformRunOutcome, rewrite_rollup_query,
};

fn block_on<F: Future>(future: F) -> F::Output {
    let waker = Waker::noop();
    let mut cx = Context::from_waker(waker);
    let mut fut = std::pin::pin!(future);
    loop {
        match fut.as_mut().poll(&mut cx) {
            Poll::Ready(val) => return val,
            Poll::Pending => std::thread::yield_now(),
        }
    }
}

fn node(id: &str) -> NodeId {
    NodeId::new(id).expect("valid node id")
}

fn dispatch(
    registry: &PluginRegistry,
    method: &str,
    path: &str,
    body: &str,
    sec: &SecurityContext,
) -> PluginResponse {
    dispatch_with_query(registry, method, path, body, &[], sec)
}

fn dispatch_with_query(
    registry: &PluginRegistry,
    method: &str,
    path: &str,
    body: &str,
    query: &[(&str, &str)],
    sec: &SecurityContext,
) -> PluginResponse {
    let mut request = PluginRequest {
        method: method.to_owned(),
        path: path.to_owned(),
        body: body.as_bytes().to_vec(),
        ..PluginRequest::default()
    };
    for (key, value) in query {
        request.query.insert((*key).to_owned(), (*value).to_owned());
    }
    block_on(async {
        registry
            .dispatch(request, sec)
            .await
            .expect("rollup/transform route must be registered")
            .expect("plugin handler must not fail")
    })
}

fn response_json(resp: &PluginResponse) -> JsonValue {
    let text = std::str::from_utf8(&resp.body).expect("utf8 response");
    parse_json(text).unwrap_or_else(|err| {
        panic!(
            "invalid JSON response (status {}): {err}; body={text}",
            resp.status
        )
    })
}

fn doc(index: &str, id: &str, body: &str) -> DataDocument {
    DataDocument::new(index, id, parse_json(body).expect("valid document JSON"))
}

struct Harness {
    clock: Arc<SimClock>,
    backend: Arc<InMemoryDataBackend>,
    lock_store: Arc<InMemoryJobLockStore>,
    rollup: Arc<RollupEngine>,
    transform: Arc<TransformEngine>,
    registry: PluginRegistry,
}

fn harness(node_id: &str, epoch: u64) -> Harness {
    let clock = Arc::new(SimClock::new(1_700_000_000_000));
    let clock_dyn: Arc<dyn QuorixClock> = clock.clone();
    let backend = Arc::new(InMemoryDataBackend::new());
    let lock_store = Arc::new(InMemoryJobLockStore::new(Arc::clone(&clock_dyn)));
    let lock_dyn: Arc<dyn JobLockStore> = lock_store.clone();
    let rollup = Arc::new(RollupEngine::new(
        Arc::clone(&backend),
        Arc::clone(&lock_dyn),
        node(node_id),
        Arc::clone(&clock_dyn),
    ));
    rollup.set_bucket_epoch(epoch);
    let transform = Arc::new(TransformEngine::new(
        Arc::clone(&backend),
        Arc::clone(&lock_dyn),
        node(node_id),
        Arc::clone(&clock_dyn),
    ));
    transform.set_bucket_epoch(epoch);
    let router = Arc::new(RollupsTransformsPluginRouter::new(
        Arc::clone(&rollup),
        Arc::clone(&transform),
    ));
    let registry = PluginRegistry::new();
    registry.register(Arc::clone(&router) as Arc<dyn PluginRouter>);
    Harness {
        clock,
        backend,
        lock_store,
        rollup,
        transform,
        registry,
    }
}

fn admin() -> SecurityContext {
    SecurityContext::unrestricted()
}

fn low_privilege_reader() -> SecurityContext {
    SecurityContext::new(
        Principal::new("bob").with_roles(vec!["logs_reader".to_owned()]),
        Tenant::Global,
        1,
    )
}

const ROLLUP_BODY: &str = r#"{
  "job": {
    "enabled": true,
    "schedule": "*/5 * * * *",
    "source_index": "logs-*",
    "target_index": "logs-rollup",
    "page_size": 1000,
    "delay": 0,
    "continuous": true,
    "dimensions": [
      {"date_histogram": {"source_field": "@timestamp", "target_field": "timestamp", "fixed_interval": "1h"}},
      {"terms": {"source_field": "service", "target_field": "service"}}
    ],
    "metrics": [
      {"source_field": "latency", "target_field": "avg_latency", "metrics": [{"avg": {}}]},
      {"source_field": "latency", "target_field": "sum_latency", "metrics": [{"sum": {}}]},
      {"source_field": "latency", "target_field": "min_latency", "metrics": [{"min": {}}]},
      {"source_field": "latency", "target_field": "max_latency", "metrics": [{"max": {}}]},
      {"source_field": "latency", "target_field": "count_latency", "metrics": [{"value_count": {}}]}
    ]
  }
}"#;

const TRANSFORM_BODY: &str = r#"{
  "transform": {
    "enabled": true,
    "continuous": true,
    "schedule": "*/5 * * * *",
    "source_index": "logs-*",
    "target_index": "logs-transform",
    "page_size": 100,
    "data_selection_query": {"match_all": {}},
    "groups": [
      {"terms": {"source_field": "service", "target_field": "service"}}
    ],
    "aggregations": [
      {"sum": {"source_field": "amount", "target_field": "total_amount"}},
      {"avg": {"source_field": "amount", "target_field": "avg_amount"}},
      {"value_count": {"source_field": "amount", "target_field": "count_amount"}},
      {"cardinality": {"source_field": "user", "target_field": "unique_users"}},
      {"scripted_metric": {"expression": "doc['amount'].value * 2", "target_field": "double_amount"}}
    ]
  }
}"#;

#[test]
fn all_rollup_and_transform_routes_dispatch_without_501() {
    assert_eq!(ROLLUP_API_OPERATIONS.len(), 12);
    assert_eq!(TRANSFORM_API_OPERATIONS.len(), 8);
    let unique_rollup: BTreeSet<(&str, &str)> = ROLLUP_API_OPERATIONS.iter().copied().collect();
    assert_eq!(unique_rollup.len(), ROLLUP_API_OPERATIONS.len());
    let unique_transform: BTreeSet<(&str, &str)> =
        TRANSFORM_API_OPERATIONS.iter().copied().collect();
    assert_eq!(unique_transform.len(), TRANSFORM_API_OPERATIONS.len());

    let compiled = PluginRegistry::with_compiled_plugins();
    let plugins = compiled.list_plugins();
    assert!(
        plugins
            .iter()
            .any(|meta| meta.name == "rollup" && meta.component == "opensearch-rollup"),
        "compiled registry must expose opensearch-rollup"
    );
    let routes = compiled.list_routes();
    let rollup_routes = routes
        .iter()
        .filter(|route| route.path_pattern.contains("/_rollup/"))
        .count();
    let transform_routes = routes
        .iter()
        .filter(|route| route.path_pattern.contains("/_transform"))
        .count();
    assert_eq!(rollup_routes, 12);
    assert_eq!(transform_routes, 8);

    let h = harness("node-routes", 1);
    let sec = admin();
    let put_rollup = dispatch(
        &h.registry,
        "PUT",
        "/_plugins/_rollup/jobs/route-rollup",
        ROLLUP_BODY,
        &sec,
    );
    assert_eq!(put_rollup.status, 201);
    let put_transform = dispatch(
        &h.registry,
        "PUT",
        "/_plugins/_transform/route-transform",
        TRANSFORM_BODY,
        &sec,
    );
    assert_eq!(put_transform.status, 201);

    for (method, path) in ROLLUP_API_OPERATIONS {
        let concrete = path.replace("{id}", "route-rollup");
        let body = if *method == "PUT" { ROLLUP_BODY } else { "" };
        assert!(h.registry.matches_route(method, &concrete));
        let resp = dispatch(&h.registry, method, &concrete, body, &sec);
        assert_ne!(
            resp.status, 501,
            "{method} {concrete} returned scaffold 501"
        );
        assert!(
            resp.status < 500,
            "{method} {concrete} returned {}: {}",
            resp.status,
            String::from_utf8_lossy(&resp.body)
        );
    }
    for (method, path) in TRANSFORM_API_OPERATIONS {
        let concrete = path.replace("{id}", "route-transform");
        let body = match *method {
            "PUT" => TRANSFORM_BODY,
            "POST" if concrete.ends_with("/_preview") => TRANSFORM_BODY,
            _ => "",
        };
        assert!(h.registry.matches_route(method, &concrete));
        let resp = dispatch(&h.registry, method, &concrete, body, &sec);
        assert_ne!(
            resp.status, 501,
            "{method} {concrete} returned scaffold 501"
        );
        assert!(
            resp.status < 500,
            "{method} {concrete} returned {}: {}",
            resp.status,
            String::from_utf8_lossy(&resp.body)
        );
    }
}

#[test]
fn rollup_job_crud_and_optimistic_concurrency() {
    let h = harness("node-rollup-crud", 1);
    let sec = admin();

    let created = dispatch(
        &h.registry,
        "PUT",
        "/_plugins/_rollup/jobs/r-crud",
        ROLLUP_BODY,
        &sec,
    );
    assert_eq!(created.status, 201);
    let created_json = response_json(&created);
    assert_eq!(created_json.get_str("_id"), Some("r-crud"));
    assert_eq!(created_json.get_u64("_seq_no"), Some(0));
    assert_eq!(created_json.get_u64("_primary_term"), Some(1));
    assert_eq!(
        created_json
            .get("rollup")
            .and_then(|v| v.get_str("source_index")),
        Some("logs-*")
    );

    let fetched = dispatch(
        &h.registry,
        "GET",
        "/_plugins/_rollup/jobs/r-crud",
        "",
        &sec,
    );
    assert_eq!(fetched.status, 200);
    assert_eq!(response_json(&fetched).get_str("_id"), Some("r-crud"));

    let stale = dispatch_with_query(
        &h.registry,
        "PUT",
        "/_plugins/_rollup/jobs/r-crud",
        ROLLUP_BODY,
        &[("if_seq_no", "99"), ("if_primary_term", "1")],
        &sec,
    );
    assert_eq!(stale.status, 409);

    let updated = dispatch_with_query(
        &h.registry,
        "PUT",
        "/_plugins/_rollup/jobs/r-crud",
        ROLLUP_BODY,
        &[("if_seq_no", "0"), ("if_primary_term", "1")],
        &sec,
    );
    assert_eq!(updated.status, 200);
    assert_eq!(response_json(&updated).get_u64("_seq_no"), Some(1));

    let stale_delete = dispatch_with_query(
        &h.registry,
        "DELETE",
        "/_plugins/_rollup/jobs/r-crud",
        "",
        &[("if_seq_no", "0")],
        &sec,
    );
    assert_eq!(stale_delete.status, 409);

    let deleted = dispatch_with_query(
        &h.registry,
        "DELETE",
        "/_plugins/_rollup/jobs/r-crud",
        "",
        &[("if_seq_no", "1"), ("if_primary_term", "1")],
        &sec,
    );
    assert_eq!(deleted.status, 200);
    assert_eq!(response_json(&deleted).get_str("result"), Some("deleted"));

    let missing = dispatch(
        &h.registry,
        "GET",
        "/_plugins/_rollup/jobs/r-crud",
        "",
        &sec,
    );
    assert_eq!(missing.status, 404);
}

#[test]
fn rollup_start_stop_explain_and_authorization() {
    let h = harness("node-rollup-lifecycle", 1);
    let sec = admin();
    assert_eq!(
        dispatch(
            &h.registry,
            "PUT",
            "/_plugins/_rollup/jobs/r-life",
            ROLLUP_BODY,
            &sec
        )
        .status,
        201
    );

    let started = dispatch(
        &h.registry,
        "POST",
        "/_plugins/_rollup/jobs/r-life/_start",
        "",
        &sec,
    );
    assert_eq!(started.status, 200);
    assert_eq!(response_json(&started).get_bool("acknowledged"), Some(true));

    let explain = dispatch(
        &h.registry,
        "GET",
        "/_plugins/_rollup/jobs/r-life/_explain",
        "",
        &sec,
    );
    assert_eq!(explain.status, 200);
    let explain_json = response_json(&explain);
    let entry = explain_json.get("r-life").expect("explain keyed by job id");
    assert_eq!(
        entry.get("metadata").and_then(|m| m.get_str("status")),
        Some("started")
    );
    assert_eq!(
        entry.get("metadata").and_then(|m| m.get_bool("started")),
        Some(true)
    );

    let stopped = dispatch(
        &h.registry,
        "POST",
        "/_plugins/_rollup/jobs/r-life/_stop",
        "",
        &sec,
    );
    assert_eq!(stopped.status, 200);
    let explain_stopped = response_json(&dispatch(
        &h.registry,
        "GET",
        "/_plugins/_rollup/jobs/r-life/_explain",
        "",
        &sec,
    ));
    assert_eq!(
        explain_stopped
            .get("r-life")
            .and_then(|e| e.get("metadata"))
            .and_then(|m| m.get_str("status")),
        Some("stopped")
    );

    let low = low_privilege_reader();
    assert_eq!(
        dispatch(
            &h.registry,
            "POST",
            "/_plugins/_rollup/jobs/r-life/_start",
            "",
            &low
        )
        .status,
        403
    );
    assert_eq!(
        dispatch(
            &h.registry,
            "PUT",
            "/_plugins/_rollup/jobs/r-life",
            ROLLUP_BODY,
            &low
        )
        .status,
        403
    );
    assert_eq!(
        dispatch(
            &h.registry,
            "GET",
            "/_plugins/_rollup/jobs/r-life",
            "",
            &low
        )
        .status,
        200
    );
}

#[test]
fn rollup_incremental_execution_and_fenced_checkpointing() {
    let h = harness("node-rollup-exec", 1);
    let sec = admin();
    let base = 1_700_000_000_000u64 - 10 * 3_600_000;
    let hour = 3_600_000u64;
    let docs = [
        ("1", base + 1_000, "api", 10.0),
        ("2", base + 2_000, "api", 20.0),
        ("3", base + 3_000, "db", 30.0),
        ("4", base + hour + 1_000, "api", 40.0),
        ("5", base + hour + 2_000, "db", 50.0),
    ];
    for (id, ts, service, latency) in docs {
        h.backend.add_document(doc(
            "logs-app",
            id,
            &format!(r#"{{"@timestamp":{ts},"service":"{service}","latency":{latency}}}"#),
        ));
    }
    let body = ROLLUP_BODY.replace("logs-*", "logs-app");
    assert_eq!(
        dispatch(
            &h.registry,
            "PUT",
            "/_plugins/_rollup/jobs/r-exec",
            &body,
            &sec
        )
        .status,
        201
    );
    assert_eq!(
        dispatch(
            &h.registry,
            "POST",
            "/_plugins/_rollup/jobs/r-exec/_start",
            "",
            &sec
        )
        .status,
        200
    );

    let report = h.rollup.execute_job("r-exec").expect("first rollup run");
    assert_eq!(report.processed_docs, 5);
    assert_eq!(report.buckets_written, 4);
    assert_eq!(report.docs_inserted, 4);
    assert_eq!(report.checkpoint.docs_processed, 5);
    assert_eq!(report.checkpoint.executions, 1);
    assert_eq!(report.checkpoint.last_doc_id.as_deref(), Some("5"));
    assert_eq!(
        report.checkpoint.last_processed_timestamp_ms,
        Some(base + hour + 2_000)
    );
    assert!(report.fence_seq_no.is_some());

    let target = h.backend.documents_in_index("logs-rollup");
    assert_eq!(target.len(), 4);
    let by_key = target_summaries(&target);
    let hour0 = base / hour * hour;
    let hour1 = (base + hour) / hour * hour;
    let api0 = by_key
        .get(&(hour0 as i64, "api".to_owned()))
        .expect("hour0 api bucket");
    assert_eq!(api0.get_u64("doc_count"), Some(2));
    assert_eq!(api0.get_f64("avg_latency"), Some(15.0));
    assert_eq!(api0.get_f64("sum_latency"), Some(30.0));
    assert_eq!(api0.get_f64("min_latency"), Some(10.0));
    assert_eq!(api0.get_f64("max_latency"), Some(20.0));
    assert_eq!(api0.get_u64("count_latency"), Some(2));
    let db0 = by_key
        .get(&(hour0 as i64, "db".to_owned()))
        .expect("hour0 db bucket");
    assert_eq!(db0.get_u64("doc_count"), Some(1));
    assert_eq!(db0.get_f64("avg_latency"), Some(30.0));
    let api1 = by_key
        .get(&(hour1 as i64, "api".to_owned()))
        .expect("hour1 api bucket");
    assert_eq!(api1.get_u64("doc_count"), Some(1));
    assert_eq!(api1.get_f64("avg_latency"), Some(40.0));

    // Re-running the exact same scheduled slot is CAS-fenced with zero side effects.
    let duplicate =
        h.rollup
            .run_job_at("r-exec", report.scheduled_slot_ms, h.rollup.bucket_epoch());
    assert!(matches!(
        duplicate,
        RollupRunOutcome::FenceRejected(FenceRejected::AlreadyExecuted { .. })
    ));
    assert_eq!(h.backend.documents_in_index("logs-rollup").len(), 4);

    // Add documents in the current latest hour and in a new hour, advance clock, and run again.
    h.backend.add_document(doc(
        "logs-app",
        "6",
        &format!(
            r#"{{"@timestamp":{},"service":"api","latency":60.0}}"#,
            base + hour + 3_000
        ),
    ));
    h.backend.add_document(doc(
        "logs-app",
        "7",
        &format!(
            r#"{{"@timestamp":{},"service":"api","latency":100.0}}"#,
            base + 2 * hour + 1_000
        ),
    ));
    h.backend.add_document(doc(
        "logs-app",
        "8",
        &format!(
            r#"{{"@timestamp":{},"service":"api","latency":20.0}}"#,
            base + 2 * hour + 2_000
        ),
    ));
    h.clock.advance_ms(300_000);
    let report2 = h.rollup.execute_job("r-exec").expect("second rollup run");
    assert_eq!(report2.processed_docs, 3);
    assert_eq!(report2.buckets_written, 2);
    assert_eq!(report2.docs_inserted, 1);
    assert_eq!(report2.checkpoint.docs_processed, 8);
    assert_eq!(report2.checkpoint.executions, 2);
    let target_after = h.backend.documents_in_index("logs-rollup");
    assert_eq!(target_after.len(), 5);
    let by_key_after = target_summaries(&target_after);
    let api1_after = by_key_after
        .get(&(hour1 as i64, "api".to_owned()))
        .expect("hour1 api bucket updated");
    assert_eq!(api1_after.get_u64("doc_count"), Some(2));
    assert_eq!(api1_after.get_f64("avg_latency"), Some(50.0));
    assert_eq!(api1_after.get_f64("sum_latency"), Some(100.0));
    assert_eq!(api1_after.get_f64("min_latency"), Some(40.0));
    assert_eq!(api1_after.get_f64("max_latency"), Some(60.0));
    let hour2 = (base + 2 * hour) / hour * hour;
    let api2 = by_key_after
        .get(&(hour2 as i64, "api".to_owned()))
        .expect("hour2 api bucket");
    assert_eq!(api2.get_u64("doc_count"), Some(2));
    assert_eq!(api2.get_f64("avg_latency"), Some(60.0));
    assert_eq!(api2.get_f64("sum_latency"), Some(120.0));
    assert_eq!(api2.get_f64("min_latency"), Some(20.0));
    assert_eq!(api2.get_f64("max_latency"), Some(100.0));
    assert!(
        h.lock_store
            .get_slot("r-exec", report.scheduled_slot_ms)
            .is_some()
    );

    let explain = response_json(&dispatch(
        &h.registry,
        "GET",
        "/_plugins/_rollup/jobs/r-exec/_explain",
        "",
        &sec,
    ));
    let checkpoint = explain
        .get("r-exec")
        .and_then(|e| e.get("checkpoint"))
        .expect("explain checkpoint");
    assert_eq!(checkpoint.get_u64("executions"), Some(2));
    assert_eq!(checkpoint.get_u64("docs_processed"), Some(8));
}

fn target_summaries(docs: &[DataDocument]) -> BTreeMap<(i64, String), JsonValue> {
    let mut out = BTreeMap::new();
    for doc in docs {
        let ts = doc
            .source
            .get_f64("timestamp")
            .map(|v| v as i64)
            .expect("timestamp");
        let service = doc.source.get_str("service").expect("service").to_owned();
        out.insert((ts, service), doc.source.clone());
    }
    out
}

#[test]
fn rollup_transparent_query_rewrite_matches_source_aggregations() {
    let h = harness("node-rollup-rewrite", 1);
    let sec = admin();
    let base = 1_700_000_000_000u64 - 10 * 3_600_000;
    let hour = 3_600_000u64;
    let docs = [
        ("1", base + 1_000, "api", 10.0),
        ("2", base + 2_000, "api", 20.0),
        ("3", base + 3_000, "db", 30.0),
        ("4", base + hour + 1_000, "api", 40.0),
        ("5", base + hour + 2_000, "api", 60.0),
        ("6", base + hour + 3_000, "db", 5.0),
    ];
    for (id, ts, service, latency) in docs {
        h.backend.add_document(doc(
            "logs-app",
            id,
            &format!(r#"{{"@timestamp":{ts},"service":"{service}","latency":{latency}}}"#),
        ));
    }
    let body = ROLLUP_BODY.replace("logs-*", "logs-app");
    assert_eq!(
        dispatch(
            &h.registry,
            "PUT",
            "/_plugins/_rollup/jobs/r-rewrite",
            &body,
            &sec
        )
        .status,
        201
    );
    h.rollup.execute_job("r-rewrite").expect("rollup execution");
    let job = h.rollup.get_job("r-rewrite").expect("job");

    let query = parse_json(
        r#"{
          "size": 0,
          "aggs": {
            "by_time": {
              "date_histogram": {"field": "@timestamp", "fixed_interval": "1h"},
              "aggs": {
                "by_service": {
                  "terms": {"field": "service", "size": 10},
                  "aggs": {
                    "avg_latency": {"avg": {"field": "latency"}},
                    "sum_latency": {"sum": {"field": "latency"}},
                    "min_latency": {"min": {"field": "latency"}},
                    "max_latency": {"max": {"field": "latency"}},
                    "cnt_latency": {"value_count": {"field": "latency"}}
                  }
                }
              }
            }
          }
        }"#,
    )
    .expect("query json");

    let rewritten = rewrite_rollup_query(&job, &query).expect("rewrite");
    assert_eq!(
        rewritten
            .get("_rollup")
            .and_then(|m| m.get_str("target_index")),
        Some("logs-rollup")
    );
    let by_time = rewritten
        .get("aggs")
        .and_then(|a| a.get("by_time"))
        .expect("by_time agg");
    assert_eq!(
        by_time
            .get("date_histogram")
            .and_then(|d| d.get_str("field")),
        Some("timestamp")
    );
    let by_service = by_time
        .get("aggs")
        .and_then(|a| a.get("by_service"))
        .expect("by_service agg");
    assert_eq!(
        by_service.get("terms").and_then(|t| t.get_str("field")),
        Some("service")
    );
    let metric_aggs = by_service.get("aggs").expect("metric aggs");
    assert_eq!(
        metric_aggs
            .get("avg_latency")
            .and_then(|a| a.get("weighted_avg"))
            .and_then(|w| w.get("value"))
            .and_then(|v| v.get_str("field")),
        Some("rollup_stats.latency.avg")
    );
    assert_eq!(
        metric_aggs
            .get("avg_latency")
            .and_then(|a| a.get("weighted_avg"))
            .and_then(|w| w.get("weight"))
            .and_then(|v| v.get_str("field")),
        Some("rollup_stats.latency.count")
    );
    assert_eq!(
        metric_aggs
            .get("sum_latency")
            .and_then(|a| a.get("sum"))
            .and_then(|s| s.get_str("field")),
        Some("rollup_stats.latency.sum")
    );
    assert_eq!(
        metric_aggs
            .get("cnt_latency")
            .and_then(|a| a.get("sum"))
            .and_then(|s| s.get_str("field")),
        Some("rollup_stats.latency.count")
    );

    let source_result = h
        .rollup
        .execute_source_search("r-rewrite", &query, &sec)
        .expect("source search");
    let rollup_result = h
        .rollup
        .execute_rollup_search("r-rewrite", &query, &sec)
        .expect("rollup search");
    let source_aggs = source_result.get("aggregations").expect("source aggs");
    let rollup_aggs = rollup_result.get("aggregations").expect("rollup aggs");
    assert_json_close(source_aggs, rollup_aggs, 1e-6);

    // Spot-check exact values in one bucket (hour1 api: 40 & 60 -> avg 50, sum 100).
    let buckets = source_aggs
        .get("by_time")
        .and_then(|v| v.get("buckets"))
        .and_then(JsonValue::as_array)
        .expect("buckets");
    assert_eq!(buckets.len(), 2);
    let hour1 = (base + hour) / hour * hour;
    let hour1_bucket = buckets
        .iter()
        .find(|b| b.get_f64("key") == Some(hour1 as f64))
        .expect("hour1 bucket");
    assert_eq!(hour1_bucket.get_u64("doc_count"), Some(3));
    let services = hour1_bucket
        .get("by_service")
        .and_then(|v| v.get("buckets"))
        .and_then(JsonValue::as_array)
        .expect("service buckets");
    let api = services
        .iter()
        .find(|b| b.get_str("key") == Some("api"))
        .expect("api bucket");
    assert_eq!(api.get_u64("doc_count"), Some(2));
    assert_eq!(
        api.get("avg_latency").and_then(|a| a.get_f64("value")),
        Some(50.0)
    );
    assert_eq!(
        api.get("cnt_latency").and_then(|a| a.get_f64("value")),
        Some(2.0)
    );
}

fn assert_json_close(left: &JsonValue, right: &JsonValue, tolerance: f64) {
    match (left, right) {
        (JsonValue::Number(a), JsonValue::Number(b)) => {
            assert!((a - b).abs() <= tolerance, "numbers differ: {a} vs {b}");
        }
        (JsonValue::Array(a), JsonValue::Array(b)) => {
            assert_eq!(
                a.len(),
                b.len(),
                "array length mismatch: {left:?} vs {right:?}"
            );
            for (x, y) in a.iter().zip(b.iter()) {
                assert_json_close(x, y, tolerance);
            }
        }
        (JsonValue::Object(a), JsonValue::Object(b)) => {
            let keys_a: BTreeSet<&String> = a.keys().collect();
            let keys_b: BTreeSet<&String> = b.keys().collect();
            assert_eq!(keys_a, keys_b, "object keys mismatch");
            for key in keys_a {
                assert_json_close(&a[key], &b[key], tolerance);
            }
        }
        _ => assert_eq!(left, right),
    }
}

#[test]
fn transform_job_crud_and_optimistic_concurrency() {
    let h = harness("node-transform-crud", 1);
    let sec = admin();
    let body = TRANSFORM_BODY.replace("logs-*", "logs-crud");

    let created = dispatch(
        &h.registry,
        "PUT",
        "/_plugins/_transform/t-crud",
        &body,
        &sec,
    );
    assert_eq!(created.status, 201);
    let created_json = response_json(&created);
    assert_eq!(created_json.get_str("_id"), Some("t-crud"));
    assert_eq!(created_json.get_u64("_seq_no"), Some(0));
    assert_eq!(
        created_json
            .get("transform")
            .and_then(|t| t.get_str("source_index")),
        Some("logs-crud")
    );

    let fetched = dispatch(&h.registry, "GET", "/_plugins/_transform/t-crud", "", &sec);
    assert_eq!(fetched.status, 200);
    assert_eq!(response_json(&fetched).get_str("_id"), Some("t-crud"));

    let list = dispatch(&h.registry, "GET", "/_plugins/_transform", "", &sec);
    assert_eq!(list.status, 200);
    let list_json = response_json(&list);
    assert_eq!(list_json.get_u64("total_transforms"), Some(1));
    assert_eq!(
        list_json
            .get("transforms")
            .and_then(JsonValue::as_array)
            .map(<[JsonValue]>::len),
        Some(1)
    );

    let stale = dispatch_with_query(
        &h.registry,
        "PUT",
        "/_plugins/_transform/t-crud",
        &body,
        &[("if_seq_no", "7")],
        &sec,
    );
    assert_eq!(stale.status, 409);
    let updated = dispatch_with_query(
        &h.registry,
        "PUT",
        "/_plugins/_transform/t-crud",
        &body,
        &[("if_seq_no", "0"), ("if_primary_term", "1")],
        &sec,
    );
    assert_eq!(updated.status, 200);
    assert_eq!(response_json(&updated).get_u64("_seq_no"), Some(1));

    let deleted = dispatch_with_query(
        &h.registry,
        "DELETE",
        "/_plugins/_transform/t-crud",
        "",
        &[("if_seq_no", "1")],
        &sec,
    );
    assert_eq!(deleted.status, 200);
    assert_eq!(response_json(&deleted).get_str("result"), Some("deleted"));
    assert_eq!(
        dispatch(&h.registry, "GET", "/_plugins/_transform/t-crud", "", &sec).status,
        404
    );
}

#[test]
fn transform_preview_returns_documents_without_writing_target() {
    let h = harness("node-transform-preview", 1);
    let sec = admin();
    h.backend.add_document(doc(
        "logs-preview",
        "1",
        r#"{"service":"api","status":"active","amount":10,"user":"u1"}"#,
    ));
    h.backend.add_document(doc(
        "logs-preview",
        "2",
        r#"{"service":"api","status":"active","amount":20,"user":"u2"}"#,
    ));
    h.backend.add_document(doc(
        "logs-preview",
        "3",
        r#"{"service":"db","status":"inactive","amount":5,"user":"u1"}"#,
    ));
    let body = r#"{
      "transform": {
        "source_index": "logs-preview",
        "target_index": "logs-preview-out",
        "page_size": 10,
        "data_selection_query": {"term": {"status": "active"}},
        "groups": [{"terms": {"source_field": "service", "target_field": "service"}}],
        "aggregations": [
          {"sum": {"source_field": "amount", "target_field": "total_amount"}},
          {"avg": {"source_field": "amount", "target_field": "avg_amount"}},
          {"value_count": {"source_field": "amount", "target_field": "count_amount"}},
          {"cardinality": {"source_field": "user", "target_field": "unique_users"}},
          {"scripted_metric": {"expression": "doc['amount'].value * 2", "target_field": "double_amount"}}
        ]
      }
    }"#;
    let resp = dispatch(
        &h.registry,
        "POST",
        "/_plugins/_transform/_preview",
        body,
        &sec,
    );
    assert_eq!(resp.status, 200);
    let json = response_json(&resp);
    assert_eq!(json.get_u64("total"), Some(1));
    let preview = json
        .get("preview")
        .and_then(JsonValue::as_array)
        .expect("preview array");
    assert_eq!(preview.len(), 1);
    let item = &preview[0];
    assert_eq!(item.get_str("service"), Some("api"));
    assert_eq!(item.get_u64("doc_count"), Some(2));
    assert_eq!(item.get_f64("total_amount"), Some(30.0));
    assert_eq!(item.get_f64("avg_amount"), Some(15.0));
    assert_eq!(item.get_u64("count_amount"), Some(2));
    assert_eq!(item.get_u64("unique_users"), Some(2));
    assert_eq!(item.get_f64("double_amount"), Some(60.0));
    assert!(
        h.backend.documents_in_index("logs-preview-out").is_empty(),
        "preview must not write to target_index"
    );
}

#[test]
fn transform_start_stop_explain_and_authorization() {
    let h = harness("node-transform-lifecycle", 1);
    let sec = admin();
    let body = TRANSFORM_BODY.replace("logs-*", "logs-life");
    assert_eq!(
        dispatch(
            &h.registry,
            "PUT",
            "/_plugins/_transform/t-life",
            &body,
            &sec
        )
        .status,
        201
    );
    assert_eq!(
        dispatch(
            &h.registry,
            "POST",
            "/_plugins/_transform/t-life/_start",
            "",
            &sec
        )
        .status,
        200
    );
    let explain = dispatch(
        &h.registry,
        "GET",
        "/_plugins/_transform/t-life/_explain",
        "",
        &sec,
    );
    assert_eq!(explain.status, 200);
    let explain_json = response_json(&explain);
    let entry = explain_json
        .get("t-life")
        .expect("explain keyed by transform id");
    assert_eq!(
        entry.get("metadata").and_then(|m| m.get_str("status")),
        Some("started")
    );
    assert_eq!(
        entry.get("metadata").and_then(|m| m.get_bool("started")),
        Some(true)
    );
    assert_eq!(
        dispatch(
            &h.registry,
            "POST",
            "/_plugins/_transform/t-life/_stop",
            "",
            &sec
        )
        .status,
        200
    );
    let explain_stopped = response_json(&dispatch(
        &h.registry,
        "GET",
        "/_plugins/_transform/t-life/_explain",
        "",
        &sec,
    ));
    assert_eq!(
        explain_stopped
            .get("t-life")
            .and_then(|e| e.get("metadata"))
            .and_then(|m| m.get_str("status")),
        Some("stopped")
    );

    let low = low_privilege_reader();
    assert_eq!(
        dispatch(
            &h.registry,
            "PUT",
            "/_plugins/_transform/t-life",
            &body,
            &low
        )
        .status,
        403
    );
    assert_eq!(
        dispatch(
            &h.registry,
            "POST",
            "/_plugins/_transform/t-life/_start",
            "",
            &low
        )
        .status,
        403
    );
    assert_eq!(
        dispatch(
            &h.registry,
            "GET",
            "/_plugins/_transform/t-life/_explain",
            "",
            &low
        )
        .status,
        200
    );
}

#[test]
fn transform_paginated_composite_checkpoint_survives_restart_with_zero_duplicates_or_skips() {
    let h = harness("node-transform-page", 1);
    let sec = admin();
    let seed_docs = [
        ("1", "s1", 10.0, "u1"),
        ("2", "s1", 20.0, "u2"),
        ("3", "s2", 30.0, "u1"),
        ("4", "s3", 40.0, "u3"),
        ("5", "s4", 50.0, "u1"),
        ("6", "s5", 60.0, "u2"),
    ];
    for (id, service, amount, user) in seed_docs {
        h.backend.add_document(doc(
            "logs-page",
            id,
            &format!(r#"{{"service":"{service}","amount":{amount},"user":"{user}"}}"#),
        ));
    }
    let body = r#"{
      "transform": {
        "enabled": true,
        "continuous": true,
        "schedule": "*/5 * * * *",
        "source_index": "logs-page",
        "target_index": "logs-page-out",
        "page_size": 2,
        "groups": [{"terms": {"source_field": "service", "target_field": "service"}}],
        "aggregations": [
          {"sum": {"source_field": "amount", "target_field": "total_amount"}},
          {"avg": {"source_field": "amount", "target_field": "avg_amount"}},
          {"value_count": {"source_field": "amount", "target_field": "count_amount"}}
        ]
      }
    }"#;
    assert_eq!(
        dispatch(
            &h.registry,
            "PUT",
            "/_plugins/_transform/t-page",
            body,
            &sec
        )
        .status,
        201
    );
    let job = h.transform.get_job("t-page").expect("stored transform");

    // Page 1: s1, s2.
    let page1 = h.transform.execute_page("t-page").expect("page1");
    assert_eq!(page1.buckets_in_page, 2);
    assert_eq!(page1.documents_inserted, 2);
    assert!(!page1.checkpoint.completed);
    assert!(page1.checkpoint.after_key.is_some());
    assert!(page1.checkpoint.after_key_key.is_some());
    assert_eq!(page1.checkpoint.pages_completed, 1);
    assert_eq!(h.backend.documents_in_index("logs-page-out").len(), 2);

    // Simulated restart: new engine instance sharing the backend persists checkpoint via backend.
    let clock_dyn: Arc<dyn QuorixClock> = h.clock.clone();
    let lock_dyn: Arc<dyn JobLockStore> = h.lock_store.clone();
    let restarted = TransformEngine::new(
        Arc::clone(&h.backend),
        lock_dyn,
        node("node-transform-page-restarted"),
        clock_dyn,
    );
    restarted.set_bucket_epoch(1);
    restarted
        .put_job(Some("t-page"), job.clone(), None, None)
        .expect("re-register transform after restart");
    let resumed_checkpoint = restarted
        .checkpoint_of("t-page")
        .expect("checkpoint loaded after restart");
    assert_eq!(resumed_checkpoint.pages_completed, 1);
    assert_eq!(
        resumed_checkpoint.after_key_key,
        page1.checkpoint.after_key_key
    );
    assert!(!resumed_checkpoint.completed);

    // Page 2 after restart: s3, s4.
    let page2 = restarted.execute_page("t-page").expect("page2");
    assert_eq!(page2.buckets_in_page, 2);
    assert_eq!(page2.documents_inserted, 2);
    assert_eq!(page2.documents_updated, 0);
    assert_eq!(page2.checkpoint.pages_completed, 2);
    assert!(!page2.checkpoint.completed);
    assert_eq!(h.backend.documents_in_index("logs-page-out").len(), 4);

    // Second restart then final page 3: s5.
    let restarted_again = TransformEngine::new(
        Arc::clone(&h.backend),
        Arc::clone(&h.lock_store) as Arc<dyn JobLockStore>,
        node("node-transform-page-restarted-2"),
        Arc::clone(&h.clock) as Arc<dyn QuorixClock>,
    );
    restarted_again.set_bucket_epoch(1);
    restarted_again
        .put_job(Some("t-page"), job.clone(), None, None)
        .expect("re-register transform after second restart");
    let page3 = restarted_again.execute_page("t-page").expect("page3");
    assert_eq!(page3.buckets_in_page, 1);
    assert_eq!(page3.documents_inserted, 1);
    assert!(page3.checkpoint.completed);
    assert!(page3.checkpoint.after_key.is_none());
    assert_eq!(page3.checkpoint.pages_completed, 3);
    assert_eq!(page3.checkpoint.cycles_completed, 1);

    let target = h.backend.documents_in_index("logs-page-out");
    assert_eq!(target.len(), 5, "0 duplicates and 0 skipped buckets");
    let mut seen = BTreeSet::new();
    for doc in &target {
        let service = doc.source.get_str("service").expect("service").to_owned();
        assert!(seen.insert(service), "duplicate entity bucket detected");
    }
    assert_eq!(
        seen,
        ["s1", "s2", "s3", "s4", "s5"]
            .into_iter()
            .map(str::to_owned)
            .collect()
    );
    let s1 = target
        .iter()
        .find(|d| d.source.get_str("service") == Some("s1"))
        .expect("s1 bucket");
    assert_eq!(s1.source.get_u64("doc_count"), Some(2));
    assert_eq!(s1.source.get_f64("total_amount"), Some(30.0));
    assert_eq!(s1.source.get_f64("avg_amount"), Some(15.0));

    // Continuous update: add one doc to existing bucket s1 and one new bucket s6, then run full cycle.
    h.backend.add_document(doc(
        "logs-page",
        "7",
        r#"{"service":"s1","amount":40,"user":"u4"}"#,
    ));
    h.backend.add_document(doc(
        "logs-page",
        "8",
        r#"{"service":"s6","amount":70,"user":"u5"}"#,
    ));
    h.clock.advance_ms(300_000);
    let run = restarted_again
        .execute("t-page")
        .expect("continuous transform run");
    assert_eq!(run.buckets_processed, 6);
    assert_eq!(run.pages, 3);
    assert_eq!(run.documents_inserted, 1);
    assert_eq!(run.documents_updated, 5);
    assert!(run.checkpoint.completed);
    assert_eq!(run.checkpoint.cycles_completed, 2);

    let target_after = h.backend.documents_in_index("logs-page-out");
    assert_eq!(
        target_after.len(),
        6,
        "continuous upsert keeps one doc per bucket"
    );
    let mut seen_after = BTreeSet::new();
    for doc in &target_after {
        let service = doc.source.get_str("service").expect("service").to_owned();
        assert!(
            seen_after.insert(service),
            "duplicate entity bucket after update"
        );
    }
    assert_eq!(seen_after.len(), 6);
    let s1_after = target_after
        .iter()
        .find(|d| d.source.get_str("service") == Some("s1"))
        .expect("s1 updated");
    assert_eq!(s1_after.source.get_u64("doc_count"), Some(3));
    assert_eq!(s1_after.source.get_f64("total_amount"), Some(70.0));
    assert_eq!(s1_after.source.get_f64("avg_amount"), Some(70.0 / 3.0));
    let s6 = target_after
        .iter()
        .find(|d| d.source.get_str("service") == Some("s6"))
        .expect("s6 new");
    assert_eq!(s6.source.get_u64("doc_count"), Some(1));
    assert_eq!(s6.source.get_f64("total_amount"), Some(70.0));

    // Re-running the same scheduled slot is CAS-fenced with zero side effects.
    let duplicate = restarted_again.run_due("t-page");
    assert!(matches!(
        duplicate,
        TransformRunOutcome::FenceRejected(FenceRejected::AlreadyExecuted { .. })
    ));
    assert_eq!(h.backend.documents_in_index("logs-page-out").len(), 6);

    let explain = response_json(&dispatch(
        &h.registry,
        "GET",
        "/_plugins/_transform/t-page/_explain",
        "",
        &sec,
    ));
    assert!(
        explain
            .get("t-page")
            .and_then(|e| e.get("checkpoint"))
            .and_then(|c| c.get_bool("completed"))
            == Some(true)
    );
}

#[test]
fn rollup_and_transform_enforce_creator_security_context_isolation() {
    let h = harness("node-security-isolation", 1);
    let ts = 1_700_000_000_000u64 - 10 * 3_600_000;
    // Visible to alice: logs-sec, tenant global, org acme, no role restriction.
    h.backend.add_document(doc(
        "logs-sec",
        "a1",
        &format!(r#"{{"@timestamp":{ts},"service":"api","org":"acme","amount":10,"user":"u1"}}"#),
    ));
    // Excluded by tenant mismatch.
    h.backend.add_document(
        doc(
            "logs-sec",
            "a2",
            &format!(
                r#"{{"@timestamp":{ts},"service":"api","org":"acme","amount":100,"user":"u2"}}"#
            ),
        )
        .with_tenant("acme"),
    );
    // Excluded by DLS (org != acme).
    h.backend.add_document(doc(
        "logs-sec",
        "a3",
        &format!(
            r#"{{"@timestamp":{ts},"service":"api","org":"secret","amount":1000,"user":"u3"}}"#
        ),
    ));
    // Excluded by allowed_roles.
    h.backend.add_document(
        doc(
            "logs-sec",
            "a4",
            &format!(
                r#"{{"@timestamp":{ts},"service":"api","org":"acme","amount":10000,"user":"u4"}}"#
            ),
        )
        .with_allowed_roles(vec!["admins_only".to_owned()]),
    );
    // Excluded by index grant (alice only has index:logs-sec).
    h.backend.add_document(doc(
        "logs-secret",
        "b1",
        &format!(
            r#"{{"@timestamp":{ts},"service":"api","org":"acme","amount":100000,"user":"u5"}}"#
        ),
    ));

    let alice = SecurityContext::new(
        Principal::new("alice").with_roles(vec![
            "transform_write".to_owned(),
            "rollup_write".to_owned(),
            "index:logs-sec".to_owned(),
        ]),
        Tenant::Global,
        1,
    )
    .with_dls(DlsFilter::Predicate {
        expr_hash: 1,
        raw_query_json: r#"{"term":{"org":"acme"}}"#.to_owned(),
        has_user_substitution: false,
    });

    let transform_body = r#"{
      "transform": {
        "enabled": true,
        "continuous": true,
        "source_index": "logs-*",
        "target_index": "sec-transform-out",
        "page_size": 10,
        "groups": [{"terms": {"source_field": "service", "target_field": "service"}}],
        "aggregations": [
          {"sum": {"source_field": "amount", "target_field": "total_amount"}},
          {"value_count": {"source_field": "amount", "target_field": "count_amount"}},
          {"cardinality": {"source_field": "org", "target_field": "orgs"}}
        ]
      }
    }"#;
    let put_transform = dispatch(
        &h.registry,
        "PUT",
        "/_plugins/_transform/t-sec",
        transform_body,
        &alice,
    );
    assert_eq!(put_transform.status, 201);
    assert_eq!(
        h.transform
            .get_job("t-sec")
            .expect("transform")
            .creator
            .principal
            .username,
        "alice"
    );
    assert_eq!(
        dispatch(
            &h.registry,
            "POST",
            "/_plugins/_transform/t-sec/_start",
            "",
            &alice
        )
        .status,
        200
    );
    h.transform.execute("t-sec").expect("transform execution");
    let transform_target = h.backend.documents_in_index("sec-transform-out");
    assert_eq!(transform_target.len(), 1);
    let t_doc = &transform_target[0].source;
    assert_eq!(t_doc.get_u64("doc_count"), Some(1));
    assert_eq!(t_doc.get_f64("total_amount"), Some(10.0));
    assert_eq!(t_doc.get_u64("count_amount"), Some(1));
    assert_eq!(t_doc.get_u64("orgs"), Some(1));

    let rollup_body = r#"{
      "job": {
        "enabled": true,
        "schedule": "*/5 * * * *",
        "source_index": "logs-*",
        "target_index": "sec-rollup-out",
        "page_size": 100,
        "continuous": true,
        "dimensions": [
          {"date_histogram": {"source_field": "@timestamp", "target_field": "timestamp", "fixed_interval": "1h"}},
          {"terms": {"source_field": "service", "target_field": "service"}}
        ],
        "metrics": [
          {"source_field": "amount", "target_field": "sum_amount", "type": "sum"},
          {"source_field": "amount", "target_field": "avg_amount", "type": "avg"},
          {"source_field": "amount", "target_field": "count_amount", "type": "value_count"}
        ]
      }
    }"#;
    let put_rollup = dispatch(
        &h.registry,
        "PUT",
        "/_plugins/_rollup/jobs/r-sec",
        rollup_body,
        &alice,
    );
    assert_eq!(put_rollup.status, 201);
    assert_eq!(
        h.rollup
            .get_job("r-sec")
            .expect("rollup")
            .creator
            .principal
            .username,
        "alice"
    );
    assert_eq!(
        dispatch(
            &h.registry,
            "POST",
            "/_plugins/_rollup/jobs/r-sec/_start",
            "",
            &alice
        )
        .status,
        200
    );
    h.rollup.execute_job("r-sec").expect("rollup execution");
    let rollup_target = h.backend.documents_in_index("sec-rollup-out");
    assert_eq!(rollup_target.len(), 1);
    let r_doc = &rollup_target[0].source;
    assert_eq!(r_doc.get_u64("doc_count"), Some(1));
    assert_eq!(r_doc.get_f64("sum_amount"), Some(10.0));
    assert_eq!(r_doc.get_f64("avg_amount"), Some(10.0));
    assert_eq!(r_doc.get_u64("count_amount"), Some(1));

    // Adding a forbidden document later must not leak on the next execution.
    h.backend.add_document(doc(
        "logs-secret",
        "b2",
        &format!(
            r#"{{"@timestamp":{ts},"service":"api","org":"acme","amount":500000,"user":"u6"}}"#
        ),
    ));
    h.clock.advance_ms(300_000);
    h.transform.execute("t-sec").expect("second transform run");
    let transform_target_after = h.backend.documents_in_index("sec-transform-out");
    assert_eq!(transform_target_after.len(), 1);
    assert_eq!(
        transform_target_after[0].source.get_f64("total_amount"),
        Some(10.0)
    );

    // An unrelated writer cannot modify alice's transform.
    let mallory = SecurityContext::new(
        Principal::new("mallory").with_roles(vec!["transform_write".to_owned()]),
        Tenant::Global,
        1,
    );
    assert_eq!(
        dispatch(
            &h.registry,
            "DELETE",
            "/_plugins/_transform/t-sec",
            "",
            &mallory
        )
        .status,
        403
    );
}
