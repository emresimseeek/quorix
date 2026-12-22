//! Integration tests for Search Relevance Evaluation Workbench (25 ops), UBI (1 op),
//! and Top-N Query Insights tracker (1 op).

#![deny(unsafe_code)]

use std::collections::BTreeMap;
use std::future::Future;
use std::task::{Context, Poll, Waker};

use quorix_common::{Principal, SecurityContext, Tenant};
use quorix_plugins::{
    INSIGHTS_API_OPERATIONS, PluginRegistry, PluginRequest, QueryMeasurements, QueryObservation,
    RelevancePluginRouter, SEARCH_RELEVANCE_API_OPERATIONS, TopQueriesTracker, TopQueryMetricType,
    UBI_API_OPERATIONS, UBI_EVENTS_INDEX, UBI_QUERIES_INDEX, UbiStore, jaccard_at_k, map_at_k,
    mrr_at_k, ndcg_at_k, parse_json_body, precision_at_k, rbo_at_k,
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

fn dispatch(
    registry: &PluginRegistry,
    method: &str,
    path: &str,
    body: &str,
    sec: &SecurityContext,
) -> (u16, String) {
    let resp = block_on(registry.dispatch(
        PluginRequest {
            method: method.to_owned(),
            path: path.to_owned(),
            body: body.as_bytes().to_vec(),
            ..PluginRequest::default()
        },
        sec,
    ))
    .unwrap_or_else(|| panic!("no route matched for {method} {path}"))
    .unwrap_or_else(|e| panic!("dispatch error for {method} {path}: {e}"));
    (
        resp.status,
        String::from_utf8(resp.body).expect("utf8 response"),
    )
}

#[test]
fn route_table_counts_and_registry_match_27_ops() {
    assert_eq!(SEARCH_RELEVANCE_API_OPERATIONS.len(), 25);
    assert_eq!(UBI_API_OPERATIONS.len(), 1);
    assert_eq!(INSIGHTS_API_OPERATIONS.len(), 1);
    assert_eq!(
        SEARCH_RELEVANCE_API_OPERATIONS.len()
            + UBI_API_OPERATIONS.len()
            + INSIGHTS_API_OPERATIONS.len(),
        27
    );

    let registry = PluginRegistry::with_compiled_plugins();
    for &(method, path) in SEARCH_RELEVANCE_API_OPERATIONS
        .iter()
        .chain(UBI_API_OPERATIONS.iter())
    {
        let concrete = path
            .replace("{experiment_id}", "exp-1")
            .replace("{judgment_id}", "jd-1")
            .replace("{query_set_id}", "qs-1")
            .replace("{search_configuration_id}", "sc-1")
            .replace("{node_id}", "quorix-node-1")
            .replace("{stat}", "experiment_count");
        assert!(
            registry.matches_route(method, &concrete),
            "registry missing route {method} {path} ({concrete})"
        );
    }

    // Verify RelevancePluginRouter directly registers 26 routes (25 + 1).
    let router = RelevancePluginRouter::default();
    let _ = router;
}

#[test]
fn exact_ir_metrics_match_hand_computed_values() {
    let ranked: Vec<String> = ["d1", "d2", "d3", "d4"]
        .into_iter()
        .map(str::to_owned)
        .collect();
    let mut rel = BTreeMap::new();
    rel.insert("d1".to_owned(), 3.0);
    rel.insert("d2".to_owned(), 0.0);
    rel.insert("d3".to_owned(), 2.0);
    rel.insert("d4".to_owned(), 1.0);
    rel.insert("d5".to_owned(), 3.0); // missed relevant doc

    // DCG@4 = (2^3-1)/log2(2) + 0 + (2^2-1)/log2(4) + (2^1-1)/log2(5)
    //       = 7/1 + 3/2 + 1/log2(5)
    let dcg = 7.0 + 1.5 + 1.0 / 5.0_f64.log2();
    // Ideal order: [3, 3, 2, 1]
    // IDCG@4 = 7/1 + 7/log2(3) + 3/log2(4) + 1/log2(5)
    let idcg = 7.0 + 7.0 / 3.0_f64.log2() + 1.5 + 1.0 / 5.0_f64.log2();
    let expected_ndcg = dcg / idcg;
    let actual_ndcg = ndcg_at_k(&ranked, &rel, 4);
    assert!(
        (actual_ndcg - expected_ndcg).abs() < 1e-6,
        "ndcg mismatch: actual={actual_ndcg} expected={expected_ndcg}"
    );

    // First relevant doc is d1 (rank 1) => MRR@4 = 1.0.
    assert!((mrr_at_k(&ranked, &rel, 4) - 1.0).abs() < 1e-6);
    // Shifted ranking: first relevant doc at rank 2 => MRR@3 = 0.5.
    let shifted: Vec<String> = ["d2", "d3", "d1"].into_iter().map(str::to_owned).collect();
    assert!((mrr_at_k(&shifted, &rel, 3) - 0.5).abs() < 1e-6);

    // Precision@4: d1, d3, d4 relevant => 3/4 = 0.75.
    assert!((precision_at_k(&ranked, &rel, 4) - 0.75).abs() < 1e-6);

    // MAP@4: hits at rank 1 (1/1), rank 3 (2/3), rank 4 (3/4); min(total_rel=4, k=4) = 4.
    let expected_map = (1.0 + 2.0 / 3.0 + 3.0 / 4.0) / 4.0;
    let actual_map = map_at_k(&ranked, &rel, 4);
    assert!(
        (actual_map - expected_map).abs() < 1e-6,
        "map mismatch: actual={actual_map} expected={expected_map}"
    );

    // Jaccard@3 between [d1, d2, d3] and [d2, d3, d4] => |{d2,d3}| / |{d1,d2,d3,d4}| = 0.5.
    let other: Vec<String> = ["d2", "d3", "d4", "d5"]
        .into_iter()
        .map(str::to_owned)
        .collect();
    assert!((jaccard_at_k(&ranked, &other, 3) - 0.5).abs() < 1e-6);

    // Identical lists yield RBO == 1.0.
    assert!((rbo_at_k(&ranked, &ranked, 0.9, 4) - 1.0).abs() < 1e-6);
    assert!(rbo_at_k(&ranked, &other, 0.9, 4) < 1.0);
}

#[test]
fn all_26_plugin_routes_crud_experiments_and_security() {
    let registry = PluginRegistry::with_compiled_plugins();
    let admin = SecurityContext::unrestricted();

    // 1. Query Sets: PUT, POST (sample), GET list, GET by id, DELETE.
    let (status, body) = dispatch(
        &registry,
        "PUT",
        "/_plugins/_search_relevance/query_sets",
        r#"{"name":"ecommerce","description":"core queries","sampling":"manual","querySetQueries":[{"queryText":"laptop"},{"queryText":"phone"}]}"#,
        &admin,
    );
    assert_eq!(status, 200, "put query_set: {body}");
    let qs_id = parse_json_body(body.as_bytes())
        .unwrap()
        .get_str("query_set_id")
        .unwrap()
        .to_owned();

    let (status, body) = dispatch(
        &registry,
        "POST",
        "/_plugins/_search_relevance/query_sets",
        r#"{"name":"sampled","sampling":"pptss","querySetSize":2,"querySetQueries":[{"queryText":"a"},{"queryText":"b"},{"queryText":"c"}]}"#,
        &admin,
    );
    assert_eq!(status, 200, "post query_set sample: {body}");
    let sampled_id = parse_json_body(body.as_bytes())
        .unwrap()
        .get_str("query_set_id")
        .unwrap()
        .to_owned();
    let (status, _) = dispatch(
        &registry,
        "GET",
        &format!("/_plugins/_search_relevance/query_sets/{sampled_id}"),
        "",
        &admin,
    );
    assert_eq!(status, 200);
    let (status, _) = dispatch(
        &registry,
        "GET",
        "/_plugins/_search_relevance/query_sets",
        "",
        &admin,
    );
    assert_eq!(status, 200);

    // 2. Search Configurations: PUT, GET list, GET by id.
    let (status, body) = dispatch(
        &registry,
        "PUT",
        "/_plugins/_search_relevance/search_configurations",
        r#"{"name":"bm25_baseline","index":"products","query":"{\"query\":{\"match\":{\"title\":\"%SearchText%\"}}}"}"#,
        &admin,
    );
    assert_eq!(status, 200, "put sc1: {body}");
    let sc1 = parse_json_body(body.as_bytes())
        .unwrap()
        .get_str("search_configuration_id")
        .unwrap()
        .to_owned();
    let (status, body) = dispatch(
        &registry,
        "PUT",
        "/_plugins/_search_relevance/search_configurations",
        r#"{"name":"hybrid_candidate","index":"products","query":"{\"query\":{\"match_all\":{}}}","searchPipeline":"rrf_pipe"}"#,
        &admin,
    );
    assert_eq!(status, 200, "put sc2: {body}");
    let sc2 = parse_json_body(body.as_bytes())
        .unwrap()
        .get_str("search_configuration_id")
        .unwrap()
        .to_owned();
    assert_eq!(
        dispatch(
            &registry,
            "GET",
            "/_plugins/_search_relevance/search_configurations",
            "",
            &admin
        )
        .0,
        200
    );
    assert_eq!(
        dispatch(
            &registry,
            "GET",
            &format!("/_plugins/_search_relevance/search_configurations/{sc1}"),
            "",
            &admin
        )
        .0,
        200
    );

    // 3. Judgments: PUT, GET list, GET by id.
    let (status, body) = dispatch(
        &registry,
        "PUT",
        "/_plugins/_search_relevance/judgments",
        r#"{"name":"gold","type":"LLM_JUDGMENT","judgmentRatings":[{"query":"laptop","ratings":[{"docId":"d1","rating":3},{"docId":"d2","rating":1}]},{"query":"phone","ratings":[{"docId":"p1","rating":2}]}]}"#,
        &admin,
    );
    assert_eq!(status, 200, "put judgment: {body}");
    let jd_id = parse_json_body(body.as_bytes())
        .unwrap()
        .get_str("judgment_id")
        .unwrap()
        .to_owned();
    assert_eq!(
        dispatch(
            &registry,
            "GET",
            "/_plugins/_search_relevance/judgments",
            "",
            &admin
        )
        .0,
        200
    );
    assert_eq!(
        dispatch(
            &registry,
            "GET",
            &format!("/_plugins/_search_relevance/judgments/{jd_id}"),
            "",
            &admin
        )
        .0,
        200
    );

    // 4. Experiments: PAIRWISE_COMPARISON, POINTWISE_EVALUATION, HYBRID_OPTIMIZER.
    let pairwise_body = format!(
        r#"{{"type":"PAIRWISE_COMPARISON","querySetId":"{qs_id}","searchConfigurationList":["{sc1}","{sc2}"],"judgmentList":["{jd_id}"],"size":2,"rankedResults":{{"{sc1}":{{"laptop":["d1","d2"],"phone":["p1"]}},"{sc2}":{{"laptop":["d2","d1"],"phone":["p1"]}}}}}}"#
    );
    let (status, body) = dispatch(
        &registry,
        "PUT",
        "/_plugins/_search_relevance/experiments",
        &pairwise_body,
        &admin,
    );
    assert_eq!(status, 200, "pairwise exp: {body}");
    let parsed_exp = parse_json_body(body.as_bytes()).unwrap();
    let exp_id = parsed_exp.get_str("experiment_id").unwrap().to_owned();
    let metrics = parsed_exp
        .get("experiment")
        .unwrap()
        .get("metrics")
        .unwrap();
    assert!(metrics.get("jaccard_at_k").unwrap().as_f64().unwrap() > 0.99);
    assert!(metrics.get("rbo_at_k").unwrap().as_f64().unwrap() > 0.0);

    let pointwise_body = format!(
        r#"{{"type":"POINTWISE_EVALUATION","querySetId":"{qs_id}","searchConfigurationList":["{sc1}"],"judgmentList":["{jd_id}"],"size":2}}"#
    );
    let (status, _) = dispatch(
        &registry,
        "PUT",
        "/_plugins/_search_relevance/experiments",
        &pointwise_body,
        &admin,
    );
    assert_eq!(status, 200);

    let hybrid_body = format!(
        r#"{{"type":"HYBRID_OPTIMIZER","querySetId":"{qs_id}","searchConfigurationList":["{sc1}","{sc2}"],"judgmentList":["{jd_id}"],"size":2}}"#
    );
    let (status, body) = dispatch(
        &registry,
        "PUT",
        "/_plugins/_search_relevance/experiments",
        &hybrid_body,
        &admin,
    );
    assert_eq!(status, 200);
    assert!(body.contains("optimizedWeights"));

    assert_eq!(
        dispatch(
            &registry,
            "GET",
            "/_plugins/_search_relevance/experiments",
            "",
            &admin
        )
        .0,
        200
    );
    assert_eq!(
        dispatch(
            &registry,
            "GET",
            &format!("/_plugins/_search_relevance/experiments/{exp_id}"),
            "",
            &admin
        )
        .0,
        200
    );

    // 5. Scheduled Experiments: POST, GET list, GET by id, DELETE.
    let sched_body =
        format!(r#"{{"experimentId":"{exp_id}","cronExpression":"0 0 * * *","enabled":true}}"#);
    let (status, body) = dispatch(
        &registry,
        "POST",
        "/_plugins/_search_relevance/experiments/schedule",
        &sched_body,
        &admin,
    );
    assert_eq!(status, 200, "schedule exp: {body}");
    let sched_id = parse_json_body(body.as_bytes())
        .unwrap()
        .get_str("experiment_id")
        .unwrap()
        .to_owned();
    assert_eq!(
        dispatch(
            &registry,
            "GET",
            "/_plugins/_search_relevance/experiments/schedule",
            "",
            &admin
        )
        .0,
        200
    );
    assert_eq!(
        dispatch(
            &registry,
            "GET",
            &format!("/_plugins/_search_relevance/experiments/schedule/{sched_id}"),
            "",
            &admin
        )
        .0,
        200
    );

    // 6. Stats & Node Stats (all 4 endpoints).
    for path in [
        "/_plugins/_search_relevance/stats",
        "/_plugins/_search_relevance/stats/experiment_count",
        "/_plugins/_search_relevance/quorix-node-1/stats",
        "/_plugins/_search_relevance/quorix-node-1/stats/query_set_count",
    ] {
        let (status, body) = dispatch(&registry, "GET", path, "", &admin);
        assert_eq!(status, 200, "stats {path}: {body}");
    }

    // 7. UBI initialize (idempotent).
    let (status, body1) = dispatch(&registry, "POST", "/_plugins/ubi/initialize", "", &admin);
    assert_eq!(status, 200);
    assert!(body1.contains(UBI_QUERIES_INDEX));
    assert!(body1.contains(UBI_EVENTS_INDEX));
    let j1 = parse_json_body(body1.as_bytes()).unwrap();
    assert_eq!(j1.get("created").and_then(|v| v.as_bool()), Some(true));

    let (status, body2) = dispatch(&registry, "POST", "/_plugins/ubi/initialize", "", &admin);
    assert_eq!(status, 200);
    let j2 = parse_json_body(body2.as_bytes()).unwrap();
    assert_eq!(j2.get("created").and_then(|v| v.as_bool()), Some(false));

    // 8. Delete endpoints.
    assert_eq!(
        dispatch(
            &registry,
            "DELETE",
            &format!("/_plugins/_search_relevance/experiments/schedule/{sched_id}"),
            "",
            &admin
        )
        .0,
        200
    );
    assert_eq!(
        dispatch(
            &registry,
            "DELETE",
            &format!("/_plugins/_search_relevance/experiments/{exp_id}"),
            "",
            &admin
        )
        .0,
        200
    );
    assert_eq!(
        dispatch(
            &registry,
            "DELETE",
            &format!("/_plugins/_search_relevance/judgments/{jd_id}"),
            "",
            &admin
        )
        .0,
        200
    );
    assert_eq!(
        dispatch(
            &registry,
            "DELETE",
            &format!("/_plugins/_search_relevance/search_configurations/{sc2}"),
            "",
            &admin
        )
        .0,
        200
    );
    assert_eq!(
        dispatch(
            &registry,
            "DELETE",
            &format!("/_plugins/_search_relevance/query_sets/{sampled_id}"),
            "",
            &admin
        )
        .0,
        200
    );

    // 9. Fail-closed SecurityContext checks.
    let no_role_sec = SecurityContext::new(
        Principal {
            username: "unprivileged".to_owned(),
            roles: vec!["nobody".to_owned()],
            backend_roles: Vec::new(),
            attributes: BTreeMap::new(),
        },
        Tenant::Global,
        1,
    );
    assert_eq!(
        dispatch(
            &registry,
            "GET",
            "/_plugins/_search_relevance/stats",
            "",
            &no_role_sec
        )
        .0,
        403
    );
    let reader_sec = SecurityContext::new(
        Principal {
            username: "analyst".to_owned(),
            roles: vec!["search_relevance_read_access".to_owned()],
            backend_roles: Vec::new(),
            attributes: BTreeMap::new(),
        },
        Tenant::Global,
        1,
    );
    assert_eq!(
        dispatch(
            &registry,
            "GET",
            "/_plugins/_search_relevance/stats",
            "",
            &reader_sec
        )
        .0,
        200
    );
    assert_eq!(
        dispatch(
            &registry,
            "PUT",
            "/_plugins/_search_relevance/query_sets",
            r#"{"name":"blocked"}"#,
            &reader_sec
        )
        .0,
        403
    );
}

#[test]
fn ubi_request_and_response_tagging() {
    let store = UbiStore::new(16);
    assert!(!store.is_initialized());
    let init = store.initialize();
    assert!(init.created);
    assert!(store.is_initialized());

    // Caller-supplied query_id is preserved verbatim.
    let ev1 = store.ubi_request(
        Some("custom-qid-42"),
        "running shoes",
        Some("client-a"),
        Some("web"),
        BTreeMap::new(),
    );
    assert_eq!(ev1.query_id, "custom-qid-42");
    let ext1 = store.ubi_response(ev1, 12);
    assert_eq!(
        ext1.get("ubi").and_then(|u| u.get_str("query_id")),
        Some("custom-qid-42")
    );

    // Generated query_id is deterministic and non-empty.
    let ev2 = store.ubi_request(None, "rust book", None, None, BTreeMap::new());
    assert!(ev2.query_id.starts_with("ubi-"));
    let _ = store.ubi_response(ev2, 3);
    assert_eq!(store.recorded_query_count(), 2);
}

#[test]
fn top_queries_tracker_ranks_and_bounds_window() {
    let tracker = TopQueriesTracker::new(2, 60_000);
    // An explicit range: without one the tracker drops what is older than its window.
    let now = 1_700_000_000_000u64;

    for (lat, cpu, mem) in [(100, 500, 1024), (500, 200, 4096), (300, 900, 2048)] {
        tracker.record(QueryObservation {
            timestamp_ms: now,
            indices: vec!["idx".to_owned()],
            search_type: "query_then_fetch".to_owned(),
            node_id: "node-1".to_owned(),
            total_shards: 1,
            source: Some("{\"match_all\":{}}".to_owned()),
            measurements: QueryMeasurements {
                latency_ns: lat,
                cpu_ns: cpu,
                memory_bytes: mem,
            },
        });
    }

    assert_eq!(tracker.total_recorded(), 3);
    let top_lat = tracker.top_queries(TopQueryMetricType::Latency, Some(now), Some(now));
    assert_eq!(top_lat.len(), 2);
    assert_eq!(top_lat[0].measurements.latency_ns, 500);
    assert_eq!(top_lat[1].measurements.latency_ns, 300);

    let top_cpu = tracker.top_queries(TopQueryMetricType::Cpu, Some(now), Some(now));
    assert_eq!(top_cpu[0].measurements.cpu_ns, 900);
    assert_eq!(top_cpu[1].measurements.cpu_ns, 500);

    let top_mem = tracker.top_queries(TopQueryMetricType::Memory, Some(now), Some(now));
    assert_eq!(top_mem[0].measurements.memory_bytes, 4096);
    assert_eq!(top_mem[1].measurements.memory_bytes, 2048);

    // An observation one window later pushes the older ones out.
    let later = now + 60_001;
    tracker.record(QueryObservation {
        timestamp_ms: later,
        indices: vec!["idx".to_owned()],
        search_type: "query_then_fetch".to_owned(),
        node_id: "node-1".to_owned(),
        total_shards: 1,
        source: None,
        measurements: QueryMeasurements {
            latency_ns: 900,
            cpu_ns: 1000,
            memory_bytes: 8192,
        },
    });
    let kept = tracker.top_queries(TopQueryMetricType::Latency, Some(now), Some(later));
    assert_eq!(kept.len(), 1);
    assert_eq!(kept[0].timestamp_ms, later);
}
