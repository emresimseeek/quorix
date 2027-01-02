//! `_reindex`, `_update_by_query` and `_delete_by_query` over HTTP: every matching document in
//! batches, slices, scripts, background tasks, `_cancel` and `_rethrottle`.

#![deny(unsafe_code)]
#![cfg(not(miri))]

use std::net::{IpAddr, Ipv4Addr, SocketAddr};
use std::pin::pin;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use hyper::body::{Body, Bytes, Incoming};
use hyper::header::CONTENT_TYPE;
use hyper::{Method, Request, StatusCode};
use hyper_util::rt::TokioIo;
use quorix_common::{
    BreakerLimits, CircuitBreakerRegistry, IndexUuid, LocalWalMetadataStore, QuorixResult,
    SegmentUlid, ThreadPoolRegistry,
};
use quorix_http::{
    DEFAULT_INDEXING_BUFFER_BYTES, FullBytesBody, HttpServerConfig, NodePersistence,
    QuorixHttpServer, ServerHandle, SingleNodeEngine, UnifiedHttpHandler, WalBatchEntry, WalOp,
};
use serde_json::{Value, json};
use tokio::net::TcpStream;

struct Node {
    addr: SocketAddr,
    handle: Option<ServerHandle>,
}

impl Drop for Node {
    fn drop(&mut self) {
        if let Some(h) = self.handle.take() {
            let _ = h.shutdown_handle();
        }
    }
}

fn breakers() -> CircuitBreakerRegistry {
    let limit = 256 * 1024 * 1024;
    CircuitBreakerRegistry::with_batch_size(
        BreakerLimits {
            parent: limit,
            request: limit,
            in_flight_requests: limit,
            fielddata: limit,
            knn: limit,
            script: limit,
        },
        0,
    )
}

async fn start_node() -> Node {
    start_node_with(quorix_http::new_engine().expect("engine")).await
}

async fn start_node_with(engine: Arc<SingleNodeEngine>) -> Node {
    let config = HttpServerConfig::default()
        .with_bind_addr(SocketAddr::new(IpAddr::V4(Ipv4Addr::LOCALHOST), 0))
        .with_header_read_timeout(Duration::from_secs(5));
    let info = config.handshake.clone();
    let server = QuorixHttpServer::bind(config, breakers())
        .await
        .expect("bind");
    let addr = server.local_addr();
    let handler = Arc::new(UnifiedHttpHandler::new(Arc::clone(&engine), info));
    let handle = server.start(handler);
    Node {
        addr,
        handle: Some(handle),
    }
}

async fn read_body(body: Incoming) -> Bytes {
    let mut out = Vec::new();
    let mut body = pin!(body);
    while let Some(frame) = std::future::poll_fn(|cx| body.as_mut().poll_frame(cx)).await {
        if let Ok(chunk) = frame.expect("body frame").into_data() {
            out.extend_from_slice(&chunk);
        }
    }
    Bytes::from(out)
}

async fn send_raw(node: &Node, method: Method, path: &str, body: String) -> (StatusCode, Value) {
    let stream = TcpStream::connect(node.addr).await.expect("connect");
    let (mut sender, conn) = hyper::client::conn::http1::handshake(TokioIo::new(stream))
        .await
        .expect("handshake");
    tokio::spawn(async move {
        let _ = conn.await;
    });
    let req = Request::builder()
        .method(method)
        .uri(path)
        .header(CONTENT_TYPE, "application/json")
        .body(FullBytesBody::new(Bytes::from(body)))
        .expect("req");
    let resp = sender.send_request(req).await.expect("send");
    let status = resp.status();
    let bytes = read_body(resp.into_body()).await;
    (
        status,
        serde_json::from_slice(&bytes).unwrap_or(Value::Null),
    )
}

async fn send(node: &Node, method: Method, path: &str, body: Value) -> (StatusCode, Value) {
    send_raw(node, method, path, body.to_string()).await
}

/// Indexes `count` documents `{ "n": i, "keep": i % 2 == 0 }` into `index`.
async fn seed(node: &Node, index: &str, count: usize) {
    let mut ndjson = String::new();
    for i in 0..count {
        ndjson.push_str(&format!(
            "{{\"index\":{{\"_index\":\"{index}\",\"_id\":\"{i}\"}}}}\n"
        ));
        ndjson.push_str(&format!("{{\"n\":{i},\"keep\":{}}}\n", i % 2 == 0));
    }
    let (status, body) = send_raw(node, Method::POST, "/_bulk?refresh=true", ndjson).await;
    assert_eq!(status, StatusCode::OK, "{body}");
    assert_eq!(body["errors"], json!(false), "{body}");
}

async fn count(node: &Node, index: &str) -> u64 {
    let (status, body) = send(node, Method::POST, &format!("/{index}/_count"), json!({})).await;
    assert_eq!(status, StatusCode::OK, "{body}");
    body["count"].as_u64().expect("count")
}

#[tokio::test]
async fn reindex_copies_every_document_in_batches() {
    let node = start_node().await;
    seed(&node, "src", 25).await;

    let (status, body) = send(
        &node,
        Method::POST,
        "/_reindex?refresh=true",
        json!({"source": {"index": "src", "size": 10}, "dest": {"index": "dst"}}),
    )
    .await;
    assert_eq!(status, StatusCode::OK, "{body}");
    assert_eq!(body["total"], 25, "{body}");
    assert_eq!(body["created"], 25, "{body}");
    assert_eq!(body["batches"], 3, "{body}");
    assert_eq!(body["failures"], json!([]), "{body}");
    assert_eq!(count(&node, "dst").await, 25);

    let (status, body) = send(
        &node,
        Method::POST,
        "/_reindex?refresh=true",
        json!({"source": {"index": "src"}, "dest": {"index": "limited"}, "max_docs": 7}),
    )
    .await;
    assert_eq!(status, StatusCode::OK, "{body}");
    assert_eq!(body["total"], 7, "{body}");
    assert_eq!(count(&node, "limited").await, 7);

    // A second copy with op_type create meets the documents of the first.
    let (status, body) = send(
        &node,
        Method::POST,
        "/_reindex",
        json!({"source": {"index": "src"}, "dest": {"index": "dst", "op_type": "create"}, "conflicts": "proceed"}),
    )
    .await;
    assert_eq!(status, StatusCode::OK, "{body}");
    assert_eq!(body["version_conflicts"], 25, "{body}");
    assert_eq!(body["created"], 0, "{body}");
}

#[tokio::test]
async fn by_query_reads_past_ten_thousand_documents() {
    let node = start_node().await;
    seed(&node, "big", 10_050).await;

    let (status, body) = send(
        &node,
        Method::POST,
        "/big/_update_by_query?refresh=true&scroll_size=2000",
        json!({"script": {"source": "ctx._source.seen = true"}}),
    )
    .await;
    assert_eq!(status, StatusCode::OK, "{body}");
    assert_eq!(body["total"], 10_050, "{body}");
    assert_eq!(body["updated"], 10_050, "{body}");
    assert_eq!(body["batches"], 6, "{body}");

    let (status, body) = send(
        &node,
        Method::POST,
        "/big/_delete_by_query?refresh=true&slices=2",
        json!({"query": {"term": {"keep": true}}}),
    )
    .await;
    assert_eq!(status, StatusCode::OK, "{body}");
    assert_eq!(body["deleted"], 5025, "{body}");
    let slices = body["slices"].as_array().expect("slices");
    assert_eq!(slices.len(), 2, "{body}");
    assert_eq!(slices[0]["slice_id"], 0);
    let per_slice: u64 = slices.iter().map(|s| s["deleted"].as_u64().unwrap()).sum();
    assert_eq!(per_slice, 5025, "{body}");
    assert!(body.get("updated").is_none(), "{body}");
    assert_eq!(count(&node, "big").await, 5025);
}

#[tokio::test]
async fn scripts_change_documents_and_destination() {
    let node = start_node().await;
    seed(&node, "src", 10).await;

    let (status, body) = send(
        &node,
        Method::POST,
        "/_reindex?refresh=true",
        json!({
            "source": {"index": "src"},
            "dest": {"index": "dst"},
            "script": {"source": "if (ctx._source.keep) { ctx._source.copied = ctx._index; } else { ctx.op = 'noop'; }"}
        }),
    )
    .await;
    assert_eq!(status, StatusCode::OK, "{body}");
    assert_eq!(body["created"], 5, "{body}");
    assert_eq!(body["noops"], 5, "{body}");
    let (status, doc) = send(&node, Method::GET, "/dst/_doc/0", json!({})).await;
    assert_eq!(status, StatusCode::OK, "{doc}");
    assert_eq!(doc["_source"]["copied"], "src", "{doc}");

    let (status, body) = send(
        &node,
        Method::POST,
        "/src/_update_by_query",
        json!({"script": {"source": "ctx._id = 'x'"}}),
    )
    .await;
    assert_eq!(status, StatusCode::BAD_REQUEST, "{body}");
    assert_eq!(
        body["error"]["reason"], "Modifying [_id] not allowed",
        "{body}"
    );
}

#[tokio::test]
async fn invalid_requests_and_remote_sources_are_rejected() {
    let node = start_node().await;
    seed(&node, "src", 3).await;

    let (status, body) = send(
        &node,
        Method::POST,
        "/_reindex",
        json!({"source": {"index": "src", "remote": {"host": "http://other:9200"}}, "dest": {"index": "dst"}}),
    )
    .await;
    assert_eq!(status, StatusCode::BAD_REQUEST, "{body}");
    assert_eq!(
        body["error"]["type"], "illegal_argument_exception",
        "{body}"
    );
    assert_eq!(
        body["error"]["reason"], "[other:9200] not allowlisted in reindex.remote.allowlist",
        "{body}"
    );

    let (status, body) = send(
        &node,
        Method::POST,
        "/_reindex",
        json!({"source": {"index": "src"}, "dest": {"index": "src"}}),
    )
    .await;
    assert_eq!(status, StatusCode::BAD_REQUEST, "{body}");
    assert_eq!(
        body["error"]["reason"],
        "Validation Failed: 1: reindex cannot write into an index its reading from [src];",
        "{body}"
    );

    let (status, body) = send(
        &node,
        Method::POST,
        "/src/_update_by_query?slices=0",
        json!({}),
    )
    .await;
    assert_eq!(status, StatusCode::BAD_REQUEST, "{body}");
    assert_eq!(
        body["error"]["reason"],
        "[slices] must be a positive integer or the string \"auto\", but was [0]",
        "{body}"
    );

    let (status, body) = send(
        &node,
        Method::POST,
        "/_reindex",
        json!({"source": {"index": "src", "size": 0}, "dest": {"index": "dst"}}),
    )
    .await;
    assert_eq!(status, StatusCode::BAD_REQUEST, "{body}");
    assert_eq!(
        body["error"]["reason"], "Validation Failed: 1: [size] cannot be [0] in a scroll context;",
        "{body}"
    );
}

#[tokio::test]
async fn background_task_shows_progress_is_rethrottled_and_keeps_its_result() {
    let node = start_node().await;
    seed(&node, "src", 30).await;

    let (status, body) = send(
        &node,
        Method::POST,
        "/_reindex?wait_for_completion=false&requests_per_second=0.001&refresh=true",
        json!({"source": {"index": "src", "size": 10}, "dest": {"index": "dst"}}),
    )
    .await;
    assert_eq!(status, StatusCode::OK, "{body}");
    let task = body["task"].as_str().expect("task id").to_owned();

    let (status, body) = send(&node, Method::GET, &format!("/_tasks/{task}"), json!({})).await;
    assert_eq!(status, StatusCode::OK, "{body}");
    assert_eq!(body["completed"], false, "{body}");
    assert_eq!(
        body["task"]["action"], "indices:data/write/reindex",
        "{body}"
    );
    assert_eq!(
        body["task"]["status"]["requests_per_second"], 0.001,
        "{body}"
    );

    let (status, body) = send(
        &node,
        Method::POST,
        &format!("/_reindex/{task}/_rethrottle?requests_per_second=-1"),
        json!({}),
    )
    .await;
    assert_eq!(status, StatusCode::OK, "{body}");
    assert_eq!(
        body["nodes"]["quorix-node-1"]["tasks"][&task]["status"]["requests_per_second"], -1.0,
        "{body}"
    );

    let (status, body) = send(
        &node,
        Method::GET,
        &format!("/_tasks/{task}?wait_for_completion=true&timeout=60s"),
        json!({}),
    )
    .await;
    assert_eq!(status, StatusCode::OK, "{body}");
    assert_eq!(body["completed"], true, "{body}");
    assert_eq!(body["response"]["total"], 30, "{body}");
    assert_eq!(body["response"]["created"], 30, "{body}");
    assert_eq!(count(&node, "dst").await, 30);

    let (status, body) = send(
        &node,
        Method::GET,
        "/_tasks/quorix-node-1:999999",
        json!({}),
    )
    .await;
    assert_eq!(status, StatusCode::NOT_FOUND, "{body}");
    assert_eq!(
        body["error"]["reason"],
        "task [quorix-node-1:999999] isn't running and hasn't stored its results",
        "{body}"
    );
}

#[tokio::test]
async fn cancelled_task_stops_and_reports_the_reason() {
    let node = start_node().await;
    seed(&node, "src", 30).await;

    let (status, body) = send(
        &node,
        Method::POST,
        "/src/_update_by_query?wait_for_completion=false&requests_per_second=0.001&scroll_size=10",
        json!({}),
    )
    .await;
    assert_eq!(status, StatusCode::OK, "{body}");
    let task = body["task"].as_str().expect("task id").to_owned();

    let (status, listed) = send(&node, Method::GET, "/_tasks?actions=*byquery", json!({})).await;
    assert_eq!(status, StatusCode::OK, "{listed}");
    assert!(
        listed["nodes"]["quorix-node-1"]["tasks"][&task].is_object(),
        "{listed}"
    );

    let (status, body) = send(
        &node,
        Method::POST,
        &format!("/_tasks/{task}/_cancel"),
        json!({}),
    )
    .await;
    assert_eq!(status, StatusCode::OK, "{body}");
    assert_eq!(
        body["nodes"]["quorix-node-1"]["tasks"][&task]["cancelled"], true,
        "{body}"
    );
    assert!(
        body["nodes"]["quorix-node-1"]["tasks"][&task]
            .as_object()
            .expect("task object")
            .get("status")
            == Some(&Value::Null),
        "{body}"
    );

    let (status, body) = send(
        &node,
        Method::GET,
        &format!("/_tasks/{task}?wait_for_completion=true&timeout=60s"),
        json!({}),
    )
    .await;
    assert_eq!(status, StatusCode::OK, "{body}");
    assert_eq!(body["completed"], true, "{body}");
    assert_eq!(body["response"]["canceled"], "by user request", "{body}");
    assert_eq!(body["response"]["requests_per_second"], -1.0, "{body}");
    assert_eq!(body["response"]["throttled_millis"], 0, "{body}");
    assert_eq!(body["response"]["throttled_until_millis"], 0, "{body}");
    assert_eq!(body["response"]["throttled"], "0s", "{body}");
    assert_eq!(body["response"]["throttled_until"], "0s", "{body}");
    assert_eq!(
        body["task"]["status"]["requests_per_second"], -1.0,
        "{body}"
    );
    assert_eq!(body["task"]["status"]["throttled_millis"], 0, "{body}");
    assert_eq!(
        body["task"]["status"]["throttled_until_millis"], 0,
        "{body}"
    );

    // Cancelling a finished task or an unknown task on a known node returns 200 with node_failures.
    for missing in [task.as_str(), "quorix-node-1:999999"] {
        let (status, body) = send(
            &node,
            Method::POST,
            &format!("/_tasks/{missing}/_cancel"),
            json!({}),
        )
        .await;
        assert_eq!(status, StatusCode::OK, "{body}");
        assert_eq!(body["nodes"], json!({}), "{body}");
        assert_eq!(
            body["node_failures"][0]["caused_by"]["type"], "resource_not_found_exception",
            "{body}"
        );
        assert_eq!(
            body["node_failures"][0]["caused_by"]["reason"],
            format!("task [{missing}] is not found"),
            "{body}"
        );
    }
}

#[tokio::test]
async fn cancelled_task_keeps_finished_throttle_delay_and_drops_interrupted_wait() {
    let node = start_node().await;
    seed(&node, "src2", 30).await;

    // Give batch #1 a practically endless wait (3600s cap) so the test can never miss it.
    let (status, body) = send(
        &node,
        Method::POST,
        "/src2/_update_by_query?wait_for_completion=false&requests_per_second=0.001&scroll_size=10",
        json!({}),
    )
    .await;
    assert_eq!(status, StatusCode::OK, "{body}");
    let task = body["task"].as_str().expect("task id").to_owned();

    let wait_batch_sleeping = |task_id: &str, expected_batches: u64| {
        let node = &node;
        let task = task_id.to_owned();
        async move {
            let deadline = tokio::time::Instant::now() + std::time::Duration::from_secs(10);
            loop {
                let (st, view) =
                    send(node, Method::GET, &format!("/_tasks/{task}"), json!({})).await;
                assert_eq!(st, StatusCode::OK, "{view}");
                assert_eq!(view["completed"], false, "task ended early: {view}");
                let batches = view["task"]["status"]["batches"].as_u64().unwrap_or(0);
                let until = view["task"]["status"]["throttled_until_millis"]
                    .as_u64()
                    .unwrap_or(0);
                if batches == expected_batches && until > 0 {
                    return view;
                }
                assert!(
                    tokio::time::Instant::now() < deadline,
                    "timed out waiting for batch {expected_batches} throttle wait: {view}"
                );
                tokio::time::sleep(std::time::Duration::from_millis(10)).await;
            }
        }
    };

    wait_batch_sleeping(&task, 1).await;
    // Slowing down during delay #1 leaves delay #1 running instead of releasing batch #2 early.
    let (status, rt_body) = send(
        &node,
        Method::POST,
        &format!("/_update_by_query/{task}/_rethrottle?requests_per_second=0.0005"),
        json!({}),
    )
    .await;
    assert_eq!(status, StatusCode::OK, "{rt_body}");
    let rt_until = rt_body["nodes"]
        .as_object()
        .and_then(|n| n.values().next())
        .and_then(|info| info["tasks"][&task]["status"]["throttled_until_millis"].as_u64())
        .unwrap_or(0);
    assert!(
        rt_until > 0,
        "slowdown during delay #1 must keep remaining wait: {rt_body}"
    );

    let (status, body) = send(
        &node,
        Method::POST,
        &format!("/_tasks/{task}/_cancel"),
        json!({}),
    )
    .await;
    assert_eq!(status, StatusCode::OK, "{body}");
    let (status, body) = send(
        &node,
        Method::GET,
        &format!("/_tasks/{task}?wait_for_completion=true&timeout=60s"),
        json!({}),
    )
    .await;
    assert_eq!(status, StatusCode::OK, "{body}");
    assert_eq!(body["completed"], true, "{body}");
    assert_eq!(body["response"]["batches"], 1, "{body}");
    assert_eq!(body["response"]["updated"], 10, "{body}");
    assert_eq!(body["response"]["canceled"], "by user request", "{body}");
    assert_eq!(body["response"]["requests_per_second"], -1.0, "{body}");
    assert_eq!(body["response"]["throttled_until_millis"], 0, "{body}");
    assert_eq!(
        body["task"]["status"]["throttled_until_millis"], 0,
        "{body}"
    );
    assert_eq!(body["response"]["throttled_millis"], 0, "{body}");
    assert_eq!(body["task"]["status"]["throttled_millis"], 0, "{body}");

    // Ending a long wait via `_rethrottle` to unlimited (-1) finishes cleanly without charging it.
    seed(&node, "src3", 30).await;
    let (status, body) = send(
        &node,
        Method::POST,
        "/src3/_update_by_query?wait_for_completion=false&requests_per_second=0.001&scroll_size=10",
        json!({}),
    )
    .await;
    assert_eq!(status, StatusCode::OK, "{body}");
    let task3 = body["task"].as_str().expect("task id").to_owned();
    wait_batch_sleeping(&task3, 1).await;
    let (status, body) = send(
        &node,
        Method::POST,
        &format!("/_update_by_query/{task3}/_rethrottle?requests_per_second=-1"),
        json!({}),
    )
    .await;
    assert_eq!(status, StatusCode::OK, "{body}");
    let (status, body) = send(
        &node,
        Method::GET,
        &format!("/_tasks/{task3}?wait_for_completion=true&timeout=60s"),
        json!({}),
    )
    .await;
    assert_eq!(status, StatusCode::OK, "{body}");
    assert_eq!(body["completed"], true, "{body}");
    assert_eq!(body["response"]["batches"], 3, "{body}");
    assert_eq!(body["response"]["updated"], 30, "{body}");
    assert_eq!(body["response"]["throttled_until_millis"], 0, "{body}");
    assert_eq!(body["response"]["throttled_millis"], 0, "{body}");
}

#[tokio::test]
async fn finished_throttled_tasks_keep_their_requests_per_second() {
    let node = start_node().await;
    seed(&node, "src", 4).await;

    for (path, payload) in [
        (
            "/_reindex?wait_for_completion=false&requests_per_second=100",
            json!({"source": {"index": "src", "size": 2}, "dest": {"index": "dst"}}),
        ),
        (
            "/src/_update_by_query?wait_for_completion=false&requests_per_second=100",
            json!({"query": {"match_all": {}}, "script": {"source": "ctx._source.v = 2"}}),
        ),
        (
            "/src/_delete_by_query?wait_for_completion=false&requests_per_second=100",
            json!({"query": {"match_all": {}}}),
        ),
    ] {
        let (status, body) = send(&node, Method::POST, path, payload).await;
        assert_eq!(status, StatusCode::OK, "{path}: {body}");
        let task = body["task"].as_str().expect("task id");
        let (status, body) = send(
            &node,
            Method::GET,
            &format!("/_tasks/{task}?wait_for_completion=true&timeout=60s"),
            json!({}),
        )
        .await;
        assert_eq!(status, StatusCode::OK, "{path}: {body}");
        assert_eq!(body["completed"], true, "{path}: {body}");
        assert_eq!(
            body["response"]["requests_per_second"], 100.0,
            "{path}: {body}"
        );
        assert_eq!(
            body["task"]["status"]["requests_per_second"], 100.0,
            "{path}: {body}"
        );
    }
}

#[tokio::test]
async fn stored_scripts_and_unknown_fields() {
    let node = start_node().await;
    seed(&node, "src", 4).await;

    let (status, body) = send(
        &node,
        Method::PUT,
        "/_scripts/mark",
        json!({"script": {"lang": "painless", "source": "ctx._source.mark = params.value"}}),
    )
    .await;
    assert_eq!(status, StatusCode::OK, "{body}");

    let (status, body) = send(
        &node,
        Method::POST,
        "/src/_update_by_query?refresh=true",
        json!({"script": {"id": "mark", "params": {"value": 7}}}),
    )
    .await;
    assert_eq!(status, StatusCode::OK, "{body}");
    assert_eq!(body["updated"], 4, "{body}");
    let (_, doc) = send(&node, Method::GET, "/src/_doc/1", json!({})).await;
    assert_eq!(doc["_source"]["mark"], 7, "{doc}");

    let (status, body) = send(
        &node,
        Method::POST,
        "/src/_update_by_query",
        json!({"script": {"id": "missing"}}),
    )
    .await;
    assert_eq!(status, StatusCode::NOT_FOUND, "{body}");
    assert_eq!(
        body["error"]["reason"], "unable to find script [missing] in cluster state",
        "{body}"
    );

    let (status, body) = send(
        &node,
        Method::POST,
        "/_reindex",
        json!({"source": {"index": "src"}, "dest": {"index": "dst"}, "bogus": 1}),
    )
    .await;
    assert_eq!(status, StatusCode::BAD_REQUEST, "{body}");
    assert_eq!(body["error"]["type"], "x_content_parse_exception", "{body}");
}

#[tokio::test(flavor = "multi_thread")]
async fn a_failure_item_names_its_cause_without_root_causes() {
    let node = start_node().await;
    seed(&node, "src", 3).await;
    let (status, _) = send(
        &node,
        Method::POST,
        "/_reindex?refresh=true",
        json!({"source": {"index": "src"}, "dest": {"index": "dst", "version_type": "external"}}),
    )
    .await;
    assert_eq!(status, StatusCode::OK);
    let (status, body) = send(
        &node,
        Method::POST,
        "/_reindex",
        json!({"source": {"index": "src"}, "dest": {"index": "dst", "version_type": "external"}}),
    )
    .await;
    assert_eq!(status, StatusCode::CONFLICT, "{body}");
    let failures = body["failures"].as_array().expect("failures");
    assert_eq!(failures.len(), 3, "{body}");
    for failure in failures {
        assert_eq!(
            failure["cause"]["type"],
            "version_conflict_engine_exception"
        );
        assert!(failure["cause"].get("root_cause").is_none(), "{failure}");
    }
}

/// Counts how the log is written: records alone, and records per batch.
#[derive(Default)]
struct LogCounter {
    alone: AtomicUsize,
    batches: Mutex<Vec<usize>>,
}

impl NodePersistence for LogCounter {
    fn on_index_created(&self, _index: &str, _key: quorix_common::ShardKey) -> QuorixResult<()> {
        Ok(())
    }

    fn on_index_deleted(&self, _index: &str, _key: quorix_common::ShardKey) -> QuorixResult<()> {
        Ok(())
    }

    fn on_wal_record(
        &self,
        _index: &str,
        _key: quorix_common::ShardKey,
        _expected_epoch: u64,
        _op: &WalOp<'_>,
    ) -> QuorixResult<()> {
        self.alone.fetch_add(1, Ordering::SeqCst);
        Ok(())
    }

    fn on_wal_records_batch(
        &self,
        _index: &str,
        _key: quorix_common::ShardKey,
        _expected_epoch: u64,
        _primary_term: u64,
        records: Vec<WalBatchEntry>,
    ) -> QuorixResult<()> {
        self.batches.lock().expect("batches").push(records.len());
        Ok(())
    }

    fn on_segment_flushed(
        &self,
        _index: &str,
        _key: quorix_common::ShardKey,
        _expected_epoch: u64,
        _ulid: SegmentUlid,
        _doc_count: u32,
        _qseg_bytes: &[u8],
        _file_xxh3_128: u128,
        _active_segments: &[(SegmentUlid, u32, u64, u128)],
        _max_seq_no: u64,
        _primary_term: u64,
    ) -> QuorixResult<()> {
        Ok(())
    }

    fn on_segments_replaced(
        &self,
        _index: &str,
        _key: quorix_common::ShardKey,
        _expected_epoch: u64,
        _active_segments: &[(SegmentUlid, u32, u64, u128)],
        _max_seq_no: u64,
        _primary_term: u64,
    ) -> QuorixResult<()> {
        Ok(())
    }
}

#[tokio::test]
async fn every_page_is_one_write_of_the_log() {
    let log = Arc::new(LogCounter::default());
    let engine = quorix_http::engine_with_store_and_persistence(
        Arc::new(LocalWalMetadataStore::in_memory(
            IndexUuid::from_bytes([7; 16]),
            "by-query-log",
        )),
        Arc::new(ThreadPoolRegistry::with_default_for_cores(2).expect("pools")),
        DEFAULT_INDEXING_BUFFER_BYTES,
        Some(Arc::clone(&log) as Arc<dyn NodePersistence>),
    )
    .expect("engine");
    let node = start_node_with(engine).await;
    seed(&node, "src", 25).await;
    let taken = || std::mem::take(&mut *log.batches.lock().expect("batches"));
    taken();

    let (status, body) = send(
        &node,
        Method::POST,
        "/_reindex?refresh=true",
        json!({"source": {"index": "src", "size": 10}, "dest": {"index": "dst"}}),
    )
    .await;
    assert_eq!(status, StatusCode::OK, "{body}");
    assert_eq!(taken(), [10, 10, 5]);

    let update = json!({"script": {"source": "if (ctx._source.keep) { ctx.op = 'delete' }"}});
    let path = "/dst/_update_by_query?refresh=true&scroll_size=20";
    let (status, body) = send(&node, Method::POST, path, update).await;
    assert_eq!(status, StatusCode::OK, "{body}");
    assert_eq!(body["deleted"], 13, "{body}");
    assert_eq!(taken(), [20, 5]);

    let path = "/dst/_delete_by_query?scroll_size=8";
    let query = json!({"query": {"match_all": {}}});
    let (status, body) = send(&node, Method::POST, path, query).await;
    assert_eq!(status, StatusCode::OK, "{body}");
    assert_eq!(body["deleted"], 12, "{body}");
    assert_eq!(taken(), [8, 4]);
    assert_eq!(log.alone.load(Ordering::SeqCst), 0);
}
