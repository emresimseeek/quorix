//! Comprehensive integration tests for all 24 `_cat/*` (36 ops) and 3 `_list/*` (5 ops)
//! endpoints: `text`/`json`/`yaml`/`cbor`/`smile` round-trips, `?v`, `?help`,
//! `?h=`, `?s=`, `?bytes=`, `?time=`, `next_token` pagination (including 1,000-index traversal),
//! and fail-closed `&SecurityContext` filtering.

#![deny(unsafe_code)]
#![cfg(not(miri))]

use std::collections::BTreeSet;
use std::net::{IpAddr, Ipv4Addr, SocketAddr};
use std::pin::pin;
use std::sync::Arc;
use std::time::Duration;

use hyper::body::{Body, Bytes, Incoming};
use hyper::header::{ACCEPT, CONTENT_TYPE, HeaderValue};
use hyper::{Method, Request, StatusCode};
use hyper_util::rt::TokioIo;
use quorix_common::{
    BreakerLimits, CircuitBreakerRegistry, FlsPolicy, Principal, SecurityContext, Tenant,
};
use quorix_http::cat_list::{
    COLS_CAT_INDICES, TabularFormat, TabularOptions, paginate_cursor_rows, render_list_page,
    render_table,
};
use quorix_http::xcontent::{XContentType, decode_to_json};
use quorix_http::{
    FullBytesBody, HttpServerConfig, QuorixHttpServer, ServerHandle, SingleNodeEngine,
    UnifiedHttpHandler,
};
use serde_json::{Value, json};
use tokio::net::TcpStream;

async fn read_response_bytes(body: Incoming) -> Bytes {
    let mut out = Vec::new();
    let mut body = pin!(body);
    while let Some(frame_res) = std::future::poll_fn(|cx| body.as_mut().poll_frame(cx)).await {
        let frame = frame_res.expect("response body frame");
        if let Ok(chunk) = frame.into_data() {
            out.extend_from_slice(&chunk);
        }
    }
    Bytes::from(out)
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

struct Node {
    addr: SocketAddr,
    engine: Arc<SingleNodeEngine>,
    handle: Option<ServerHandle>,
}

struct Reply {
    status: StatusCode,
    content_type: String,
    body: Bytes,
}

impl Reply {
    fn text(&self) -> &str {
        std::str::from_utf8(&self.body).expect("utf-8 body")
    }

    fn json(&self) -> Value {
        serde_json::from_slice(&self.body).unwrap_or_else(|e| {
            panic!(
                "response is not JSON ({e}): {}",
                String::from_utf8_lossy(&self.body)
            )
        })
    }

    fn decode_xcontent(&self, fmt: XContentType) -> Value {
        let json_bytes = decode_to_json(fmt, &self.body)
            .unwrap_or_else(|e| panic!("failed to decode {fmt:?} response: {e}"));
        serde_json::from_slice(&json_bytes).unwrap_or_else(|e| {
            panic!(
                "decoded {fmt:?} is not valid JSON ({e}): {}",
                String::from_utf8_lossy(&json_bytes)
            )
        })
    }
}

impl Node {
    async fn start() -> Self {
        let engine = quorix_http::new_engine().expect("engine");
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
        Self {
            addr,
            engine,
            handle: Some(handle),
        }
    }

    async fn send(
        &self,
        method: Method,
        target: &str,
        body: Option<&str>,
        accept: Option<&str>,
    ) -> Reply {
        let stream = TcpStream::connect(self.addr).await.expect("connect");
        let io = TokioIo::new(stream);
        let (mut sender, conn) = hyper::client::conn::http1::handshake(io)
            .await
            .expect("handshake");
        tokio::spawn(async move {
            let _ = conn.await;
        });

        let payload = body.map(|s| Bytes::from(s.to_owned())).unwrap_or_default();
        let mut builder = Request::builder()
            .method(method)
            .uri(target)
            .header("host", self.addr.to_string());
        if body.is_some() {
            builder = builder.header(CONTENT_TYPE, HeaderValue::from_static("application/json"));
        }
        if let Some(a) = accept {
            builder = builder.header(ACCEPT, HeaderValue::from_str(a).expect("accept header"));
        }
        let req = builder.body(FullBytesBody::new(payload)).expect("request");
        let resp = sender.send_request(req).await.expect("response");
        let status = resp.status();
        let content_type = resp
            .headers()
            .get(CONTENT_TYPE)
            .and_then(|v| v.to_str().ok())
            .unwrap_or("")
            .to_owned();
        let body = read_response_bytes(resp.into_body()).await;
        Reply {
            status,
            content_type,
            body,
        }
    }

    async fn get(&self, target: &str) -> Reply {
        self.send(Method::GET, target, None, None).await
    }

    async fn put_json(&self, target: &str, body: &str) -> Reply {
        self.send(Method::PUT, target, Some(body), Some("application/json"))
            .await
    }

    async fn post_json(&self, target: &str, body: &str) -> Reply {
        self.send(Method::POST, target, Some(body), Some("application/json"))
            .await
    }
}

impl Drop for Node {
    fn drop(&mut self) {
        if let Some(h) = self.handle.take() {
            h.shutdown_handle().shutdown();
        }
    }
}

const ALL_CAT_PATHS: &[&str] = &[
    "/_cat/aliases",
    "/_cat/aliases/logs-alias",
    "/_cat/allocation",
    "/_cat/allocation/quorix-node-1",
    "/_cat/cluster_manager",
    "/_cat/count",
    "/_cat/count/logs-a",
    "/_cat/fielddata",
    "/_cat/fielddata/message",
    "/_cat/health",
    "/_cat/indices",
    "/_cat/indices/logs-*",
    "/_cat/master",
    "/_cat/nodeattrs",
    "/_cat/nodes",
    "/_cat/pending_tasks",
    "/_cat/pit_segments/_all",
    "/_cat/plugins",
    "/_cat/recovery",
    "/_cat/recovery/logs-a",
    "/_cat/repositories",
    "/_cat/segment_replication",
    "/_cat/segment_replication/logs-a",
    "/_cat/segments",
    "/_cat/segments/logs-a",
    "/_cat/shards",
    "/_cat/shards/logs-a",
    "/_cat/snapshots/my-repo",
    "/_cat/tasks",
    "/_cat/templates",
    "/_cat/templates/logs-*",
    "/_cat/thread_pool",
    "/_cat/thread_pool/search",
];

const ALL_LIST_PATHS: &[&str] = &[
    "/_list/indices",
    "/_list/indices/logs-*",
    "/_list/shards",
    "/_list/shards/logs-*",
];

/// Columns with a new value in every request: the clock, the load of the machine and the
/// request itself in the list of tasks.
const CHANGING_COLUMNS: &[&str] = &[
    "epoch",
    "timestamp",
    "task_id",
    "start_time",
    "running_time",
    "heap.percent",
    "ram.percent",
    "cpu",
    "load_1m",
    "load_5m",
    "load_15m",
    "disk.used",
    "disk.avail",
    "disk.percent",
];

/// Replaces the values of [`CHANGING_COLUMNS`], so that answers to two requests can be compared.
fn steady(mut table: Value) -> Value {
    for row in table.as_array_mut().into_iter().flatten() {
        for name in CHANGING_COLUMNS {
            if let Some(cell) = row.get_mut(*name) {
                *cell = json!("*");
            }
        }
    }
    table
}

#[tokio::test]
async fn all_24_cat_and_3_list_groups_roundtrip_all_5_formats() {
    let node = Node::start().await;

    // Seed indices, docs, alias, and composable template.
    assert_eq!(
        node.put_json(
            "/logs-a",
            r#"{"mappings":{"properties":{"message":{"type":"text"}}}}"#,
        )
        .await
        .status,
        StatusCode::OK
    );
    assert_eq!(node.put_json("/logs-b", "{}").await.status, StatusCode::OK);
    assert_eq!(
        node.put_json("/metrics-1", "{}").await.status,
        StatusCode::OK
    );
    assert_eq!(
        node.post_json("/logs-a/_doc", r#"{"message":"hello"}"#)
            .await
            .status,
        StatusCode::CREATED
    );
    assert_eq!(
        node.post_json("/logs-a/_doc", r#"{"message":"world"}"#)
            .await
            .status,
        StatusCode::CREATED
    );
    assert_eq!(
        node.post_json("/logs-b/_doc", r#"{"message":"one"}"#)
            .await
            .status,
        StatusCode::CREATED
    );
    assert_eq!(node.post_json("/_refresh", "").await.status, StatusCode::OK);
    assert_eq!(
        node.post_json(
            "/_aliases",
            r#"{"actions":[{"add":{"index":"logs-a","alias":"logs-alias","is_write_index":true}}]}"#,
        )
        .await
        .status,
        StatusCode::OK
    );
    assert_eq!(
        node.put_json(
            "/_index_template/logs-tpl",
            r#"{"index_patterns":["logs-*"],"priority":100}"#,
        )
        .await
        .status,
        StatusCode::OK
    );

    assert_eq!(
        node.put_json("/_snapshot/my-repo", r#"{"type":"sim"}"#)
            .await
            .status,
        StatusCode::OK
    );
    assert_eq!(
        node.put_json(
            "/_snapshot/my-repo/snap-1?wait_for_completion=true",
            r#"{"indices":"logs-a"}"#,
        )
        .await
        .status,
        StatusCode::OK
    );

    let formats = [
        ("text", "text/plain"),
        ("json", "application/json"),
        ("yaml", "application/yaml"),
        ("cbor", "application/cbor"),
        ("smile", "application/smile"),
    ];

    for path in ALL_CAT_PATHS.iter().chain(ALL_LIST_PATHS.iter()) {
        let mut baseline_json: Option<Value> = None;
        for &(fmt, expected_ct) in &formats {
            let target = format!("{path}?format={fmt}");
            let reply = node.get(&target).await;
            assert_eq!(
                reply.status,
                StatusCode::OK,
                "expected 200 OK for {target}, got {} body={}",
                reply.status,
                String::from_utf8_lossy(&reply.body)
            );
            assert!(
                reply.content_type.starts_with(expected_ct),
                "unexpected Content-Type for {target}: {}",
                reply.content_type
            );
            match fmt {
                "text" => {
                    let _ = reply.text();
                }
                "json" => {
                    let v = steady(reply.json());
                    baseline_json = Some(v);
                }
                "yaml" => {
                    let v = steady(reply.decode_xcontent(XContentType::Yaml));
                    assert_eq!(Some(&v), baseline_json.as_ref(), "YAML mismatch on {path}");
                }
                "cbor" => {
                    let v = steady(reply.decode_xcontent(XContentType::Cbor));
                    assert_eq!(Some(&v), baseline_json.as_ref(), "CBOR mismatch on {path}");
                }
                "smile" => {
                    let v = steady(reply.decode_xcontent(XContentType::Smile));
                    assert_eq!(Some(&v), baseline_json.as_ref(), "Smile mismatch on {path}");
                }
                _ => unreachable!(),
            }
        }
    }

    let snapshots = node.get("/_cat/snapshots/my-repo?format=json").await.json();
    assert_eq!(snapshots.as_array().map(Vec::len), Some(1));
    assert_eq!(snapshots[0]["id"], "snap-1");

    // The two overviews are plain text in every format.
    for (path, first, entry) in [
        ("/_cat", "=^.^=", "/_cat/snapshots/{repository}"),
        ("/_list", ":\u{2011}|", "/_list/shards/{index}"),
    ] {
        for (fmt, _) in formats {
            let reply = node.get(&format!("{path}?format={fmt}")).await;
            assert_eq!(reply.status, StatusCode::OK);
            assert!(reply.content_type.starts_with("text/plain"), "{path} {fmt}");
            assert_eq!(reply.text().lines().next(), Some(first));
            assert!(reply.text().lines().any(|l| l == entry), "{path} {fmt}");
        }
    }

    // Requests without the name they need, and with an unknown one.
    for (path, status, kind, reason) in [
        (
            "/_cat/snapshots",
            StatusCode::BAD_REQUEST,
            "action_request_validation_exception",
            "Validation Failed: 1: repository is missing;",
        ),
        (
            "/_cat/pit_segments",
            StatusCode::BAD_REQUEST,
            "action_request_validation_exception",
            "Validation Failed: 1: no pit ids specified;",
        ),
        (
            "/_cat/snapshots/nope",
            StatusCode::NOT_FOUND,
            "repository_missing_exception",
            "[nope] missing",
        ),
        (
            "/_cat/snapshots/_all",
            StatusCode::NOT_FOUND,
            "repository_missing_exception",
            "[_all] missing",
        ),
    ] {
        let reply = node.get(path).await;
        assert_eq!(reply.status, status, "{path}");
        let error = &reply.json()["error"];
        assert_eq!(error["type"], kind, "{path}");
        assert_eq!(error["reason"], reason, "{path}");
    }

    // Verify Accept header negotiation works without ?format=.
    let accept_yaml = node
        .send(Method::GET, "/_cat/indices", None, Some("application/yaml"))
        .await;
    assert_eq!(accept_yaml.status, StatusCode::OK);
    assert!(accept_yaml.content_type.starts_with("application/yaml"));
    let decoded = accept_yaml.decode_xcontent(XContentType::Yaml);
    assert!(decoded.is_array());
}

#[tokio::test]
async fn cat_query_params_verbose_help_projection_sort_bytes_time() {
    let node = Node::start().await;
    assert_eq!(node.put_json("/alpha", "{}").await.status, StatusCode::OK);
    assert_eq!(node.put_json("/beta", "{}").await.status, StatusCode::OK);
    assert_eq!(node.put_json("/gamma", "{}").await.status, StatusCode::OK);
    for i in 0..10 {
        assert_eq!(
            node.post_json("/alpha/_doc", &format!(r#"{{"n":{i}}}"#))
                .await
                .status,
            StatusCode::CREATED
        );
    }
    for i in 0..2 {
        assert_eq!(
            node.post_json("/beta/_doc", &format!(r#"{{"n":{i}}}"#))
                .await
                .status,
            StatusCode::CREATED
        );
    }
    assert_eq!(node.post_json("/_refresh", "").await.status, StatusCode::OK);

    // ?help
    let help = node.get("/_cat/indices?help").await;
    assert_eq!(help.status, StatusCode::OK);
    assert!(help.text().contains("docs.count"));
    assert!(help.text().contains("available docs"));

    // The help page is text in every format.
    let help_json = node.get("/_cat/indices?help&format=json").await;
    assert_eq!(help_json.status, StatusCode::OK);
    assert!(help_json.content_type.starts_with("text/plain"));
    assert_eq!(help_json.text(), help.text());

    // ?v + ?h= with alias & wildcard + ?s= numeric desc then lexical asc
    let sorted = node
        .get("/_cat/indices?format=json&h=index,dc,docs*&s=docs.count:desc,index:asc")
        .await;
    assert_eq!(sorted.status, StatusCode::OK);
    let arr = sorted.json();
    let arr = arr.as_array().expect("array");
    assert_eq!(arr[0]["index"], json!("alpha"));
    assert_eq!(arr[0]["docs.count"], json!("10"));
    assert_eq!(arr[1]["index"], json!("beta"));
    assert_eq!(arr[1]["docs.count"], json!("2"));
    assert_eq!(arr[2]["index"], json!("gamma"));
    assert_eq!(arr[2]["docs.count"], json!("0"));
    assert!(arr[0].get("uuid").is_none());

    // ?v header line in text mode
    let verbose = node.get("/_cat/indices?v&h=index,docs.count").await;
    assert_eq!(verbose.status, StatusCode::OK);
    let first_line = verbose.text().lines().next().unwrap_or("");
    assert!(first_line.contains("index"));
    assert!(first_line.contains("docs.count"));

    // ?bytes=
    for unit in ["b", "kb", "mb", "gb", "tb"] {
        let r = node
            .get(&format!("/_cat/indices?format=json&bytes={unit}"))
            .await;
        assert_eq!(r.status, StatusCode::OK, "bytes={unit}");
    }
    // An unknown unit counts as none: the size keeps its own suffix.
    let sizes = node
        .get("/_cat/indices/alpha?format=json&bytes=invalid")
        .await;
    assert_eq!(sizes.status, StatusCode::OK);
    let size = sizes.json()[0]["store.size"].as_str().unwrap().to_owned();
    assert!(size.ends_with('b'), "{size}");

    // ?time=
    for unit in ["nanos", "micros", "ms", "s", "m", "h", "d"] {
        let r = node
            .get(&format!("/_cat/recovery?format=json&time={unit}"))
            .await;
        assert_eq!(r.status, StatusCode::OK, "time={unit}");
    }
    let times = node
        .get("/_cat/recovery/alpha?format=json&time=bogus")
        .await;
    assert_eq!(times.status, StatusCode::OK);
    let time = times.json()[0]["time"].as_str().unwrap().to_owned();
    assert!(time.ends_with('s'), "{time}");
}

#[tokio::test]
async fn list_indices_and_shards_http_cursor_pagination() {
    let node = Node::start().await;
    for i in 0..10 {
        let name = format!("page-idx-{i:02}");
        assert_eq!(
            node.put_json(&format!("/{name}"), "{}").await.status,
            StatusCode::OK
        );
    }

    let mut collected = Vec::new();
    let mut token: Option<String> = None;
    let mut pages = 0usize;
    loop {
        pages += 1;
        let uri = match &token {
            None => "/_list/indices?format=json&max_results=3".to_owned(),
            Some(tok) => {
                let encoded = tok
                    .replace('+', "%2B")
                    .replace('/', "%2F")
                    .replace('=', "%3D");
                format!("/_list/indices?format=json&max_results=3&next_token={encoded}")
            }
        };
        let reply = node.get(&uri).await;
        assert_eq!(reply.status, StatusCode::OK);
        let body = reply.json();
        let rows = body["indices"].as_array().expect("indices array");
        for row in rows {
            collected.push(row["index"].as_str().unwrap().to_owned());
        }
        token = body["next_token"].as_str().map(str::to_owned);
        if token.is_none() {
            break;
        }
        assert!(pages < 10, "pagination loop did not terminate");
    }

    assert_eq!(pages, 4);
    assert_eq!(collected.len(), 10);
    let unique: BTreeSet<&str> = collected.iter().map(String::as_str).collect();
    assert_eq!(unique.len(), 10);
    let mut expected: Vec<String> = (0..10).map(|i| format!("page-idx-{i:02}")).collect();
    expected.sort();
    assert_eq!(collected, expected);

    // Also verify _list/shards pagination
    let shards_p1 = node.get("/_list/shards?format=json&max_results=4").await;
    assert_eq!(shards_p1.status, StatusCode::OK);
    let sj = shards_p1.json();
    assert_eq!(sj["shards"].as_array().unwrap().len(), 4);
    assert!(sj["next_token"].as_str().is_some());

    // Sanity check engine count matches
    assert_eq!(node.engine.list_indices().len(), 10);
}

#[test]
fn list_indices_1000_entries_paginates_cleanly_zero_duplicates_zero_skips() {
    let items: Vec<(String, Vec<String>)> = (0..1_000)
        .map(|i| {
            let name = format!("idx-{i:04}");
            let row = vec![
                "green".to_owned(),
                "open".to_owned(),
                name.clone(),
                format!("uuid-{i:04}"),
                "1".to_owned(),
                "0".to_owned(),
                i.to_string(),
                "0".to_owned(),
                "0b".to_owned(),
                "0b".to_owned(),
            ];
            (name, row)
        })
        .collect();

    let opts = TabularOptions {
        verbose: false,
        help: false,
        headers: None,
        sort: Vec::new(),
        bytes: None,
        time: None,
        format: TabularFormat::XContent(XContentType::Json),
        max_results: 250,
        next_token: None,
        ..TabularOptions::default()
    };
    let sec = SecurityContext::unrestricted();

    let mut seen = Vec::with_capacity(1_000);
    let mut token: Option<String> = None;
    let mut pages = 0usize;
    loop {
        pages += 1;
        let (page, next) = paginate_cursor_rows(items.clone(), 250, token.as_deref()).unwrap();
        let rendered = render_list_page(
            "indices",
            COLS_CAT_INDICES,
            page,
            next.as_deref(),
            &opts,
            &sec,
            Some("index"),
        )
        .unwrap();
        let parsed: Value = serde_json::from_slice(&rendered.body).unwrap();
        for row in parsed["indices"].as_array().unwrap() {
            seen.push(row["index"].as_str().unwrap().to_owned());
        }
        assert_eq!(parsed["next_token"].as_str(), next.as_deref());
        token = next;
        if token.is_none() {
            break;
        }
    }

    assert_eq!(pages, 4);
    assert_eq!(seen.len(), 1_000);
    let unique: BTreeSet<&str> = seen.iter().map(String::as_str).collect();
    assert_eq!(unique.len(), 1_000);
    assert_eq!(seen.first().map(String::as_str), Some("idx-0000"));
    assert_eq!(seen.last().map(String::as_str), Some("idx-0999"));
}

#[test]
fn security_context_enforces_index_and_fls_filtering() {
    let rows = vec![
        vec![
            "green".into(),
            "open".into(),
            "logs-2026".into(),
            "u1".into(),
            "1".into(),
            "0".into(),
            "5".into(),
            "0".into(),
            "0b".into(),
            "0b".into(),
        ],
        vec![
            "green".into(),
            "open".into(),
            "pii-users".into(),
            "u2".into(),
            "1".into(),
            "0".into(),
            "50".into(),
            "0".into(),
            "0b".into(),
            "0b".into(),
        ],
    ];
    let opts = TabularOptions {
        verbose: false,
        help: false,
        headers: Some(vec!["index".into(), "docs.count".into(), "uuid".into()]),
        sort: Vec::new(),
        bytes: None,
        time: None,
        format: TabularFormat::XContent(XContentType::Json),
        max_results: 1000,
        next_token: None,
        ..TabularOptions::default()
    };

    let sec = SecurityContext::new(
        Principal::new("analyst").with_attribute("allowed_indices", "logs-*"),
        Tenant::Global,
        1,
    )
    .with_fls(FlsPolicy::Exclude(vec!["uuid".into()]));

    let rendered = render_table(COLS_CAT_INDICES, rows, &opts, &sec, Some("index")).unwrap();
    let parsed: Value = serde_json::from_slice(&rendered.body).unwrap();
    let arr = parsed.as_array().unwrap();
    assert_eq!(arr.len(), 1);
    assert_eq!(arr[0]["index"], json!("logs-2026"));
    assert_eq!(arr[0]["docs.count"], json!("5"));
    assert!(arr[0].get("uuid").is_none(), "FLS must strip uuid column");
}

#[tokio::test]
async fn stats_query_cache_reports_real_filter_cache_counters() {
    let node = Node::start().await;
    let create = node
        .send(
            Method::PUT,
            "/qc-idx",
            Some(r#"{"settings":{"number_of_shards":1,"number_of_replicas":0},"mappings":{"properties":{"tag":{"type":"keyword"}}}}"#),
            None,
        )
        .await;
    assert_eq!(create.status, StatusCode::OK, "{}", create.text());

    for i in 0..8 {
        let tag = if i % 2 == 0 { "even" } else { "odd" };
        let doc = format!(r#"{{"tag":"{tag}"}}"#);
        let r = node
            .send(Method::PUT, &format!("/qc-idx/_doc/{i}"), Some(&doc), None)
            .await;
        assert!(r.status.is_success(), "{}", r.text());
    }
    let rf = node
        .send(Method::POST, "/qc-idx/_refresh", None, None)
        .await;
    assert_eq!(rf.status, StatusCode::OK, "{}", rf.text());

    let before = node
        .send(Method::GET, "/qc-idx/_stats/query_cache", None, None)
        .await;
    assert_eq!(before.status, StatusCode::OK, "{}", before.text());
    let b_qc = &before.json()["indices"]["qc-idx"]["total"]["query_cache"];
    let b_hits = b_qc["hit_count"].as_u64().unwrap();
    let b_misses = b_qc["miss_count"].as_u64().unwrap();
    let b_cache_count = b_qc["cache_count"].as_u64().unwrap();

    // Two identical filter queries (bypassing request cache): first populates the filter cache, second hits it.
    let q = r#"{"size":0,"query":{"bool":{"filter":[{"term":{"tag":"even"}}]}}}"#;
    for _ in 0..2 {
        let s = node
            .send(
                Method::POST,
                "/qc-idx/_search?request_cache=false",
                Some(q),
                None,
            )
            .await;
        assert_eq!(s.status, StatusCode::OK, "{}", s.text());
        assert_eq!(s.json()["hits"]["total"]["value"], json!(4));
    }

    let after = node
        .send(Method::GET, "/qc-idx/_stats/query_cache", None, None)
        .await;
    assert_eq!(after.status, StatusCode::OK, "{}", after.text());
    let a_json = after.json();
    let a_qc = &a_json["indices"]["qc-idx"]["total"]["query_cache"];
    let a_hits = a_qc["hit_count"].as_u64().unwrap();
    let a_misses = a_qc["miss_count"].as_u64().unwrap();
    let a_total = a_qc["total_count"].as_u64().unwrap();
    let a_cache_size = a_qc["cache_size"].as_u64().unwrap();
    let a_cache_count = a_qc["cache_count"].as_u64().unwrap();
    let a_mem = a_qc["memory_size_in_bytes"].as_u64().unwrap();
    assert_eq!(a_total, a_hits + a_misses);
    assert!(a_misses > b_misses, "expected miss delta: {a_qc}");
    assert!(a_hits > b_hits, "expected hit delta: {a_qc}");
    assert!(
        a_cache_count > b_cache_count,
        "expected insert delta: {a_qc}"
    );
    assert!(a_cache_size >= 1, "expected cached entry: {a_qc}");
    assert!(a_mem > 0, "expected nonzero cache bytes: {a_qc}");

    let nodes = node
        .send(Method::GET, "/_nodes/stats/indices/query_cache", None, None)
        .await;
    assert_eq!(nodes.status, StatusCode::OK, "{}", nodes.text());
    let n_json = nodes.json();
    let n_qc = n_json["nodes"]
        .as_object()
        .unwrap()
        .values()
        .next()
        .unwrap()["indices"]["query_cache"]
        .clone();
    assert_eq!(n_qc["total_count"], json!(a_total));
    assert_eq!(n_qc["hit_count"], json!(a_hits));
    assert_eq!(n_qc["miss_count"], json!(a_misses));
    assert_eq!(n_qc["cache_size"], json!(a_cache_size));

    let cluster = node.send(Method::GET, "/_cluster/stats", None, None).await;
    assert_eq!(cluster.status, StatusCode::OK, "{}", cluster.text());
    let c_qc = &cluster.json()["indices"]["query_cache"];
    assert_eq!(c_qc["total_count"], json!(a_total));
    assert_eq!(c_qc["memory_size_in_bytes"], json!(a_mem));
}
