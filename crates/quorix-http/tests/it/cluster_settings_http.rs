//! End-to-end HTTP tests of the cluster settings: validation, defaults, reset and the settings
//! that other requests read (`action.*`, `search.*`, `cluster.max_shards_per_node`).

#![deny(unsafe_code)]
#![cfg(not(miri))]

use std::net::{IpAddr, Ipv4Addr, SocketAddr};
use std::pin::pin;
use std::sync::Arc;
use std::time::Duration;

use hyper::body::{Body, Bytes, Incoming};
use hyper::header::CONTENT_TYPE;
use hyper::{Method, Request, StatusCode};
use hyper_util::rt::TokioIo;
use quorix_common::{BreakerLimits, CircuitBreakerRegistry};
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

struct Node {
    addr: SocketAddr,
    handle: Option<ServerHandle>,
}

struct Reply {
    status: StatusCode,
    body: Bytes,
}

impl Reply {
    fn json(&self) -> Value {
        serde_json::from_slice(&self.body).unwrap_or_else(|e| {
            panic!(
                "response is not JSON ({e}): {}",
                String::from_utf8_lossy(&self.body)
            )
        })
    }

    fn text(&self) -> String {
        String::from_utf8_lossy(&self.body).into_owned()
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

async fn node() -> Node {
    node_with_auto_create(None).await
}

async fn node_with_auto_create(auto_create: Option<&str>) -> Node {
    let config = HttpServerConfig::default()
        .with_bind_addr(SocketAddr::new(IpAddr::V4(Ipv4Addr::LOCALHOST), 0))
        .with_header_read_timeout(Duration::from_secs(5));
    let info = config.handshake.clone();
    let server = QuorixHttpServer::bind(config, breakers())
        .await
        .expect("bind");
    let addr = server.local_addr();
    let engine = SingleNodeEngine::new().expect("engine");
    if let Some(value) = auto_create {
        engine
            .set_node_auto_create_index(value.to_owned())
            .expect("node default");
    }
    let handler = Arc::new(UnifiedHttpHandler::new(engine, info));
    let handle = server.start(handler);
    Node {
        addr,
        handle: Some(handle),
    }
}

impl Node {
    async fn send(&self, method: &str, path: &str, body: &str) -> Reply {
        let req = Request::builder()
            .method(Method::from_bytes(method.as_bytes()).expect("method"))
            .uri(format!("http://{}{path}", self.addr))
            .header(CONTENT_TYPE, "application/json")
            .body(FullBytesBody::new(Bytes::copy_from_slice(body.as_bytes())))
            .expect("request");
        let stream = TcpStream::connect(self.addr).await.expect("connect");
        let (mut sender, conn) = hyper::client::conn::http1::handshake(TokioIo::new(stream))
            .await
            .expect("handshake");
        let conn_task = tokio::spawn(async move {
            let _ = conn.await;
        });
        let resp = sender.send_request(req).await.expect("send");
        let status = resp.status();
        let body = read_response_bytes(resp.into_body()).await;
        drop(sender);
        let _ = conn_task.await;
        Reply { status, body }
    }

    async fn get(&self, path: &str) -> Reply {
        self.send("GET", path, "").await
    }

    async fn put(&self, path: &str, body: &str) -> Reply {
        self.send("PUT", path, body).await
    }

    async fn post(&self, path: &str, body: &str) -> Reply {
        self.send("POST", path, body).await
    }

    async fn delete(&self, path: &str) -> Reply {
        self.send("DELETE", path, "").await
    }

    async fn shutdown(mut self) {
        if let Some(handle) = self.handle.take() {
            let _ = handle.shutdown_and_wait().await;
        }
    }
}

#[tokio::test]
async fn an_index_without_any_primary_answers_like_one_without_shards() {
    let n = node().await;
    for (name, extra) in [
        (
            "red",
            r#","index.routing.allocation.require._name":"nobody""#,
        ),
        ("green", ""),
    ] {
        let body = format!(r#"{{"settings":{{"number_of_shards":2{extra}}}}}"#);
        let made = n
            .put(&format!("/{name}?wait_for_active_shards=0"), &body)
            .await;
        assert_eq!(made.status, StatusCode::OK, "{}", made.text());
    }

    let both = n.post("/red,green/_search", "").await;
    assert_eq!(both.status, StatusCode::OK, "{}", both.text());
    let shards = &both.json()["_shards"];
    assert_eq!(
        [&shards["total"], &shards["successful"], &shards["failed"]],
        [&json!(4), &json!(2), &json!(0)],
        "{}",
        both.text()
    );

    // Later pages of a scroll count the same shards.
    for (id, doc) in [("1", r#"{"t":"a"}"#), ("2", r#"{"t":"b"}"#)] {
        n.put(&format!("/green/_doc/{id}?refresh=true"), doc).await;
    }
    let first = n
        .post("/red,green/_search?scroll=1m", r#"{"size":1}"#)
        .await;
    assert_eq!(first.status, StatusCode::OK, "{}", first.text());
    let next = json!({"scroll_id": first.json()["_scroll_id"]}).to_string();
    let page = n.post("/_search/scroll", &next).await;
    assert_eq!(
        page.json()["_shards"],
        first.json()["_shards"],
        "{}",
        page.text()
    );
    assert_eq!(page.json()["_shards"]["successful"], 2, "{}", page.text());

    let counted = n.get("/red,green/_count").await;
    assert_eq!(
        counted.json()["_shards"],
        json!({"total": 4, "successful": 2, "skipped": 0, "failed": 0}),
        "{}",
        counted.text()
    );

    let valid = n.get("/red/_validate/query?q=t:a").await;
    assert_eq!(valid.status, StatusCode::OK, "{}", valid.text());
    assert_eq!(
        valid.json(),
        json!({"_shards": {"total": 1, "successful": 0, "failed": 0}, "valid": true})
    );

    let refused = [
        (
            n.post("/red/_analyze", r#"{"text":"a"}"#).await,
            "analyze [red]",
        ),
        (n.get("/red/_termvectors/1").await, "termvectors [red][1]"),
        (
            n.post("/red/_explain/1", r#"{"query":{"match_all":{}}}"#)
                .await,
            "explain [red][1]",
        ),
    ];
    for (reply, what) in refused {
        assert_eq!(reply.status, StatusCode::SERVICE_UNAVAILABLE, "{what}");
        let error = &reply.json()["error"];
        let kind = json!("no_shard_available_action_exception");
        assert_eq!(error["type"], kind, "{}", reply.text());
        assert_eq!(error["root_cause"][0]["type"], kind, "{}", reply.text());
        assert_eq!(
            error["reason"],
            json!(format!("No shard available for [{what}: routing [null]]")),
        );
    }
    n.shutdown().await;
}

const WILDCARD_REFUSED: &str = "Wildcard expressions or all indices are not allowed";

fn error_of(reply: &Reply) -> (String, String) {
    let json = reply.json();
    (
        json["error"]["type"]
            .as_str()
            .unwrap_or_default()
            .to_owned(),
        json["error"]["reason"]
            .as_str()
            .unwrap_or_default()
            .to_owned(),
    )
}

async fn set(n: &Node, body: &str) -> Reply {
    n.put("/_cluster/settings?flat_settings=true", body).await
}

#[tokio::test]
async fn updates_are_checked_like_opensearch() {
    let n = node().await;

    let unknown = set(&n, r#"{"persistent":{"foo.bar":1}}"#).await;
    assert_eq!(unknown.status, StatusCode::BAD_REQUEST);
    assert_eq!(
        error_of(&unknown),
        (
            "settings_exception".to_owned(),
            "persistent setting [foo.bar], not recognized".to_owned()
        )
    );

    let fixed = set(&n, r#"{"transient":{"cluster.name":"other"}}"#).await;
    assert_eq!(
        error_of(&fixed),
        (
            "settings_exception".to_owned(),
            "transient setting [cluster.name], not dynamically updateable".to_owned()
        )
    );

    // Transient settings are checked before persistent ones.
    let both = set(
        &n,
        r#"{"persistent":{"foo.bar":1},"transient":{"cluster.name":"other"}}"#,
    )
    .await;
    assert!(
        error_of(&both)
            .1
            .starts_with("transient setting [cluster.name]")
    );

    let low = set(&n, r#"{"persistent":{"cluster.max_shards_per_node":0}}"#).await;
    assert_eq!(low.status, StatusCode::BAD_REQUEST);
    assert_eq!(
        error_of(&low),
        (
            "illegal_argument_exception".to_owned(),
            "Failed to parse value [0] for setting [cluster.max_shards_per_node] must be >= 1"
                .to_owned()
        )
    );

    let flag = set(
        &n,
        r#"{"transient":{"search.allow_expensive_queries":"maybe"}}"#,
    )
    .await;
    assert_eq!(
        error_of(&flag).1,
        "Failed to parse value [maybe] as only [true] or [false] are allowed."
    );

    let time = set(
        &n,
        r#"{"transient":{"search.default_search_timeout":"soon"}}"#,
    )
    .await;
    assert_eq!(
        error_of(&time).1,
        "failed to parse setting [search.default_search_timeout] with value [soon] as a time value: unit is missing or unrecognized"
    );

    let empty = set(&n, "{}").await;
    assert_eq!(empty.status, StatusCode::BAD_REQUEST);
    assert_eq!(
        error_of(&empty),
        (
            "action_request_validation_exception".to_owned(),
            "Validation Failed: 1: no settings to update;".to_owned()
        )
    );

    // A refused update changes nothing.
    let current = n.get("/_cluster/settings").await.json();
    assert_eq!(current["persistent"], json!({}));
    assert_eq!(current["transient"], json!({}));

    n.shutdown().await;
}

#[tokio::test]
async fn settings_are_set_reset_and_listed_with_defaults() {
    let n = node().await;

    let put = set(
        &n,
        r#"{"persistent":{"search.max_open_scroll_context":7,"search.default_search_timeout":"5s"},"transient":{"search.max_open_scroll_context":9}}"#,
    )
    .await;
    assert_eq!(put.status, StatusCode::OK, "{}", put.text());
    assert_eq!(
        put.json(),
        json!({
            "acknowledged": true,
            "persistent": {
                "search.default_search_timeout": "5s",
                "search.max_open_scroll_context": "7"
            },
            "transient": {"search.max_open_scroll_context": "9"}
        })
    );

    let get = n
        .get("/_cluster/settings?include_defaults=true&flat_settings=true")
        .await
        .json();
    assert_eq!(
        get["persistent"]["search.max_open_scroll_context"],
        json!("7")
    );
    assert_eq!(
        get["transient"]["search.max_open_scroll_context"],
        json!("9")
    );
    let defaults = &get["defaults"];
    assert!(defaults.get("search.max_open_scroll_context").is_none());
    assert!(defaults.get("search.default_search_timeout").is_none());
    assert_eq!(defaults["cluster.max_shards_per_node"], json!("1000"));
    assert_eq!(defaults["search.max_buckets"], json!("65535"));
    assert_eq!(defaults["action.auto_create_index"], json!("true"));
    assert_eq!(defaults["action.destructive_requires_name"], json!("false"));
    assert_eq!(defaults["search.allow_expensive_queries"], json!("true"));
    assert_eq!(
        defaults["search.default_allow_partial_results"],
        json!("true")
    );

    // A wildcard resets every dynamic setting it matches.
    let reset = set(
        &n,
        r#"{"persistent":{"search.*":null},"transient":{"search.max_open_scroll_context":null}}"#,
    )
    .await;
    assert_eq!(reset.status, StatusCode::OK, "{}", reset.text());
    assert_eq!(
        reset.json(),
        json!({"acknowledged": true, "persistent": {}, "transient": {}})
    );
    let after = n
        .get("/_cluster/settings?include_defaults=true&flat_settings=true")
        .await
        .json();
    assert_eq!(after["persistent"], json!({}));
    assert_eq!(after["transient"], json!({}));
    assert_eq!(
        after["defaults"]["search.max_open_scroll_context"],
        json!("500")
    );

    // Nested keys are the same settings as dotted ones.
    set(
        &n,
        r#"{"persistent":{"search":{"max_open_scroll_context":3}}}"#,
    )
    .await;
    let nested = n.get("/_cluster/settings").await.json();
    assert_eq!(
        nested["persistent"]["search"]["max_open_scroll_context"],
        json!("3")
    );

    // Static settings cannot be reset either.
    let static_reset = set(&n, r#"{"persistent":{"cluster.name":null}}"#).await;
    assert_eq!(
        error_of(&static_reset).1,
        "persistent setting [cluster.name], not dynamically updateable"
    );

    n.shutdown().await;
}

#[tokio::test]
async fn destructive_operations_require_names() {
    let n = node().await;
    for name in ["a1", "a2"] {
        assert_eq!(
            n.put(&format!("/{name}"), "{}").await.status,
            StatusCode::OK
        );
    }
    let on = set(
        &n,
        r#"{"transient":{"action.destructive_requires_name":true}}"#,
    )
    .await;
    assert_eq!(on.status, StatusCode::OK, "{}", on.text());

    for reply in [
        n.delete("/a*").await,
        n.delete("/_all").await,
        n.delete("/a1,b*").await,
        n.post("/a*/_close", "").await,
        n.post("/_all/_open", "").await,
        n.put("/a*/_block/write", "").await,
    ] {
        assert_eq!(reply.status, StatusCode::BAD_REQUEST, "{}", reply.text());
        assert_eq!(
            error_of(&reply),
            (
                "illegal_argument_exception".to_owned(),
                WILDCARD_REFUSED.to_owned()
            )
        );
    }
    let named = n.delete("/a1").await;
    assert_eq!(named.status, StatusCode::OK, "{}", named.text());

    set(
        &n,
        r#"{"transient":{"action.destructive_requires_name":null}}"#,
    )
    .await;
    let wildcard = n.delete("/a*").await;
    assert_eq!(wildcard.status, StatusCode::OK, "{}", wildcard.text());
    n.shutdown().await;
}

#[tokio::test]
async fn auto_create_index_decides_which_writes_create_indices() {
    let n = node().await;
    assert_eq!(n.put("/kept", "{}").await.status, StatusCode::OK);

    set(&n, r#"{"transient":{"action.auto_create_index":"false"}}"#).await;
    let refused = n.put("/fresh/_doc/1", r#"{"a":1}"#).await;
    assert_eq!(refused.status, StatusCode::NOT_FOUND, "{}", refused.text());
    assert_eq!(
        error_of(&refused),
        (
            "index_not_found_exception".to_owned(),
            "no such index [fresh] and [action.auto_create_index] is [false]".to_owned()
        )
    );
    // An index that exists needs no creation.
    let kept = n.put("/kept/_doc/1", r#"{"a":1}"#).await;
    assert_eq!(kept.status, StatusCode::CREATED, "{}", kept.text());

    set(
        &n,
        r#"{"transient":{"action.auto_create_index":"-logs-x*,logs-*"}}"#,
    )
    .await;
    let allowed = n.put("/logs-a/_doc/1", r#"{"a":1}"#).await;
    assert_eq!(allowed.status, StatusCode::CREATED, "{}", allowed.text());
    let forbidden = n.put("/logs-x1/_doc/1", r#"{"a":1}"#).await;
    assert_eq!(
        error_of(&forbidden).1,
        "no such index [logs-x1] and [action.auto_create_index] contains [-logs-x*] which forbids automatic creation of the index"
    );
    let unmatched = n.put("/other/_doc/1", r#"{"a":1}"#).await;
    assert_eq!(
        error_of(&unmatched).1,
        "no such index [other] and [action.auto_create_index] ([-logs-x*,logs-*]) doesn't match"
    );

    let bad = set(
        &n,
        r#"{"transient":{"action.auto_create_index":"logs-*,"}}"#,
    )
    .await;
    assert_eq!(
        error_of(&bad).1,
        "Can't parse [logs-*,] for setting [action.auto_create_index] must be either [true, false, or a comma separated list of index patterns]"
    );
    n.shutdown().await;
}

#[tokio::test]
async fn auto_create_index_applies_to_bulk_node_default_and_data_streams() {
    let n = node_with_auto_create(Some("+logs-*,-*")).await;
    assert_eq!(n.put("/kept", "{}").await.status, StatusCode::OK);
    let defaults = n.get("/_cluster/settings?include_defaults=true").await;
    assert_eq!(
        defaults.json()["defaults"]["action"]["auto_create_index"],
        json!("+logs-*,-*")
    );

    // Data stream template does not bypass action.auto_create_index.
    let tpl = n
        .put(
            "/_index_template/ds-tpl",
            r#"{"index_patterns":["metrics-*"],"data_stream":{},"priority":500}"#,
        )
        .await;
    assert_eq!(tpl.status, StatusCode::OK, "{}", tpl.text());

    // Node default allows logs-*, refuses other and metrics-1.
    let bulk = n
        .post(
            "/_bulk",
            concat!(
                r#"{"index":{"_index":"swap","_id":"1"}}"#,
                "\n",
                r#"{"a":1}"#,
                "\n",
                r#"{"create":{"_index":"metrics-1","_id":"2"}}"#,
                "\n",
                r#"{"@timestamp":"2026-01-01T00:00:00Z"}"#,
                "\n",
                r#"{"index":{"_index":"logs-ok","_id":"3"}}"#,
                "\n",
                r#"{"a":3}"#,
                "\n",
                r#"{"index":{"_index":"kept","_id":"4"}}"#,
                "\n",
                r#"{"a":4}"#,
                "\n",
                r#"{"index":{"_index":"logs-ra","_id":"5","require_alias":true}}"#,
                "\n",
                r#"{"a":5}"#,
                "\n",
            ),
        )
        .await;
    assert_eq!(bulk.status, StatusCode::OK, "{}", bulk.text());
    let body = bulk.json();
    assert_eq!(body["errors"], json!(true), "{body}");
    assert_eq!(body["items"][0]["index"]["status"], json!(404));
    assert_eq!(
        body["items"][0]["index"]["error"]["type"],
        json!("index_not_found_exception")
    );
    assert_eq!(body["items"][1]["create"]["status"], json!(404));
    assert_eq!(body["items"][2]["index"]["status"], json!(201));
    assert_eq!(body["items"][3]["index"]["status"], json!(201));
    assert_eq!(body["items"][4]["index"]["status"], json!(404));
    assert!(
        body["items"][4]["index"]["error"]["reason"]
            .as_str()
            .unwrap_or_default()
            .contains("require_alias")
    );
    assert_eq!(
        n.send("HEAD", "/swap", "").await.status,
        StatusCode::NOT_FOUND
    );
    assert_eq!(
        n.send("HEAD", "/metrics-1", "").await.status,
        StatusCode::NOT_FOUND
    );
    assert_eq!(
        n.send("HEAD", "/logs-ra", "").await.status,
        StatusCode::NOT_FOUND
    );

    // Persistent false overrides node default, and resetting falls back to node default.
    set(&n, r#"{"persistent":{"action.auto_create_index":false}}"#).await;
    let bulk_false = n
        .post(
            "/_bulk",
            "{\"index\":{\"_index\":\"logs-bulk\",\"_id\":\"1\"}}\n{\"a\":1}\n",
        )
        .await;
    assert_eq!(bulk_false.status, StatusCode::OK, "{}", bulk_false.text());
    assert_eq!(
        bulk_false.json()["items"][0]["index"]["error"]["reason"],
        "no such index [logs-bulk]"
    );
    let upd = n
        .post(
            "/logs-new/_update/1",
            r#"{"doc":{"a":1},"doc_as_upsert":true}"#,
        )
        .await;
    assert_eq!(upd.status, StatusCode::NOT_FOUND, "{}", upd.text());
    let reindex = n
        .post(
            "/_reindex",
            r#"{"source":{"index":"kept"},"dest":{"index":"logs-new"}}"#,
        )
        .await;
    assert_eq!(reindex.status, StatusCode::NOT_FOUND, "{}", reindex.text());

    set(&n, r#"{"persistent":{"action.auto_create_index":null}}"#).await;
    let allowed = n.put("/logs-again/_doc/1", r#"{"a":1}"#).await;
    assert_eq!(allowed.status, StatusCode::CREATED, "{}", allowed.text());
    n.shutdown().await;
}

#[tokio::test]
async fn expensive_queries_are_refused_when_not_allowed() {
    let n = node().await;
    let create = n
        .put(
            "/exp",
            r#"{"mappings":{"properties":{"k":{"type":"keyword"},"n":{"type":"long"}}}}"#,
        )
        .await;
    assert_eq!(create.status, StatusCode::OK, "{}", create.text());
    n.put("/exp/_doc/1?refresh=true", r#"{"k":"abc","n":1}"#)
        .await;

    set(
        &n,
        r#"{"persistent":{"search.allow_expensive_queries":false}}"#,
    )
    .await;
    let refused = |what: &str| {
        format!(
            "[{what}] queries cannot be executed when 'search.allow_expensive_queries' is set to false."
        )
    };
    let cases = [
        (r#"{"wildcard":{"k":"a*"}}"#, refused("wildcard")),
        (r#"{"regexp":{"k":"a.*"}}"#, refused("regexp")),
        (r#"{"fuzzy":{"k":"abd"}}"#, refused("fuzzy")),
        (r#"{"match":{"k":{"query":"abd","fuzziness":1}}}"#, refused("fuzzy")),
        (
            r#"{"prefix":{"k":"a"}}"#,
            "[prefix] queries cannot be executed when 'search.allow_expensive_queries' is set to false. For optimised prefix queries on text fields please enable [index_prefixes].".to_owned(),
        ),
        (
            r#"{"range":{"k":{"gte":"a"}}}"#,
            "[range] queries on [text] or [keyword] fields cannot be executed when 'search.allow_expensive_queries' is set to false.".to_owned(),
        ),
        (
            r#"{"script":{"script":{"source":"doc['n'].value > 0"}}}"#,
            refused("script"),
        ),
    ];
    for (query, reason) in cases {
        let reply = n
            .post("/exp/_search", &format!(r#"{{"query":{query}}}"#))
            .await;
        assert_eq!(
            reply.status,
            StatusCode::BAD_REQUEST,
            "{query}: {}",
            reply.text()
        );
        let json = reply.json();
        assert_eq!(
            json["error"]["type"],
            json!("search_phase_execution_exception")
        );
        assert_eq!(
            json["error"]["root_cause"][0]["type"],
            json!("exception"),
            "{query}"
        );
        assert_eq!(
            json["error"]["root_cause"][0]["reason"],
            json!(reason),
            "{query}"
        );
        let failed = &json["error"]["failed_shards"][0]["reason"];
        assert_eq!(failed["type"], json!("query_shard_exception"), "{query}");
        assert_eq!(
            failed["reason"],
            json!(format!("failed to create query: {reason}"))
        );
        assert_eq!(failed["caused_by"]["type"], json!("exception"), "{query}");
        assert_eq!(
            json["error"]["caused_by"],
            json!({"type": "exception", "reason": reason}),
            "{query}"
        );
    }

    // `_count` refuses them too.
    let counted = n
        .post("/exp/_count", r#"{"query":{"wildcard":{"k":"a*"}}}"#)
        .await;
    assert_eq!(counted.status, StatusCode::BAD_REQUEST);
    assert_eq!(
        counted.json()["error"]["root_cause"][0]["reason"],
        json!(refused("wildcard"))
    );

    // The filter of an aggregation fails as it is.
    for agg in [
        r#"{"filter":{"wildcard":{"k":"a*"}}}"#,
        r#"{"significant_terms":{"field":"k","background_filter":{"wildcard":{"k":"a*"}}}}"#,
        r#"{"significant_text":{"field":"k","background_filter":{"wildcard":{"k":"a*"}}}}"#,
    ] {
        let filtered = n
            .post(
                "/exp/_search",
                &format!(r#"{{"size":0,"aggs":{{"f":{agg}}}}}"#),
            )
            .await;
        assert_eq!(filtered.status, StatusCode::INTERNAL_SERVER_ERROR, "{agg}");
        assert_eq!(
            filtered.json()["error"]["failed_shards"][0]["reason"],
            json!({"type": "exception", "reason": refused("wildcard")}),
            "{agg}"
        );
    }

    // Queries that are not expensive keep working.
    for query in [r#"{"term":{"k":"abc"}}"#, r#"{"range":{"n":{"gte":1}}}"#] {
        let reply = n
            .post("/exp/_search", &format!(r#"{{"query":{query}}}"#))
            .await;
        assert_eq!(reply.status, StatusCode::OK, "{query}: {}", reply.text());
        assert_eq!(reply.json()["hits"]["total"]["value"], json!(1));
    }

    set(
        &n,
        r#"{"persistent":{"search.allow_expensive_queries":null}}"#,
    )
    .await;
    let wildcard = n
        .post("/exp/_search", r#"{"query":{"wildcard":{"k":"a*"}}}"#)
        .await;
    assert_eq!(wildcard.status, StatusCode::OK, "{}", wildcard.text());
    n.shutdown().await;
}

#[tokio::test]
async fn shard_limit_follows_max_shards_per_node() {
    let n = node().await;
    set(&n, r#"{"persistent":{"cluster.max_shards_per_node":3}}"#).await;
    let shards = |replicas: u32| {
        format!(r#"{{"settings":{{"number_of_shards":1,"number_of_replicas":{replicas}}}}}"#)
    };
    assert_eq!(n.put("/s1", &shards(0)).await.status, StatusCode::OK);
    assert_eq!(n.put("/s2", &shards(1)).await.status, StatusCode::OK);

    let over = n.put("/s3", &shards(0)).await;
    assert_eq!(over.status, StatusCode::BAD_REQUEST, "{}", over.text());
    assert_eq!(
        error_of(&over),
        (
            "validation_exception".to_owned(),
            "Validation Failed: 1: this action would add [1] total LOCAL_ONLY shards, but this cluster currently has [3]/[3] maximum LOCAL_ONLY shards open;".to_owned()
        )
    );

    // The limit of the whole cluster must not be below the one of a node.
    let below = set(
        &n,
        r#"{"persistent":{"cluster.routing.allocation.total_shards_limit":2}}"#,
    )
    .await;
    assert_eq!(
        error_of(&below).1,
        "MaxShardPerCluster 2 should be greater than or equal to MaxShardPerNode 3"
    );

    // Deleting an index frees its shards.
    assert_eq!(n.delete("/s2").await.status, StatusCode::OK);
    assert_eq!(n.put("/s3", &shards(0)).await.status, StatusCode::OK);
    n.shutdown().await;
}

/// The refused scroll context fails like a shard, with the rejection as its cause.
fn assert_scroll_refused(reply: &Reply, max: usize) {
    let json = reply.json();
    let error = &json["error"];
    let rejected = json!({
        "type": "rejected_execution_exception",
        "reason": format!("Trying to create too many scroll contexts. Must be less than or equal to: [{max}]. This limit can be set by changing the [search.max_open_scroll_context] setting.")
    });
    assert_eq!(json["status"], json!(429));
    assert_eq!(
        error_of(reply),
        (
            "search_phase_execution_exception".to_owned(),
            "all shards failed".to_owned()
        )
    );
    assert_eq!(error["phase"], json!("query"));
    assert_eq!(error["grouped"], json!(true));
    assert_eq!(error["root_cause"], json!([rejected]));
    assert_eq!(error["failed_shards"].as_array().map(Vec::len), Some(1));
    assert_eq!(error["failed_shards"][0]["shard"], json!(0));
    assert_eq!(error["failed_shards"][0]["index"], json!("sc"));
    assert_eq!(error["failed_shards"][0]["reason"], rejected);
    let mut cause = rejected.clone();
    cause["caused_by"] = rejected;
    assert_eq!(error["caused_by"], cause);
}

#[tokio::test]
async fn open_scroll_contexts_follow_the_setting() {
    let n = node().await;
    n.put("/sc/_doc/1?refresh=true", r#"{"a":1}"#).await;
    let body = r#"{"query":{"match_all":{}}}"#;

    set(&n, r#"{"transient":{"search.max_open_scroll_context":0}}"#).await;
    let none = n.post("/sc/_search?scroll=12h", body).await;
    assert_eq!(
        none.status,
        StatusCode::TOO_MANY_REQUESTS,
        "{}",
        none.text()
    );
    assert_scroll_refused(&none, 0);

    set(&n, r#"{"transient":{"search.max_open_scroll_context":1}}"#).await;
    assert_eq!(
        n.post("/sc/_search?scroll=12h", body).await.status,
        StatusCode::OK
    );
    let second = n.post("/sc/_search?scroll=12h", body).await;
    assert_eq!(second.status, StatusCode::TOO_MANY_REQUESTS);
    assert_scroll_refused(&second, 1);
    n.shutdown().await;
}
