//! End-to-end acceptance tests: Indices (12 groups), `_cat` (4 groups),
//! `_cluster` (4 groups), and `_nodes` (2 groups) over a real `QuorixHttpServer` (`127.0.0.1:0`)
//! backed by the unified `UnifiedHttpHandler` + `SingleNodeEngine`.

#![deny(unsafe_code)]
#![cfg(not(miri))]

use std::collections::BTreeSet;
use std::net::{IpAddr, Ipv4Addr, SocketAddr};
use std::pin::pin;
use std::sync::Arc;
use std::time::Duration;

use hyper::body::{Body, Bytes, Incoming};
use hyper::header::{ACCEPT, CONTENT_TYPE, HeaderValue};
use hyper::{HeaderMap, Method, Request, StatusCode};
use hyper_util::rt::TokioIo;
use quorix_common::{BreakerLimits, CircuitBreakerRegistry};
use quorix_http::{
    CORE_IMPLEMENTED_GROUPS, CORE_ROUTE_COUNT, FullBytesBody, HttpServerConfig, OPENAPI_ROUTES,
    QuorixHttpServer, ServerHandle, SingleNodeEngine, UnifiedHttpHandler,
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
    headers: HeaderMap,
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

    fn text(&self) -> &str {
        std::str::from_utf8(&self.body).expect("utf-8 body")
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
    let config = HttpServerConfig::default()
        .with_bind_addr(SocketAddr::new(IpAddr::V4(Ipv4Addr::LOCALHOST), 0))
        .with_header_read_timeout(Duration::from_secs(5));
    let info = config.handshake.clone();
    let server = QuorixHttpServer::bind(config, breakers())
        .await
        .expect("bind");
    let addr = server.local_addr();
    let engine = SingleNodeEngine::new().expect("engine");
    let handler = Arc::new(UnifiedHttpHandler::new(engine, info));
    let handle = server.start(handler);
    Node {
        addr,
        handle: Some(handle),
    }
}

impl Node {
    async fn send(
        &self,
        method: Method,
        uri: &str,
        body: Option<&str>,
        accept: Option<&str>,
    ) -> Reply {
        let stream = TcpStream::connect(self.addr).await.expect("connect");
        let io = TokioIo::new(stream);
        let (mut sender, conn) = hyper::client::conn::http1::handshake(io)
            .await
            .expect("http1 handshake");
        tokio::spawn(async move {
            let _ = conn.await;
        });

        let mut builder = Request::builder()
            .method(method)
            .uri(uri)
            .header("host", format!("127.0.0.1:{}", self.addr.port()));
        let bytes = match body {
            Some(s) => {
                builder =
                    builder.header(CONTENT_TYPE, HeaderValue::from_static("application/json"));
                Bytes::copy_from_slice(s.as_bytes())
            }
            None => Bytes::new(),
        };
        if let Some(a) = accept {
            builder = builder.header(ACCEPT, HeaderValue::from_str(a).expect("accept header"));
        }
        let req = builder.body(FullBytesBody::new(bytes)).expect("build req");
        let resp = sender.send_request(req).await.expect("send req");
        let status = resp.status();
        let headers = resp.headers().clone();
        let body = read_response_bytes(resp.into_body()).await;
        Reply {
            status,
            headers,
            body,
        }
    }

    async fn get(&self, uri: &str) -> Reply {
        self.send(Method::GET, uri, None, None).await
    }

    async fn head(&self, uri: &str) -> Reply {
        self.send(Method::HEAD, uri, None, None).await
    }

    async fn put(&self, uri: &str, body: &str) -> Reply {
        self.send(Method::PUT, uri, Some(body), None).await
    }

    async fn post(&self, uri: &str, body: &str) -> Reply {
        self.send(Method::POST, uri, Some(body), None).await
    }

    async fn delete(&self, uri: &str) -> Reply {
        self.send(Method::DELETE, uri, None, None).await
    }
}

impl Drop for Node {
    fn drop(&mut self) {
        if let Some(handle) = self.handle.take() {
            handle.shutdown_handle().shutdown();
        }
    }
}

#[tokio::test]
async fn indices_lifecycle_mapping_settings_refresh_flush_stats_and_delete() {
    let node = start_node().await;

    // 1. HEAD missing index -> 404 empty body.
    let head_miss = node.head("/articles").await;
    assert_eq!(head_miss.status, StatusCode::NOT_FOUND);
    assert!(head_miss.body.is_empty());

    // 2. Invalid index name -> 400 invalid_index_name_exception.
    let bad_name = node.put("/BadName", "{}").await;
    assert_eq!(bad_name.status, StatusCode::BAD_REQUEST);
    assert_eq!(
        bad_name.json()["error"]["type"],
        json!("invalid_index_name_exception")
    );

    // 3. Create index with explicit mapping & settings.
    let create = node
        .put(
            "/articles",
            r#"{"settings":{"number_of_shards":1,"number_of_replicas":0},"mappings":{"properties":{"title":{"type":"text"},"views":{"type":"long"}}}}"#,
        )
        .await;
    assert_eq!(create.status, StatusCode::OK);
    let create_json = create.json();
    assert_eq!(create_json["acknowledged"], json!(true));
    assert_eq!(create_json["shards_acknowledged"], json!(true));
    assert_eq!(create_json["index"], json!("articles"));

    // 4. Duplicate create -> 400 resource_already_exists_exception.
    let dup = node.put("/articles", "{}").await;
    assert_eq!(dup.status, StatusCode::BAD_REQUEST);
    assert_eq!(
        dup.json()["error"]["type"],
        json!("resource_already_exists_exception")
    );

    // 5. HEAD existing index -> 200 empty body.
    let head_ok = node.head("/articles").await;
    assert_eq!(head_ok.status, StatusCode::OK);
    assert!(head_ok.body.is_empty());

    // 6. GET /{index}.
    let get_idx = node.get("/articles").await;
    assert_eq!(get_idx.status, StatusCode::OK);
    let idx_json = get_idx.json();
    assert_eq!(
        idx_json["articles"]["settings"]["index"]["number_of_shards"],
        json!("1")
    );
    assert_eq!(
        idx_json["articles"]["settings"]["index"]["provided_name"],
        json!("articles")
    );
    assert_eq!(
        idx_json["articles"]["settings"]["index"]["version"]["created"],
        json!("137317927")
    );
    assert_eq!(
        idx_json["articles"]["mappings"]["properties"]["title"]["type"],
        json!("text")
    );

    // 7. GET/PUT /{index}/_mapping and GET /_mapping.
    let put_map = node
        .put(
            "/articles/_mapping",
            r#"{"properties":{"author":{"type":"keyword"}}}"#,
        )
        .await;
    assert_eq!(put_map.status, StatusCode::OK);
    assert_eq!(put_map.json()["acknowledged"], json!(true));

    let get_map = node.get("/articles/_mapping").await;
    assert_eq!(get_map.status, StatusCode::OK);
    assert_eq!(
        get_map.json()["articles"]["mappings"]["properties"]["author"]["type"],
        json!("keyword")
    );
    let get_all_map = node.get("/_mapping").await;
    assert_eq!(get_all_map.status, StatusCode::OK);
    assert!(get_all_map.json()["articles"]["mappings"].is_object());

    // 8. GET/PUT /{index}/_settings (flat_settings, include_defaults, name filter).
    let put_settings = node
        .put(
            "/articles/_settings",
            r#"{"index":{"number_of_replicas":2,"refresh_interval":"5s"}}"#,
        )
        .await;
    assert_eq!(put_settings.status, StatusCode::OK);
    assert_eq!(put_settings.json()["acknowledged"], json!(true));

    let get_settings = node
        .get("/articles/_settings?include_defaults=true&flat_settings=true")
        .await;
    assert_eq!(get_settings.status, StatusCode::OK);
    let sjson = get_settings.json();
    assert_eq!(
        sjson["articles"]["settings"]["index.number_of_replicas"],
        json!("2")
    );
    assert_eq!(
        sjson["articles"]["settings"]["index.refresh_interval"],
        json!("5s")
    );
    assert_eq!(
        sjson["articles"]["defaults"]["index.max_result_window"],
        json!("10000")
    );

    let filtered = node.get("/articles/_settings/index.number_*").await;
    assert_eq!(filtered.status, StatusCode::OK);
    let fjson = filtered.json();
    assert_eq!(
        fjson["articles"]["settings"]["index"]["number_of_replicas"],
        json!("2")
    );
    assert!(fjson["articles"]["settings"]["index"]["uuid"].is_null());

    // 9. Index a document (through CoreHttpHandler), refresh, flush, and inspect _stats.
    let doc = node
        .put(
            "/articles/_doc/1",
            r#"{"title":"hello quorix","views":42,"author":"ada"}"#,
        )
        .await;
    assert_eq!(doc.status, StatusCode::CREATED);

    let refresh = node.post("/articles/_refresh", "").await;
    assert_eq!(refresh.status, StatusCode::OK);
    assert_eq!(refresh.json()["_shards"]["successful"], json!(1));

    let refresh_all = node.post("/_refresh", "").await;
    assert_eq!(refresh_all.status, StatusCode::OK);

    let flush = node.post("/articles/_flush", "").await;
    assert_eq!(flush.status, StatusCode::OK);
    assert_eq!(flush.json()["_shards"]["successful"], json!(1));

    let flush_all = node.post("/_flush", "").await;
    assert_eq!(flush_all.status, StatusCode::OK);

    let stats = node.get("/articles/_stats").await;
    assert_eq!(stats.status, StatusCode::OK);
    let st = stats.json();
    assert_eq!(st["_all"]["total"]["docs"]["count"], json!(1));
    assert_eq!(
        st["indices"]["articles"]["total"]["docs"]["count"],
        json!(1)
    );
    assert_eq!(
        st["indices"]["articles"]["total"]["segments"]["count"],
        json!(1)
    );
    assert_eq!(
        st["indices"]["articles"]["total"]["flush"]["total"],
        json!(2)
    );

    let stats_docs = node.get("/_stats/docs,store").await;
    assert_eq!(stats_docs.status, StatusCode::OK);
    let sd = stats_docs.json();
    assert_eq!(sd["_all"]["total"]["docs"]["count"], json!(1));
    assert!(sd["_all"]["total"]["store"]["size_in_bytes"].is_number());
    assert!(sd["_all"]["total"]["indexing"].is_null());

    // 10. Delete index + verify missing delete returns 404 unless ignore_unavailable=true.
    let del = node.delete("/articles").await;
    assert_eq!(del.status, StatusCode::OK);
    assert_eq!(del.json()["acknowledged"], json!(true));

    let del_missing = node.delete("/articles").await;
    assert_eq!(del_missing.status, StatusCode::NOT_FOUND);
    assert_eq!(
        del_missing.json()["error"]["type"],
        json!("index_not_found_exception")
    );

    let del_ignore = node.delete("/articles?ignore_unavailable=true").await;
    assert_eq!(del_ignore.status, StatusCode::OK);
}

#[tokio::test]
async fn indices_analyze_standard_turkish_custom_and_explain() {
    let node = start_node().await;
    assert_eq!(node.put("/lang", "{}").await.status, StatusCode::OK);

    // Standard analyzer.
    let std_resp = node
        .post(
            "/_analyze",
            r#"{"analyzer":"standard","text":"The Quick Brown Fox"}"#,
        )
        .await;
    assert_eq!(std_resp.status, StatusCode::OK);
    let tokens = std_resp.json()["tokens"]
        .as_array()
        .cloned()
        .expect("tokens");
    assert_eq!(tokens.len(), 4);
    assert_eq!(tokens[0]["token"], json!("the"));
    assert_eq!(tokens[0]["start_offset"], json!(0));
    assert_eq!(tokens[0]["end_offset"], json!(3));
    assert_eq!(tokens[0]["position"], json!(0));

    // Turkish lowercase folding (İ -> i, I -> ı).
    let tr_resp = node
        .post(
            "/lang/_analyze",
            r#"{"tokenizer":"standard","filter":["turkish_lowercase"],"text":"İstanbul IŞIK"}"#,
        )
        .await;
    assert_eq!(tr_resp.status, StatusCode::OK);
    let tr_json = tr_resp.json();
    let tr_tokens: Vec<&str> = tr_json["tokens"]
        .as_array()
        .expect("tokens")
        .iter()
        .map(|t| t["token"].as_str().expect("str"))
        .collect();
    assert_eq!(tr_tokens, vec!["istanbul", "ışık"]);

    // Custom tokenizer + filters.
    let custom = node
        .post(
            "/_analyze",
            r#"{"tokenizer":"whitespace","filter":["lowercase"],"text":"Foo BAR Baz"}"#,
        )
        .await;
    assert_eq!(custom.status, StatusCode::OK);
    let custom_json = custom.json();
    let custom_tokens: Vec<&str> = custom_json["tokens"]
        .as_array()
        .expect("tokens")
        .iter()
        .map(|t| t["token"].as_str().expect("str"))
        .collect();
    assert_eq!(custom_tokens, vec!["foo", "bar", "baz"]);

    // explain: true returns `detail` instead of `tokens`.
    let explain = node
        .post(
            "/_analyze",
            r#"{"analyzer":"standard","text":"Hello World","explain":true}"#,
        )
        .await;
    assert_eq!(explain.status, StatusCode::OK);
    assert!(explain.json()["detail"].is_object());
}

#[tokio::test]
async fn cat_endpoints_support_json_text_verbose_and_column_projection() {
    let node = start_node().await;
    assert_eq!(node.put("/logs-1", "{}").await.status, StatusCode::OK);
    assert_eq!(
        node.put("/logs-1/_doc/1?refresh=true", r#"{"msg":"ok"}"#)
            .await
            .status,
        StatusCode::CREATED
    );

    // cat.health (json + text?v)
    let health_json = node.get("/_cat/health?format=json").await;
    assert_eq!(health_json.status, StatusCode::OK);
    let h = health_json.json();
    // The index keeps one replica that no other node can hold: yellow, as in OpenSearch.
    assert_eq!(h[0]["status"], json!("yellow"));
    assert_eq!(h[0]["node.total"], json!("1"));
    assert_eq!(h[0]["pri"], json!("1"));

    let health_text = node.get("/_cat/health?v").await;
    assert_eq!(health_text.status, StatusCode::OK);
    assert!(
        health_text
            .headers
            .get(CONTENT_TYPE)
            .and_then(|v| v.to_str().ok())
            .is_some_and(|ct| ct.starts_with("text/plain"))
    );
    assert!(health_text.text().contains("discovered_cluster_manager"));
    assert!(health_text.text().contains("yellow"));

    // cat.indices (Accept: application/json + ?h= + text?v)
    let idx_json = node
        .send(
            Method::GET,
            "/_cat/indices/logs-*?h=index,pri,docs.count",
            None,
            Some("application/json"),
        )
        .await;
    assert_eq!(idx_json.status, StatusCode::OK);
    let ij = idx_json.json();
    assert_eq!(ij[0]["index"], json!("logs-1"));
    assert_eq!(ij[0]["pri"], json!("1"));
    assert_eq!(ij[0]["docs.count"], json!("1"));
    assert!(ij[0]["uuid"].is_null());

    let idx_text = node.get("/_cat/indices?v&h=health,index,docs.count").await;
    assert_eq!(idx_text.status, StatusCode::OK);
    assert!(idx_text.text().contains("health"));
    assert!(idx_text.text().contains("logs-1"));

    // cat.nodes
    let nodes_json = node.get("/_cat/nodes?format=json").await;
    assert_eq!(nodes_json.status, StatusCode::OK);
    assert_eq!(nodes_json.json()[0]["cluster_manager"], json!("*"));
    assert_eq!(nodes_json.json()[0]["node.role"], json!("dim"));

    // cat.shards
    let shards_text = node.get("/_cat/shards/logs-1?v").await;
    assert_eq!(shards_text.status, StatusCode::OK);
    assert!(shards_text.text().contains("STARTED"));
    assert!(shards_text.text().contains("logs-1"));

    let shards_json = node.get("/_cat/shards?format=json").await;
    assert_eq!(shards_json.status, StatusCode::OK);
    assert_eq!(shards_json.json()[0]["state"], json!("STARTED"));
    assert_eq!(shards_json.json()[0]["docs"], json!("1"));
}

#[tokio::test]
async fn health_of_a_missing_index_is_red_and_times_out() {
    let node = start_node().await;
    let health = node.get("/_cluster/health/no_such_index?timeout=0s").await;
    assert_eq!(health.status, StatusCode::REQUEST_TIMEOUT);
    let body = health.json();
    assert_eq!(body["status"], json!("red"));
    assert_eq!(body["timed_out"], json!(true));
}

#[tokio::test]
async fn cluster_health_settings_and_stats_match_opensearch_schema() {
    let node = start_node().await;
    assert_eq!(node.put("/orders", "{}").await.status, StatusCode::OK);

    // cluster.health + level=indices
    let health = node.get("/_cluster/health/orders?level=indices").await;
    assert_eq!(health.status, StatusCode::OK);
    let hj = health.json();
    assert_eq!(hj["status"], json!("yellow"));
    assert_eq!(hj["timed_out"], json!(false));
    assert_eq!(hj["number_of_nodes"], json!(1));
    assert_eq!(hj["number_of_data_nodes"], json!(1));
    assert_eq!(hj["discovered_master"], json!(true));
    assert_eq!(hj["discovered_cluster_manager"], json!(true));
    assert_eq!(hj["active_primary_shards"], json!(1));
    assert_eq!(hj["active_shards"], json!(1));
    assert_eq!(hj["relocating_shards"], json!(0));
    assert_eq!(hj["initializing_shards"], json!(0));
    assert_eq!(hj["unassigned_shards"], json!(1));
    assert_eq!(hj["delayed_unassigned_shards"], json!(0));
    assert_eq!(hj["number_of_pending_tasks"], json!(0));
    assert_eq!(hj["number_of_in_flight_fetch"], json!(0));
    assert_eq!(hj["task_max_waiting_in_queue_millis"], json!(0));
    assert_eq!(hj["active_shards_percent_as_number"], json!(50.0));
    assert_eq!(hj["indices"]["orders"]["status"], json!("yellow"));

    // cluster.put_settings & get_settings (persistent + transient + null reset)
    let put = node
        .put(
            "/_cluster/settings",
            r#"{"persistent":{"cluster.routing.allocation.enable":"primaries"},"transient":{"indices.breaker.total.limit":"80%"}}"#,
        )
        .await;
    assert_eq!(put.status, StatusCode::OK);
    assert_eq!(put.json()["acknowledged"], json!(true));

    let get = node
        .get("/_cluster/settings?include_defaults=true&flat_settings=true")
        .await;
    assert_eq!(get.status, StatusCode::OK);
    let gj = get.json();
    assert_eq!(
        gj["persistent"]["cluster.routing.allocation.enable"],
        json!("primaries")
    );
    assert_eq!(gj["transient"]["indices.breaker.total.limit"], json!("80%"));
    assert!(gj["defaults"]["cluster.name"].is_string());

    // Reset transient key via null.
    let reset = node
        .put(
            "/_cluster/settings",
            r#"{"transient":{"indices.breaker.total.limit":null}}"#,
        )
        .await;
    assert_eq!(reset.status, StatusCode::OK);
    let after = node.get("/_cluster/settings?flat_settings=true").await;
    assert!(after.json()["transient"]["indices.breaker.total.limit"].is_null());

    // cluster.stats
    let stats = node.get("/_cluster/stats").await;
    assert_eq!(stats.status, StatusCode::OK);
    let sj = stats.json();
    assert_eq!(sj["status"], json!("yellow"));
    assert_eq!(sj["indices"]["count"], json!(1));
    assert_eq!(sj["nodes"]["count"]["total"], json!(1));
    assert_eq!(sj["nodes"]["versions"], json!(["3.10.1"]));
    assert!(sj["nodes"]["jvm"].is_null());
}

#[tokio::test]
async fn nodes_info_and_stats_support_metric_filters() {
    let node = start_node().await;
    assert_eq!(
        node.put("/metrics/_doc/1?refresh=true", r#"{"v":1}"#)
            .await
            .status,
        StatusCode::CREATED
    );

    let info = node.get("/_nodes").await;
    assert_eq!(info.status, StatusCode::OK);
    let ij = info.json();
    assert_eq!(ij["_nodes"]["total"], json!(1));
    assert_eq!(ij["_nodes"]["successful"], json!(1));
    let n = &ij["nodes"]["quorix-node-1"];
    assert_eq!(n["version"], json!("3.10.1"));
    assert_eq!(n["build_type"], json!("tar"));
    assert_eq!(n["roles"], json!(["cluster_manager", "data", "ingest"]));
    assert!(n["thread_pool"].is_object());

    let info_filtered = node.get("/_nodes/quorix-node-1/os,http").await;
    assert_eq!(info_filtered.status, StatusCode::OK);
    let nf = &info_filtered.json()["nodes"]["quorix-node-1"];
    assert!(nf["os"].is_object());
    assert!(nf["http"].is_object());
    assert!(nf["settings"].is_null());

    let stats = node.get("/_nodes/stats").await;
    assert_eq!(stats.status, StatusCode::OK);
    let st = &stats.json()["nodes"]["quorix-node-1"];
    assert_eq!(st["indices"]["docs"]["count"], json!(1));
    assert!(st["os"].is_object());
    assert!(st["process"].is_object());
    assert!(st["thread_pool"].is_object());
    assert!(st["fs"].is_object());
    assert!(st["http"].is_object());
    assert!(st["breakers"].is_object());

    let stats_filtered = node.get("/_nodes/stats/indices").await;
    assert_eq!(stats_filtered.status, StatusCode::OK);
    let sf = &stats_filtered.json()["nodes"]["quorix-node-1"];
    assert!(sf["indices"].is_object());
    assert!(sf["os"].is_null());
}

#[tokio::test]
async fn unimplemented_extended_routes_return_501_not_implemented_envelope() {
    let node = start_node().await;
    for (method, uri) in [(Method::GET, "/_plugins/_unimplemented_test")] {
        let resp = node.send(method, uri, Some("{}"), None).await;
        assert_eq!(
            resp.status,
            StatusCode::NOT_IMPLEMENTED,
            "expected 501 for {uri}, got {} body={}",
            resp.status,
            String::from_utf8_lossy(&resp.body)
        );
        let j = resp.json();
        assert_eq!(j["status"], json!(501));
        assert_eq!(j["error"]["type"], json!("not_implemented_exception"));
    }
}

#[test]
fn all_85_core_routes_in_openapi_table_are_covered() {
    let covered: BTreeSet<&str> = CORE_IMPLEMENTED_GROUPS.iter().copied().collect();
    assert_eq!(covered.len(), 36);
    let core: Vec<_> = OPENAPI_ROUTES.iter().filter(|r| r.tier == 1).collect();
    assert_eq!(core.len(), CORE_ROUTE_COUNT);
    for route in core {
        assert!(
            covered.contains(route.operation_group),
            "uncovered route: {} {} ({})",
            route.namespace,
            route.path_template,
            route.operation_group
        );
    }
}
