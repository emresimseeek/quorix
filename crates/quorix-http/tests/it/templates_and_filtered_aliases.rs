//! End-to-end HTTP tests for composable `_index_template`, `_component_template`, legacy
//! `_template`, atomic `_aliases`, `is_write_index` routing, filtered aliases (zero leaks),
//! multi-index distinct per-index filters, and WAL restart recovery.

#![deny(unsafe_code)]
#![cfg(not(miri))]

use std::net::{IpAddr, Ipv4Addr, SocketAddr};
use std::pin::pin;
use std::sync::Arc;
use std::time::Duration;

use hyper::body::{Body, Bytes, Incoming};
use hyper::header::{CONTENT_TYPE, HeaderValue};
use hyper::{Method, Request, StatusCode};
use hyper_util::rt::TokioIo;
use quorix_common::{
    BreakerLimits, CircuitBreakerRegistry, IndexUuid, LocalWalMetadataStore, MetadataStore,
    ThreadPoolRegistry,
};
use quorix_http::{
    DEFAULT_INDEXING_BUFFER_BYTES, FullBytesBody, HttpServerConfig, QuorixHttpServer, ServerHandle,
    SingleNodeEngine, UnifiedHttpHandler,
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

impl Node {
    async fn start_with_engine(engine: Arc<SingleNodeEngine>) -> Self {
        let config = HttpServerConfig::default()
            .with_bind_addr(SocketAddr::new(IpAddr::V4(Ipv4Addr::LOCALHOST), 0))
            .with_header_read_timeout(Duration::from_secs(5));
        let info = config.handshake.clone();
        let server = QuorixHttpServer::bind(config, breakers())
            .await
            .expect("bind");
        let addr = server.local_addr();
        let handler = Arc::new(UnifiedHttpHandler::new(engine, info));
        let handle = server.start(handler);
        Self {
            addr,
            handle: Some(handle),
        }
    }

    async fn start() -> Self {
        let engine = quorix_http::new_engine().expect("engine");
        Self::start_with_engine(engine).await
    }

    async fn send(&self, method: Method, target: &str, body: Option<&str>) -> Reply {
        let stream = TcpStream::connect(self.addr).await.expect("connect");
        let io = TokioIo::new(stream);
        let (mut sender, conn) = hyper::client::conn::http1::handshake(io)
            .await
            .expect("handshake");
        tokio::spawn(async move {
            let _ = conn.await;
        });
        let bytes = body
            .map(|b| Bytes::copy_from_slice(b.as_bytes()))
            .unwrap_or_default();
        let mut req = Request::builder()
            .method(method)
            .uri(target)
            .header("host", self.addr.to_string())
            .body(FullBytesBody::new(bytes))
            .expect("request");
        if body.is_some() {
            req.headers_mut()
                .insert(CONTENT_TYPE, HeaderValue::from_static("application/json"));
        }
        let resp = sender.send_request(req).await.expect("send");
        let status = resp.status();
        let body = read_response_bytes(resp.into_body()).await;
        Reply { status, body }
    }

    async fn shutdown(mut self) {
        if let Some(h) = self.handle.take() {
            h.shutdown_handle().shutdown();
        }
    }
}

#[tokio::test]
async fn templates_crud_precedence_and_allow_auto_create() {
    let node = Node::start().await;

    // Component template CRUD.
    let r = node
        .send(
            Method::PUT,
            "/_component_template/base_logs",
            Some(
                &json!({
                    "template": {
                        "settings": { "number_of_shards": 2, "number_of_replicas": 0 },
                        "mappings": { "properties": { "host": { "type": "keyword" } } }
                    },
                    "_meta": { "team": "obs" }
                })
                .to_string(),
            ),
        )
        .await;
    assert_eq!(r.status, StatusCode::OK);
    assert_eq!(
        node.send(Method::HEAD, "/_component_template/base_logs", None)
            .await
            .status,
        StatusCode::OK
    );
    assert_eq!(
        node.send(Method::HEAD, "/_component_template/missing", None)
            .await
            .status,
        StatusCode::NOT_FOUND
    );

    // Composable template referencing component template + allow_auto_create: false.
    let r = node
        .send(
            Method::PUT,
            "/_index_template/logs_tpl",
            Some(
                &json!({
                    "index_patterns": ["logs-*"],
                    "priority": 100,
                    "composed_of": ["base_logs"],
                    "allow_auto_create": false,
                    "template": {
                        "mappings": { "properties": { "env": { "type": "keyword" } } },
                        "aliases": { "logs_all": {} }
                    }
                })
                .to_string(),
            ),
        )
        .await;
    assert_eq!(r.status, StatusCode::OK);

    // Deleting component template while in use must return 400.
    let r = node
        .send(Method::DELETE, "/_component_template/base_logs", None)
        .await;
    assert_eq!(r.status, StatusCode::BAD_REQUEST);

    // Overlapping composable template with same priority must return 400.
    let r = node
        .send(
            Method::PUT,
            "/_index_template/logs_dup",
            Some(
                &json!({
                    "index_patterns": ["logs-2026-*"],
                    "priority": 100
                })
                .to_string(),
            ),
        )
        .await;
    assert_eq!(r.status, StatusCode::BAD_REQUEST);

    // Auto-create on write must be rejected when allow_auto_create: false.
    let r = node
        .send(
            Method::POST,
            "/logs-auto/_doc/1",
            Some(r#"{"host":"a","env":"prod"}"#),
        )
        .await;
    assert_eq!(r.status, StatusCode::BAD_REQUEST);

    // Explicit PUT /{index} applies template settings, mappings, and aliases.
    let r = node.send(Method::PUT, "/logs-2026", None).await;
    assert_eq!(r.status, StatusCode::OK);

    let r = node.send(Method::GET, "/logs-2026/_mapping", None).await;
    assert_eq!(r.status, StatusCode::OK);
    let mapping = r.json();
    assert_eq!(
        mapping["logs-2026"]["mappings"]["properties"]["host"]["type"],
        "keyword"
    );
    assert_eq!(
        mapping["logs-2026"]["mappings"]["properties"]["env"]["type"],
        "keyword"
    );

    // Template alias was automatically attached.
    let r = node
        .send(Method::HEAD, "/logs-2026/_alias/logs_all", None)
        .await;
    assert_eq!(r.status, StatusCode::OK);

    // Simulate index endpoint works.
    let r = node
        .send(
            Method::POST,
            "/_index_template/_simulate_index/logs-2027",
            None,
        )
        .await;
    assert_eq!(r.status, StatusCode::OK);
    assert_eq!(
        r.json()["template"]["settings"]["index"]["number_of_shards"],
        "2"
    );

    // Legacy template CRUD works.
    let r = node
        .send(
            Method::PUT,
            "/_template/legacy_metrics",
            Some(
                &json!({
                    "index_patterns": ["metrics-*"],
                    "order": 5,
                    "settings": { "number_of_replicas": 0 }
                })
                .to_string(),
            ),
        )
        .await;
    assert_eq!(r.status, StatusCode::OK);
    assert_eq!(
        node.send(Method::GET, "/_template/legacy_metrics", None)
            .await
            .status,
        StatusCode::OK
    );
    assert_eq!(
        node.send(Method::DELETE, "/_template/legacy_metrics", None)
            .await
            .status,
        StatusCode::OK
    );
    assert_eq!(
        node.send(Method::HEAD, "/_template/legacy_metrics", None)
            .await
            .status,
        StatusCode::NOT_FOUND
    );

    node.shutdown().await;
}

#[tokio::test]
async fn atomic_aliases_write_index_and_filtered_alias_isolation() {
    let node = Node::start().await;

    // Create two indices.
    assert_eq!(
        node.send(Method::PUT, "/idx-a", None).await.status,
        StatusCode::OK
    );
    assert_eq!(
        node.send(Method::PUT, "/idx-b", None).await.status,
        StatusCode::OK
    );

    // Atomic rollback: second action fails (missing index), so first action must NOT commit.
    let r = node
        .send(
            Method::POST,
            "/_aliases",
            Some(
                &json!({
                    "actions": [
                        { "add": { "index": "idx-a", "alias": "should_not_exist" } },
                        { "add": { "index": "nonexistent", "alias": "should_not_exist" } }
                    ]
                })
                .to_string(),
            ),
        )
        .await;
    assert_eq!(r.status, StatusCode::NOT_FOUND);
    assert_eq!(
        node.send(Method::HEAD, "/_alias/should_not_exist", None)
            .await
            .status,
        StatusCode::NOT_FOUND
    );

    // Reject two write indices for the same alias.
    let r = node
        .send(
            Method::POST,
            "/_aliases",
            Some(
                &json!({
                    "actions": [
                        { "add": { "index": "idx-a", "alias": "w_alias", "is_write_index": true } },
                        { "add": { "index": "idx-b", "alias": "w_alias", "is_write_index": true } }
                    ]
                })
                .to_string(),
            ),
        )
        .await;
    assert_eq!(r.status, StatusCode::INTERNAL_SERVER_ERROR);

    // Index documents into idx-a and idx-b with distinct tenant values.
    assert_eq!(
        node.send(
            Method::PUT,
            "/idx-a/_doc/1?refresh=true",
            Some(r#"{"tenant":"alpha","msg":"hello"}"#)
        )
        .await
        .status,
        StatusCode::CREATED
    );
    assert_eq!(
        node.send(
            Method::PUT,
            "/idx-a/_doc/2?refresh=true",
            Some(r#"{"tenant":"beta","msg":"hello"}"#)
        )
        .await
        .status,
        StatusCode::CREATED
    );
    assert_eq!(
        node.send(
            Method::PUT,
            "/idx-b/_doc/3?refresh=true",
            Some(r#"{"tenant":"alpha","msg":"hello"}"#)
        )
        .await
        .status,
        StatusCode::CREATED
    );
    assert_eq!(
        node.send(
            Method::PUT,
            "/idx-b/_doc/4?refresh=true",
            Some(r#"{"tenant":"gamma","msg":"hello"}"#)
        )
        .await
        .status,
        StatusCode::CREATED
    );

    // Attach multi-index alias with DISTINCT per-index filters and unique write index.
    let r = node
        .send(
            Method::POST,
            "/_aliases",
            Some(
                &json!({
                    "actions": [
                        {
                            "add": {
                                "index": "idx-a",
                                "alias": "scoped",
                                "is_write_index": true,
                                "filter": { "term": { "tenant.keyword": "alpha" } }
                            }
                        },
                        {
                            "add": {
                                "index": "idx-b",
                                "alias": "scoped",
                                "is_write_index": false,
                                "filter": { "term": { "tenant.keyword": "gamma" } }
                            }
                        }
                    ]
                })
                .to_string(),
            ),
        )
        .await;
    assert_eq!(r.status, StatusCode::OK);

    // Write via alias routes to unique write index `idx-a`.
    let r = node
        .send(
            Method::PUT,
            "/scoped/_doc/5?refresh=true",
            Some(r#"{"tenant":"alpha","msg":"routed"}"#),
        )
        .await;
    assert_eq!(r.status, StatusCode::CREATED);
    assert_eq!(r.json()["_index"], "idx-a");

    // Search via `scoped` alias MUST only return:
    // - idx-a docs with tenant=alpha (ids 1, 5)
    // - idx-b docs with tenant=gamma (id 4)
    // NEVER leaking idx-a/2 (beta) or idx-b/3 (alpha)!
    let r = node
        .send(
            Method::POST,
            "/scoped/_search",
            Some(r#"{"query":{"match_all":{}}}"#),
        )
        .await;
    assert_eq!(r.status, StatusCode::OK);
    let body = r.json();
    assert_eq!(body["hits"]["total"]["value"], 3);
    let mut ids: Vec<&str> = body["hits"]["hits"]
        .as_array()
        .unwrap()
        .iter()
        .map(|h| h["_id"].as_str().unwrap())
        .collect();
    ids.sort();
    assert_eq!(ids, vec!["1", "4", "5"]);

    // An explicit `_id` sort and paging must hold across indices with distinct filters.
    for (order, from, size, expected) in [
        ("asc", 0, 10, vec!["1", "4", "5"]),
        ("desc", 0, 10, vec!["5", "4", "1"]),
        ("asc", 1, 1, vec!["4"]),
    ] {
        let r = node
            .send(
                Method::POST,
                "/scoped/_search",
                Some(
                    &json!({
                        "query": { "match_all": {} },
                        "sort": [{ "_id": order }],
                        "from": from,
                        "size": size
                    })
                    .to_string(),
                ),
            )
            .await;
        assert_eq!(r.status, StatusCode::OK);
        let body = r.json();
        let got: Vec<&str> = body["hits"]["hits"]
            .as_array()
            .unwrap()
            .iter()
            .map(|h| h["_id"].as_str().unwrap())
            .collect();
        assert_eq!(got, expected, "order={order} from={from} size={size}");
    }

    // _count via filtered alias MUST match exactly (3).
    let r = node.send(Method::GET, "/scoped/_count", None).await;
    assert_eq!(r.status, StatusCode::OK);
    assert_eq!(r.json()["count"], 3);

    // _msearch via filtered alias enforces filter too.
    let r = node
        .send(
            Method::POST,
            "/_msearch",
            Some("{\"index\":\"scoped\"}\n{\"query\":{\"match_all\":{}}}\n"),
        )
        .await;
    assert_eq!(r.status, StatusCode::OK);
    assert_eq!(r.json()["responses"][0]["hits"]["total"]["value"], 3);

    node.shutdown().await;
}

#[tokio::test]
async fn templates_and_aliases_survive_wal_restart() {
    let tmp = std::env::temp_dir().join(format!(
        "quorix-templates-wal-{}",
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ));
    std::fs::create_dir_all(&tmp).unwrap();
    let wal_path = tmp.join("meta.qwal");
    let cluster_uuid = IndexUuid::from_bytes([42u8; 16]);

    {
        let store = Arc::new(
            LocalWalMetadataStore::open(&wal_path, cluster_uuid, "wal-test").expect("open wal"),
        );
        let pools = Arc::new(ThreadPoolRegistry::with_default_for_cores(2).expect("pools"));
        let engine = quorix_http::engine_with_store_and_persistence(
            store,
            pools,
            DEFAULT_INDEXING_BUFFER_BYTES,
            None,
        )
        .unwrap();
        let node = Node::start_with_engine(engine).await;

        assert_eq!(
            node.send(
                Method::PUT,
                "/_component_template/ct1",
                Some(r#"{"template":{"settings":{"number_of_shards":3}}}"#),
            )
            .await
            .status,
            StatusCode::OK
        );
        assert_eq!(
            node.send(
                Method::PUT,
                "/_index_template/it1",
                Some(r#"{"index_patterns":["events-*"],"priority":10,"composed_of":["ct1"]}"#),
            )
            .await
            .status,
            StatusCode::OK
        );
        assert_eq!(
            node.send(Method::PUT, "/events-1", None).await.status,
            StatusCode::OK
        );
        assert_eq!(
            node.send(
                Method::PUT,
                "/events-1/_alias/events_live",
                Some(r#"{"filter":{"term":{"active":true}}}"#),
            )
            .await
            .status,
            StatusCode::OK
        );
        node.shutdown().await;
    }

    // Re-open the WAL and verify templates and aliases recovered cleanly.
    let reopened = LocalWalMetadataStore::open(&wal_path, cluster_uuid, "wal-test").unwrap();
    let state = reopened.current_state();
    assert!(state.component_template("ct1").is_some());
    assert!(state.index_template("it1").is_some());
    let bindings = state.alias("events_live").expect("alias recovered");
    assert!(bindings.contains_key("events-1"));
    assert_eq!(
        bindings["events-1"].filter.as_deref(),
        Some(r#"{"term":{"active":true}}"#)
    );

    let _ = std::fs::remove_dir_all(&tmp);
}

#[tokio::test]
async fn dynamic_templates_merge_simulate_create_and_search() {
    let node = Node::start().await;
    assert_eq!(
        node.send(
            Method::PUT,
            "/_component_template/cf-base",
            Some(
                &json!({
                    "template": {
                        "mappings": {
                            "dynamic_templates": [
                                {"copy_text": {"path_match": "extra.*", "mapping": {"type": "keyword", "copy_to": "extra_text"}}}
                            ]
                        }
                    }
                })
                .to_string(),
            ),
        )
        .await
        .status,
        StatusCode::OK
    );
    assert_eq!(
        node.send(
            Method::PUT,
            "/_index_template/cf-tpl",
            Some(
                &json!({
                    "index_patterns": ["items", "auto-*"],
                    "priority": 100,
                    "composed_of": ["cf-base"],
                    "template": {
                        "mappings": {
                            "properties": {
                                "extra_text": {"type": "text"},
                                "subject": {"type": "text", "analyzer": "standard", "search_analyzer": "standard"}
                            }
                        }
                    }
                })
                .to_string(),
            ),
        )
        .await
        .status,
        StatusCode::OK
    );

    for path in [
        "/_index_template/_simulate/cf-tpl",
        "/_index_template/_simulate_index/items",
    ] {
        let r = node.send(Method::POST, path, None).await;
        assert_eq!(r.status, StatusCode::OK);
        let m = &r.json()["template"]["mappings"];
        assert_eq!(
            m["dynamic_templates"],
            json!([{"copy_text": {"path_match": "extra.*", "mapping": {"copy_to": "extra_text", "type": "keyword"}}}])
        );
        assert!(m["properties"]["subject"].get("search_analyzer").is_none());
    }

    assert_eq!(
        node.send(
            Method::PUT,
            "/items",
            Some(
                &json!({
                    "mappings": {
                        "dynamic_templates": [
                            {"objects": {"path_match": "extra.*", "match_mapping_type": "object", "mapping": {"type": "object", "dynamic": true, "properties": {"*": {"type": "keyword", "ignore_above": 256}}}}},
                            {"rest_as_keyword": {"path_match": "extra.*", "mapping": {"type": "keyword", "ignore_above": 256}}}
                        ],
                        "properties": {
                            "extra": {"type": "object", "dynamic": true}
                        }
                    }
                })
                .to_string(),
            ),
        )
        .await
        .status,
        StatusCode::OK
    );

    let m = node.send(Method::GET, "/items/_mapping", None).await.json();
    let dts = m["items"]["mappings"]["dynamic_templates"]
        .as_array()
        .unwrap();
    assert_eq!(dts.len(), 3);
    assert!(dts[0].get("copy_text").is_some());
    assert_eq!(dts[1]["objects"]["mapping"]["type"], "object");
    assert_eq!(dts[1]["objects"]["mapping"]["dynamic"], true);
    assert!(
        m["items"]["mappings"]["properties"]["subject"]
            .get("search_analyzer")
            .is_none()
    );

    // Scalar custom field copies into extra_text.
    let r = node
        .send(
            Method::PUT,
            "/items/_doc/501?refresh=true",
            Some(r#"{"extra":{"code":"AB-7"}}"#),
        )
        .await;
    assert_eq!(r.status, StatusCode::CREATED);
    let hits = node
        .send(
            Method::POST,
            "/items/_search",
            Some(r#"{"query":{"match":{"extra_text":"ab-7"}}}"#),
        )
        .await
        .json();
    assert_eq!(hits["hits"]["total"]["value"], 1);
    assert_eq!(hits["hits"]["hits"][0]["_id"], "501");

    // Object custom field hits copy_text (keyword) and fails without creating the field.
    let bulk = node
        .send(
            Method::POST,
            "/_bulk",
            Some(
                "{\"index\":{\"_index\":\"items\",\"_id\":\"9\"}}\n{\"extra\":{\"address\":{\"city\":\"Rome\",\"floor\":3}}}\n",
            ),
        )
        .await
        .json();
    assert_eq!(bulk["errors"], true);
    assert_eq!(bulk["items"][0]["index"]["status"], 400);
    assert_eq!(
        bulk["items"][0]["index"]["error"]["caused_by"]["reason"],
        "Can't get text on a START_OBJECT at 1:1"
    );
    let m_after = node.send(Method::GET, "/items/_mapping", None).await.json();
    assert!(
        m_after["items"]["mappings"]["properties"]["extra"]["properties"]
            .get("address")
            .is_none()
    );

    // Auto-created index inherits the same merged dynamic template.
    assert_eq!(
        node.send(
            Method::PUT,
            "/auto-1/_doc/1?refresh=true",
            Some(r#"{"extra":{"tag":"v1"}}"#),
        )
        .await
        .status,
        StatusCode::CREATED
    );
    let auto_m = node
        .send(Method::GET, "/auto-1/_mapping", None)
        .await
        .json();
    assert!(
        auto_m["auto-1"]["mappings"]["dynamic_templates"][0]
            .get("copy_text")
            .is_some()
    );

    // Data stream creation and rollover use the same composed template.
    assert_eq!(
        node.send(
            Method::PUT,
            "/_index_template/ds-cf-tpl",
            Some(
                &json!({
                    "index_patterns": ["logs-cf-*"],
                    "priority": 120,
                    "composed_of": ["cf-base"],
                    "data_stream": {},
                    "template": {
                        "mappings": {
                            "dynamic_templates": [
                                {"other": {"path_match": "other.*", "mapping": {"type": "keyword"}}}
                            ]
                        }
                    }
                })
                .to_string(),
            ),
        )
        .await
        .status,
        StatusCode::OK
    );
    assert_eq!(
        node.send(Method::PUT, "/_data_stream/logs-cf-app", None)
            .await
            .status,
        StatusCode::OK
    );
    let ds_info = node
        .send(Method::GET, "/_data_stream/logs-cf-app", None)
        .await
        .json();
    let backing1 = ds_info["data_streams"][0]["indices"][0]["index_name"]
        .as_str()
        .unwrap()
        .to_owned();
    let m1 = node
        .send(Method::GET, &format!("/{backing1}/_mapping"), None)
        .await
        .json();
    let dts1 = m1[&backing1]["mappings"]["dynamic_templates"]
        .as_array()
        .unwrap();
    assert!(dts1[0].get("copy_text").is_some());
    assert!(dts1[1].get("other").is_some());

    let roll = node
        .send(Method::POST, "/logs-cf-app/_rollover", None)
        .await
        .json();
    assert_eq!(roll["rolled_over"], true);
    let backing2 = roll["new_index"].as_str().unwrap();
    let m2 = node
        .send(Method::GET, &format!("/{backing2}/_mapping"), None)
        .await
        .json();
    let dts2 = m2[backing2]["mappings"]["dynamic_templates"]
        .as_array()
        .unwrap();
    assert!(dts2[0].get("copy_text").is_some());
    assert!(dts2[1].get("other").is_some());

    node.shutdown().await;
}

#[tokio::test]
async fn trailing_dot_field_names_match_opensearch_across_mapping_template_and_search() {
    let engine = quorix_http::new_engine().expect("engine");
    let legacy_meta = engine
        .create_index("dot-legacy", b"{}")
        .expect("legacy index create");
    let legacy_mapping = quorix_index::parse_create_index_mapping_lenient(
        "dot-legacy",
        br#"{"mappings":{"properties":{"a.":{"type":"keyword"}}}}"#,
    )
    .expect("lenient legacy mapping");
    engine
        .metadata_store()
        .apply_delta_sync(quorix_common::ClusterStateDelta::PutMappingDelta(
            quorix_common::PutMappingDelta::new(
                legacy_meta.uuid,
                vec![quorix_common::DocMappingGroup::new(
                    0,
                    vec![legacy_mapping.fields["a."].clone()],
                )],
            ),
        ))
        .expect("apply legacy trailing-dot field");
    let node = Node::start_with_engine(engine).await;

    let created = node
        .send(
            Method::PUT,
            "/dot-explicit",
            Some(r#"{"mappings":{"properties":{"a.":{"type":"keyword"},"b.c.":{"type":"keyword"}}}}"#),
        )
        .await;
    assert_eq!(created.status, StatusCode::OK);
    let m = node
        .send(Method::GET, "/dot-explicit/_mapping", None)
        .await
        .json();
    assert_eq!(
        m["dot-explicit"]["mappings"]["properties"],
        json!({"a":{"type":"keyword"},"b":{"properties":{"c":{"type":"keyword"}}}})
    );

    let bad = node
        .send(
            Method::PUT,
            "/dot-bad",
            Some(r#"{"mappings":{"properties":{".a":{"type":"keyword"}}}}"#),
        )
        .await;
    assert_eq!(bad.status, StatusCode::BAD_REQUEST);
    let bad_json = bad.json();
    assert_eq!(bad_json["error"]["type"], "mapper_parsing_exception");
    assert_eq!(
        bad_json["error"]["reason"],
        "Failed to parse mapping [_doc]: name cannot be empty string"
    );

    let put_m = node
        .send(
            Method::PUT,
            "/dot-explicit/_mapping",
            Some(r#"{"properties":{"d.":{"type":"keyword"}}}"#),
        )
        .await;
    assert_eq!(put_m.status, StatusCode::OK);
    let m_after = node
        .send(Method::GET, "/dot-explicit/_mapping", None)
        .await
        .json();
    assert_eq!(
        m_after["dot-explicit"]["mappings"]["properties"]["d"],
        json!({"type":"keyword"})
    );

    let tpl = node
        .send(
            Method::PUT,
            "/_index_template/dot-tpl",
            Some(
                r#"{"index_patterns":["dot-tpl-*"],"template":{"mappings":{"properties":{"x.":{"type":"keyword"}}}}}"#,
            ),
        )
        .await;
    assert_eq!(tpl.status, StatusCode::OK);
    let sim = node
        .send(Method::POST, "/_index_template/_simulate/dot-tpl", None)
        .await
        .json();
    assert_eq!(
        sim["template"]["mappings"]["properties"],
        json!({"x":{"type":"keyword"}})
    );
    let from_tpl = node.send(Method::PUT, "/dot-tpl-1", None).await;
    assert_eq!(from_tpl.status, StatusCode::OK);
    let m_tpl = node
        .send(Method::GET, "/dot-tpl-1/_mapping", None)
        .await
        .json();
    assert_eq!(
        m_tpl["dot-tpl-1"]["mappings"]["properties"],
        json!({"x":{"type":"keyword"}})
    );

    let indexed = node
        .send(
            Method::PUT,
            "/dot-dyn/_doc/1?refresh=true",
            Some(r#"{"a.":1}"#),
        )
        .await;
    assert_eq!(indexed.status, StatusCode::CREATED);
    let m_dyn = node
        .send(Method::GET, "/dot-dyn/_mapping", None)
        .await
        .json();
    assert_eq!(
        m_dyn["dot-dyn"]["mappings"]["properties"],
        json!({"a":{"type":"long"}})
    );
    let hit_a = node
        .send(
            Method::POST,
            "/dot-dyn/_search",
            Some(r#"{"query":{"term":{"a":1}}}"#),
        )
        .await
        .json();
    assert_eq!(hit_a["hits"]["total"]["value"], 1);
    let hit_dot = node
        .send(
            Method::POST,
            "/dot-dyn/_search",
            Some(r#"{"query":{"term":{"a.":1}}}"#),
        )
        .await
        .json();
    assert_eq!(hit_dot["hits"]["total"]["value"], 0);

    // An older index that literally stored "a." stays writable and searchable.
    assert_eq!(
        node.send(
            Method::PUT,
            "/dot-legacy/_doc/1?refresh=true",
            Some(r#"{"a.":"v"}"#),
        )
        .await
        .status,
        StatusCode::CREATED
    );
    let legacy_hit = node
        .send(
            Method::POST,
            "/dot-legacy/_search",
            Some(r#"{"query":{"term":{"a.":"v"}}}"#),
        )
        .await
        .json();
    assert_eq!(legacy_hit["hits"]["total"]["value"], 1);

    node.shutdown().await;
}
