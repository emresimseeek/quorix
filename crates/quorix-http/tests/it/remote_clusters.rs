//! Integration tests for Cross-Cluster Search (CCS) over HTTP(S):
//! - runtime `cluster.remote.*` registry sync, removal, and rejection of secrets/allowlist in API
//! - live `/_remote/info` connectivity state without leaking credentials or dialing disallowed hosts
//! - target parsing (`local`, `alias:pattern`, wildcard alias, `-alias:*`, date math untouched)
//! - `_search` merging (hits, sort, `from`/`size`, totals, `_shards`, `_clusters`, aggregations,
//!   `top_hits`, `inner_hits`, and `alias:index` prefixing)
//! - single remote cluster passthrough, `skip_unavailable`, `ccs_minimize_roundtrips`, timeouts
//! - `_msearch`, `_count`, `_field_caps`, `_resolve/index`
//! - refusals for `scroll`, `pit`, writes, and non-mergeable aggregations over multiple clusters
//! - security: `alias:index` caller rights, closed-by-default allowlist, redirect refusal,
//!   response size limit, and sanitized remote error messages

#![deny(unsafe_code)]
#![cfg(not(miri))]

use std::net::{IpAddr, Ipv4Addr, SocketAddr};
use std::pin::pin;
use std::sync::{Arc, Mutex};
use std::time::Duration;

use hyper::body::{Body, Bytes, Incoming};
use hyper::header::{AUTHORIZATION, CONTENT_TYPE, HeaderValue};
use hyper::{Method, Request, StatusCode};
use hyper_util::rt::TokioIo;
use quorix_cluster::RemoteClusterConfig;
use quorix_common::{BreakerLimits, CircuitBreakerRegistry};
use quorix_http::{
    FullBytesBody, HttpSecurityMode, HttpServerConfig, NodeHandshakeInfo, QuorixHttpServer,
    RemoteClusterCredentials, ServerHandle, SingleNodeEngine, UnifiedHttpHandler,
};
use serde_json::{Value, json};
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::{TcpListener, TcpStream};
use tokio::sync::Notify;
use tokio::task::JoinHandle;

#[derive(Debug, Clone)]
struct SeenRequest {
    method: String,
    target: String,
    authorization: Option<String>,
    body: String,
}

enum MockReply {
    Json(u16, Value),
    Raw {
        status: u16,
        headers: Vec<(String, String)>,
        body: Vec<u8>,
    },
    Hang(Arc<Notify>),
}

struct MockRemote {
    addr: SocketAddr,
    seen: Arc<Mutex<Vec<SeenRequest>>>,
    task: JoinHandle<()>,
}

impl MockRemote {
    async fn start<F>(handler: F) -> Self
    where
        F: Fn(&SeenRequest) -> MockReply + Send + Sync + 'static,
    {
        let listener = TcpListener::bind("127.0.0.1:0").await.expect("bind mock");
        let addr = listener.local_addr().expect("mock addr");
        let seen = Arc::new(Mutex::new(Vec::new()));
        let seen_bg = Arc::clone(&seen);
        let handler = Arc::new(handler);
        let task = tokio::spawn(async move {
            loop {
                let Ok((mut socket, _)) = listener.accept().await else {
                    break;
                };
                let seen_conn = Arc::clone(&seen_bg);
                let handler = Arc::clone(&handler);
                tokio::spawn(async move {
                    let Some(req) = read_http_request(&mut socket).await else {
                        return;
                    };
                    seen_conn.lock().expect("seen").push(req.clone());
                    let reply = handler(&req);
                    match reply {
                        MockReply::Hang(notify) => {
                            notify.notified().await;
                        }
                        MockReply::Json(status, value) => {
                            let body = serde_json::to_vec(&value).expect("json");
                            let head = format!(
                                "HTTP/1.1 {status} OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
                                body.len()
                            );
                            let _ = socket.write_all(head.as_bytes()).await;
                            let _ = socket.write_all(&body).await;
                            let _ = socket.flush().await;
                        }
                        MockReply::Raw {
                            status,
                            headers,
                            body,
                        } => {
                            let mut head = format!(
                                "HTTP/1.1 {status} Status\r\nContent-Length: {}\r\nConnection: close\r\n",
                                body.len()
                            );
                            for (k, v) in headers {
                                head.push_str(&format!("{k}: {v}\r\n"));
                            }
                            head.push_str("\r\n");
                            let _ = socket.write_all(head.as_bytes()).await;
                            let _ = socket.write_all(&body).await;
                            let _ = socket.flush().await;
                        }
                    }
                });
            }
        });
        Self { addr, seen, task }
    }

    fn authority(&self) -> String {
        self.addr.to_string()
    }

    fn requests(&self) -> Vec<SeenRequest> {
        self.seen.lock().expect("seen").clone()
    }

    fn stop(self) {
        self.task.abort();
    }
}

async fn read_http_request(socket: &mut TcpStream) -> Option<SeenRequest> {
    let mut buf = Vec::with_capacity(1024);
    let mut chunk = [0u8; 4096];
    let header_end = loop {
        let n = socket.read(&mut chunk).await.ok()?;
        if n == 0 {
            return None;
        }
        buf.extend_from_slice(&chunk[..n]);
        if let Some(pos) = buf.windows(4).position(|w| w == b"\r\n\r\n") {
            break pos;
        }
    };
    let head = String::from_utf8_lossy(&buf[..header_end]).into_owned();
    let mut lines = head.split("\r\n");
    let first = lines.next()?;
    let mut parts = first.split_whitespace();
    let method = parts.next()?.to_owned();
    let target = parts.next()?.to_owned();
    let mut content_length = 0usize;
    let mut authorization = None;
    for line in lines {
        if let Some((name, val)) = line.split_once(':') {
            if name.trim().eq_ignore_ascii_case("content-length") {
                content_length = val.trim().parse().unwrap_or(0);
            } else if name.trim().eq_ignore_ascii_case("authorization") {
                authorization = Some(val.trim().to_owned());
            }
        }
    }
    let body_start = header_end + 4;
    while buf.len() - body_start < content_length {
        let n = socket.read(&mut chunk).await.ok()?;
        if n == 0 {
            break;
        }
        buf.extend_from_slice(&chunk[..n]);
    }
    let body_end = (body_start + content_length).min(buf.len());
    let body = String::from_utf8_lossy(&buf[body_start..body_end]).into_owned();
    Some(SeenRequest {
        method,
        target,
        authorization,
        body,
    })
}

async fn read_response_bytes(body: Incoming) -> Bytes {
    let mut out = Vec::new();
    let mut body = pin!(body);
    while let Some(frame_res) = std::future::poll_fn(|cx| body.as_mut().poll_frame(cx)).await {
        let frame = frame_res.expect("frame");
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

impl Node {
    async fn start(security_mode: HttpSecurityMode) -> Self {
        let engine = SingleNodeEngine::new().expect("engine");
        let config = HttpServerConfig::default()
            .with_bind_addr(SocketAddr::new(IpAddr::V4(Ipv4Addr::LOCALHOST), 0))
            .with_security_mode(security_mode)
            .with_header_read_timeout(Duration::from_secs(5));
        let info = NodeHandshakeInfo::default();
        let server = QuorixHttpServer::bind(config, breakers())
            .await
            .expect("bind")
            .with_security_store(Arc::clone(engine.security_config_store()))
            .with_observability_engine(Arc::clone(&engine));
        let addr = server.local_addr();
        let handler = Arc::new(UnifiedHttpHandler::new(Arc::clone(&engine), info));
        let handle = server.start(handler);
        Self {
            addr,
            engine,
            handle: Some(handle),
        }
    }

    async fn send(&self, method: Method, uri: &str, body: &str, auth: Option<&str>) -> Reply {
        let stream = TcpStream::connect(self.addr).await.expect("connect");
        let (mut sender, conn) = hyper::client::conn::http1::handshake(TokioIo::new(stream))
            .await
            .expect("handshake");
        tokio::spawn(async move {
            let _ = conn.await;
        });
        let mut builder = Request::builder().method(method).uri(uri);
        if !body.is_empty() {
            builder = builder.header(CONTENT_TYPE, HeaderValue::from_static("application/json"));
        }
        if let Some(auth) = auth {
            builder = builder.header(AUTHORIZATION, HeaderValue::from_str(auth).expect("auth"));
        }
        let req = builder
            .body(FullBytesBody::new(Bytes::from(body.to_owned())))
            .expect("req");
        let resp = sender.send_request(req).await.expect("send");
        let status = resp.status();
        let body = read_response_bytes(resp.into_body()).await;
        Reply { status, body }
    }

    async fn get(&self, uri: &str) -> Reply {
        self.send(Method::GET, uri, "", None).await
    }

    async fn post(&self, uri: &str, body: &str) -> Reply {
        self.send(Method::POST, uri, body, None).await
    }

    async fn put(&self, uri: &str, body: &str) -> Reply {
        self.send(Method::PUT, uri, body, None).await
    }

    async fn delete(&self, uri: &str, body: &str) -> Reply {
        self.send(Method::DELETE, uri, body, None).await
    }

    async fn shutdown(mut self) {
        if let Some(h) = self.handle.take() {
            h.shutdown_handle().shutdown();
        }
    }
}

fn basic_auth(user: &str, pass: &str) -> String {
    let pair = format!("{user}:{pass}");
    format!(
        "Basic {}",
        quorix_http::xcontent::base64::encode_base64(pair.as_bytes())
    )
}

fn seed_user(node: &Node, user: &str, pass: &str, role: Value) {
    let store = node.engine.security_config_store();
    store
        .upsert_resource("roles", user, role, "system")
        .expect("role");
    store
        .upsert_resource(
            "internalusers",
            user,
            json!({
                "password": pass,
                "roles": [user],
                "backend_roles": [user],
            }),
            "system",
        )
        .expect("user");
}

#[tokio::test]
async fn settings_sync_credentials_refused_and_live_remote_info() {
    let remote = MockRemote::start(|req| {
        if req.target == "/" {
            MockReply::Json(
                200,
                json!({
                    "cluster_name": "east-cluster",
                    "version": { "number": "3.10.1" }
                }),
            )
        } else {
            MockReply::Json(404, json!({"error": "unexpected"}))
        }
    })
    .await;
    let attacker = MockRemote::start(|_| MockReply::Json(200, json!({"stolen": true}))).await;
    let node = Node::start(HttpSecurityMode::Disabled).await;
    node.engine
        .set_remote_cluster_allowlist(vec![remote.authority(), attacker.authority()]);
    node.engine.remote_cluster_runtime().set_alias_credentials(
        "east",
        RemoteClusterCredentials {
            username: Some("ccs_user".to_owned()),
            password: Some("super-secret".to_owned()),
        },
    );
    node.engine
        .register_static_remote_cluster(RemoteClusterConfig::new("east", vec![remote.authority()]))
        .expect("register static east");

    // Credentials and allowlist cannot be written through cluster settings.
    for body in [
        r#"{"transient":{"cluster.remote.east.username":"x"}}"#,
        r#"{"transient":{"cluster.remote.east.password":"y"}}"#,
        r#"{"transient":{"cluster.remote.allowlist":["127.0.0.1:*"]}}"#,
    ] {
        let resp = node.put("/_cluster/settings", body).await;
        assert_eq!(resp.status, StatusCode::BAD_REQUEST, "{body}");
    }

    // Dynamic registration without credentials works against an allowlisted endpoint.
    let resp = node
        .put(
            "/_cluster/settings",
            &json!({
                "transient": {
                    "cluster.remote.west.seeds": [remote.authority()],
                    "cluster.remote.west.skip_unavailable": true
                }
            })
            .to_string(),
        )
        .await;
    assert_eq!(resp.status, StatusCode::OK, "{}", resp.text());

    let info = node.get("/_remote/info").await;
    assert_eq!(info.status, StatusCode::OK);
    let text = info.text();
    assert!(!text.contains("super-secret"), "{text}");
    assert!(!text.contains("ccs_user"), "{text}");
    let body = info.json();
    assert_eq!(body["east"]["connected"], true);
    assert_eq!(body["east"]["num_nodes_connected"], 1);
    assert_eq!(body["east"]["cluster_name"], "east-cluster");
    assert_eq!(body["east"]["version"], "3.10.1");
    assert_eq!(body["west"]["connected"], true);
    assert_eq!(body["west"]["skip_unavailable"], true);

    // Basic Auth header was sent only to the static endpoint for `east`.
    let expected_auth = basic_auth("ccs_user", "super-secret");
    assert!(
        remote
            .requests()
            .iter()
            .any(|r| r.target == "/" && r.authorization.as_deref() == Some(expected_auth.as_str()))
    );

    // Repointing `east` to another allowlisted endpoint via settings must not send credentials.
    let resp = node
        .put(
            "/_cluster/settings",
            &json!({
                "transient": {
                    "cluster.remote.east.seeds": [attacker.authority()]
                }
            })
            .to_string(),
        )
        .await;
    assert_eq!(resp.status, StatusCode::OK, "{}", resp.text());
    let repointed_info = node.get("/_remote/info").await.json();
    assert_eq!(repointed_info["east"]["connected"], false);
    assert_eq!(
        node.get("/east:logs/_search").await.status,
        StatusCode::BAD_REQUEST
    );
    assert!(attacker.requests().is_empty());

    // Removing seeds via null drops the dynamic cluster from registry.
    let resp = node
        .put(
            "/_cluster/settings",
            r#"{"transient":{"cluster.remote.west.seeds":null,"cluster.remote.west.skip_unavailable":null,"cluster.remote.east.seeds":null}}"#,
        )
        .await;
    assert_eq!(resp.status, StatusCode::OK);
    let after = node.get("/_remote/info").await.json();
    assert!(after.get("west").is_none(), "{after}");
    assert!(after.get("east").is_some(), "{after}");

    node.shutdown().await;
    attacker.stop();
    remote.stop();
}

#[tokio::test]
async fn search_merges_local_and_remotes_with_prefixes_clusters_and_exclusions() {
    let remote_a = MockRemote::start(|req| {
        if req.target.starts_with("/logs-*/_search") {
            let parsed: Value = serde_json::from_str(&req.body).unwrap_or(json!({}));
            // Multi-cluster merge requests from=0 and size=from+size.
            assert_eq!(parsed.get("from"), None);
            assert_eq!(parsed["size"], 3);
            MockReply::Json(
                200,
                json!({
                    "took": 5,
                    "timed_out": false,
                    "_shards": {"total": 1, "successful": 1, "skipped": 0, "failed": 0},
                    "hits": {
                        "total": {"value": 2, "relation": "eq"},
                        "max_score": 1.0,
                        "hits": [
                            {
                                "_index": "logs-1",
                                "_id": "a1",
                                "_score": 1.0,
                                "sort": [20],
                                "inner_hits": {
                                    "children": {
                                        "hits": {
                                            "total": {"value": 1, "relation": "eq"},
                                            "max_score": 1.0,
                                            "hits": [{"_index": "logs-1", "_id": "c1", "_score": 1.0}]
                                        }
                                    }
                                }
                            },
                            {
                                "_index": "logs-1",
                                "_id": "a2",
                                "_score": 1.0,
                                "sort": [40]
                            }
                        ]
                    },
                    "aggregations": {
                        "avg_v": {"count": 2, "min": 20.0, "max": 40.0, "avg": 30.0, "sum": 60.0},
                        "top": {
                            "hits": {
                                "total": {"value": 1, "relation": "eq"},
                                "max_score": 1.0,
                                "hits": [{"_index": "logs-1", "_id": "a1", "_score": 1.0, "sort": [20]}]
                            }
                        }
                    }
                }),
            )
        } else {
            MockReply::Json(404, json!({}))
        }
    })
    .await;
    let remote_b = MockRemote::start(|_| {
        MockReply::Json(
            200,
            json!({
                "took": 1,
                "timed_out": false,
                "_shards": {"total": 1, "successful": 1, "skipped": 0, "failed": 0},
                "hits": {"total": {"value": 99, "relation": "eq"}, "max_score": null, "hits": []}
            }),
        )
    })
    .await;

    let node = Node::start(HttpSecurityMode::Disabled).await;
    node.engine
        .register_static_remote_cluster(RemoteClusterConfig::new(
            "rem_a",
            vec![remote_a.authority()],
        ))
        .expect("reg a");
    node.engine
        .register_static_remote_cluster(RemoteClusterConfig::new(
            "rem_b",
            vec![remote_b.authority()],
        ))
        .expect("reg b");

    assert_eq!(
        node.put(
            "/local-1",
            r#"{"mappings":{"properties":{"n":{"type":"long"}}}}"#
        )
        .await
        .status,
        StatusCode::OK
    );
    for (id, n) in [("l1", 10), ("l2", 30)] {
        assert_eq!(
            node.put(
                &format!("/local-1/_doc/{id}?refresh=true"),
                &json!({"n": n}).to_string()
            )
            .await
            .status,
            StatusCode::CREATED
        );
    }

    // Wildcard alias with `-rem_b:*` excludes rem_b completely.
    let resp = node
        .post(
            "/local-1,rem*:logs-*,-rem_b:*/_search",
            &json!({
                "from": 1,
                "size": 2,
                "sort": [{"n": "asc"}],
                "aggs": {
                    "avg_v": {"avg": {"field": "n"}},
                    "top": {"top_hits": {"size": 2, "sort": [{"n": "asc"}]}}
                }
            })
            .to_string(),
        )
        .await;
    assert_eq!(resp.status, StatusCode::OK, "{}", resp.text());
    let body = resp.json();
    assert_eq!(
        body["_clusters"],
        json!({"total": 2, "successful": 2, "skipped": 0})
    );
    assert_eq!(body["hits"]["total"]["value"], 4);
    assert_eq!(body["_shards"]["total"], 2);
    assert_eq!(body["hits"]["hits"].as_array().expect("hits").len(), 2);
    assert_eq!(body["hits"]["hits"][0]["_index"], "rem_a:logs-1");
    assert_eq!(body["hits"]["hits"][0]["_id"], "a1");
    assert_eq!(
        body["hits"]["hits"][0]["inner_hits"]["children"]["hits"]["hits"][0]["_index"],
        "rem_a:logs-1"
    );
    assert_eq!(body["hits"]["hits"][1]["_index"], "local-1");
    assert_eq!(body["hits"]["hits"][1]["_id"], "l2");
    assert_eq!(body["aggregations"]["avg_v"]["value"], 25.0);
    assert_eq!(
        body["aggregations"]["top"]["hits"]["hits"][0]["_index"],
        "local-1"
    );
    assert_eq!(
        body["aggregations"]["top"]["hits"]["hits"][1]["_index"],
        "rem_a:logs-1"
    );
    assert!(remote_b.requests().is_empty());

    // Single remote passthrough allows cardinality aggregation without merging.
    let single = MockRemote::start(|_| {
        MockReply::Json(
            200,
            json!({
                "took": 1,
                "timed_out": false,
                "_shards": {"total": 1, "successful": 1, "skipped": 0, "failed": 0},
                "hits": {"total": {"value": 1, "relation": "eq"}, "max_score": 1.0, "hits": [{"_index": "logs-1", "_id": "1", "_score": 1.0}]},
                "aggregations": {"uniq": {"value": 42}}
            }),
        )
    })
    .await;
    node.engine
        .register_static_remote_cluster(RemoteClusterConfig::new("only", vec![single.authority()]))
        .expect("reg only");
    let passthrough = node
        .post(
            "/only:logs-*/_search",
            r#"{"aggs":{"uniq":{"cardinality":{"field":"user"}}}}"#,
        )
        .await;
    assert_eq!(passthrough.status, StatusCode::OK, "{}", passthrough.text());
    let pj = passthrough.json();
    assert_eq!(pj["hits"]["hits"][0]["_index"], "only:logs-1");
    assert_eq!(pj["aggregations"]["uniq"]["value"], 42);
    assert_eq!(
        pj["_clusters"],
        json!({"total": 1, "successful": 1, "skipped": 0})
    );

    node.shutdown().await;
    remote_a.stop();
    remote_b.stop();
    single.stop();
}

#[tokio::test]
async fn msearch_count_field_caps_and_resolve_index() {
    let remote = MockRemote::start(|req| {
        if req.target.starts_with("/logs-*/_search") {
            MockReply::Json(
                200,
                json!({
                    "took": 2,
                    "timed_out": false,
                    "_shards": {"total": 1, "successful": 1, "skipped": 0, "failed": 0},
                    "hits": {
                        "total": {"value": 1, "relation": "eq"},
                        "max_score": 1.0,
                        "hits": [{"_index": "logs-2", "_id": "r1", "_score": 1.0}]
                    }
                }),
            )
        } else if req.target.starts_with("/logs-*/_count") {
            MockReply::Json(
                200,
                json!({"count": 7, "_shards": {"total": 1, "successful": 1, "skipped": 0, "failed": 0}}),
            )
        } else if req.target.starts_with("/logs-*/_field_caps") {
            MockReply::Json(
                200,
                json!({
                    "indices": ["logs-2"],
                    "fields": {
                        "msg": {"text": {"type": "text", "searchable": true, "aggregatable": false}}
                    }
                }),
            )
        } else if req.target.starts_with("/_resolve/index/logs-*") {
            MockReply::Json(
                200,
                json!({
                    "indices": [{"name": "logs-2", "attributes": ["open"], "aliases": ["all-logs"]}],
                    "aliases": [{"name": "all-logs", "indices": ["logs-2"]}],
                    "data_streams": []
                }),
            )
        } else {
            MockReply::Json(404, json!({}))
        }
    })
    .await;

    let node = Node::start(HttpSecurityMode::Disabled).await;
    node.engine
        .register_static_remote_cluster(RemoteClusterConfig::new("rem", vec![remote.authority()]))
        .expect("reg");
    node.put(
        "/local-1",
        r#"{"mappings":{"properties":{"msg":{"type":"keyword"}}}}"#,
    )
    .await;
    node.put("/local-1/_doc/1?refresh=true", r#"{"msg":"hi"}"#)
        .await;

    let count = node.get("/local-1,rem:logs-*/_count").await;
    assert_eq!(count.status, StatusCode::OK, "{}", count.text());
    assert_eq!(count.json()["count"], 8);
    assert_eq!(
        count.json()["_clusters"],
        json!({"total": 2, "successful": 2, "skipped": 0})
    );

    let caps = node.get("/local-1,rem:logs-*/_field_caps?fields=msg").await;
    assert_eq!(caps.status, StatusCode::OK, "{}", caps.text());
    let cj = caps.json();
    assert_eq!(cj["indices"], json!(["local-1", "rem:logs-2"]));
    assert!(cj["fields"]["msg"]["keyword"].is_object());
    assert!(cj["fields"]["msg"]["text"].is_object());
    assert_eq!(
        cj["fields"]["msg"]["text"]["indices"],
        json!(["rem:logs-2"])
    );

    let resolved = node.get("/_resolve/index/local-1,rem:logs-*").await;
    assert_eq!(resolved.status, StatusCode::OK, "{}", resolved.text());
    let rj = resolved.json();
    assert_eq!(rj["indices"][0]["name"], "local-1");
    assert_eq!(rj["indices"][1]["name"], "rem:logs-2");
    assert_eq!(rj["indices"][1]["aliases"], json!(["rem:all-logs"]));
    assert_eq!(rj["aliases"][0]["name"], "rem:all-logs");

    let msearch_body = concat!(
        r#"{"index":"rem:logs-*"}"#,
        "\n",
        r#"{"query":{"match_all":{}}}"#,
        "\n",
        r#"{"index":"rem:logs-*","ccs_minimize_roundtrips":false}"#,
        "\n",
        r#"{}"#,
        "\n",
        r#"{"index":"local-1"}"#,
        "\n",
        r#"{}"#,
        "\n",
    );
    let msearch = node.post("/_msearch", msearch_body).await;
    assert_eq!(msearch.status, StatusCode::OK, "{}", msearch.text());
    let mj = msearch.json();
    assert_eq!(
        mj["responses"][0]["hits"]["hits"][0]["_index"],
        "rem:logs-2"
    );
    assert_eq!(mj["responses"][0]["_clusters"]["successful"], 1);
    assert_eq!(mj["responses"][1]["status"], 400);
    assert_eq!(mj["responses"][2]["hits"]["hits"][0]["_index"], "local-1");

    node.shutdown().await;
    remote.stop();
}

#[tokio::test]
async fn skip_unavailable_timeout_and_refusals() {
    let gate = Arc::new(Notify::new());
    let gate_bg = Arc::clone(&gate);
    let slow = MockRemote::start(move |_| MockReply::Hang(Arc::clone(&gate_bg))).await;

    let node = Node::start(HttpSecurityMode::Disabled).await;
    node.engine
        .register_static_remote_cluster(
            RemoteClusterConfig::new("slow", vec![slow.authority()]).with_skip_unavailable(true),
        )
        .expect("reg slow");
    node.engine
        .register_static_remote_cluster(
            RemoteClusterConfig::new("strict_slow", vec![slow.authority()])
                .with_skip_unavailable(false),
        )
        .expect("reg strict");
    node.put("/local-1", "{}").await;

    // Timed-out remote with skip_unavailable=true returns empty 200 and skipped=1.
    let skipped = node.get("/slow:logs-*/_search?timeout=80ms").await;
    assert_eq!(skipped.status, StatusCode::OK, "{}", skipped.text());
    assert_eq!(
        skipped.json()["_clusters"],
        json!({"total": 1, "successful": 0, "skipped": 1})
    );

    // Timed-out remote with skip_unavailable=false fails with 504.
    let failed = node.get("/strict_slow:logs-*/_search?timeout=80ms").await;
    assert_eq!(
        failed.status,
        StatusCode::GATEWAY_TIMEOUT,
        "{}",
        failed.text()
    );

    // Refusals: ccs_minimize_roundtrips=false, scroll, pit, writes, non-mergeable aggs.
    assert_eq!(
        node.get("/slow:logs-*/_search?ccs_minimize_roundtrips=false")
            .await
            .status,
        StatusCode::BAD_REQUEST
    );
    assert_eq!(
        node.get("/slow:logs-*/_search?scroll=1m").await.status,
        StatusCode::BAD_REQUEST
    );
    assert_eq!(
        node.post("/slow:logs-*/_search", r#"{"pit":{"id":"abc"}}"#)
            .await
            .status,
        StatusCode::BAD_REQUEST
    );
    assert_eq!(
        node.post("/slow:logs-*/_pit?keep_alive=1m", "")
            .await
            .status,
        StatusCode::BAD_REQUEST
    );
    assert_eq!(
        node.put("/slow:logs-1/_doc/1", r#"{"a":1}"#).await.status,
        StatusCode::BAD_REQUEST
    );
    assert_eq!(
        node.delete("/slow:logs-1/_doc/1", "").await.status,
        StatusCode::BAD_REQUEST
    );
    assert_eq!(
        node.post("/slow:logs-1/_update/1", r#"{"doc":{"a":2}}"#)
            .await
            .status,
        StatusCode::BAD_REQUEST
    );
    assert_eq!(
        node.post(
            "/_bulk",
            "{\"index\":{\"_index\":\"slow:logs-1\"}}\n{\"a\":1}\n"
        )
        .await
        .status,
        StatusCode::BAD_REQUEST
    );
    assert_eq!(
        node.post(
            "/slow:logs-1/_delete_by_query",
            r#"{"query":{"match_all":{}}}"#
        )
        .await
        .status,
        StatusCode::BAD_REQUEST
    );
    assert_eq!(
        node.post(
            "/local-1,slow:logs-*/_search",
            r#"{"aggs":{"u":{"cardinality":{"field":"x"}}}}"#,
        )
        .await
        .status,
        StatusCode::BAD_REQUEST
    );
    assert_eq!(
        node.post(
            "/local-1,slow:logs-*/_search",
            r#"{"aggs":{"t":{"terms":{"field":"k","order":{"s":"desc"}},"aggs":{"s":{"sum":{"field":"v"}}}}}}"#,
        )
        .await
        .status,
        StatusCode::BAD_REQUEST
    );

    gate.notify_waiters();
    node.shutdown().await;
    slow.stop();
}

#[tokio::test]
async fn security_authz_allowlist_no_redirect_size_limit_and_sanitized_errors() {
    let target_after_redirect =
        MockRemote::start(|_| MockReply::Json(200, json!({"leak": true}))).await;
    let redirect_target_url = format!("http://{}/_search", target_after_redirect.authority());
    let bad_remote = MockRemote::start(move |req| {
        if req.target.starts_with("/redir/_search") {
            MockReply::Raw {
                status: 302,
                headers: vec![("Location".to_owned(), redirect_target_url.clone())],
                body: Vec::new(),
            }
        } else if req.target.starts_with("/big/_search") {
            MockReply::Raw {
                status: 200,
                headers: vec![("Content-Type".to_owned(), "application/json".to_owned())],
                body: vec![b'a'; 4096],
            }
        } else if req.target.starts_with("/secret_err/_search") {
            MockReply::Json(
                500,
                json!({"error": {"reason": "SQLSTATE 42P01 password=leaked /etc/shadow"}}),
            )
        } else {
            MockReply::Json(
                200,
                json!({
                    "took": 1,
                    "timed_out": false,
                    "_shards": {"total": 1, "successful": 1, "skipped": 0, "failed": 0},
                    "hits": {"total": {"value": 0, "relation": "eq"}, "max_score": null, "hits": []}
                }),
            )
        }
    })
    .await;

    let unallowlisted = MockRemote::start(|_| MockReply::Json(200, json!({}))).await;

    let node = Node::start(HttpSecurityMode::Enforced).await;
    node.engine
        .register_static_remote_cluster(RemoteClusterConfig::new(
            "rem_a",
            vec![bad_remote.authority()],
        ))
        .expect("reg a");
    node.engine
        .register_static_remote_cluster(RemoteClusterConfig::new(
            "rem_b",
            vec![bad_remote.authority()],
        ))
        .expect("reg b");
    // Runtime-added remote without allowlist entry must never be dialed.
    node.engine
        .remote_clusters()
        .register(RemoteClusterConfig::new(
            "runtime_denied",
            vec![unallowlisted.authority()],
        ))
        .expect("reg denied");

    seed_user(
        &node,
        "local_only",
        "pass",
        json!({
            "cluster_permissions": ["indices:data/read/msearch"],
            "index_permissions": [{"index_patterns": ["logs-*"], "allowed_actions": ["indices:data/read/search"]}]
        }),
    );
    seed_user(
        &node,
        "rem_a_reader",
        "pass",
        json!({
            "cluster_permissions": ["indices:data/read/msearch", "cluster:monitor/remote/info"],
            "index_permissions": [{"index_patterns": ["rem_a:*"], "allowed_actions": ["indices:data/read/search"]}]
        }),
    );

    let local_auth = basic_auth("local_only", "pass");
    let rem_a_auth = basic_auth("rem_a_reader", "pass");

    // Local permission `logs-*` must not grant access to `rem_a:logs-*`.
    assert_eq!(
        node.send(Method::GET, "/rem_a:logs-*/_search", "", Some(&local_auth))
            .await
            .status,
        StatusCode::FORBIDDEN
    );
    // Wildcard alias `rem*` expands to both rem_a and rem_b; rem_a_reader lacks rem_b.
    assert_eq!(
        node.send(Method::GET, "/rem*:logs-*/_search", "", Some(&rem_a_auth))
            .await
            .status,
        StatusCode::FORBIDDEN
    );
    // Explicit exclusion `-rem_b:*` narrows permission check to rem_a only.
    assert_eq!(
        node.send(
            Method::GET,
            "/rem*:logs-*,-rem_b:*/_search",
            "",
            Some(&rem_a_auth)
        )
        .await
        .status,
        StatusCode::OK
    );
    // `_msearch` enforces per-item authorization on remote targets.
    let ms = node
        .send(
            Method::POST,
            "/_msearch",
            "{\"index\":\"rem_b:secret\"}\n{}\n",
            Some(&rem_a_auth),
        )
        .await;
    assert_eq!(ms.status, StatusCode::OK);
    assert_eq!(ms.json()["responses"][0]["status"], 403);

    // Unallowlisted runtime address is rejected without dialing.
    assert_eq!(
        node.send(
            Method::GET,
            "/runtime_denied:logs-*/_search",
            "",
            Some(&rem_a_auth)
        )
        .await
        .status,
        StatusCode::FORBIDDEN
    );
    seed_user(
        &node,
        "admin",
        "pass",
        json!({"cluster_permissions": ["*"], "index_permissions": [{"index_patterns": ["*"], "allowed_actions": ["*"]}]}),
    );
    let admin_auth = basic_auth("admin", "pass");
    assert_eq!(
        node.send(
            Method::GET,
            "/runtime_denied:logs-*/_search",
            "",
            Some(&admin_auth)
        )
        .await
        .status,
        StatusCode::BAD_REQUEST
    );
    assert!(unallowlisted.requests().is_empty());

    // Redirects are not followed.
    let redir = node
        .send(Method::GET, "/rem_a:redir/_search", "", Some(&admin_auth))
        .await;
    assert_eq!(redir.status, StatusCode::BAD_GATEWAY);
    assert!(target_after_redirect.requests().is_empty());

    // Remote internals are never leaked.
    let leaked = node
        .send(
            Method::GET,
            "/rem_a:secret_err/_search",
            "",
            Some(&admin_auth),
        )
        .await;
    assert_eq!(leaked.status, StatusCode::BAD_GATEWAY);
    let leaked_text = leaked.text();
    assert!(!leaked_text.contains("SQLSTATE"), "{leaked_text}");
    assert!(!leaked_text.contains("password=leaked"), "{leaked_text}");
    assert!(!leaked_text.contains("/etc/shadow"), "{leaked_text}");

    // Oversized remote responses are rejected.
    node.engine
        .remote_cluster_runtime()
        .set_max_response_bytes(1024);
    let big = node
        .send(Method::GET, "/rem_a:big/_search", "", Some(&admin_auth))
        .await;
    assert_eq!(big.status, StatusCode::BAD_GATEWAY);

    node.shutdown().await;
    bad_remote.stop();
    target_after_redirect.stop();
    unallowlisted.stop();
}
