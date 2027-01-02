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
    let _method = parts.next()?;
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
        let engine = quorix_http::new_engine().expect("engine");
        let config = HttpServerConfig::default()
            .with_bind_addr(SocketAddr::new(IpAddr::V4(Ipv4Addr::LOCALHOST), 0))
            .with_security_mode(security_mode)
            .with_header_read_timeout(Duration::from_secs(5));
        let info = NodeHandshakeInfo::default();
        let server = QuorixHttpServer::bind(config, breakers())
            .await
            .expect("bind")
            .with_security_store(Arc::clone(engine.security_config_store()))
            .with_observability_engine(Arc::clone(&engine))
            .expect("bind breakers");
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
    // The Java client of OpenSearch refuses a field that OpenSearch does not send.
    let fields: Vec<&str> = body["east"]
        .as_object()
        .unwrap()
        .keys()
        .map(String::as_str)
        .collect();
    for field in fields {
        assert!(
            [
                "connected",
                "mode",
                "seeds",
                "num_nodes_connected",
                "max_connections_per_cluster",
                "initial_connect_timeout",
                "skip_unavailable",
            ]
            .contains(&field),
            "{field}"
        );
    }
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

    // Refusals: ccs_minimize_roundtrips=false on plain search, invalid scroll/pit combinations,
    // writes, non-mergeable aggs.
    assert_eq!(
        node.get("/slow:logs-*/_search?ccs_minimize_roundtrips=false")
            .await
            .status,
        StatusCode::BAD_REQUEST
    );
    assert_eq!(
        node.post("/slow:logs-*/_search?scroll=1m", r#"{"from":1,"size":1}"#)
            .await
            .status,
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

async fn setup_pair_index(local: &Node, remote: &Node) {
    let mapping = r#"{"settings":{"number_of_shards":1,"number_of_replicas":0},"mappings":{"properties":{"grp":{"type":"keyword"},"n":{"type":"long"},"secret":{"type":"keyword"}}}}"#;
    assert_eq!(local.put("/items", mapping).await.status, StatusCode::OK);
    assert_eq!(remote.put("/ritems", mapping).await.status, StatusCode::OK);
    for (id, grp, n, secret) in [
        ("l1", "g1", 10, "s1"),
        ("l2", "g2", 30, "s2"),
        ("l3", "g1", 50, "s3"),
    ] {
        assert_eq!(
            local
                .put(
                    &format!("/items/_doc/{id}?refresh=true"),
                    &json!({"grp": grp, "n": n, "secret": secret}).to_string()
                )
                .await
                .status,
            StatusCode::CREATED
        );
    }
    for (id, grp, n, secret) in [
        ("r1", "g1", 20, "rs1"),
        ("r2", "g3", 40, "rs2"),
        ("r3", "g2", 60, "rs3"),
    ] {
        assert_eq!(
            remote
                .put(
                    &format!("/ritems/_doc/{id}?refresh=true"),
                    &json!({"grp": grp, "n": n, "secret": secret}).to_string()
                )
                .await
                .status,
            StatusCode::CREATED
        );
    }
    // Missing collapse field document on remote.
    assert_eq!(
        remote
            .put(
                "/ritems/_doc/r4?refresh=true",
                &json!({"n": 5, "secret": "rs4"}).to_string()
            )
            .await
            .status,
        StatusCode::CREATED
    );
}

#[tokio::test]
async fn scroll_across_two_clusters_pages_without_gaps_and_clears_contexts() {
    let remote = Node::start(HttpSecurityMode::Disabled).await;
    let local = Node::start(HttpSecurityMode::Disabled).await;
    setup_pair_index(&local, &remote).await;
    local
        .engine
        .register_static_remote_cluster(RemoteClusterConfig::new(
            "rem",
            vec![remote.addr.to_string()],
        ))
        .expect("reg rem");

    // First page across local and remote.
    let p1 = local
        .post(
            "/items,rem:ritems/_search?scroll=2m",
            r#"{"size":2,"sort":[{"n":"asc"}]}"#,
        )
        .await;
    assert_eq!(p1.status, StatusCode::OK, "{}", p1.text());
    let j1 = p1.json();
    assert_eq!(
        j1["_clusters"],
        json!({"total": 2, "successful": 2, "skipped": 0})
    );
    assert_eq!(j1["hits"]["total"]["value"], 7);
    let sid = j1["_scroll_id"].as_str().expect("scroll_id").to_owned();
    let mut seen: Vec<(String, String)> = Vec::new();
    let collect = |body: &Value, out: &mut Vec<(String, String)>| {
        for h in body["hits"]["hits"].as_array().expect("hits") {
            out.push((
                h["_index"].as_str().expect("idx").to_owned(),
                h["_id"].as_str().expect("id").to_owned(),
            ));
        }
    };
    collect(&j1, &mut seen);

    // Drain remaining pages with keep_alive; scroll page 2+ omits _clusters.
    let mut cur_sid = sid.clone();
    loop {
        let next = local
            .post(
                "/_search/scroll",
                &json!({"scroll_id": cur_sid, "scroll": "2m"}).to_string(),
            )
            .await;
        assert_eq!(next.status, StatusCode::OK, "{}", next.text());
        let j = next.json();
        assert!(j.get("_clusters").is_none(), "{j}");
        let len = j["hits"]["hits"].as_array().expect("hits").len();
        collect(&j, &mut seen);
        if len == 0 {
            break;
        }
        cur_sid = j["_scroll_id"].as_str().expect("next scroll_id").to_owned();
    }
    assert_eq!(
        seen,
        vec![
            ("rem:ritems".to_owned(), "r4".to_owned()),
            ("items".to_owned(), "l1".to_owned()),
            ("rem:ritems".to_owned(), "r1".to_owned()),
            ("items".to_owned(), "l2".to_owned()),
            ("rem:ritems".to_owned(), "r2".to_owned()),
            ("items".to_owned(), "l3".to_owned()),
            ("rem:ritems".to_owned(), "r3".to_owned()),
        ]
    );

    // Clearing the scroll frees contexts on both clusters and the coordinator buffer.
    let del = local
        .delete(
            "/_search/scroll",
            &json!({"scroll_id": [cur_sid]}).to_string(),
        )
        .await;
    assert_eq!(del.status, StatusCode::OK, "{}", del.text());
    assert_eq!(del.json()["num_freed"], 2);
    assert_eq!(local.engine.remote_scroll_context_count(), 0);
    assert_eq!(local.engine.search_contexts().active_scroll_count(), 0);
    assert_eq!(remote.engine.search_contexts().active_scroll_count(), 0);
    assert_eq!(remote.engine.search_contexts().active_pit_count(), 0);

    // Deleting again returns 404.
    let del_again = local
        .delete(
            "/_search/scroll",
            &json!({"scroll_id": [cur_sid]}).to_string(),
        )
        .await;
    assert_eq!(del_again.status, StatusCode::NOT_FOUND);

    // Continuation without keep_alive frees contexts on both clusters.
    let q = local
        .post(
            "/items,rem:ritems/_search?scroll=2m",
            r#"{"size":2,"sort":[{"n":"asc"}]}"#,
        )
        .await;
    assert_eq!(q.status, StatusCode::OK, "{}", q.text());
    let sid2 = q.json()["_scroll_id"].as_str().expect("sid2").to_owned();
    let last = local
        .post("/_search/scroll", &json!({"scroll_id": sid2}).to_string())
        .await;
    assert_eq!(last.status, StatusCode::OK, "{}", last.text());
    assert!(last.json().get("_scroll_id").is_none());
    assert_eq!(local.engine.remote_scroll_context_count(), 0);
    assert_eq!(local.engine.search_contexts().active_scroll_count(), 0);
    assert_eq!(remote.engine.search_contexts().active_scroll_count(), 0);
    assert_eq!(remote.engine.search_contexts().active_pit_count(), 0);

    // Single remote passthrough scroll works and clears remote context.
    let single = local
        .post(
            "/rem:ritems/_search?scroll=2m",
            r#"{"size":2,"sort":[{"n":"asc"}]}"#,
        )
        .await;
    assert_eq!(single.status, StatusCode::OK, "{}", single.text());
    let sj = single.json();
    assert_eq!(
        sj["_clusters"],
        json!({"total": 1, "successful": 1, "skipped": 0})
    );
    assert_eq!(sj["hits"]["hits"][0]["_index"], "rem:ritems");
    let rsid = sj["_scroll_id"].as_str().expect("rsid").to_owned();
    let rdel = local
        .delete("/_search/scroll", &json!({"scroll_id": [rsid]}).to_string())
        .await;
    assert_eq!(rdel.status, StatusCode::OK, "{}", rdel.text());
    assert_eq!(remote.engine.search_contexts().active_scroll_count(), 0);

    // Validation refusals matching OpenSearch 3.10.1.
    for body in [
        r#"{"collapse":{"field":"grp"}}"#,
        r#"{"from":1,"size":2}"#,
        r#"{"size":0}"#,
        r#"{"track_total_hits":false}"#,
        r#"{"sort":[{"n":"asc"}],"search_after":[10]}"#,
        r#"{"rescore":{"query":{"rescore_query":{"match_all":{}}}}}"#,
        r#"{"sort":["_shard_doc"]}"#,
        r#"{"pit":{"id":"abc"}}"#,
    ] {
        let resp = local
            .post("/items,rem:ritems/_search?scroll=1m", body)
            .await;
        assert_ne!(
            resp.status,
            StatusCode::OK,
            "expected refusal for {body}: {}",
            resp.text()
        );
    }
    assert_eq!(remote.engine.search_contexts().active_scroll_count(), 0);

    // Failing local index closes already-opened remote scroll contexts.
    let fail = local
        .post(
            "/missing_local,rem:ritems/_search?scroll=2m",
            r#"{"size":2,"sort":[{"n":"asc"}]}"#,
        )
        .await;
    assert_eq!(fail.status, StatusCode::NOT_FOUND, "{}", fail.text());
    assert_eq!(remote.engine.search_contexts().active_scroll_count(), 0);

    // Open scroll context limit is enforced on multi-cluster scrolls.
    local
        .engine
        .search_contexts()
        .set_max_open_scroll_contexts(1);
    let first = local
        .post(
            "/items,rem:ritems/_search?scroll=2m",
            r#"{"size":2,"sort":[{"n":"asc"}]}"#,
        )
        .await;
    assert_eq!(first.status, StatusCode::OK, "{}", first.text());
    let fsid = first.json()["_scroll_id"]
        .as_str()
        .expect("fsid")
        .to_owned();
    let over = local
        .post(
            "/items,rem:ritems/_search?scroll=2m",
            r#"{"size":2,"sort":[{"n":"asc"}]}"#,
        )
        .await;
    assert_eq!(
        over.status,
        StatusCode::TOO_MANY_REQUESTS,
        "{}",
        over.text()
    );
    local
        .delete("/_search/scroll", &json!({"scroll_id": [fsid]}).to_string())
        .await;
    assert_eq!(remote.engine.search_contexts().active_scroll_count(), 0);

    local.shutdown().await;
    remote.shutdown().await;
}

#[tokio::test]
async fn scroll_and_pit_handle_remote_stopping_with_and_without_skip_unavailable() {
    // skip_unavailable = true
    {
        let remote = Node::start(HttpSecurityMode::Disabled).await;
        let local = Node::start(HttpSecurityMode::Disabled).await;
        setup_pair_index(&local, &remote).await;
        local
            .engine
            .register_static_remote_cluster(
                RemoteClusterConfig::new("rem", vec![remote.addr.to_string()])
                    .with_skip_unavailable(true),
            )
            .expect("reg rem");

        let p1 = local
            .post(
                "/items,rem:ritems/_search?scroll=2m",
                r#"{"size":2,"sort":[{"n":"asc"}]}"#,
            )
            .await;
        assert_eq!(p1.status, StatusCode::OK, "{}", p1.text());
        let sid = p1.json()["_scroll_id"].as_str().expect("sid").to_owned();

        let pit = local
            .post("/items,rem:ritems/_search/point_in_time?keep_alive=2m", "")
            .await;
        assert_eq!(pit.status, StatusCode::OK, "{}", pit.text());
        let pit_id = pit.json()["pit_id"].as_str().expect("pit_id").to_owned();

        // Stop remote between pages.
        remote.shutdown().await;

        let p2 = local
            .post(
                "/_search/scroll",
                &json!({"scroll_id": sid, "scroll": "2m"}).to_string(),
            )
            .await;
        assert_eq!(p2.status, StatusCode::OK, "{}", p2.text());
        let j2 = p2.json();
        assert!(!j2["hits"]["hits"].as_array().expect("hits").is_empty());
        assert!(j2["_shards"]["failed"].as_u64().unwrap_or(0) >= 1, "{j2}");
        local
            .delete("/_search/scroll", &json!({"scroll_id": [sid]}).to_string())
            .await;
        assert_eq!(local.engine.remote_scroll_context_count(), 0);

        let pit_p2 = local
            .post(
                "/_search",
                &json!({"size": 10, "pit": {"id": pit_id, "keep_alive": "2m"}, "sort": [{"n": "asc"}]}).to_string(),
            )
            .await;
        assert_eq!(pit_p2.status, StatusCode::OK, "{}", pit_p2.text());
        let pj2 = pit_p2.json();
        assert_eq!(
            pj2["_clusters"],
            json!({"total": 2, "successful": 1, "skipped": 1})
        );
        assert_eq!(pj2["hits"]["hits"].as_array().expect("hits").len(), 3);
        let del = local
            .delete(
                "/_search/point_in_time",
                &json!({"pit_id": [pit_id]}).to_string(),
            )
            .await;
        assert_eq!(del.status, StatusCode::OK, "{}", del.text());
        assert_eq!(local.engine.search_contexts().active_pit_count(), 0);

        local.shutdown().await;
    }

    // skip_unavailable = false
    {
        let remote = Node::start(HttpSecurityMode::Disabled).await;
        let local = Node::start(HttpSecurityMode::Disabled).await;
        setup_pair_index(&local, &remote).await;
        local
            .engine
            .register_static_remote_cluster(
                RemoteClusterConfig::new("rem", vec![remote.addr.to_string()])
                    .with_skip_unavailable(false),
            )
            .expect("reg rem");

        let p1 = local
            .post(
                "/items,rem:ritems/_search?scroll=2m",
                r#"{"size":2,"sort":[{"n":"asc"}]}"#,
            )
            .await;
        assert_eq!(p1.status, StatusCode::OK, "{}", p1.text());
        let sid = p1.json()["_scroll_id"].as_str().expect("sid").to_owned();

        let pit = local
            .post("/items,rem:ritems/_search/point_in_time?keep_alive=2m", "")
            .await;
        assert_eq!(pit.status, StatusCode::OK, "{}", pit.text());
        let pit_id = pit.json()["pit_id"].as_str().expect("pit_id").to_owned();

        remote.shutdown().await;

        let p2 = local
            .post(
                "/_search/scroll",
                &json!({"scroll_id": sid, "scroll": "2m"}).to_string(),
            )
            .await;
        assert_eq!(p2.status, StatusCode::SERVICE_UNAVAILABLE, "{}", p2.text());
        assert_eq!(local.engine.remote_scroll_context_count(), 0);
        assert_eq!(local.engine.search_contexts().active_scroll_count(), 0);

        let pit_p2 = local
            .post(
                "/_search",
                &json!({"size": 10, "pit": {"id": pit_id, "keep_alive": "2m"}}).to_string(),
            )
            .await;
        assert_eq!(
            pit_p2.status,
            StatusCode::SERVICE_UNAVAILABLE,
            "{}",
            pit_p2.text()
        );
        local
            .delete(
                "/_search/point_in_time",
                &json!({"pit_id": [pit_id]}).to_string(),
            )
            .await;
        assert_eq!(local.engine.search_contexts().active_pit_count(), 0);

        local.shutdown().await;
    }
}

#[tokio::test]
async fn pit_and_collapse_with_inner_hits_across_two_clusters() {
    let remote = Node::start(HttpSecurityMode::Disabled).await;
    let local = Node::start(HttpSecurityMode::Disabled).await;
    setup_pair_index(&local, &remote).await;
    local
        .engine
        .register_static_remote_cluster(RemoteClusterConfig::new(
            "rem",
            vec![remote.addr.to_string()],
        ))
        .expect("reg rem");

    // Open PIT across local and remote, then index new documents that must not appear in PIT.
    let created = local
        .post("/items,rem:ritems/_search/point_in_time?keep_alive=2m", "")
        .await;
    assert_eq!(created.status, StatusCode::OK, "{}", created.text());
    let pit_id = created.json()["pit_id"]
        .as_str()
        .expect("pit_id")
        .to_owned();
    assert_eq!(created.json()["_shards"]["total"], 2);
    assert_eq!(
        local
            .put("/items/_doc/new_l?refresh=true", r#"{"grp":"g9","n":99}"#)
            .await
            .status,
        StatusCode::CREATED
    );
    assert_eq!(
        remote
            .put("/ritems/_doc/new_r?refresh=true", r#"{"grp":"g9","n":100}"#)
            .await
            .status,
        StatusCode::CREATED
    );

    // PIT search_after pagination.
    let mut after: Option<Value> = None;
    let mut ids = Vec::new();
    loop {
        let mut body = json!({
            "size": 3,
            "pit": {"id": pit_id, "keep_alive": "2m"},
            "sort": [{"n": "asc"}]
        });
        if let Some(sa) = &after {
            body["search_after"] = sa.clone();
        }
        let resp = local.post("/_search", &body.to_string()).await;
        assert_eq!(resp.status, StatusCode::OK, "{}", resp.text());
        let j = resp.json();
        assert_eq!(j["pit_id"], pit_id);
        assert_eq!(
            j["_clusters"],
            json!({"total": 2, "successful": 2, "skipped": 0})
        );
        let hits = j["hits"]["hits"].as_array().expect("hits");
        if hits.is_empty() {
            break;
        }
        for h in hits {
            ids.push(format!(
                "{}:{}",
                h["_index"].as_str().expect("idx"),
                h["_id"].as_str().expect("id")
            ));
        }
        after = hits.last().and_then(|h| h.get("sort")).cloned();
    }
    assert_eq!(
        ids,
        vec![
            "rem:ritems:r4",
            "items:l1",
            "rem:ritems:r1",
            "items:l2",
            "rem:ritems:r2",
            "items:l3",
            "rem:ritems:r3",
        ]
    );

    // PIT + collapse + inner_hits + max_concurrent_group_searches.
    let collapsed_pit = local
        .post(
            "/_search",
            &json!({
                "size": 10,
                "pit": {"id": pit_id, "keep_alive": "2m"},
                "sort": [{"grp": "asc"}],
                "collapse": {
                    "field": "grp",
                    "max_concurrent_group_searches": 2,
                    "inner_hits": {"name": "top_group", "size": 5, "sort": [{"n": "asc"}]}
                }
            })
            .to_string(),
        )
        .await;
    assert_eq!(
        collapsed_pit.status,
        StatusCode::OK,
        "{}",
        collapsed_pit.text()
    );
    let cj = collapsed_pit.json();
    let chits = cj["hits"]["hits"].as_array().expect("hits");
    assert_eq!(chits.len(), 4);
    let g1 = chits
        .iter()
        .find(|h| h["fields"]["grp"][0] == "g1")
        .expect("g1 group");
    let g1_inner: Vec<&str> = g1["inner_hits"]["top_group"]["hits"]["hits"]
        .as_array()
        .expect("inner hits")
        .iter()
        .map(|h| h["_id"].as_str().expect("id"))
        .collect();
    assert_eq!(g1_inner, vec!["l1", "r1", "l3"]);

    // PIT refusals.
    assert_eq!(
        local
            .post(
                "/items/_search",
                &json!({"pit": {"id": pit_id}}).to_string()
            )
            .await
            .status,
        StatusCode::BAD_REQUEST
    );
    assert_eq!(
        local
            .post(
                "/_search",
                &json!({"pit": {"id": pit_id}, "sort": ["_shard_doc"]}).to_string()
            )
            .await
            .status,
        StatusCode::OK
    );
    assert_eq!(
        local
            .post(
                "/_search?scroll=1m",
                &json!({"pit": {"id": pit_id}}).to_string()
            )
            .await
            .status,
        StatusCode::BAD_REQUEST
    );

    // Delete PIT frees both local and remote contexts.
    let del = local
        .delete(
            "/_search/point_in_time",
            &json!({"pit_id": [pit_id]}).to_string(),
        )
        .await;
    assert_eq!(del.status, StatusCode::OK, "{}", del.text());
    assert_eq!(del.json()["pits"][0]["successful"], true);
    assert_eq!(local.engine.search_contexts().active_pit_count(), 0);
    assert_eq!(remote.engine.search_contexts().active_pit_count(), 0);

    // Non-PIT collapse across local + remote with best hit per group (including g9 added after PIT)
    // and inner_hits across both clusters.
    let collapsed = local
        .post(
            "/items,rem:ritems/_search",
            &json!({
                "size": 10,
                "sort": [{"n": "asc"}],
                "collapse": {
                    "field": "grp",
                    "max_concurrent_group_searches": 2,
                    "inner_hits": {"name": "members", "size": 5, "sort": [{"n": "asc"}]}
                }
            })
            .to_string(),
        )
        .await;
    assert_eq!(collapsed.status, StatusCode::OK, "{}", collapsed.text());
    let collapsed_json = collapsed.json();
    let chits_arr = collapsed_json["hits"]["hits"].as_array().expect("hits");
    let chits: Vec<&str> = chits_arr
        .iter()
        .map(|h| h["_id"].as_str().expect("id"))
        .collect();
    assert_eq!(chits, vec!["r4", "l1", "l2", "r2", "new_l"]);
    let g9_inner: Vec<&str> = chits_arr[4]["inner_hits"]["members"]["hits"]["hits"]
        .as_array()
        .expect("g9 inner")
        .iter()
        .map(|h| h["_id"].as_str().expect("id"))
        .collect();
    assert_eq!(g9_inner, vec!["new_l", "new_r"]);
    assert_eq!(
        local
            .post(
                "/items,rem:ritems/_search",
                r#"{"collapse":{"field":"grp","max_concurrent_group_searches":0}}"#
            )
            .await
            .status,
        StatusCode::BAD_REQUEST
    );
    assert_eq!(
        local
            .post(
                "/items,rem:ritems/_search",
                r#"{"sort":[{"n":"asc"}],"search_after":[10],"collapse":{"field":"grp"}}"#
            )
            .await
            .status,
        StatusCode::INTERNAL_SERVER_ERROR
    );

    // allow_partial_pit_creation=false with missing remote index cleans up local PIT context.
    let partial_fail = local
        .post(
            "/items,rem:no_such_index/_search/point_in_time?keep_alive=2m&allow_partial_pit_creation=false",
            "",
        )
        .await;
    assert_eq!(partial_fail.status, StatusCode::NOT_FOUND);
    assert_eq!(local.engine.search_contexts().active_pit_count(), 0);
    assert_eq!(remote.engine.search_contexts().active_pit_count(), 0);

    local.shutdown().await;
    remote.shutdown().await;
}

#[tokio::test]
async fn remote_dls_fls_and_local_pit_authz_enforced() {
    let remote = Node::start(HttpSecurityMode::Enforced).await;
    let local = Node::start(HttpSecurityMode::Enforced).await;

    seed_user(
        &remote,
        "rem_admin",
        "pass",
        json!({
            "cluster_permissions": ["*"],
            "index_permissions": [{"index_patterns": ["*"], "allowed_actions": ["*"]}]
        }),
    );
    seed_user(
        &remote,
        "rem_reader",
        "pass",
        json!({
            "cluster_permissions": ["indices:data/read/scroll", "indices:data/read/scroll/clear"],
            "index_permissions": [{
                "index_patterns": ["ritems"],
                "dls": "{\"term\":{\"grp\":\"g1\"}}",
                "fls": ["~secret"],
                "allowed_actions": [
                    "indices:data/read/search",
                    "indices:data/read/point_in_time/create",
                    "indices:data/read/point_in_time/delete"
                ]
            }]
        }),
    );
    let r_admin = basic_auth("rem_admin", "pass");
    assert_eq!(
        remote
            .send(
                Method::PUT,
                "/ritems",
                r#"{"mappings":{"properties":{"grp":{"type":"keyword"},"n":{"type":"long"},"secret":{"type":"keyword"}}}}"#,
                Some(&r_admin),
            )
            .await
            .status,
        StatusCode::OK
    );
    for (id, grp, n, secret) in [("r1", "g1", 10, "top-secret"), ("r2", "g2", 20, "hidden")] {
        assert_eq!(
            remote
                .send(
                    Method::PUT,
                    &format!("/ritems/_doc/{id}?refresh=true"),
                    &json!({"grp": grp, "n": n, "secret": secret}).to_string(),
                    Some(&r_admin),
                )
                .await
                .status,
            StatusCode::CREATED
        );
    }

    local.engine.remote_cluster_runtime().set_alias_credentials(
        "rem",
        RemoteClusterCredentials {
            username: Some("rem_reader".to_owned()),
            password: Some("pass".to_owned()),
        },
    );
    local
        .engine
        .register_static_remote_cluster(RemoteClusterConfig::new(
            "rem",
            vec![remote.addr.to_string()],
        ))
        .expect("reg rem");
    seed_user(
        &local,
        "alice",
        "pass",
        json!({
            "cluster_permissions": ["indices:data/read/scroll", "indices:data/read/scroll/clear"],
            "index_permissions": [{
                "index_patterns": ["rem:*"],
                "allowed_actions": [
                    "indices:data/read/search",
                    "indices:data/read/point_in_time/create",
                    "indices:data/read/point_in_time/delete"
                ]
            }]
        }),
    );
    seed_user(
        &local,
        "mallory",
        "pass",
        json!({
            "cluster_permissions": ["indices:data/read/scroll", "indices:data/read/scroll/clear"],
            "index_permissions": [{
                "index_patterns": ["other:*"],
                "allowed_actions": ["indices:data/read/search", "indices:data/read/point_in_time/delete"]
            }]
        }),
    );
    let alice = basic_auth("alice", "pass");
    let mallory = basic_auth("mallory", "pass");

    // Remote user's DLS + FLS apply over remote PIT search.
    let pit = local
        .send(
            Method::POST,
            "/rem:ritems/_search/point_in_time?keep_alive=2m",
            "",
            Some(&alice),
        )
        .await;
    assert_eq!(pit.status, StatusCode::OK, "{}", pit.text());
    let pit_id = pit.json()["pit_id"].as_str().expect("pit_id").to_owned();

    let search = local
        .send(
            Method::POST,
            "/_search",
            &json!({"pit": {"id": pit_id, "keep_alive": "2m"}}).to_string(),
            Some(&alice),
        )
        .await;
    assert_eq!(search.status, StatusCode::OK, "{}", search.text());
    let text = search.text();
    assert!(text.contains("\"r1\""), "{text}");
    assert!(!text.contains("\"r2\""), "{text}");
    assert!(!text.contains("top-secret"), "{text}");

    // Mallory cannot search or delete Alice's remote PIT.
    assert_eq!(
        local
            .send(
                Method::POST,
                "/_search",
                &json!({"pit": {"id": pit_id, "keep_alive": "2m"}}).to_string(),
                Some(&mallory),
            )
            .await
            .status,
        StatusCode::FORBIDDEN
    );
    assert_eq!(
        local
            .send(
                Method::DELETE,
                "/_search/point_in_time",
                &json!({"pit_id": [pit_id]}).to_string(),
                Some(&mallory),
            )
            .await
            .status,
        StatusCode::FORBIDDEN
    );

    assert_eq!(
        local
            .send(
                Method::DELETE,
                "/_search/point_in_time",
                &json!({"pit_id": [pit_id]}).to_string(),
                Some(&alice),
            )
            .await
            .status,
        StatusCode::OK
    );
    assert_eq!(remote.engine.search_contexts().active_pit_count(), 0);

    local.shutdown().await;
    remote.shutdown().await;
}

#[tokio::test]
async fn remote_only_scroll_and_pit_enforce_owner_and_reject_tampered_cursors() {
    let remote = Node::start(HttpSecurityMode::Enforced).await;
    seed_user(
        &remote,
        "rem_admin",
        "pass",
        json!({
            "cluster_permissions": ["*"],
            "index_permissions": [{"index_patterns": ["*"], "allowed_actions": ["*"]}]
        }),
    );
    seed_user(
        &remote,
        "rem_reader",
        "pass",
        json!({
            "cluster_permissions": ["indices:data/read/scroll", "indices:data/read/scroll/clear"],
            "index_permissions": [{
                "index_patterns": ["ritems"],
                "allowed_actions": [
                    "indices:data/read/search",
                    "indices:data/read/point_in_time/create",
                    "indices:data/read/point_in_time/delete"
                ]
            }]
        }),
    );
    let r_admin = basic_auth("rem_admin", "pass");
    assert_eq!(
        remote
            .send(
                Method::PUT,
                "/ritems",
                r#"{"mappings":{"properties":{"n":{"type":"long"}}}}"#,
                Some(&r_admin),
            )
            .await
            .status,
        StatusCode::OK
    );
    for (id, n) in [("r1", 10), ("r2", 20), ("r3", 30)] {
        assert_eq!(
            remote
                .send(
                    Method::PUT,
                    &format!("/ritems/_doc/{id}?refresh=true"),
                    &json!({"n": n}).to_string(),
                    Some(&r_admin),
                )
                .await
                .status,
            StatusCode::CREATED
        );
    }

    // Start local node with Basic users, API keys, and static bearer tokens.
    let engine = quorix_http::new_engine().expect("engine");
    let config = HttpServerConfig::default()
        .with_bind_addr(SocketAddr::new(IpAddr::V4(Ipv4Addr::LOCALHOST), 0))
        .with_security_mode(HttpSecurityMode::Enforced)
        .with_header_read_timeout(Duration::from_secs(5));
    let info = NodeHandshakeInfo::default();
    let server = QuorixHttpServer::bind(config, breakers())
        .await
        .expect("bind")
        .with_security_store(Arc::clone(engine.security_config_store()))
        .with_observability_engine(Arc::clone(&engine))
        .expect("bind breakers")
        .with_api_key("k1", "s1", "svc_a", vec!["rem_role".to_owned()])
        .with_api_key("k2", "s2", "svc_b", vec!["rem_role".to_owned()])
        .with_bearer_token("tok-a-secret", "tok_a", vec!["rem_role".to_owned()])
        .with_bearer_token("tok-b-secret", "tok_b", vec!["rem_role".to_owned()]);
    let local_addr = server.local_addr();
    let handler = Arc::new(UnifiedHttpHandler::new(Arc::clone(&engine), info));
    let handle = server.start(handler);
    let local = Node {
        addr: local_addr,
        engine,
        handle: Some(handle),
    };
    local.engine.remote_cluster_runtime().set_alias_credentials(
        "rem",
        RemoteClusterCredentials {
            username: Some("rem_reader".to_owned()),
            password: Some("pass".to_owned()),
        },
    );
    local
        .engine
        .register_static_remote_cluster(RemoteClusterConfig::new(
            "rem",
            vec![remote.addr.to_string()],
        ))
        .expect("reg rem");
    let rem_role = json!({
        "cluster_permissions": [
            "indices:data/read/scroll",
            "indices:data/read/scroll/clear",
            "indices:data/read/msearch"
        ],
        "index_permissions": [{
            "index_patterns": ["rem:*"],
            "allowed_actions": [
                "indices:data/read/search",
                "indices:data/read/point_in_time/create",
                "indices:data/read/point_in_time/delete"
            ]
        }]
    });
    local
        .engine
        .security_config_store()
        .upsert_resource("roles", "rem_role", rem_role.clone(), "system")
        .expect("rem_role");
    seed_user(&local, "alice", "pass", rem_role.clone());
    seed_user(&local, "bob", "pass", rem_role);
    let alice = basic_auth("alice", "pass");
    let bob = basic_auth("bob", "pass");
    let key_a = format!(
        "ApiKey {}",
        quorix_http::xcontent::base64::encode_base64(b"k1:s1")
    );
    let key_b = format!(
        "ApiKey {}",
        quorix_http::xcontent::base64::encode_base64(b"k2:s2")
    );
    let tok_a = "Bearer tok-a-secret";
    let tok_b = "Bearer tok-b-secret";

    // 1) Single-remote scroll: client ID carries no raw remote ID (`r` empty, `cb` set).
    let s1 = local
        .send(
            Method::POST,
            "/rem:ritems/_search?scroll=2m",
            r#"{"size":1,"sort":[{"n":"asc"}]}"#,
            Some(&alice),
        )
        .await;
    assert_eq!(s1.status, StatusCode::OK, "{}", s1.text());
    let sid = s1.json()["_scroll_id"].as_str().expect("sid").to_owned();
    let decoded = quorix_http::cross_cursor::CrossId::decode(&sid, 64).expect("decode sid");
    assert!(decoded.r.is_empty(), "raw remote id exposed: {decoded:?}");
    assert!(decoded.cb.is_some(), "missing owner key: {decoded:?}");

    // Bob (same permissions) is refused on page read, single delete, and _all delete.
    assert_eq!(
        local
            .send(
                Method::POST,
                "/_search/scroll",
                &json!({"scroll_id": sid, "scroll": "2m"}).to_string(),
                Some(&bob),
            )
            .await
            .status,
        StatusCode::FORBIDDEN
    );
    assert_eq!(
        local
            .send(
                Method::DELETE,
                "/_search/scroll",
                &json!({"scroll_id": [sid]}).to_string(),
                Some(&bob),
            )
            .await
            .status,
        StatusCode::FORBIDDEN
    );
    assert_eq!(
        local
            .send(Method::DELETE, "/_search/scroll/_all", "", Some(&bob))
            .await
            .status,
        StatusCode::FORBIDDEN
    );

    // Crafted cursor omitting `cb` or injecting `r` is refused with 403; unknown `cb` is 404.
    let crafted_no_cb = quorix_http::cross_cursor::CrossId {
        r: vec![quorix_http::cross_cursor::RemoteContext {
            a: "rem".to_owned(),
            c: "forged".to_owned(),
            i: vec!["ritems".to_owned()],
            s: 1,
        }],
        ..quorix_http::cross_cursor::CrossId::default()
    }
    .encode();
    let mut injected = decoded.clone();
    injected.r.push(quorix_http::cross_cursor::RemoteContext {
        a: "rem".to_owned(),
        c: "forged".to_owned(),
        i: vec!["ritems".to_owned()],
        s: 1,
    });
    let unknown_cb = quorix_http::cross_cursor::CrossId {
        cb: Some("00000000000000000000000000000000".to_owned()),
        ..quorix_http::cross_cursor::CrossId::default()
    }
    .encode();
    for bad in [crafted_no_cb.as_str(), &injected.encode()] {
        assert_eq!(
            local
                .send(
                    Method::POST,
                    "/_search/scroll",
                    &json!({"scroll_id": bad, "scroll": "2m"}).to_string(),
                    Some(&alice),
                )
                .await
                .status,
            StatusCode::FORBIDDEN
        );
        assert_eq!(
            local
                .send(
                    Method::DELETE,
                    "/_search/scroll",
                    &json!({"scroll_id": [bad]}).to_string(),
                    Some(&alice),
                )
                .await
                .status,
            StatusCode::FORBIDDEN
        );
    }
    assert_eq!(
        local
            .send(
                Method::POST,
                "/_search/scroll",
                &json!({"scroll_id": unknown_cb, "scroll": "2m"}).to_string(),
                Some(&alice),
            )
            .await
            .status,
        StatusCode::NOT_FOUND
    );

    // Alice can still continue and delete her own scroll; both sides end at zero contexts.
    let s2 = local
        .send(
            Method::POST,
            "/_search/scroll",
            &json!({"scroll_id": sid, "scroll": "2m"}).to_string(),
            Some(&alice),
        )
        .await;
    assert_eq!(s2.status, StatusCode::OK, "{}", s2.text());
    assert_eq!(s2.json()["hits"]["hits"][0]["_id"], "r2");
    assert_eq!(
        local
            .send(
                Method::DELETE,
                "/_search/scroll",
                &json!({"scroll_id": [sid]}).to_string(),
                Some(&alice),
            )
            .await
            .status,
        StatusCode::OK
    );
    assert_eq!(local.engine.remote_scroll_context_count(), 0);
    assert_eq!(remote.engine.search_contexts().active_scroll_count(), 0);

    // 2) Remote-only PIT: client ID carries no raw remote ID (`r` empty, `cb` set).
    let p1 = local
        .send(
            Method::POST,
            "/rem:ritems/_search/point_in_time?keep_alive=2m",
            "",
            Some(&alice),
        )
        .await;
    assert_eq!(p1.status, StatusCode::OK, "{}", p1.text());
    let pit_id = p1.json()["pit_id"].as_str().expect("pit_id").to_owned();
    let pdec = quorix_http::cross_cursor::CrossId::decode(&pit_id, 64).expect("decode pit");
    assert!(pdec.r.is_empty(), "raw remote pit exposed: {pdec:?}");
    assert!(pdec.cb.is_some(), "missing pit owner key: {pdec:?}");

    // Bob is refused on _search, _msearch, DELETE one, and DELETE _all.
    let pit_body =
        json!({"size": 1, "pit": {"id": pit_id, "keep_alive": "2m"}, "sort": [{"n": "asc"}]})
            .to_string();
    let msearch_body = format!("{{}}\n{pit_body}\n");
    assert_eq!(
        local
            .send(Method::POST, "/_search", &pit_body, Some(&bob))
            .await
            .status,
        StatusCode::FORBIDDEN
    );
    let mbob = local
        .send(Method::POST, "/_msearch", &msearch_body, Some(&bob))
        .await;
    assert_eq!(mbob.status, StatusCode::OK, "{}", mbob.text());
    assert_eq!(mbob.json()["responses"][0]["status"], 403);
    assert_eq!(
        local
            .send(
                Method::DELETE,
                "/_search/point_in_time",
                &json!({"pit_id": [pit_id]}).to_string(),
                Some(&bob),
            )
            .await
            .status,
        StatusCode::FORBIDDEN
    );
    let bob_del_all = local
        .send(
            Method::DELETE,
            "/_search/point_in_time/_all",
            "",
            Some(&bob),
        )
        .await;
    assert_eq!(
        bob_del_all.status,
        StatusCode::FORBIDDEN,
        "{}",
        bob_del_all.text()
    );
    assert_eq!(remote.engine.search_contexts().active_pit_count(), 1);
    assert_eq!(local.engine.remote_pit_context_count(), 1);
    assert_eq!(
        local
            .send(
                Method::POST,
                "/_search",
                &json!({"pit": {"id": crafted_no_cb, "keep_alive": "2m"}}).to_string(),
                Some(&alice),
            )
            .await
            .status,
        StatusCode::FORBIDDEN
    );
    assert_eq!(
        local
            .send(
                Method::POST,
                "/_search",
                &json!({"pit": {"id": unknown_cb, "keep_alive": "2m"}}).to_string(),
                Some(&alice),
            )
            .await
            .status,
        StatusCode::NOT_FOUND
    );

    // Alice still reads via _search and _msearch and clears her PIT cleanly.
    let malice = local
        .send(Method::POST, "/_msearch", &msearch_body, Some(&alice))
        .await;
    assert_eq!(malice.status, StatusCode::OK, "{}", malice.text());
    assert_eq!(malice.json()["responses"][0]["status"], 200);
    assert_eq!(
        local
            .send(
                Method::DELETE,
                "/_search/point_in_time",
                &json!({"pit_id": [pit_id]}).to_string(),
                Some(&alice),
            )
            .await
            .status,
        StatusCode::OK
    );
    assert_eq!(local.engine.remote_pit_context_count(), 0);
    assert_eq!(remote.engine.search_contexts().active_pit_count(), 0);

    // 3) API keys and static bearer tokens enforce the same owner binding.
    for (owner_hdr, other_hdr) in [(key_a.as_str(), key_b.as_str()), (tok_a, tok_b)] {
        let sc = local
            .send(
                Method::POST,
                "/rem:ritems/_search?scroll=2m",
                r#"{"size":1,"sort":[{"n":"asc"}]}"#,
                Some(owner_hdr),
            )
            .await;
        assert_eq!(sc.status, StatusCode::OK, "{}", sc.text());
        let sc_id = sc.json()["_scroll_id"].as_str().expect("sid").to_owned();
        assert_eq!(
            local
                .send(
                    Method::POST,
                    "/_search/scroll",
                    &json!({"scroll_id": sc_id, "scroll": "2m"}).to_string(),
                    Some(other_hdr),
                )
                .await
                .status,
            StatusCode::FORBIDDEN
        );
        assert_eq!(
            local
                .send(
                    Method::DELETE,
                    "/_search/scroll",
                    &json!({"scroll_id": [sc_id]}).to_string(),
                    Some(owner_hdr),
                )
                .await
                .status,
            StatusCode::OK
        );
    }

    // 4) Secured single-remote scrolls count into `max_open_scroll_context`.
    local
        .engine
        .search_contexts()
        .set_max_open_scroll_contexts(1);
    let one = local
        .send(
            Method::POST,
            "/rem:ritems/_search?scroll=2m",
            r#"{"size":1,"sort":[{"n":"asc"}]}"#,
            Some(&alice),
        )
        .await;
    assert_eq!(one.status, StatusCode::OK, "{}", one.text());
    let one_id = one.json()["_scroll_id"].as_str().expect("sid").to_owned();
    assert_eq!(
        local
            .send(
                Method::POST,
                "/rem:ritems/_search?scroll=2m",
                r#"{"size":1,"sort":[{"n":"asc"}]}"#,
                Some(&bob),
            )
            .await
            .status,
        StatusCode::TOO_MANY_REQUESTS
    );
    assert_eq!(
        local
            .send(
                Method::DELETE,
                "/_search/scroll",
                &json!({"scroll_id": [one_id]}).to_string(),
                Some(&alice),
            )
            .await
            .status,
        StatusCode::OK
    );
    assert_eq!(local.engine.remote_scroll_context_count(), 0);
    assert_eq!(remote.engine.search_contexts().active_scroll_count(), 0);

    local.shutdown().await;
    remote.shutdown().await;
}

#[tokio::test]
async fn mixed_and_remote_only_pit_all_match_opensearch() {
    let remote = Node::start(HttpSecurityMode::Disabled).await;
    let local = Node::start(HttpSecurityMode::Disabled).await;
    setup_pair_index(&local, &remote).await;
    local
        .engine
        .register_static_remote_cluster(RemoteClusterConfig::new(
            "rem",
            vec![remote.addr.to_string()],
        ))
        .expect("reg rem");

    // 1) Mixed PIT: GET _all returns created mixed pit_id; DELETE _all closes both clusters.
    let mixed = local
        .post("/items,rem:ritems/_search/point_in_time?keep_alive=2m", "")
        .await;
    assert_eq!(mixed.status, StatusCode::OK, "{}", mixed.text());
    let mixed_id = mixed.json()["pit_id"]
        .as_str()
        .expect("mixed pit_id")
        .to_owned();
    assert_eq!(local.engine.search_contexts().active_pit_count(), 1);
    assert_eq!(remote.engine.search_contexts().active_pit_count(), 1);

    let get_mixed = local.get("/_search/point_in_time/_all").await;
    assert_eq!(get_mixed.status, StatusCode::OK, "{}", get_mixed.text());
    assert_eq!(
        get_mixed.json()["pits"][0]["pit_id"].as_str(),
        Some(mixed_id.as_str()),
        "GET _all must return the full mixed pit_id: {}",
        get_mixed.text()
    );

    let del_mixed = local.delete("/_search/point_in_time/_all", "").await;
    assert_eq!(del_mixed.status, StatusCode::OK, "{}", del_mixed.text());
    assert_eq!(
        del_mixed.json()["pits"],
        json!([{"pit_id": mixed_id, "successful": true}])
    );
    assert_eq!(local.engine.search_contexts().active_pit_count(), 0);
    assert_eq!(
        remote.engine.search_contexts().active_pit_count(),
        0,
        "DELETE _all must close the remote half of a mixed PIT"
    );

    // 2) Purely remote PIT: GET/DELETE _all ignore it; DELETE by id closes it.
    let rem_only = local
        .post("/rem:ritems/_search/point_in_time?keep_alive=2m", "")
        .await;
    assert_eq!(rem_only.status, StatusCode::OK, "{}", rem_only.text());
    let rem_id = rem_only.json()["pit_id"]
        .as_str()
        .expect("remote pit_id")
        .to_owned();
    assert_eq!(local.engine.search_contexts().active_pit_count(), 0);
    assert_eq!(remote.engine.search_contexts().active_pit_count(), 1);

    let get_rem = local.get("/_search/point_in_time/_all").await;
    assert_eq!(get_rem.status, StatusCode::OK, "{}", get_rem.text());
    assert_eq!(get_rem.json()["pits"], json!([]));

    let del_rem_all = local.delete("/_search/point_in_time/_all", "").await;
    assert_eq!(del_rem_all.status, StatusCode::OK, "{}", del_rem_all.text());
    assert_eq!(del_rem_all.json()["pits"], json!([]));
    assert_eq!(remote.engine.search_contexts().active_pit_count(), 1);

    let del_rem = local
        .delete(
            "/_search/point_in_time",
            &json!({"pit_id": [rem_id]}).to_string(),
        )
        .await;
    assert_eq!(del_rem.status, StatusCode::OK, "{}", del_rem.text());
    assert_eq!(remote.engine.search_contexts().active_pit_count(), 0);

    local.shutdown().await;
    remote.shutdown().await;
}

#[tokio::test]
async fn pit_shard_doc_paginates_every_doc_once_across_clusters() {
    let remote = Node::start(HttpSecurityMode::Disabled).await;
    let local = Node::start(HttpSecurityMode::Disabled).await;
    for (node, index) in [(&local, "loc"), (&remote, "remidx")] {
        assert_eq!(
            node.put(
                &format!("/{index}"),
                r#"{"settings":{"number_of_shards":1,"number_of_replicas":0},"mappings":{"properties":{"grp":{"type":"keyword"},"k":{"type":"integer"}}}}"#,
            )
            .await
            .status,
            StatusCode::OK
        );
        for i in 0..6 {
            let prefix = if index == "loc" { "l" } else { "r" };
            assert_eq!(
                node.put(
                    &format!("/{index}/_doc/{prefix}{i}"),
                    &json!({"grp": "same", "k": i}).to_string(),
                )
                .await
                .status,
                StatusCode::CREATED
            );
        }
        assert_eq!(
            node.post(&format!("/{index}/_refresh"), "").await.status,
            StatusCode::OK
        );
    }
    local
        .engine
        .register_static_remote_cluster(RemoteClusterConfig::new(
            "rem",
            vec![remote.addr.to_string()],
        ))
        .expect("reg rem");

    let created = local
        .post("/loc,rem:remidx/_search/point_in_time?keep_alive=2m", "")
        .await;
    assert_eq!(created.status, StatusCode::OK, "{}", created.text());
    let pit_id = created.json()["pit_id"]
        .as_str()
        .expect("pit_id")
        .to_owned();

    let expected: std::collections::BTreeSet<String> = (0..6)
        .flat_map(|i| [format!("loc:l{i}"), format!("rem:remidx:r{i}")])
        .collect();

    for (size, sort) in [
        (1usize, json!(["_shard_doc"])),
        (2, json!(["_shard_doc"])),
        (1, json!([{"_shard_doc": "desc"}])),
        (2, json!([{"_shard_doc": "desc"}])),
        (1, json!([{"grp": "asc"}, {"_shard_doc": "asc"}])),
        (2, json!([{"grp": "asc"}, {"_shard_doc": "asc"}])),
        (2, json!([{"grp": "desc"}, {"_shard_doc": "desc"}])),
        (2, json!([{"grp": "asc"}, {"_shard_doc": "desc"}])),
    ] {
        let mut seen = Vec::new();
        let mut after: Option<Value> = None;
        for _ in 0..20 {
            let mut body = json!({
                "size": size,
                "pit": {"id": pit_id, "keep_alive": "2m"},
                "sort": sort,
            });
            if let Some(sa) = &after {
                body["search_after"] = sa.clone();
            }
            let resp = local.post("/_search", &body.to_string()).await;
            assert_eq!(
                resp.status,
                StatusCode::OK,
                "size={size} sort={sort}: {}",
                resp.text()
            );
            let j = resp.json();
            assert_eq!(
                j["hits"]["total"]["value"],
                expected.len(),
                "hits.total must stay constant across pages: size={size} sort={sort} resp={j}"
            );
            let hits = j["hits"]["hits"].as_array().expect("hits");
            if hits.is_empty() {
                break;
            }
            for h in hits {
                if let Some(sort_arr) = h.get("sort").and_then(Value::as_array) {
                    let sd_pos = if sort_arr.len() == 2 { 1 } else { 0 };
                    let sd_val = sort_arr[sd_pos].as_i64().expect("_shard_doc i64");
                    assert!(
                        sd_val <= (1i64 << 53),
                        "_shard_doc exceeds JS safe integer limit: {sd_val}"
                    );
                }
                seen.push(format!(
                    "{}:{}",
                    h["_index"].as_str().unwrap_or(""),
                    h["_id"].as_str().unwrap_or("")
                ));
            }
            after = hits.last().and_then(|h| h.get("sort").cloned());
        }
        assert_eq!(
            seen.len(),
            expected.len(),
            "size={size} sort={sort} seen={seen:?}"
        );
        let unique: std::collections::BTreeSet<String> = seen.into_iter().collect();
        assert_eq!(unique, expected, "size={size} sort={sort}");
    }

    let del = local
        .delete(
            "/_search/point_in_time",
            &json!({"pit_id": [pit_id]}).to_string(),
        )
        .await;
    assert_eq!(del.status, StatusCode::OK, "{}", del.text());
    assert_eq!(local.engine.search_contexts().active_pit_count(), 0);
    assert_eq!(remote.engine.search_contexts().active_pit_count(), 0);

    local.shutdown().await;
    remote.shutdown().await;
}

#[tokio::test]
async fn scroll_cleanup_uses_opener_identity_on_remote_failure() {
    let remote_mock = MockRemote::start(|_req| {
        MockReply::Json(
            500,
            json!({"error": {"type": "internal_server_error", "reason": "boom"}, "status": 500}),
        )
    })
    .await;
    let local = Node::start(HttpSecurityMode::Enforced).await;
    seed_user(
        &local,
        "admin",
        "pass",
        json!({
            "cluster_permissions": ["*"],
            "index_permissions": [{"index_patterns": ["*"], "allowed_actions": ["*"]}]
        }),
    );
    seed_user(
        &local,
        "alice",
        "pass",
        json!({
            "cluster_permissions": ["indices:data/read/scroll", "indices:data/read/scroll/clear"],
            "index_permissions": [{
                "index_patterns": ["*"],
                "allowed_actions": ["indices:data/read/search"]
            }]
        }),
    );
    let admin = basic_auth("admin", "pass");
    let alice = basic_auth("alice", "pass");
    assert_eq!(
        local
            .send(
                Method::PUT,
                "/sloc",
                r#"{"settings":{"number_of_shards":1,"number_of_replicas":0}}"#,
                Some(&admin)
            )
            .await
            .status,
        StatusCode::OK
    );
    assert_eq!(
        local
            .send(
                Method::PUT,
                "/sloc/_doc/1?refresh=true",
                r#"{"k":1}"#,
                Some(&admin)
            )
            .await
            .status,
        StatusCode::CREATED
    );
    local
        .engine
        .register_static_remote_cluster(RemoteClusterConfig::new(
            "bad",
            vec![remote_mock.addr.to_string()],
        ))
        .expect("reg bad");

    let resp = local
        .send(
            Method::POST,
            "/sloc,bad:idx/_search?scroll=2m",
            r#"{"size":1}"#,
            Some(&alice),
        )
        .await;
    assert_ne!(resp.status, StatusCode::OK);
    // Local scroll opened for alice must be cleared using alice's identity (not 403/leaked).
    assert_eq!(local.engine.search_contexts().active_scroll_count(), 0);

    local.shutdown().await;
    remote_mock.task.abort();
}

#[tokio::test]
async fn scroll_and_pit_delete_by_id_close_reachable_when_alias_removed() {
    let rem1 = Node::start(HttpSecurityMode::Disabled).await;
    let rem2 = Node::start(HttpSecurityMode::Disabled).await;
    let local = Node::start(HttpSecurityMode::Disabled).await;
    setup_pair_index(&local, &rem1).await;
    assert_eq!(
        rem2.put(
            "/ritems2",
            r#"{"settings":{"number_of_shards":1,"number_of_replicas":0}}"#,
        )
        .await
        .status,
        StatusCode::OK
    );
    assert_eq!(
        rem2.put("/ritems2/_doc/d1?refresh=true", r#"{"v":1}"#)
            .await
            .status,
        StatusCode::CREATED
    );
    local
        .engine
        .register_static_remote_cluster(RemoteClusterConfig::new(
            "rem1",
            vec![rem1.addr.to_string()],
        ))
        .expect("reg rem1");
    local
        .engine
        .register_static_remote_cluster(RemoteClusterConfig::new(
            "rem2",
            vec![rem2.addr.to_string()],
        ))
        .expect("reg rem2");

    // PIT by id with one alias removed: rem2 + local are closed, response reports successful: false.
    let pit = local
        .post(
            "/items,rem1:ritems,rem2:ritems2/_search/point_in_time?keep_alive=2m",
            "",
        )
        .await;
    assert_eq!(pit.status, StatusCode::OK, "{}", pit.text());
    let pit_id = pit.json()["pit_id"].as_str().expect("pit_id").to_owned();

    // Scroll by id with one alias removed: rem2 + local are closed, response reports succeeded: false.
    let scroll = local
        .post(
            "/items,rem1:ritems,rem2:ritems2/_search?scroll=2m",
            r#"{"size":1}"#,
        )
        .await;
    assert_eq!(scroll.status, StatusCode::OK, "{}", scroll.text());
    let scroll_id = scroll.json()["_scroll_id"]
        .as_str()
        .expect("scroll_id")
        .to_owned();

    local.engine.remote_clusters().remove("rem1");

    let del_pit = local
        .delete(
            "/_search/point_in_time",
            &json!({"pit_id": [pit_id]}).to_string(),
        )
        .await;
    assert_eq!(del_pit.status, StatusCode::OK, "{}", del_pit.text());
    assert_eq!(
        del_pit.json()["pits"],
        json!([{"pit_id": pit_id, "successful": false}])
    );
    assert_eq!(local.engine.search_contexts().active_pit_count(), 0);
    assert_eq!(rem2.engine.search_contexts().active_pit_count(), 0);

    let del_scroll = local
        .delete(
            "/_search/scroll",
            &json!({"scroll_id": [scroll_id]}).to_string(),
        )
        .await;
    assert_eq!(del_scroll.status, StatusCode::OK, "{}", del_scroll.text());
    assert_eq!(del_scroll.json()["succeeded"], false);
    assert_eq!(local.engine.search_contexts().active_scroll_count(), 0);
    assert_eq!(rem2.engine.search_contexts().active_scroll_count(), 0);

    local.shutdown().await;
    rem1.shutdown().await;
    rem2.shutdown().await;
}

#[tokio::test]
async fn delete_all_pit_reports_false_when_remote_alias_removed() {
    let remote = Node::start(HttpSecurityMode::Disabled).await;
    let local = Node::start(HttpSecurityMode::Disabled).await;
    setup_pair_index(&local, &remote).await;
    local
        .engine
        .register_static_remote_cluster(RemoteClusterConfig::new(
            "rem",
            vec![remote.addr.to_string()],
        ))
        .expect("reg rem");

    let mixed = local
        .post("/items,rem:ritems/_search/point_in_time?keep_alive=2m", "")
        .await;
    assert_eq!(mixed.status, StatusCode::OK, "{}", mixed.text());
    let mixed_id = mixed.json()["pit_id"].as_str().expect("id").to_owned();

    // Remove the remote cluster alias before DELETE _all.
    local.engine.remote_clusters().remove("rem");
    let del = local.delete("/_search/point_in_time/_all", "").await;
    assert_eq!(del.status, StatusCode::OK, "{}", del.text());
    assert_eq!(
        del.json()["pits"],
        json!([{"pit_id": mixed_id, "successful": false}])
    );

    local.shutdown().await;
    remote.shutdown().await;
}

#[tokio::test]
async fn pit_shard_doc_skip_unavailable_recovers_on_next_page() {
    let remote_up = Arc::new(std::sync::atomic::AtomicBool::new(true));
    let up_ref = Arc::clone(&remote_up);
    let mock = MockRemote::start(move |req| {
        if req.target.starts_with("/ridx/_search/point_in_time") {
            return MockReply::Json(
                200,
                json!({
                    "pit_id": "rp1",
                    "_shards": {"total": 1, "successful": 1, "skipped": 0, "failed": 0},
                    "creation_time": 1
                }),
            );
        }
        if !up_ref.load(std::sync::atomic::Ordering::SeqCst) {
            return MockReply::Raw {
                status: 503,
                headers: vec![],
                body: Vec::new(),
            };
        }
        if req.target == "/_search" {
            let body: Value = serde_json::from_str(&req.body).unwrap_or_default();
            let after = body
                .get("search_after")
                .and_then(Value::as_array)
                .and_then(|a| a.first())
                .and_then(Value::as_i64)
                .unwrap_or(-1);
            let all = [(0i64, "r0"), (1, "r1"), (2, "r2")];
            let hits: Vec<Value> = all
                .iter()
                .filter(|(raw, _)| *raw > after)
                .take(1)
                .map(|(raw, id)| json!({"_index": "ridx", "_id": id, "_score": null, "_source": {"k": raw}, "sort": [raw]}))
                .collect();
            return MockReply::Json(
                200,
                json!({
                    "pit_id": "rp1",
                    "took": 1,
                    "timed_out": false,
                    "_shards": {"total": 1, "successful": 1, "skipped": 0, "failed": 0},
                    "hits": {"total": {"value": 3, "relation": "eq"}, "max_score": null, "hits": hits}
                }),
            );
        }
        MockReply::Json(200, json!({"pits": [{"pit_id": "rp1", "successful": true}]}))
    })
    .await;

    let local = Node::start(HttpSecurityMode::Disabled).await;
    assert_eq!(
        local
            .put(
                "/lidx",
                r#"{"settings":{"number_of_shards":1,"number_of_replicas":0},"mappings":{"properties":{"k":{"type":"integer"}}}}"#,
            )
            .await
            .status,
        StatusCode::OK
    );
    for i in 0..2 {
        assert_eq!(
            local
                .put(&format!("/lidx/_doc/l{i}"), &json!({"k": i}).to_string())
                .await
                .status,
            StatusCode::CREATED
        );
    }
    assert_eq!(
        local.post("/lidx/_refresh", "").await.status,
        StatusCode::OK
    );
    local
        .engine
        .register_static_remote_cluster(
            RemoteClusterConfig::new("rem", vec![mock.addr.to_string()])
                .with_skip_unavailable(true),
        )
        .expect("reg rem");

    let created = local
        .post("/lidx,rem:ridx/_search/point_in_time?keep_alive=2m", "")
        .await;
    assert_eq!(created.status, StatusCode::OK, "{}", created.text());
    let pit_id = created.json()["pit_id"].as_str().expect("id").to_owned();

    // Page 1 (both up): gets l0 (0*2+0 = 0), total = 5.
    let p1 = local
        .post(
            "/_search",
            &json!({"size": 1, "pit": {"id": pit_id, "keep_alive": "2m"}, "sort": ["_shard_doc"]})
                .to_string(),
        )
        .await;
    assert_eq!(p1.status, StatusCode::OK, "{}", p1.text());
    assert_eq!(p1.json()["hits"]["hits"][0]["_id"], "l0");
    assert_eq!(p1.json()["hits"]["total"]["value"], 5);
    let mut after = p1.json()["hits"]["hits"][0]["sort"].clone();

    // Page 2 (remote down -> skipped): gets l1 (1*2+0 = 2), _clusters.skipped = 1.
    remote_up.store(false, std::sync::atomic::Ordering::SeqCst);
    let p2 = local
        .post(
            "/_search",
            &json!({"size": 1, "pit": {"id": pit_id, "keep_alive": "2m"}, "sort": ["_shard_doc"], "search_after": after}).to_string(),
        )
        .await;
    assert_eq!(p2.status, StatusCode::OK, "{}", p2.text());
    assert_eq!(p2.json()["_clusters"]["skipped"], 1);
    assert_eq!(p2.json()["hits"]["hits"][0]["_id"], "l1");
    after = p2.json()["hits"]["hits"][0]["sort"].clone();

    // Page 3 (remote is back!): resumes cleanly at r1 (1*2+1 = 3), total = 5!
    remote_up.store(true, std::sync::atomic::Ordering::SeqCst);
    let p3 = local
        .post(
            "/_search",
            &json!({"size": 1, "pit": {"id": pit_id, "keep_alive": "2m"}, "sort": ["_shard_doc"], "search_after": after}).to_string(),
        )
        .await;
    assert_eq!(p3.status, StatusCode::OK, "{}", p3.text());
    assert_eq!(p3.json()["_clusters"]["skipped"], 0);
    assert_eq!(p3.json()["hits"]["total"]["value"], 5);
    assert_eq!(p3.json()["hits"]["hits"][0]["_id"], "r1");

    mock.task.abort();
    local.shutdown().await;
}

#[tokio::test]
async fn pit_all_checks_wildcard_index_permission() {
    let node = Node::start(HttpSecurityMode::Enforced).await;
    seed_user(
        &node,
        "admin",
        "pass",
        json!({
            "cluster_permissions": ["*"],
            "index_permissions": [{"index_patterns": ["*"], "allowed_actions": ["*"]}]
        }),
    );
    seed_user(
        &node,
        "user_a",
        "pass",
        json!({
            "cluster_permissions": [],
            "index_permissions": [{
                "index_patterns": ["idx_a"],
                "allowed_actions": [
                    "indices:data/read/point_in_time/create",
                    "indices:data/read/point_in_time/delete",
                    "indices:data/read/point_in_time/readall",
                    "indices:data/read/search"
                ]
            }]
        }),
    );
    seed_user(
        &node,
        "user_read_all_del_a",
        "pass",
        json!({
            "cluster_permissions": [],
            "index_permissions": [
                {
                    "index_patterns": ["*"],
                    "allowed_actions": ["indices:data/read/point_in_time/readall"]
                },
                {
                    "index_patterns": ["idx_a"],
                    "allowed_actions": [
                        "indices:data/read/point_in_time/create",
                        "indices:data/read/point_in_time/delete",
                        "indices:data/read/search"
                    ]
                }
            ]
        }),
    );
    seed_user(
        &node,
        "user_star",
        "pass",
        json!({
            "cluster_permissions": [],
            "index_permissions": [{
                "index_patterns": ["*"],
                "allowed_actions": [
                    "indices:data/read/point_in_time/create",
                    "indices:data/read/point_in_time/delete",
                    "indices:data/read/point_in_time/readall",
                    "indices:data/read/search"
                ]
            }]
        }),
    );

    let admin = basic_auth("admin", "pass");
    let user_a = basic_auth("user_a", "pass");
    let user_read_all_del_a = basic_auth("user_read_all_del_a", "pass");
    let user_star = basic_auth("user_star", "pass");

    for idx in ["idx_a", "idx_b"] {
        assert_eq!(
            node.send(
                Method::PUT,
                &format!("/{idx}"),
                r#"{"settings":{"number_of_shards":1,"number_of_replicas":0}}"#,
                Some(&admin),
            )
            .await
            .status,
            StatusCode::OK
        );
    }

    let pit_a = node
        .send(
            Method::POST,
            "/idx_a/_search/point_in_time?keep_alive=2m",
            "",
            Some(&admin),
        )
        .await;
    assert_eq!(pit_a.status, StatusCode::OK, "{}", pit_a.text());
    let pit_a_id = pit_a.json()["pit_id"].as_str().expect("pit_a").to_owned();

    let pit_b = node
        .send(
            Method::POST,
            "/idx_b/_search/point_in_time?keep_alive=2m",
            "",
            Some(&admin),
        )
        .await;
    assert_eq!(pit_b.status, StatusCode::OK, "{}", pit_b.text());
    let pit_b_id = pit_b.json()["pit_id"].as_str().expect("pit_b").to_owned();

    assert_eq!(
        node.send(
            Method::GET,
            "/_search/point_in_time/_all",
            "",
            Some(&user_a)
        )
        .await
        .status,
        StatusCode::FORBIDDEN
    );
    assert_eq!(
        node.send(
            Method::DELETE,
            "/_search/point_in_time/_all",
            "",
            Some(&user_a)
        )
        .await
        .status,
        StatusCode::FORBIDDEN
    );
    assert_eq!(node.engine.search_contexts().active_pit_count(), 2);

    let get_read = node
        .send(
            Method::GET,
            "/_search/point_in_time/_all",
            "",
            Some(&user_read_all_del_a),
        )
        .await;
    assert_eq!(get_read.status, StatusCode::OK, "{}", get_read.text());
    assert_eq!(get_read.json()["pits"].as_array().expect("pits").len(), 2);
    assert_eq!(
        node.send(
            Method::DELETE,
            "/_search/point_in_time/_all",
            "",
            Some(&user_read_all_del_a),
        )
        .await
        .status,
        StatusCode::FORBIDDEN
    );
    assert_eq!(node.engine.search_contexts().active_pit_count(), 2);

    let own_pit_a = node
        .send(
            Method::POST,
            "/idx_a/_search/point_in_time?keep_alive=2m",
            "",
            Some(&user_a),
        )
        .await;
    assert_eq!(own_pit_a.status, StatusCode::OK, "{}", own_pit_a.text());
    let own_pit_a_id = own_pit_a.json()["pit_id"]
        .as_str()
        .expect("own_pit_a")
        .to_owned();

    assert_eq!(
        node.send(
            Method::DELETE,
            "/_search/point_in_time",
            &json!({"pit_id": [pit_b_id]}).to_string(),
            Some(&user_a),
        )
        .await
        .status,
        StatusCode::FORBIDDEN
    );
    assert_eq!(
        node.send(
            Method::DELETE,
            "/_search/point_in_time",
            &json!({"pit_id": [pit_a_id]}).to_string(),
            Some(&user_a),
        )
        .await
        .status,
        StatusCode::FORBIDDEN
    );
    assert_eq!(
        node.send(
            Method::DELETE,
            "/_search/point_in_time",
            &json!({"pit_id": [own_pit_a_id]}).to_string(),
            Some(&user_a),
        )
        .await
        .status,
        StatusCode::OK
    );

    let del_star = node
        .send(
            Method::DELETE,
            "/_search/point_in_time/_all",
            "",
            Some(&user_star),
        )
        .await;
    assert_eq!(del_star.status, StatusCode::OK, "{}", del_star.text());
    assert_eq!(node.engine.search_contexts().active_pit_count(), 0);

    node.shutdown().await;
}
