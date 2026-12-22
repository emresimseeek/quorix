//! End-to-end HTTP integration tests for all 25 SQL (`12` ops), PPL (`8` ops), and
//! query datasource (`5` ops) endpoints.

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
use quorix_common::{BreakerLimits, CircuitBreakerRegistry};
use quorix_http::{
    FullBytesBody, HttpServerConfig, QuorixHttpServer, SQL_PPL_QUERY_ROUTE_COUNT, ServerHandle,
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
    handle: Option<ServerHandle>,
}

impl Node {
    async fn start() -> Self {
        let engine = SingleNodeEngine::new().expect("engine");
        let config = HttpServerConfig::default()
            .with_bind_addr(SocketAddr::new(IpAddr::V4(Ipv4Addr::LOCALHOST), 0))
            .with_header_read_timeout(Duration::from_secs(5));
        let info = config.handshake.clone();
        let server = QuorixHttpServer::bind(config, breakers())
            .await
            .expect("bind");
        let local_addr = server.local_addr();
        let handler = Arc::new(UnifiedHttpHandler::new(engine, info));
        let handle = server.start(handler);
        Self {
            addr: local_addr,
            handle: Some(handle),
        }
    }

    async fn send(
        &self,
        method: Method,
        target: &str,
        body: &str,
        ct: &str,
    ) -> (StatusCode, String, Bytes) {
        let stream = TcpStream::connect(self.addr).await.expect("connect");
        let (mut sender, conn) = hyper::client::conn::http1::handshake(TokioIo::new(stream))
            .await
            .expect("handshake");
        tokio::spawn(async move {
            let _ = conn.await;
        });

        let mut req = Request::builder()
            .method(method)
            .uri(target)
            .header("host", "localhost")
            .body(FullBytesBody::from(Bytes::copy_from_slice(body.as_bytes())))
            .expect("request");
        if !body.is_empty() {
            req.headers_mut()
                .insert(CONTENT_TYPE, HeaderValue::from_str(ct).expect("ct"));
        }

        let resp = sender.send_request(req).await.expect("send");
        let status = resp.status();
        let resp_ct = resp
            .headers()
            .get(CONTENT_TYPE)
            .and_then(|v| v.to_str().ok())
            .unwrap_or("")
            .to_owned();
        let bytes = read_response_bytes(resp.into_body()).await;
        (status, resp_ct, bytes)
    }

    async fn post_json(&self, target: &str, payload: &Value) -> (StatusCode, String, Bytes) {
        self.send(
            Method::POST,
            target,
            &payload.to_string(),
            "application/json",
        )
        .await
    }

    async fn shutdown(mut self) {
        if let Some(handle) = self.handle.take() {
            handle.shutdown_and_wait().await.expect("shutdown");
        }
    }
}

async fn seed_logs(node: &Node) {
    let (status, _, body) = node
        .send(
            Method::PUT,
            "/logs",
            r#"{"mappings":{"properties":{"host":{"type":"keyword"},"status":{"type":"long"},"latency":{"type":"long"}}}}"#,
            "application/json",
        )
        .await;
    assert_eq!(
        status,
        StatusCode::OK,
        "create logs failed: {}",
        String::from_utf8_lossy(&body)
    );

    let bulk = concat!(
        "{\"index\":{\"_index\":\"logs\",\"_id\":\"1\"}}\n",
        "{\"host\":\"=SUM(A1)\",\"status\":200,\"latency\":12}\n",
        "{\"index\":{\"_index\":\"logs\",\"_id\":\"2\"}}\n",
        "{\"host\":\"web-1\",\"status\":201,\"latency\":24}\n",
        "{\"index\":{\"_index\":\"logs\",\"_id\":\"3\"}}\n",
        "{\"host\":\"web-2\",\"status\":404,\"latency\":5}\n",
        "{\"index\":{\"_index\":\"logs\",\"_id\":\"4\"}}\n",
        "{\"host\":\"web-3\",\"status\":500,\"latency\":80}\n",
        "{\"index\":{\"_index\":\"logs\",\"_id\":\"5\"}}\n",
        "{\"host\":\"web-4\",\"status\":200,\"latency\":15}\n"
    );
    let (status, _, body) = node
        .send(Method::POST, "/_bulk", bulk, "application/x-ndjson")
        .await;
    assert_eq!(
        status,
        StatusCode::OK,
        "bulk failed: {}",
        String::from_utf8_lossy(&body)
    );

    let (status, _, _) = node
        .send(Method::POST, "/logs/_refresh", "", "application/json")
        .await;
    assert_eq!(status, StatusCode::OK);
}

#[tokio::test]
async fn sql_jdbc_cursor_pagination_and_close() {
    assert_eq!(SQL_PPL_QUERY_ROUTE_COUNT, 25);
    let node = Node::start().await;
    seed_logs(&node).await;

    // Page 1 with fetch_size = 2
    let (status, ct, bytes) = node
        .post_json(
            "/_plugins/_sql?format=jdbc",
            &json!({
                "query": "SELECT host, status FROM logs ORDER BY status ASC",
                "fetch_size": 2
            }),
        )
        .await;
    assert_eq!(
        status,
        StatusCode::OK,
        "{}",
        String::from_utf8_lossy(&bytes)
    );
    assert!(ct.starts_with("application/json"));
    let p1: Value = serde_json::from_slice(&bytes).expect("json");
    assert_eq!(p1["status"], 200);
    // OpenSearch 3.10.1 reports the page row count in `total` for cursor-paginated responses.
    assert_eq!(p1["total"], 2);
    assert_eq!(p1["size"], 2);
    assert_eq!(p1["schema"].as_array().expect("schema").len(), 2);
    let cursor1 = p1["cursor"].as_str().expect("cursor").to_owned();

    // Page 2
    let (status, _, bytes) = node
        .post_json("/_plugins/_sql?format=jdbc", &json!({ "cursor": cursor1 }))
        .await;
    assert_eq!(status, StatusCode::OK);
    let p2: Value = serde_json::from_slice(&bytes).expect("json");
    assert_eq!(p2["size"], 2);
    let cursor2 = p2["cursor"].as_str().expect("cursor2").to_owned();

    // Close cursor early
    let (status, _, bytes) = node
        .post_json("/_plugins/_sql/_close", &json!({ "cursor": cursor2 }))
        .await;
    assert_eq!(status, StatusCode::OK);
    let close_resp: Value = serde_json::from_slice(&bytes).expect("json");
    assert_eq!(close_resp["succeeded"], true);

    // Closed cursor must return 400
    let (status, _, _) = node
        .post_json("/_plugins/_sql?format=jdbc", &json!({ "cursor": cursor2 }))
        .await;
    assert_eq!(status, StatusCode::BAD_REQUEST);

    node.shutdown().await;
}

#[tokio::test]
async fn sql_multi_formats_csv_sanitization_json_raw_yaml() {
    let node = Node::start().await;
    seed_logs(&node).await;

    let q = json!({ "query": "SELECT host, status FROM logs ORDER BY status ASC" });

    // CSV with sanitize=true (default)
    let (status, ct, bytes) = node
        .post_json("/_plugins/_sql?format=csv&sanitize=true", &q)
        .await;
    assert_eq!(
        status,
        StatusCode::OK,
        "{}",
        String::from_utf8_lossy(&bytes)
    );
    assert!(ct.starts_with("text/csv"));
    let csv = String::from_utf8_lossy(&bytes);
    assert!(csv.starts_with("host,status\n"), "csv={csv}");
    assert!(
        csv.contains("'=SUM(A1),200"),
        "expected sanitized cell in {csv}"
    );

    // JSON
    let (status, ct, bytes) = node.post_json("/_plugins/_sql?format=json", &q).await;
    assert_eq!(status, StatusCode::OK);
    assert!(ct.starts_with("application/json"));
    let j: Value = serde_json::from_slice(&bytes).expect("json");
    assert_eq!(j["total"], 5);

    // RAW
    let (status, ct, bytes) = node.post_json("/_plugins/_sql?format=raw", &q).await;
    assert_eq!(status, StatusCode::OK);
    assert!(ct.starts_with("text/plain"));
    let raw = String::from_utf8_lossy(&bytes);
    assert!(raw.starts_with("host|status\n"), "raw={raw}");

    // YAML
    let (status, ct, bytes) = node.post_json("/_plugins/_sql?format=yaml", &q).await;
    assert_eq!(status, StatusCode::OK);
    assert!(ct.starts_with("text/yaml"));
    let yaml = String::from_utf8_lossy(&bytes);
    assert!(
        yaml.contains("schema:") && yaml.contains("total: 5"),
        "yaml={yaml}"
    );

    node.shutdown().await;
}

#[tokio::test]
async fn sql_and_ppl_explain_and_multistage_ppl() {
    let node = Node::start().await;
    seed_logs(&node).await;

    // SQL _explain
    let (status, _, bytes) = node
        .post_json(
            "/_plugins/_sql/_explain",
            &json!({ "query": "SELECT host, status FROM logs WHERE status >= 200" }),
        )
        .await;
    assert_eq!(
        status,
        StatusCode::OK,
        "{}",
        String::from_utf8_lossy(&bytes)
    );
    let sql_exp: Value = serde_json::from_slice(&bytes).expect("json");
    assert!(sql_exp["root"]["name"].is_string());

    // PPL _explain
    let (status, _, bytes) = node
        .post_json(
            "/_plugins/_ppl/_explain",
            &json!({ "query": "source=logs | where status >= 200 | fields host, status | sort - status | head 3" }),
        )
        .await;
    assert_eq!(
        status,
        StatusCode::OK,
        "{}",
        String::from_utf8_lossy(&bytes)
    );
    let ppl_exp: Value = serde_json::from_slice(&bytes).expect("json");
    assert!(ppl_exp["root"]["name"].is_string());

    // Multi-stage PPL execution
    let (status, _, bytes) = node
        .post_json(
            "/_plugins/_ppl",
            &json!({ "query": "source=logs | where status >= 200 | fields host, status | sort - status | head 3" }),
        )
        .await;
    assert_eq!(
        status,
        StatusCode::OK,
        "{}",
        String::from_utf8_lossy(&bytes)
    );
    let ppl_res: Value = serde_json::from_slice(&bytes).expect("json");
    assert_eq!(ppl_res["size"], 3);
    assert_eq!(ppl_res["datarows"][0][1], 500);

    // Active /_plugins stats routes return 200; legacy /_opendistro/_sql & /_opendistro/_ppl
    // routes were removed in OpenSearch 3.10.1 and return 400 "no handler found".
    for path in ["/_plugins/_sql/stats", "/_plugins/_ppl/stats"] {
        let (st, _, b) = node.send(Method::GET, path, "", "application/json").await;
        assert_eq!(
            st,
            StatusCode::OK,
            "path {path} failed: {}",
            String::from_utf8_lossy(&b)
        );
    }
    for (method, path, payload) in [
        (
            Method::POST,
            "/_opendistro/_sql",
            r#"{"query":"SELECT host FROM logs"}"#,
        ),
        (
            Method::POST,
            "/_opendistro/_sql/_explain",
            r#"{"query":"SELECT host FROM logs"}"#,
        ),
        (Method::GET, "/_opendistro/_sql/stats", ""),
        (
            Method::POST,
            "/_opendistro/_ppl",
            r#"{"query":"source=logs | head 2"}"#,
        ),
        (Method::GET, "/_opendistro/_ppl/stats", ""),
    ] {
        let (st, _, b) = node.send(method, path, payload, "application/json").await;
        assert_eq!(
            st,
            StatusCode::BAD_REQUEST,
            "legacy path {path} expected 400: {}",
            String::from_utf8_lossy(&b)
        );
        let body_str = String::from_utf8_lossy(&b);
        assert!(
            body_str.contains("no handler found for uri"),
            "legacy path {path} unexpected body: {body_str}"
        );
    }

    let (st, _, b) = node
        .send(
            Method::PUT,
            "/_plugins/_sql/settings",
            r#"{"persistent":{"plugins.query.size_limit":500}}"#,
            "application/json",
        )
        .await;
    assert_eq!(st, StatusCode::OK, "{}", String::from_utf8_lossy(&b));
    let s: Value = serde_json::from_slice(&b).expect("json");
    assert_eq!(s["settings"]["plugins.query.size_limit"], 500);

    let (st, _, _) = node
        .send(
            Method::PUT,
            "/_plugins/_ppl/settings",
            r#"{"persistent":{"plugins.ppl.enabled":true}}"#,
            "application/json",
        )
        .await;
    assert_eq!(st, StatusCode::OK);

    node.shutdown().await;
}

#[tokio::test]
async fn query_datasources_crud_5_ops() {
    let node = Node::start().await;

    // 1. POST create
    let (status, _, bytes) = node
        .post_json(
            "/_plugins/_query/_datasources",
            &json!({
                "name": "prom_prod",
                "connector": "PROMETHEUS",
                "description": "Prod metrics",
                "properties": { "prometheus.uri": "http://localhost:9090" }
            }),
        )
        .await;
    assert_eq!(
        status,
        StatusCode::CREATED,
        "{}",
        String::from_utf8_lossy(&bytes)
    );

    // 2. GET list
    let (status, _, bytes) = node
        .send(
            Method::GET,
            "/_plugins/_query/_datasources",
            "",
            "application/json",
        )
        .await;
    assert_eq!(status, StatusCode::OK);
    let list: Value = serde_json::from_slice(&bytes).expect("json");
    assert_eq!(list.as_array().expect("arr").len(), 1);

    // 3. GET /{name}
    let (status, _, bytes) = node
        .send(
            Method::GET,
            "/_plugins/_query/_datasources/prom_prod",
            "",
            "application/json",
        )
        .await;
    assert_eq!(status, StatusCode::OK);
    let got: Value = serde_json::from_slice(&bytes).expect("json");
    assert_eq!(got["connector"], "PROMETHEUS");

    // 4. PUT update
    let (status, _, bytes) = node
        .send(
            Method::PUT,
            "/_plugins/_query/_datasources",
            &json!({
                "name": "prom_prod",
                "connector": "PROMETHEUS",
                "description": "Updated prod metrics",
                "status": "DISABLED",
                "properties": { "prometheus.uri": "http://localhost:9091" }
            })
            .to_string(),
            "application/json",
        )
        .await;
    assert_eq!(
        status,
        StatusCode::OK,
        "{}",
        String::from_utf8_lossy(&bytes)
    );

    let (status, _, bytes) = node
        .send(
            Method::GET,
            "/_plugins/_query/_datasources/prom_prod",
            "",
            "application/json",
        )
        .await;
    assert_eq!(status, StatusCode::OK);
    let updated: Value = serde_json::from_slice(&bytes).expect("json");
    assert_eq!(updated["status"], "DISABLED");

    // 5. DELETE /{name}
    let (status, _, _) = node
        .send(
            Method::DELETE,
            "/_plugins/_query/_datasources/prom_prod",
            "",
            "application/json",
        )
        .await;
    assert_eq!(status, StatusCode::OK);

    let (status, _, _) = node
        .send(
            Method::GET,
            "/_plugins/_query/_datasources/prom_prod",
            "",
            "application/json",
        )
        .await;
    assert_eq!(status, StatusCode::NOT_FOUND);

    node.shutdown().await;
}
