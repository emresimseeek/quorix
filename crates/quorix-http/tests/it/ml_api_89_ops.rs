//! End-to-end HTTP integration tests covering all **89** OpenSearch 3.10.1 `_plugins/_ml`
//! OpenAPI operations.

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
use quorix_http::ml_handler::ML_API_OPERATIONS;
use quorix_http::router::{HttpMethod, PriorityDfaRouter};
use quorix_http::{
    FullBytesBody, HttpServerConfig, NodeHandshakeInfo, QuorixHttpServer, ServerHandle,
    SingleNodeEngine, UnifiedHttpHandler,
};
use quorix_plugins::quorix_ml::{AeadAlgorithm, MockKmsProvider, RemoteClientConfig, SsrfPolicy};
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

async fn start_server() -> (ServerHandle, SocketAddr) {
    let engine = SingleNodeEngine::new().expect("single node engine");
    let kms = Arc::new(MockKmsProvider::new("kek-test", AeadAlgorithm::Aes256Gcm).expect("kms"));
    engine.set_ml_kms(kms);
    engine.ml_runtime().set_client_config(RemoteClientConfig {
        ssrf_policy: SsrfPolicy::for_tests_with_patterns(["^https://api\\.openai\\.com/.*$"])
            .expect("ssrf"),
        ..RemoteClientConfig::default()
    });
    let info = NodeHandshakeInfo::default();
    let handler = Arc::new(UnifiedHttpHandler::new(engine, info));
    let config = HttpServerConfig::default()
        .with_bind_addr(SocketAddr::new(IpAddr::V4(Ipv4Addr::LOCALHOST), 0))
        .with_header_read_timeout(Duration::from_secs(5));
    let server = QuorixHttpServer::bind(config, breakers())
        .await
        .expect("bind server");
    let addr = server.local_addr();
    let handle = server.start(handler);
    (handle, addr)
}

async fn send(
    addr: SocketAddr,
    method: Method,
    path: &str,
    body: Option<Value>,
    headers: &[(&str, &str)],
) -> (StatusCode, Value) {
    let stream = TcpStream::connect(addr).await.expect("connect");
    let io = TokioIo::new(stream);
    let (mut sender, conn) = hyper::client::conn::http1::handshake(io)
        .await
        .expect("handshake");
    tokio::spawn(async move {
        let _ = conn.await;
    });

    let bytes = body
        .map(|v| Bytes::from(serde_json::to_vec(&v).expect("serialize")))
        .unwrap_or_default();
    let mut builder = Request::builder().method(method).uri(path);
    if !bytes.is_empty() {
        builder = builder.header(CONTENT_TYPE, HeaderValue::from_static("application/json"));
    }
    for (k, v) in headers {
        builder = builder.header(*k, *v);
    }
    let req = builder.body(FullBytesBody::new(bytes)).expect("request");
    let resp = sender.send_request(req).await.expect("send_request");
    let status = resp.status();
    let raw = read_response_bytes(resp.into_body()).await;
    let json: Value = serde_json::from_slice(&raw).unwrap_or(Value::Null);
    (status, json)
}

#[test]
fn all_89_ml_operations_match_openapi_router() {
    assert_eq!(ML_API_OPERATIONS.len(), 89, "expected exactly 89 ML ops");
    let router = PriorityDfaRouter::new();
    let mut matched_ids = std::collections::BTreeSet::new();

    for &(method_str, template) in ML_API_OPERATIONS {
        let method = match method_str {
            "GET" => HttpMethod::Get,
            "POST" => HttpMethod::Post,
            "PUT" => HttpMethod::Put,
            "DELETE" => HttpMethod::Delete,
            other => panic!("unexpected method {other}"),
        };
        let concrete = template
            .replace("{algorithm_name}", "kmeans")
            .replace("{model_id}", "model-000001")
            .replace("{agent_id}", "agent-000001")
            .replace("{connector_id}", "conn-000001")
            .replace("{memory_id}", "mem-000001")
            .replace("{message_id}", "msg-000001")
            .replace("{memory_container_id}", "mc-000001")
            .replace("{type}", "working")
            .replace("{id}", "am-000001")
            .replace("{model_group_id}", "mg-000001")
            .replace("{chunk_number}", "0")
            .replace("{task_id}", "task-000001")
            .replace("{stat}", "ml_model_count")
            .replace("{tool_name}", "ListIndexTool")
            .replace("{node_id}", "node-1");

        let matched = router.match_route(method, &concrete).unwrap_or_else(|e| {
            panic!("failed to match {method_str} {template} ({concrete}): {e:?}")
        });
        assert!(
            matched.route.operation_id.starts_with("ml."),
            "route {method_str} {template} resolved to non-ml op {}",
            matched.route.operation_id
        );
        matched_ids.insert(matched.route.operation_id);
    }
    assert_eq!(
        matched_ids.len(),
        89,
        "all 89 operation_ids must be distinct"
    );
}

#[tokio::test]
async fn end_to_end_ml_lifecycle_and_rbac_over_http() {
    let (server, addr) = start_server().await;

    // 1. Model Group with restricted RBAC.
    let (st, mg) = send(
        addr,
        Method::POST,
        "/_plugins/_ml/model_groups/_register",
        Some(json!({
            "name": "secure-group",
            "description": "team-ml only",
            "access_mode": "restricted",
            "backend_roles": ["team-ml"]
        })),
        &[
            ("x-quorix-user", "alice"),
            ("x-quorix-backend-roles", "team-ml"),
        ],
    )
    .await;
    assert_eq!(st, StatusCode::OK);
    let mg_id = mg["model_group_id"].as_str().expect("mg_id").to_owned();

    // Unauthorized user gets 403 security_exception.
    let (st_forb, body_forb) = send(
        addr,
        Method::GET,
        &format!("/_plugins/_ml/model_groups/{mg_id}"),
        None,
        &[
            ("x-quorix-user", "eve"),
            ("x-quorix-backend-roles", "team-other"),
        ],
    )
    .await;
    assert_eq!(st_forb, StatusCode::FORBIDDEN);
    assert_eq!(body_forb["error"]["type"], "security_exception");

    // Authorized team member gets 200.
    let (st_ok, _) = send(
        addr,
        Method::GET,
        &format!("/_plugins/_ml/model_groups/{mg_id}"),
        None,
        &[
            ("x-quorix-user", "bob"),
            ("x-quorix-backend-roles", "team-ml"),
        ],
    )
    .await;
    assert_eq!(st_ok, StatusCode::OK);

    // 2. Connector credential redaction.
    let (st, conn) = send(
        addr,
        Method::POST,
        "/_plugins/_ml/connectors/_create",
        Some(json!({
            "name": "remote-llm",
            "protocol": "http",
            "credential": { "api_key": "sk-top-secret-123" },
            "actions": [{
                "action_type": "predict",
                "method": "POST",
                "url": "https://api.openai.com/v1/embeddings",
                "headers": { "Authorization": "Bearer ${credential.api_key}" },
                "request_body": "{\"input\": ${parameters.input}}"
            }]
        })),
        &[],
    )
    .await;
    assert_eq!(st, StatusCode::OK, "connector create failed: {conn}");
    let conn_id = conn["connector_id"].as_str().expect("conn_id").to_owned();

    let (st, conn_get) = send(
        addr,
        Method::GET,
        &format!("/_plugins/_ml/connectors/{conn_id}"),
        None,
        &[],
    )
    .await;
    assert_eq!(st, StatusCode::OK);
    assert!(!conn_get.to_string().contains("sk-top-secret-123"));
    assert!(conn_get.get("encrypted_credentials").is_none());

    // 3. Model register -> chunk -> deploy -> predict -> controller -> task.
    let (st, reg) = send(
        addr,
        Method::POST,
        "/_plugins/_ml/models/_register",
        Some(json!({
            "name": "embed-v1",
            "model_group_id": mg_id,
            "function_name": "TEXT_EMBEDDING",
            "connector_id": conn_id
        })),
        &[],
    )
    .await;
    assert_eq!(st, StatusCode::OK);
    let model_id = reg["model_id"].as_str().expect("model_id").to_owned();
    let task_id = reg["task_id"].as_str().expect("task_id").to_owned();

    let (st, _) = send(
        addr,
        Method::POST,
        &format!("/_plugins/_ml/models/{model_id}/upload_chunk/0"),
        Some(json!({ "chunk": "data" })),
        &[],
    )
    .await;
    assert_eq!(st, StatusCode::OK);

    let (st, _) = send(
        addr,
        Method::POST,
        &format!("/_plugins/_ml/models/{model_id}/_deploy"),
        None,
        &[],
    )
    .await;
    assert_eq!(st, StatusCode::OK);

    let (st, pred) = send(
        addr,
        Method::POST,
        &format!("/_plugins/_ml/models/{model_id}/_predict"),
        Some(json!({ "text_docs": ["hello quorix"] })),
        &[],
    )
    .await;
    assert_eq!(st, StatusCode::BAD_REQUEST);
    assert_eq!(pred["error"]["type"], "illegal_argument_exception");
    let reason = pred["error"]["reason"].as_str().unwrap_or_default();
    assert!(
        reason.contains(&format!(
            "model [{model_id}] cannot be called: this node does not support remote models yet"
        )),
        "unexpected reason: {reason}"
    );

    let (st, _) = send(
        addr,
        Method::POST,
        &format!("/_plugins/_ml/controllers/{model_id}"),
        Some(json!({ "user_rate_limiter": {} })),
        &[],
    )
    .await;
    assert_eq!(st, StatusCode::OK);

    let (st, task) = send(
        addr,
        Method::GET,
        &format!("/_plugins/_ml/tasks/{task_id}"),
        None,
        &[],
    )
    .await;
    assert_eq!(st, StatusCode::OK);
    assert_eq!(task["state"], "COMPLETED");

    // 4. Tools & Agents + traces.
    let (st, tools) = send(addr, Method::GET, "/_plugins/_ml/tools", None, &[]).await;
    assert_eq!(st, StatusCode::OK);
    assert!(!tools.as_array().expect("tools array").is_empty());

    let (st, agent) = send(
        addr,
        Method::POST,
        "/_plugins/_ml/agents/_register",
        Some(json!({
            "name": "rag-agent",
            "type": "flow",
            "tools": [{ "type": "SearchIndexTool", "name": "search_docs" }]
        })),
        &[],
    )
    .await;
    assert_eq!(st, StatusCode::OK);
    let agent_id = agent["agent_id"].as_str().expect("agent_id").to_owned();

    let (st, exec) = send(
        addr,
        Method::POST,
        &format!("/_plugins/_ml/agents/{agent_id}/_execute"),
        Some(json!({ "parameters": { "question": "status" } })),
        &[],
    )
    .await;
    assert_eq!(st, StatusCode::NOT_IMPLEMENTED);
    assert_eq!(exec["error"]["type"], "not_implemented_exception");

    let (st, tool_exec) = send(
        addr,
        Method::POST,
        "/_plugins/_ml/tools/_execute/ListIndexTool",
        Some(json!({ "parameters": {} })),
        &[],
    )
    .await;
    assert_eq!(st, StatusCode::NOT_IMPLEMENTED);
    assert_eq!(tool_exec["error"]["type"], "not_implemented_exception");

    let (st, tp_exec) = send(
        addr,
        Method::POST,
        "/_plugins/_ml/_train_predict/kmeans",
        Some(json!({ "parameters": {} })),
        &[],
    )
    .await;
    assert_eq!(st, StatusCode::NOT_IMPLEMENTED);
    assert_eq!(tp_exec["error"]["type"], "not_implemented_exception");

    // 5. Memory containers & agentic memories + profile + stats.
    let (st, mc) = send(
        addr,
        Method::POST,
        "/_plugins/_ml/memory_containers/_create",
        Some(json!({ "name": "mc-1" })),
        &[],
    )
    .await;
    assert_eq!(st, StatusCode::OK);
    let mc_id = mc["memory_container_id"]
        .as_str()
        .expect("mc_id")
        .to_owned();

    let (st, am) = send(
        addr,
        Method::POST,
        &format!("/_plugins/_ml/memory_containers/{mc_id}/memories"),
        Some(json!({ "memory_type": "working", "data": { "fact": "rust" } })),
        &[],
    )
    .await;
    assert_eq!(st, StatusCode::OK);
    let am_id = am["id"].as_str().expect("am_id").to_owned();

    let (st, _) = send(
        addr,
        Method::GET,
        &format!("/_plugins/_ml/memory_containers/{mc_id}/memories/working/{am_id}"),
        None,
        &[],
    )
    .await;
    assert_eq!(st, StatusCode::OK);

    let (st, stats) = send(addr, Method::GET, "/_plugins/_ml/stats", None, &[]).await;
    assert_eq!(st, StatusCode::OK);
    assert_eq!(stats["ml_model_count"], 1);

    // 6. Undeploy & delete.
    let (st, _) = send(
        addr,
        Method::POST,
        &format!("/_plugins/_ml/models/{model_id}/_undeploy"),
        None,
        &[],
    )
    .await;
    assert_eq!(st, StatusCode::OK);

    let (st, _) = send(
        addr,
        Method::DELETE,
        &format!("/_plugins/_ml/models/{model_id}"),
        None,
        &[],
    )
    .await;
    assert_eq!(st, StatusCode::OK);

    server.shutdown_handle().shutdown();
}
