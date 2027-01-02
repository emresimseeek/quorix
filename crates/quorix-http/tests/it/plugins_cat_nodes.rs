//! HTTP integration tests for `GET /_cat/plugins`, `GET /_nodes/plugins`,
//! `GET /_nodes/{node_id}/plugins`, and dynamic `/_plugins/*` dispatch.

#![deny(unsafe_code)]
#![cfg(not(miri))]

use std::net::{IpAddr, Ipv4Addr, SocketAddr};
use std::pin::pin;
use std::sync::Arc;
use std::time::Duration;

use hyper::body::{Body, Bytes, Incoming};
use hyper::{Method, Request, StatusCode};
use hyper_util::rt::TokioIo;
use quorix_common::{
    BoxFuture, BreakerLimits, CircuitBreakerRegistry, QuorixError, SecurityContext,
};
use quorix_http::{
    FullBytesBody, HttpServerConfig, QuorixHttpServer, ServerHandle, SingleNodeEngine,
    UnifiedHttpHandler,
};
use quorix_plugins::{
    PluginKind, PluginMetadata, PluginRequest, PluginResponse, PluginRoute, PluginRouter,
};
use serde_json::Value;
use tokio::net::TcpStream;

struct EchoPlugin;

impl PluginRouter for EchoPlugin {
    fn metadata(&self) -> PluginMetadata {
        PluginMetadata {
            name: "echo".to_owned(),
            component: "quorix-echo-test".to_owned(),
            version: "1.0.0".to_owned(),
            description: "Echo test plugin".to_owned(),
            kind: PluginKind::Wasm,
            feature_flag: None,
            namespaces: vec!["/_plugins/_echo".to_owned()],
            classname: "io.quorix.test.EchoPlugin".to_owned(),
            extended_plugins: vec!["lang-painless".to_owned()],
            has_native_controller: false,
        }
    }

    fn routes(&self) -> Vec<PluginRoute> {
        vec![PluginRoute::new(
            "GET",
            "/_plugins/_echo/{msg}",
            "echo.message",
        )]
    }

    fn handle<'a>(
        &'a self,
        req: PluginRequest,
        _sec: &'a SecurityContext,
    ) -> BoxFuture<'a, Result<PluginResponse, QuorixError>> {
        Box::pin(async move {
            let msg = req.path_params.get("msg").cloned().unwrap_or_default();
            let body = format!("{{\"echo\":\"{msg}\"}}");
            Ok(PluginResponse::json(200, body.into_bytes()))
        })
    }
}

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

async fn send_request(addr: SocketAddr, method: Method, uri: &str) -> (StatusCode, Bytes) {
    let stream = TcpStream::connect(addr).await.expect("connect");
    let io = TokioIo::new(stream);
    let (mut sender, conn) = hyper::client::conn::http1::handshake(io)
        .await
        .expect("handshake");
    tokio::spawn(async move {
        let _ = conn.await;
    });
    let req = Request::builder()
        .method(method)
        .uri(uri)
        .header("host", "localhost")
        .body(FullBytesBody::empty())
        .expect("request");
    let resp = sender.send_request(req).await.expect("send");
    let status = resp.status();
    let body = read_response_bytes(resp.into_body()).await;
    (status, body)
}

async fn spawn_test_server() -> (SocketAddr, ServerHandle, Arc<SingleNodeEngine>) {
    let limit = 256 * 1024 * 1024;
    let breakers = CircuitBreakerRegistry::with_batch_size(
        BreakerLimits {
            parent: limit,
            request: limit,
            in_flight_requests: limit,
            fielddata: limit,
            knn: limit,
            script: limit,
        },
        0,
    );
    let engine = quorix_http::new_engine().expect("engine");
    let config = HttpServerConfig::default()
        .with_bind_addr(SocketAddr::new(IpAddr::V4(Ipv4Addr::LOCALHOST), 0))
        .with_header_read_timeout(Duration::from_secs(5));
    let info = config.handshake.clone();
    let server = QuorixHttpServer::bind(config, breakers)
        .await
        .expect("bind server");
    let addr = server.local_addr();
    let handler = Arc::new(UnifiedHttpHandler::new(Arc::clone(&engine), info));
    let handle = server.start(handler);
    (addr, handle, engine)
}

#[tokio::test]
async fn cat_plugins_text_verbose_and_json() {
    let (addr, handle, engine) = spawn_test_server().await;
    let expected_count = engine.plugin_registry().plugin_count();

    // JSON format with explicit columns.
    let (status, body) = send_request(
        addr,
        Method::GET,
        "/_cat/plugins?format=json&h=name,component,version,description",
    )
    .await;
    assert_eq!(status, StatusCode::OK);
    let json: Value = serde_json::from_slice(&body).expect("valid json");
    let rows = json.as_array().expect("array response");
    assert_eq!(rows.len(), expected_count);
    for row in rows {
        assert!(row.get("name").and_then(Value::as_str).is_some());
        assert!(row.get("component").and_then(Value::as_str).is_some());
        assert!(row.get("version").and_then(Value::as_str).is_some());
        assert!(row.get("description").and_then(Value::as_str).is_some());
    }

    // Text format with ?v header row.
    let (status, body) = send_request(addr, Method::GET, "/_cat/plugins?v").await;
    assert_eq!(status, StatusCode::OK);
    let text = std::str::from_utf8(&body).expect("utf8");
    let mut lines = text.lines();
    let header = lines.next().expect("header line");
    assert!(header.contains("name"), "header missing name: {header}");
    assert!(
        header.contains("component"),
        "header missing component: {header}"
    );
    assert!(
        header.contains("version"),
        "header missing version: {header}"
    );
    assert!(
        !header.contains("description"),
        "description is shown only when asked for: {header}"
    );
    assert_eq!(lines.count(), expected_count);

    handle.shutdown_handle().shutdown();
}

#[tokio::test]
async fn nodes_plugins_and_node_id_plugins_schema() {
    let (addr, handle, engine) = spawn_test_server().await;
    let expected_count = engine.plugin_registry().plugin_count();

    let (status, body) = send_request(addr, Method::GET, "/_nodes/plugins").await;
    assert_eq!(status, StatusCode::OK);
    let json: Value = serde_json::from_slice(&body).expect("valid json");
    let node = json["nodes"]["quorix-node-1"]
        .as_object()
        .expect("node object");
    let plugins = node["plugins"].as_array().expect("plugins array");
    assert_eq!(plugins.len(), expected_count);
    for plugin in plugins {
        assert!(plugin.get("name").and_then(Value::as_str).is_some());
        assert!(plugin.get("version").and_then(Value::as_str).is_some());
        assert_eq!(
            plugin.get("opensearch_version").and_then(Value::as_str),
            Some("3.10.1")
        );
        assert!(plugin.get("description").and_then(Value::as_str).is_some());
        assert!(plugin.get("classname").and_then(Value::as_str).is_some());
        assert!(
            plugin
                .get("extended_plugins")
                .and_then(Value::as_array)
                .is_some()
        );
        assert_eq!(
            plugin.get("has_native_controller").and_then(Value::as_bool),
            Some(false)
        );
    }

    // Node-scoped route.
    let (status, body) = send_request(addr, Method::GET, "/_nodes/quorix-node-1/plugins").await;
    assert_eq!(status, StatusCode::OK);
    let scoped: Value = serde_json::from_slice(&body).expect("valid json");
    assert_eq!(
        scoped["nodes"]["quorix-node-1"]["plugins"]
            .as_array()
            .expect("plugins")
            .len(),
        expected_count
    );

    // Register a dynamic plugin and verify live HTTP dispatch.
    engine.plugin_registry().register(Arc::new(EchoPlugin));
    let (status, body) = send_request(addr, Method::GET, "/_plugins/_echo/hello").await;
    assert_eq!(status, StatusCode::OK);
    let echo: Value = serde_json::from_slice(&body).expect("valid json");
    assert_eq!(echo["echo"], "hello");

    handle.shutdown_handle().shutdown();
}
