//! Integration tests:
//! - `GET /` & `HEAD /` OpenSearch 3.10.1 (`Lucene 10.6.0`) handshake + `X-Quorix-Version`
//! - Streaming `gzip` / `x-gzip` / `deflate` / `zstd` request/response round-trips over HTTP/1.1 & HTTP/2
//! - Decompression-bomb rejection (`413` & `429`) with zero breaker leaks
//! - `filter_path`, `pretty`, `human`, `error_trace`, `X-Opaque-Id`, and CORS `OPTIONS` preflight
//! - `GET`-body, `?source=` / `source_content_type`, and strict `406 Content-Type` enforcement

#![deny(unsafe_code)]

use std::collections::BTreeSet;
use std::io::Read;
use std::net::{IpAddr, Ipv4Addr, SocketAddr};
use std::pin::pin;
use std::sync::Arc;
use std::time::Duration;

use flate2::read::{MultiGzDecoder, ZlibDecoder};
use hyper::body::{Body, Bytes, Incoming};
use hyper::header::{
    ACCEPT_ENCODING, ACCESS_CONTROL_ALLOW_CREDENTIALS, ACCESS_CONTROL_ALLOW_HEADERS,
    ACCESS_CONTROL_ALLOW_METHODS, ACCESS_CONTROL_ALLOW_ORIGIN, ACCESS_CONTROL_MAX_AGE,
    CONTENT_ENCODING, CONTENT_LENGTH, CONTENT_TYPE, HeaderValue, ORIGIN, VARY,
};
use hyper::{HeaderMap, Method, Request, Response, StatusCode, Version};
use hyper_util::rt::{TokioExecutor, TokioIo};
use quorix_common::{
    BoxFuture, BreakerKind, BreakerLimits, CircuitBreakerRegistry, OpenSearchErrorEnvelope,
    QuorixError,
};
use quorix_http::{
    ContentEncoding, CorsConfig, FullBytesBody, HttpHandler, HttpRequestContext, HttpServerConfig,
    NodeHandshakeInfo, QUORIX_CRATE_VERSION, QUORIX_VERSION_HEADER, QuorixHttpServer,
    RootInfoHandler, ServerHandle, X_OPAQUE_ID_HEADER, compress_response_body, error_response,
    json_response,
};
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

fn exact_breakers(parent: u64, in_flight: u64) -> CircuitBreakerRegistry {
    CircuitBreakerRegistry::with_batch_size(
        BreakerLimits {
            parent,
            request: parent,
            in_flight_requests: in_flight,
            fielddata: parent,
            knn: parent,
            script: parent,
        },
        0,
    )
}

fn loopback_config(max_content_length: u64) -> HttpServerConfig {
    HttpServerConfig::default()
        .with_bind_addr(SocketAddr::new(IpAddr::V4(Ipv4Addr::LOCALHOST), 0))
        .with_max_content_length(max_content_length)
        .with_header_read_timeout(Duration::from_secs(5))
}

async fn send_h1<B>(addr: SocketAddr, req: Request<B>) -> (StatusCode, HeaderMap, Bytes)
where
    B: Body<Data = Bytes> + Send + 'static,
    B::Error: Into<Box<dyn std::error::Error + Send + Sync>>,
{
    let stream = TcpStream::connect(addr).await.expect("connect h1");
    let (mut sender, conn) = hyper::client::conn::http1::handshake(TokioIo::new(stream))
        .await
        .expect("h1 handshake");
    let conn_task = tokio::spawn(async move {
        let _ = conn.await;
    });
    let resp = sender.send_request(req).await.expect("h1 response");
    let status = resp.status();
    let headers = resp.headers().clone();
    let body = read_response_bytes(resp.into_body()).await;
    drop(sender);
    let _ = conn_task.await;
    (status, headers, body)
}

async fn send_h2<B>(addr: SocketAddr, req: Request<B>) -> (StatusCode, HeaderMap, Version, Bytes)
where
    B: Body<Data = Bytes> + Send + Unpin + 'static,
    B::Error: Into<Box<dyn std::error::Error + Send + Sync>>,
{
    let stream = TcpStream::connect(addr).await.expect("connect h2");
    let (mut sender, conn) =
        hyper::client::conn::http2::handshake(TokioExecutor::new(), TokioIo::new(stream))
            .await
            .expect("h2 handshake");
    let conn_task = tokio::spawn(async move {
        let _ = conn.await;
    });
    let resp = sender.send_request(req).await.expect("h2 response");
    let status = resp.status();
    let headers = resp.headers().clone();
    let version = resp.version();
    let body = read_response_bytes(resp.into_body()).await;
    drop(sender);
    let _ = conn_task.await;
    (status, headers, version, body)
}

fn decompress_client_body(headers: &HeaderMap, body: &[u8]) -> Vec<u8> {
    match headers.get(CONTENT_ENCODING).and_then(|v| v.to_str().ok()) {
        None | Some("identity") => body.to_vec(),
        Some("gzip") => {
            let mut dec = MultiGzDecoder::new(body);
            let mut out = Vec::new();
            dec.read_to_end(&mut out).expect("gunzip");
            out
        }
        Some("deflate") => {
            let mut dec = ZlibDecoder::new(body);
            let mut out = Vec::new();
            dec.read_to_end(&mut out).expect("inflate");
            out
        }
        Some("zstd") => zstd::stream::decode_all(body).expect("unzstd"),
        Some(other) => panic!("unexpected Content-Encoding: {other}"),
    }
}

struct InspectHandler;

impl HttpHandler for InspectHandler {
    fn handle(&self, ctx: HttpRequestContext) -> BoxFuture<'_, Response<FullBytesBody>> {
        Box::pin(async move {
            if ctx.uri.path() == "/_cluster/health"
                && ctx.query.extra_param("wait_for_events") == Some("fail")
            {
                return error_response(&QuorixError::IllegalArgument {
                    reason: "simulated query failure".to_owned(),
                });
            }

            if ctx.matched.route.path_template == "/{index}/_search"
                || ctx.matched.route.path_template == "/_search"
            {
                let effective_text = String::from_utf8_lossy(&ctx.effective_body).into_owned();
                let payload = serde_json::json!({
                    "method": ctx.method.as_str(),
                    "human": ctx.query.human,
                    "effective_body": effective_text,
                    "content_encoding": ctx.content_encoding.as_str(),
                    "content_type": ctx.content_type.map(|ct| ct.as_str()),
                    "opaque_id": ctx.query.opaque_id,
                    "hits": {
                        "total": { "value": 2, "relation": "eq" },
                        "hits": [
                            { "_id": "1", "_score": 1.5, "_source": { "title": "alpha" } },
                            { "_id": "2", "_score": 0.9, "_source": { "title": "beta" } }
                        ]
                    },
                    "version": {
                        "number": "3.10.1",
                        "lucene_version": "10.6.0"
                    }
                });
                let bytes = serde_json::to_vec(&payload).expect("serialize");
                return json_response(StatusCode::OK, bytes);
            }

            let payload = serde_json::json!({
                "ok": true,
                "body_len": ctx.body.len(),
                "effective_body_len": ctx.effective_body.len(),
                "content_encoding": ctx.content_encoding.as_str(),
                "content_type": ctx.content_type.map(|ct| ct.as_str()),
                "body_text": String::from_utf8_lossy(&ctx.effective_body).into_owned(),
            });
            json_response(
                StatusCode::OK,
                serde_json::to_vec(&payload).expect("serialize"),
            )
        })
    }
}

async fn start_default_server(config: HttpServerConfig) -> ServerHandle {
    let breakers = exact_breakers(4 * 1024 * 1024, 4 * 1024 * 1024);
    let server = QuorixHttpServer::bind(config, breakers)
        .await
        .expect("bind");
    server.start_default()
}

async fn start_inspect_server(
    config: HttpServerConfig,
    breakers: CircuitBreakerRegistry,
) -> ServerHandle {
    let info = config.handshake.clone();
    let server = QuorixHttpServer::bind(config, breakers)
        .await
        .expect("bind");
    server.start(Arc::new(RootInfoHandler::with_fallback(
        info,
        InspectHandler,
    )))
}

// ---------------------------------------------------------------------------
// 1. GET / and HEAD / OpenSearch 3.10.1 (Lucene 10.6.0) handshake
// ---------------------------------------------------------------------------

#[tokio::test]
async fn root_handshake_get_and_head_match_opensearch_3_10_1_parity() {
    let handshake = NodeHandshakeInfo::default()
        .with_node_name("quorix-node-a")
        .with_cluster_name("quorix-test")
        .with_cluster_uuid("11111111-2222-3333-4444-555555555555")
        .with_build_hash("abcdef0123456789")
        .with_build_date("2026-12-18T20:00:00.000000Z");

    let config = loopback_config(1024 * 1024)
        .with_handshake(handshake)
        .with_quorix_version("0.1.0-test");
    let server = start_default_server(config).await;
    let addr = server.local_addr();

    let (status, headers, body) = send_h1(
        addr,
        Request::builder()
            .method(Method::GET)
            .uri("/")
            .header("host", "localhost")
            .body(FullBytesBody::empty())
            .expect("req"),
    )
    .await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(
        headers.get(CONTENT_TYPE).and_then(|v| v.to_str().ok()),
        Some("application/json; charset=UTF-8")
    );
    assert_eq!(
        headers
            .get(QUORIX_VERSION_HEADER)
            .and_then(|v| v.to_str().ok()),
        Some("0.1.0-test")
    );

    let json: serde_json::Value = serde_json::from_slice(&body).expect("json");
    let top_keys: BTreeSet<&str> = json
        .as_object()
        .expect("object")
        .keys()
        .map(String::as_str)
        .collect();
    assert_eq!(
        top_keys,
        BTreeSet::from(["name", "cluster_name", "cluster_uuid", "version", "tagline"])
    );

    let ver = json["version"].as_object().expect("version obj");
    let ver_keys: BTreeSet<&str> = ver.keys().map(String::as_str).collect();
    assert_eq!(
        ver_keys,
        BTreeSet::from([
            "distribution",
            "number",
            "build_type",
            "build_hash",
            "build_date",
            "build_snapshot",
            "lucene_version",
            "minimum_wire_compatibility_version",
            "minimum_index_compatibility_version",
        ])
    );

    assert_eq!(json["name"], "quorix-node-a");
    assert_eq!(json["cluster_name"], "quorix-test");
    assert_eq!(json["cluster_uuid"], "11111111-2222-3333-4444-555555555555");
    assert_eq!(ver["distribution"], "opensearch");
    assert_eq!(ver["number"], "3.10.1");
    assert_eq!(ver["build_type"], "tar");
    assert_eq!(ver["build_hash"], "abcdef0123456789");
    assert_eq!(ver["build_date"], "2026-12-18T20:00:00.000000Z");
    assert_eq!(ver["build_snapshot"], false);
    assert_eq!(ver["lucene_version"], "10.6.0");
    assert_eq!(ver["minimum_wire_compatibility_version"], "2.19.0");
    assert_eq!(ver["minimum_index_compatibility_version"], "2.0.0");
    assert_eq!(
        json["tagline"],
        "The OpenSearch Project: https://opensearch.org/"
    );

    // HEAD / returns 200 with empty body + headers (including X-Quorix-Version).
    let (status, headers, body) = send_h1(
        addr,
        Request::builder()
            .method(Method::HEAD)
            .uri("/")
            .header("host", "localhost")
            .header(ACCEPT_ENCODING, "gzip")
            .body(FullBytesBody::empty())
            .expect("head req"),
    )
    .await;
    assert_eq!(status, StatusCode::OK);
    assert!(body.is_empty());
    assert_eq!(
        headers
            .get(QUORIX_VERSION_HEADER)
            .and_then(|v| v.to_str().ok()),
        Some("0.1.0-test")
    );
    assert!(headers.get(CONTENT_ENCODING).is_none());

    // Default fallback returns 404 with X-Quorix-Version header.
    let (status, headers, body) = send_h1(
        addr,
        Request::builder()
            .method(Method::GET)
            .uri("/_cluster/health")
            .header("host", "localhost")
            .body(FullBytesBody::empty())
            .expect("404 req"),
    )
    .await;
    assert_eq!(status, StatusCode::NOT_FOUND);
    assert_eq!(
        headers
            .get(QUORIX_VERSION_HEADER)
            .and_then(|v| v.to_str().ok()),
        Some("0.1.0-test")
    );
    let env: OpenSearchErrorEnvelope = serde_json::from_slice(&body).expect("404 env");
    assert_eq!(env.error.error_type, "resource_not_found_exception");

    server.shutdown_and_wait().await.expect("shutdown");
}

// ---------------------------------------------------------------------------
// 2. Streaming gzip / x-gzip / deflate / zstd + decompression bomb protection
// ---------------------------------------------------------------------------

#[tokio::test]
async fn compression_round_trips_over_http1_and_http2_plus_bomb_rejections() {
    let limit = 64 * 1024u64;
    let breakers = exact_breakers(1024 * 1024, 1024 * 1024);
    let server = start_inspect_server(loopback_config(limit), breakers.clone()).await;
    let addr = server.local_addr();

    let payload = format!(
        r#"{{"query":{{"match":{{"msg":"{}"}}}}}}"#,
        "quorix ".repeat(200)
    );

    // HTTP/1.1 round-trips for gzip, x-gzip, deflate, zstd.
    for (req_hdr, enc, accept) in [
        ("gzip", ContentEncoding::Gzip, "gzip"),
        ("x-gzip", ContentEncoding::Gzip, "deflate;q=0.4, zstd;q=0.9"),
        ("deflate", ContentEncoding::Deflate, "deflate"),
        ("zstd", ContentEncoding::Zstd, "zstd"),
    ] {
        let compressed = compress_response_body(enc, payload.as_bytes()).expect("compress req");
        let (status, headers, body) = send_h1(
            addr,
            Request::builder()
                .method(Method::POST)
                .uri("/logs/_search")
                .header("host", "localhost")
                .header(CONTENT_TYPE, "application/json")
                .header(CONTENT_ENCODING, req_hdr)
                .header(CONTENT_LENGTH, compressed.len())
                .header(ACCEPT_ENCODING, accept)
                .body(FullBytesBody::new(compressed))
                .expect("req"),
        )
        .await;
        assert_eq!(status, StatusCode::OK, "req_hdr={req_hdr}");
        let expected_resp_enc = if accept.contains("zstd") {
            "zstd"
        } else if accept == "deflate" {
            "deflate"
        } else {
            "gzip"
        };
        assert_eq!(
            headers.get(CONTENT_ENCODING).and_then(|v| v.to_str().ok()),
            Some(expected_resp_enc)
        );
        let vary = headers
            .get(VARY)
            .and_then(|v| v.to_str().ok())
            .expect("Vary header");
        assert!(vary.to_ascii_lowercase().contains("accept-encoding"));
        assert_eq!(
            headers
                .get(QUORIX_VERSION_HEADER)
                .and_then(|v| v.to_str().ok()),
            Some(QUORIX_CRATE_VERSION)
        );

        let plain = decompress_client_body(&headers, &body);
        let json: serde_json::Value = serde_json::from_slice(&plain).expect("json");
        assert_eq!(json["effective_body"], payload);
        assert_eq!(json["content_encoding"], enc.as_str());
    }

    // HTTP/2 (h2c) zstd request + gzip response round-trip respecting client order / quality.
    let zstd_body =
        compress_response_body(ContentEncoding::Zstd, payload.as_bytes()).expect("zstd req");
    let (status, headers, h2_ver, body) = send_h2(
        addr,
        Request::builder()
            .method(Method::POST)
            .uri("/logs/_search")
            .header(CONTENT_TYPE, "application/json")
            .header(CONTENT_ENCODING, "zstd")
            .header(ACCEPT_ENCODING, "gzip;q=0.9, zstd;q=0.5")
            .body(FullBytesBody::new(zstd_body))
            .expect("h2 req"),
    )
    .await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(h2_ver, Version::HTTP_2);
    assert_eq!(
        headers.get(CONTENT_ENCODING).and_then(|v| v.to_str().ok()),
        Some("gzip")
    );
    let plain = decompress_client_body(&headers, &body);
    let json: serde_json::Value = serde_json::from_slice(&plain).expect("json");
    assert_eq!(json["effective_body"], payload);
    assert_eq!(json["content_encoding"], "zstd");

    // Corrupt compressed payload -> 400 parsing_exception.
    let (status, _, body) = send_h1(
        addr,
        Request::builder()
            .method(Method::POST)
            .uri("/logs/_search")
            .header("host", "localhost")
            .header(CONTENT_TYPE, "application/json")
            .header(CONTENT_ENCODING, "gzip")
            .body(FullBytesBody::from_static(b"corrupt-gzip-payload"))
            .expect("bad gzip"),
    )
    .await;
    assert_eq!(status, StatusCode::BAD_REQUEST);
    let env: OpenSearchErrorEnvelope = serde_json::from_slice(&body).expect("400 env");
    assert_eq!(env.error.error_type, "parsing_exception");

    // Unsupported encoding -> 415.
    let (status, _, body) = send_h1(
        addr,
        Request::builder()
            .method(Method::POST)
            .uri("/logs/_search")
            .header("host", "localhost")
            .header(CONTENT_TYPE, "application/json")
            .header(CONTENT_ENCODING, "br")
            .body(FullBytesBody::from_static(b"{}"))
            .expect("unsupported enc"),
    )
    .await;
    assert_eq!(status, StatusCode::UNSUPPORTED_MEDIA_TYPE);
    let env: OpenSearchErrorEnvelope = serde_json::from_slice(&body).expect("415 env");
    assert_eq!(env.status, 415);

    // Decompression bomb exceeding max_content_length -> 413 too_long_frame_exception.
    let bomb = format!(r#"{{"pad":"{}"}}"#, "A".repeat(128 * 1024));
    for enc in [
        ContentEncoding::Gzip,
        ContentEncoding::Deflate,
        ContentEncoding::Zstd,
    ] {
        let compressed = compress_response_body(enc, bomb.as_bytes()).expect("compress bomb");
        assert!(compressed.len() < 4096);
        let (status, _, body) = send_h1(
            addr,
            Request::builder()
                .method(Method::POST)
                .uri("/logs/_search")
                .header("host", "localhost")
                .header(CONTENT_TYPE, "application/json")
                .header(CONTENT_ENCODING, enc.as_str())
                .header(CONTENT_LENGTH, compressed.len())
                .body(FullBytesBody::new(compressed))
                .expect("bomb req"),
        )
        .await;
        assert_eq!(status, StatusCode::PAYLOAD_TOO_LARGE, "enc={enc}");
        let env: OpenSearchErrorEnvelope = serde_json::from_slice(&body).expect("413 env");
        assert_eq!(env.error.error_type, "too_long_frame_exception");
        assert_eq!(breakers.estimated_bytes(BreakerKind::InFlightRequests), 0);
        assert_eq!(breakers.estimated_bytes(BreakerKind::Parent), 0);
    }

    server.shutdown_and_wait().await.expect("shutdown");

    // Decompression bomb tripping circuit breaker -> 429 circuit_breaking_exception with 0 leak.
    let tight_breakers = exact_breakers(1024 * 1024, 24 * 1024);
    let tight_server =
        start_inspect_server(loopback_config(512 * 1024), tight_breakers.clone()).await;
    let tight_addr = tight_server.local_addr();
    let compressed_bomb =
        compress_response_body(ContentEncoding::Zstd, bomb.as_bytes()).expect("zstd bomb");
    let (status, _, body) = send_h1(
        tight_addr,
        Request::builder()
            .method(Method::POST)
            .uri("/logs/_search")
            .header("host", "localhost")
            .header(CONTENT_TYPE, "application/json")
            .header(CONTENT_ENCODING, "zstd")
            .header(CONTENT_LENGTH, compressed_bomb.len())
            .body(FullBytesBody::new(compressed_bomb))
            .expect("tight bomb req"),
    )
    .await;
    assert_eq!(status, StatusCode::TOO_MANY_REQUESTS);
    let env: OpenSearchErrorEnvelope = serde_json::from_slice(&body).expect("429 env");
    assert_eq!(env.error.error_type, "circuit_breaking_exception");
    assert_eq!(
        tight_breakers.estimated_bytes(BreakerKind::InFlightRequests),
        0
    );
    assert_eq!(tight_breakers.estimated_bytes(BreakerKind::Parent), 0);

    tight_server.shutdown_and_wait().await.expect("shutdown");
}

// ---------------------------------------------------------------------------
// 3. filter_path, pretty, human, error_trace, X-Opaque-Id, and CORS
// ---------------------------------------------------------------------------

#[tokio::test]
async fn global_params_filter_path_pretty_error_trace_opaque_id_and_cors() {
    let cors = CorsConfig::with_origins(vec!["https://dashboard.local".to_owned()])
        .with_allow_credentials(true);
    let config = loopback_config(1024 * 1024).with_cors(cors);
    let server = start_inspect_server(config, exact_breakers(1024 * 1024, 1024 * 1024)).await;
    let addr = server.local_addr();

    // filter_path + bare ?pretty + human=false + X-Opaque-Id echo
    let (status, headers, body) = send_h1(
        addr,
        Request::builder()
            .method(Method::GET)
            .uri("/logs/_search?pretty&human=false&filter_path=hits.hits._id,-hits.hits._source,human,version.*")
            .header("host", "localhost")
            .header(X_OPAQUE_ID_HEADER, "req-opaque-99")
            .header(ORIGIN, "https://dashboard.local")
            .body(FullBytesBody::empty())
            .expect("req"),
    )
    .await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(
        headers
            .get(X_OPAQUE_ID_HEADER)
            .and_then(|v| v.to_str().ok()),
        Some("req-opaque-99")
    );
    assert_eq!(
        headers
            .get(ACCESS_CONTROL_ALLOW_ORIGIN)
            .and_then(|v| v.to_str().ok()),
        Some("https://dashboard.local")
    );
    assert_eq!(
        headers
            .get(ACCESS_CONTROL_ALLOW_CREDENTIALS)
            .and_then(|v| v.to_str().ok()),
        Some("true")
    );
    let text = std::str::from_utf8(&body).expect("utf8");
    assert!(
        text.contains("\n  ") && text.ends_with('\n'),
        "expected pretty JSON: {text}"
    );
    let json: serde_json::Value = serde_json::from_str(text).expect("json");
    assert_eq!(
        json,
        serde_json::json!({
            "human": false,
            "hits": {
                "hits": [
                    { "_id": "1" },
                    { "_id": "2" }
                ]
            },
            "version": {
                "number": "3.10.1",
                "lucene_version": "10.6.0"
            }
        })
    );

    // error_trace=true + pretty=true + X-Opaque-Id echo on error response
    let (status, headers, body) = send_h1(
        addr,
        Request::builder()
            .method(Method::GET)
            .uri("/_cluster/health?wait_for_events=fail&pretty=true&error_trace=true")
            .header("host", "localhost")
            .header(X_OPAQUE_ID_HEADER, "err-opaque-7")
            .body(FullBytesBody::empty())
            .expect("err req"),
    )
    .await;
    assert_eq!(status, StatusCode::BAD_REQUEST);
    assert_eq!(
        headers
            .get(X_OPAQUE_ID_HEADER)
            .and_then(|v| v.to_str().ok()),
        Some("err-opaque-7")
    );
    assert!(headers.get(QUORIX_VERSION_HEADER).is_some());
    let err_text = std::str::from_utf8(&body).expect("utf8");
    assert!(
        err_text.contains("\n  ") && err_text.ends_with('\n'),
        "expected pretty error JSON: {err_text}"
    );
    let err_json: serde_json::Value = serde_json::from_str(err_text).expect("json");
    assert_eq!(err_json["error"]["type"], "illegal_argument_exception");
    assert!(
        err_json["error"]["stack_trace"]
            .as_str()
            .is_some_and(|s| s.contains("simulated query failure"))
    );

    // CORS OPTIONS preflight (allowed origin -> 200)
    let (status, headers, body) = send_h1(
        addr,
        Request::builder()
            .method(Method::OPTIONS)
            .uri("/logs/_search")
            .header("host", "localhost")
            .header(ORIGIN, "https://dashboard.local")
            .header("access-control-request-method", "POST")
            .header(X_OPAQUE_ID_HEADER, "cors-1")
            .body(FullBytesBody::empty())
            .expect("options req"),
    )
    .await;
    assert_eq!(status, StatusCode::OK);
    assert!(body.is_empty());
    assert_eq!(
        headers
            .get(ACCESS_CONTROL_ALLOW_ORIGIN)
            .and_then(|v| v.to_str().ok()),
        Some("https://dashboard.local")
    );
    assert!(headers.get(ACCESS_CONTROL_ALLOW_METHODS).is_some());
    assert!(headers.get(ACCESS_CONTROL_ALLOW_HEADERS).is_some());
    assert!(headers.get(ACCESS_CONTROL_MAX_AGE).is_some());
    assert_eq!(
        headers
            .get(X_OPAQUE_ID_HEADER)
            .and_then(|v| v.to_str().ok()),
        Some("cors-1")
    );

    // CORS OPTIONS preflight (disallowed origin -> 403)
    let (status, _, _) = send_h1(
        addr,
        Request::builder()
            .method(Method::OPTIONS)
            .uri("/logs/_search")
            .header("host", "localhost")
            .header(ORIGIN, "https://evil.local")
            .body(FullBytesBody::empty())
            .expect("bad options"),
    )
    .await;
    assert_eq!(status, StatusCode::FORBIDDEN);

    server.shutdown_and_wait().await.expect("shutdown");
}

// ---------------------------------------------------------------------------
// 4. GET-body, ?source= / source_content_type, and strict 406 Content-Type
// ---------------------------------------------------------------------------

#[tokio::test]
async fn get_body_source_param_and_content_type_contract() {
    let breakers = exact_breakers(1024 * 1024, 1024 * 1024);
    let server = start_inspect_server(loopback_config(1024 * 1024), breakers.clone()).await;
    let addr = server.local_addr();

    let query_json = br#"{"query":{"match_all":{}}}"#;

    // GET with non-empty JSON body and valid Content-Type (with charset) -> 200 OK.
    let (status, _, body) = send_h1(
        addr,
        Request::builder()
            .method(Method::GET)
            .uri("/logs/_search")
            .header("host", "localhost")
            .header(
                CONTENT_TYPE,
                HeaderValue::from_static("application/json; charset=UTF-8"),
            )
            .header(CONTENT_LENGTH, query_json.len())
            .body(FullBytesBody::from_static(query_json))
            .expect("get body req"),
    )
    .await;
    assert_eq!(status, StatusCode::OK);
    let json: serde_json::Value = serde_json::from_slice(&body).expect("json");
    assert_eq!(json["method"], "GET");
    assert_eq!(json["effective_body"], r#"{"query":{"match_all":{}}}"#);
    assert_eq!(json["content_type"], "application/json");

    // Non-empty body with missing Content-Type -> 406 Not Acceptable.
    let (status, _, body) = send_h1(
        addr,
        Request::builder()
            .method(Method::GET)
            .uri("/logs/_search")
            .header("host", "localhost")
            .header(CONTENT_LENGTH, query_json.len())
            .body(FullBytesBody::from_static(query_json))
            .expect("missing ct"),
    )
    .await;
    assert_eq!(status, StatusCode::NOT_ACCEPTABLE);
    let env: OpenSearchErrorEnvelope = serde_json::from_slice(&body).expect("406 env");
    assert_eq!(env.error.error_type, "not_acceptable_exception");

    // Non-empty body with unsupported Content-Type -> 406 Not Acceptable.
    let (status, _, body) = send_h1(
        addr,
        Request::builder()
            .method(Method::POST)
            .uri("/logs/_search")
            .header("host", "localhost")
            .header(CONTENT_TYPE, "text/plain")
            .header(CONTENT_LENGTH, query_json.len())
            .body(FullBytesBody::from_static(query_json))
            .expect("bad ct"),
    )
    .await;
    assert_eq!(status, StatusCode::NOT_ACCEPTABLE);
    let env: OpenSearchErrorEnvelope = serde_json::from_slice(&body).expect("406 env");
    assert_eq!(env.error.error_type, "not_acceptable_exception");

    // ?source= AND non-empty HTTP body -> 400 illegal_argument_exception.
    let (status, _, body) = send_h1(
        addr,
        Request::builder()
            .method(Method::POST)
            .uri("/logs/_search?source=%7B%7D&source_content_type=application%2Fjson")
            .header("host", "localhost")
            .header(CONTENT_TYPE, "application/json")
            .header(CONTENT_LENGTH, query_json.len())
            .body(FullBytesBody::from_static(query_json))
            .expect("both source and body"),
    )
    .await;
    assert_eq!(status, StatusCode::BAD_REQUEST);
    let env: OpenSearchErrorEnvelope = serde_json::from_slice(&body).expect("400 env");
    assert_eq!(env.error.error_type, "illegal_argument_exception");

    // ?source= WITHOUT source_content_type -> 406 not_acceptable_exception.
    let (status, _, body) = send_h1(
        addr,
        Request::builder()
            .method(Method::GET)
            .uri("/logs/_search?source=%7B%22size%22%3A1%7D")
            .header("host", "localhost")
            .body(FullBytesBody::empty())
            .expect("source no sct"),
    )
    .await;
    assert_eq!(status, StatusCode::NOT_ACCEPTABLE);
    let env: OpenSearchErrorEnvelope = serde_json::from_slice(&body).expect("406 env");
    assert_eq!(env.error.error_type, "not_acceptable_exception");

    // ?source= WITH source_content_type=application/json -> 200 OK.
    let (status, _, body) = send_h1(
        addr,
        Request::builder()
            .method(Method::GET)
            .uri("/logs/_search?source=%7B%22size%22%3A1%7D&source_content_type=application%2Fjson")
            .header("host", "localhost")
            .body(FullBytesBody::empty())
            .expect("source ok"),
    )
    .await;
    assert_eq!(status, StatusCode::OK);
    let json: serde_json::Value = serde_json::from_slice(&body).expect("json");
    assert_eq!(json["effective_body"], r#"{"size":1}"#);
    assert_eq!(json["content_type"], "application/json");

    // ?source= WITH bad source_content_type -> 406 Not Acceptable.
    let (status, _, _) = send_h1(
        addr,
        Request::builder()
            .method(Method::GET)
            .uri("/logs/_search?source=%7B%7D&source_content_type=text%2Fplain")
            .header("host", "localhost")
            .body(FullBytesBody::empty())
            .expect("source bad sct"),
    )
    .await;
    assert_eq!(status, StatusCode::NOT_ACCEPTABLE);

    // application/ndjson accepted on POST /_bulk.
    let ndjson = b"{\"index\":{\"_index\":\"logs\"}}\n{\"a\":1}\n";
    let (status, _, body) = send_h1(
        addr,
        Request::builder()
            .method(Method::POST)
            .uri("/_bulk")
            .header("host", "localhost")
            .header(CONTENT_TYPE, "application/ndjson")
            .header(CONTENT_LENGTH, ndjson.len())
            .body(FullBytesBody::from_static(ndjson))
            .expect("ndjson bulk"),
    )
    .await;
    assert_eq!(status, StatusCode::OK);
    let json: serde_json::Value = serde_json::from_slice(&body).expect("json");
    assert_eq!(json["content_type"], "application/x-ndjson");

    assert_eq!(breakers.estimated_bytes(BreakerKind::InFlightRequests), 0);
    assert_eq!(breakers.estimated_bytes(BreakerKind::Parent), 0);
    server.shutdown_and_wait().await.expect("shutdown");
}

#[tokio::test]
async fn unknown_query_parameters_are_rejected_with_suggestions() {
    let breakers = exact_breakers(1024 * 1024, 1024 * 1024);
    let server = start_inspect_server(loopback_config(1024 * 1024), breakers).await;
    let addr = server.local_addr();

    let cases = [
        (
            "/?foo=1",
            "request [/] contains unrecognized parameter: [foo]",
        ),
        (
            "/_cat/indices?foo=1&bar=2",
            "request [/_cat/indices] contains unrecognized parameters: [bar], [foo]",
        ),
        (
            "/_cluster/health?levl=shards",
            "request [/_cluster/health] contains unrecognized parameter: [levl] -> did you mean [level]?",
        ),
        (
            "/_search?preferenc=1&siz=2",
            "request [/_search] contains unrecognized parameters: [preferenc] -> did you mean [preference]?, [siz] -> did you mean [size]?",
        ),
    ];

    for (uri, expected_reason) in cases {
        let (status, _, body) = send_h1(
            addr,
            Request::builder()
                .method(Method::GET)
                .uri(uri)
                .header("host", "localhost")
                .body(FullBytesBody::empty())
                .expect("req"),
        )
        .await;
        assert_eq!(status, StatusCode::BAD_REQUEST, "uri={uri}");
        let json: serde_json::Value = serde_json::from_slice(&body).expect("json");
        assert_eq!(json["error"]["type"], "illegal_argument_exception");
        assert_eq!(json["error"]["reason"], expected_reason, "uri={uri}");
    }

    let (status, _, _) = send_h1(
        addr,
        Request::builder()
            .method(Method::GET)
            .uri("/_cluster/health?level=shards&pretty=true")
            .header("host", "localhost")
            .body(FullBytesBody::empty())
            .expect("valid req"),
    )
    .await;
    assert_eq!(status, StatusCode::OK);

    server.shutdown_and_wait().await.expect("shutdown");
}
