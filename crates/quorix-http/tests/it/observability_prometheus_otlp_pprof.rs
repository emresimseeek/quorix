//! Integration tests for Prometheus/OpenMetrics exporter, W3C traceparent <-> 25-byte Trace TLV,
//! OTLP/HTTP JSON trace export, and RBAC-protected live CPU/heap profiling.

use std::net::SocketAddr;
use std::sync::{Arc, Mutex};
use std::time::Duration;

use quorix_common::{BreakerLimits, CircuitBreakerRegistry};
use quorix_http::{
    HttpMetrics, HttpServerConfig, NodeHandshakeInfo, ObservabilitySecurityPolicy, OtlpTracer,
    PROMETHEUS_CONTENT_TYPE, QuorixHttpServer, SingleNodeEngine, UnifiedHttpHandler,
    W3C_TRACE_TLV_LEN, W3cTraceTlv,
};
use serde_json::Value;
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::{TcpListener, TcpStream};

fn test_breakers() -> CircuitBreakerRegistry {
    let limit = 64 * 1024 * 1024;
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

async fn send_http(
    addr: SocketAddr,
    method: &str,
    target: &str,
    headers: &[(&str, &str)],
    body: &[u8],
) -> (u16, String, Vec<u8>) {
    let mut stream = TcpStream::connect(addr).await.expect("connect server");
    let mut req = format!("{method} {target} HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n");
    for (k, v) in headers {
        req.push_str(&format!("{k}: {v}\r\n"));
    }
    if !body.is_empty() {
        req.push_str(&format!("Content-Length: {}\r\n", body.len()));
    }
    req.push_str("\r\n");
    stream.write_all(req.as_bytes()).await.expect("write head");
    if !body.is_empty() {
        stream.write_all(body).await.expect("write body");
    }
    stream.flush().await.expect("flush");

    let mut raw = Vec::new();
    stream.read_to_end(&mut raw).await.expect("read response");
    let split = raw
        .windows(4)
        .position(|w| w == b"\r\n\r\n")
        .expect("http header separator");
    let head_str = String::from_utf8_lossy(&raw[..split]).into_owned();
    let status: u16 = head_str
        .lines()
        .next()
        .expect("status line")
        .split_whitespace()
        .nth(1)
        .expect("status code")
        .parse()
        .expect("parse status");
    let resp_body = raw[split + 4..].to_vec();
    (status, head_str, resp_body)
}

fn header_value<'a>(head: &'a str, name: &str) -> Option<&'a str> {
    head.lines().skip(1).find_map(|line| {
        let (k, v) = line.split_once(':')?;
        if k.trim().eq_ignore_ascii_case(name) {
            Some(v.trim())
        } else {
            None
        }
    })
}

#[tokio::test]
async fn prometheus_metrics_exports_live_families_and_openmetrics() {
    let engine = Arc::new(SingleNodeEngine::new().expect("engine"));
    let handshake = NodeHandshakeInfo::default()
        .with_cluster_name("test-cluster")
        .with_node_name("test-node-1");
    let handler = Arc::new(UnifiedHttpHandler::new(
        Arc::clone(&engine),
        handshake.clone(),
    ));
    let metrics = Arc::new(HttpMetrics::new());
    metrics.add_storage_io_ops(42);
    metrics.add_dwpt_flushes(3);
    metrics.add_merges(1);
    metrics.set_raft_term(7);
    metrics.set_raft_commit_lag(2);
    metrics.add_quic_plane_bytes(0, 1024);
    metrics.add_quic_plane_bytes(1, 2048);
    metrics.add_quic_plane_bytes(2, 4096);
    metrics.add_knn_cache_hits(19);
    metrics.set_knn_cache_bytes(65536);
    metrics.set_scheduler_buckets_owned(64);

    let server = QuorixHttpServer::bind(
        HttpServerConfig::default()
            .with_bind_addr("127.0.0.1:0".parse().expect("addr"))
            .with_handshake(handshake),
        test_breakers(),
    )
    .await
    .expect("bind")
    .with_metrics(metrics)
    .with_observability_engine(Arc::clone(&engine))
    .expect("bind breakers");
    let addr = server.local_addr();
    let handle = server.start(handler);

    // Index a document and run a search query.
    let (st, _, _) = send_http(addr, "PUT", "/products", &[], b"").await;
    assert_eq!(st, 200);
    let (st, _, _) = send_http(
        addr,
        "PUT",
        "/products/_doc/1?refresh=true",
        &[("Content-Type", "application/json")],
        br#"{"title":"rust search engine"}"#,
    )
    .await;
    assert_eq!(st, 201);
    let (st, _, _) = send_http(
        addr,
        "POST",
        "/products/_search",
        &[("Content-Type", "application/json")],
        br#"{"query":{"match_all":{}}}"#,
    )
    .await;
    assert_eq!(st, 200);

    // Scrape standard Prometheus format.
    let (st, head, body) = send_http(addr, "GET", "/_prometheus/metrics", &[], b"").await;
    assert_eq!(st, 200);
    assert_eq!(
        header_value(&head, "content-type"),
        Some(PROMETHEUS_CONTENT_TYPE)
    );
    let text = String::from_utf8(body).expect("utf8");
    assert!(text.contains("# HELP quorix_http_requests_total"));
    assert!(text.contains("# TYPE quorix_http_requests_total counter"));
    assert!(text.contains("quorix_http_requests_total{cluster=\"test-cluster\",node=\"test-node-1\",method=\"POST\",status=\"200\"} 1"));
    assert!(
        text.contains(
            "quorix_search_queries_total{cluster=\"test-cluster\",node=\"test-node-1\"} 1"
        )
    );
    assert!(text.contains(
        "quorix_search_latency_seconds_count{cluster=\"test-cluster\",node=\"test-node-1\"} 1"
    ));
    assert!(text.contains("quorix_indices_docs_count{cluster=\"test-cluster\",node=\"test-node-1\",index=\"products\"} 1"));
    assert!(text.contains("quorix_indices_count{cluster=\"test-cluster\",node=\"test-node-1\"} 1"));
    assert!(text.contains("quorix_circuit_breaker_used_bytes{cluster=\"test-cluster\",node=\"test-node-1\",breaker=\"parent\"}"));
    assert!(text.contains("quorix_circuit_breaker_limit_bytes{cluster=\"test-cluster\",node=\"test-node-1\",breaker=\"knn\"}"));
    assert!(text.contains("quorix_circuit_breaker_tripped_total{cluster=\"test-cluster\",node=\"test-node-1\",breaker=\"request\"}"));
    assert!(text.contains(
        "quorix_process_resident_memory_bytes{cluster=\"test-cluster\",node=\"test-node-1\"}"
    ));
    assert!(
        text.contains(
            "quorix_storage_io_ops_total{cluster=\"test-cluster\",node=\"test-node-1\"} 42"
        )
    );
    assert!(
        text.contains("quorix_dwpt_flushes_total{cluster=\"test-cluster\",node=\"test-node-1\"} 3")
    );
    assert!(text.contains("quorix_merges_total{cluster=\"test-cluster\",node=\"test-node-1\"} 1"));
    assert!(text.contains("quorix_raft_term{cluster=\"test-cluster\",node=\"test-node-1\"} 7"));
    assert!(
        text.contains("quorix_raft_commit_lag{cluster=\"test-cluster\",node=\"test-node-1\"} 2")
    );
    assert!(text.contains("quorix_quic_plane_bytes_total{cluster=\"test-cluster\",node=\"test-node-1\",plane=\"0\"} 1024"));
    assert!(text.contains("quorix_quic_plane_bytes_total{cluster=\"test-cluster\",node=\"test-node-1\",plane=\"1\"} 2048"));
    assert!(text.contains("quorix_quic_plane_bytes_total{cluster=\"test-cluster\",node=\"test-node-1\",plane=\"2\"} 4096"));
    assert!(
        text.contains(
            "quorix_knn_cache_hits_total{cluster=\"test-cluster\",node=\"test-node-1\"} 19"
        )
    );
    assert!(
        text.contains(
            "quorix_knn_cache_bytes{cluster=\"test-cluster\",node=\"test-node-1\"} 65536"
        )
    );
    assert!(text.contains(
        "quorix_scheduler_buckets_owned{cluster=\"test-cluster\",node=\"test-node-1\"} 64"
    ));

    // OpenMetrics content negotiation.
    let (st, head, body) = send_http(
        addr,
        "GET",
        "/_prometheus/metrics",
        &[("Accept", "application/openmetrics-text; version=1.0.0")],
        b"",
    )
    .await;
    assert_eq!(st, 200);
    assert!(
        header_value(&head, "content-type")
            .unwrap_or("")
            .starts_with("application/openmetrics-text")
    );
    let om = String::from_utf8(body).expect("utf8");
    assert!(om.ends_with("# EOF\n"));

    handle.shutdown_and_wait().await.expect("shutdown");
}

#[tokio::test]
async fn otlp_exporter_propagates_traceparent_and_matches_25byte_tlv() {
    // 1. Verify 25-byte W3C Trace TLV round-trip parity.
    let trace_id_hex = "4bf92f3577b34da6a3ce929d0e0e4736";
    let parent_span_hex = "00f067aa0ba902b7";
    let incoming_tp = format!("00-{trace_id_hex}-{parent_span_hex}-01");
    let parsed = W3cTraceTlv::parse_traceparent(&incoming_tp).expect("parse traceparent");
    assert!(parsed.is_sampled());
    let tlv = parsed.to_tlv_bytes();
    assert_eq!(tlv.len(), W3C_TRACE_TLV_LEN);
    let decoded = W3cTraceTlv::from_tlv_bytes(&tlv).expect("decode tlv");
    assert_eq!(decoded, parsed);
    assert_eq!(decoded.to_traceparent(), incoming_tp);

    // 2. Spin up mock OTLP collector listening on /v1/traces.
    let collector = TcpListener::bind("127.0.0.1:0")
        .await
        .expect("bind mock otlp");
    let collector_addr = collector.local_addr().expect("collector addr");
    let received_payloads: Arc<Mutex<Vec<Value>>> = Arc::new(Mutex::new(Vec::new()));
    let payloads_bg = Arc::clone(&received_payloads);

    let collector_task = tokio::spawn(async move {
        while let Ok((mut sock, _)) = collector.accept().await {
            let mut buf = Vec::new();
            let mut tmp = [0u8; 4096];
            let header_end;
            loop {
                let n = sock.read(&mut tmp).await.unwrap_or(0);
                if n == 0 {
                    return;
                }
                buf.extend_from_slice(&tmp[..n]);
                if let Some(pos) = buf.windows(4).position(|w| w == b"\r\n\r\n") {
                    header_end = pos + 4;
                    break;
                }
            }
            let head = String::from_utf8_lossy(&buf[..header_end]);
            let content_len: usize = head
                .lines()
                .find_map(|l| {
                    let (k, v) = l.split_once(':')?;
                    if k.trim().eq_ignore_ascii_case("content-length") {
                        v.trim().parse().ok()
                    } else {
                        None
                    }
                })
                .unwrap_or(0);
            while buf.len() < header_end + content_len {
                let n = sock.read(&mut tmp).await.unwrap_or(0);
                if n == 0 {
                    break;
                }
                buf.extend_from_slice(&tmp[..n]);
            }
            if let Ok(json_val) =
                serde_json::from_slice::<Value>(&buf[header_end..header_end + content_len])
            {
                payloads_bg
                    .lock()
                    .unwrap_or_else(|e| e.into_inner())
                    .push(json_val);
            }
            let _ = sock
                .write_all(b"HTTP/1.1 200 OK\r\nContent-Length: 2\r\nConnection: close\r\n\r\n{}")
                .await;
        }
    });

    // 3. Start Quorix HTTP server with OTLP exporter enabled.
    let endpoint = format!("http://{collector_addr}/v1/traces");
    let tracer = Arc::new(OtlpTracer::start(&endpoint, "quorix-test").expect("start tracer"));
    let engine = Arc::new(SingleNodeEngine::new().expect("engine"));
    let handshake = NodeHandshakeInfo::default();
    let handler = Arc::new(UnifiedHttpHandler::new(
        Arc::clone(&engine),
        handshake.clone(),
    ));

    let server = QuorixHttpServer::bind(
        HttpServerConfig::default()
            .with_bind_addr("127.0.0.1:0".parse().expect("addr"))
            .with_handshake(handshake),
        test_breakers(),
    )
    .await
    .expect("bind")
    .with_otlp_tracer(Arc::clone(&tracer));
    let addr = server.local_addr();
    let handle = server.start(handler);

    let (st, head, _) = send_http(
        addr,
        "GET",
        "/",
        &[("traceparent", incoming_tp.as_str())],
        b"",
    )
    .await;
    assert_eq!(st, 200);
    let resp_tp = header_value(&head, "traceparent").expect("response traceparent");
    assert!(resp_tp.starts_with(&format!("00-{trace_id_hex}-")));

    // The spans may be recorded after the response and may leave in several batches: flush until
    // both are at the collector.
    let spans = tokio::time::timeout(Duration::from_secs(60), async {
        loop {
            tracer.flush().await;
            let spans: Vec<Value> = received_payloads
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .iter()
                .filter_map(|p| p["resourceSpans"][0]["scopeSpans"][0]["spans"].as_array())
                .flatten()
                .cloned()
                .collect();
            let has_kind = |kind: u64| spans.iter().any(|s| s["kind"].as_u64() == Some(kind));
            if has_kind(2) && has_kind(1) {
                return spans;
            }
            tokio::time::sleep(Duration::from_millis(10)).await;
        }
    })
    .await
    .expect("mock OTLP collector must receive the server span and the child span");
    handle.shutdown_and_wait().await.expect("shutdown");
    collector_task.abort();

    let server_span = spans
        .iter()
        .find(|s| s["kind"].as_u64() == Some(2))
        .expect("server span");
    let child_span = spans
        .iter()
        .find(|s| s["kind"].as_u64() == Some(1))
        .expect("child span");

    assert_eq!(server_span["traceId"].as_str(), Some(trace_id_hex));
    assert_eq!(server_span["parentSpanId"].as_str(), Some(parent_span_hex));
    assert_eq!(child_span["traceId"].as_str(), Some(trace_id_hex));
    assert_eq!(
        child_span["parentSpanId"].as_str(),
        server_span["spanId"].as_str(),
        "child span must link to HTTP server span"
    );
}

#[tokio::test]
async fn pprof_and_metrics_rbac_plus_live_svg_flamegraph_under_load() {
    let engine = Arc::new(SingleNodeEngine::new().expect("engine"));
    let handshake = NodeHandshakeInfo::default();
    let handler = Arc::new(UnifiedHttpHandler::new(
        Arc::clone(&engine),
        handshake.clone(),
    ));

    let server = QuorixHttpServer::bind(
        HttpServerConfig::default()
            .with_bind_addr("127.0.0.1:0".parse().expect("addr"))
            .with_handshake(handshake),
        test_breakers(),
    )
    .await
    .expect("bind")
    .with_observability_engine(Arc::clone(&engine))
    .expect("bind breakers")
    .with_observability_security(ObservabilitySecurityPolicy::enforced_roles_header());
    let addr = server.local_addr();
    let handle = server.start(handler);

    // Unauthenticated callers get 403 security_exception on both metrics and pprof.
    let (st, _, body) = send_http(addr, "GET", "/_prometheus/metrics", &[], b"").await;
    assert_eq!(st, 403);
    assert!(String::from_utf8_lossy(&body).contains("security_exception"));

    let (st, _, body) = send_http(
        addr,
        "GET",
        "/_quorix/debug/pprof/profile?seconds=1",
        &[],
        b"",
    )
    .await;
    assert_eq!(st, 403);
    assert!(String::from_utf8_lossy(&body).contains("security_exception"));

    let (st, _, body) = send_http(addr, "GET", "/_quorix/debug/pprof/heap", &[], b"").await;
    assert_eq!(st, 403);
    assert!(String::from_utf8_lossy(&body).contains("security_exception"));

    // Monitoring role can scrape /_prometheus/metrics, but cannot access pprof.
    let (st, _, _) = send_http(
        addr,
        "GET",
        "/_prometheus/metrics",
        &[("x-quorix-roles", "cluster_monitor")],
        b"",
    )
    .await;
    assert_eq!(st, 200);
    let (st, _, _) = send_http(
        addr,
        "GET",
        "/_quorix/debug/pprof/profile?seconds=1",
        &[("x-quorix-roles", "cluster_monitor")],
        b"",
    )
    .await;
    assert_eq!(st, 403);

    // Spawn concurrent load while admin captures a 1-second SVG flamegraph.
    let load_task = tokio::spawn(async move {
        for _ in 0..25 {
            let (st, _, _) = send_http(addr, "GET", "/", &[], b"").await;
            assert_eq!(st, 200);
            tokio::time::sleep(Duration::from_millis(10)).await;
        }
    });

    let (st, head, body) = send_http(
        addr,
        "GET",
        "/_quorix/debug/pprof/profile?seconds=1&format=svg",
        &[("x-quorix-roles", "admin")],
        b"",
    )
    .await;
    assert_eq!(st, 200);
    assert!(
        header_value(&head, "content-type")
            .unwrap_or("")
            .starts_with("image/svg+xml")
    );
    let svg = String::from_utf8(body).expect("utf8 svg");
    assert!(svg.contains("<svg "));
    assert!(svg.contains("</svg>"));
    assert!(svg.contains("Quorix CPU Flamegraph"));

    load_task
        .await
        .expect("load task finished without deadlock");

    // Verify folded and JSON formats.
    let (st, _, body) = send_http(
        addr,
        "GET",
        "/_quorix/debug/pprof/profile?ms=50&format=folded",
        &[("x-quorix-roles", "admin")],
        b"",
    )
    .await;
    assert_eq!(st, 200);
    assert!(!String::from_utf8_lossy(&body).trim().is_empty());

    let (st, _, body) = send_http(
        addr,
        "GET",
        "/_quorix/debug/pprof/profile?ms=50&format=json",
        &[("x-quorix-roles", "admin")],
        b"",
    )
    .await;
    assert_eq!(st, 200);
    let prof_json: Value = serde_json::from_slice(&body).expect("profile json");
    assert!(prof_json["total_samples"].as_u64().unwrap_or(0) >= 1);

    // Verify heap JSON breakdown.
    let (st, _, body) = send_http(
        addr,
        "GET",
        "/_quorix/debug/pprof/heap",
        &[("x-quorix-roles", "admin")],
        b"",
    )
    .await;
    assert_eq!(st, 200);
    let heap_json: Value = serde_json::from_slice(&body).expect("heap json");
    assert!(
        heap_json["circuit_breakers"]["parent"]["limit_bytes"]
            .as_u64()
            .unwrap_or(0)
            > 0
    );
    assert!(heap_json["process_resident_memory_bytes"].is_u64());

    handle.shutdown_and_wait().await.expect("shutdown");
}
