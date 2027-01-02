//! Rollup and transform jobs created over HTTP run on their own and write real documents.

#![cfg(any(feature = "all-plugins", feature = "plugin-ism"))]
#![cfg(any(feature = "all-plugins", feature = "plugin-rollups"))]
#![cfg(not(miri))]
#![deny(unsafe_code)]

use std::net::{IpAddr, Ipv4Addr, SocketAddr};
use std::pin::pin;
use std::sync::Arc;
use std::time::Duration;

use hyper::body::{Body, Bytes, Incoming};
use hyper::{Method, Request, StatusCode};
use hyper_util::rt::TokioIo;
use quorix_common::{BreakerLimits, CircuitBreakerRegistry};
use quorix_http::{
    FullBytesBody, HttpServerConfig, QuorixHttpServer, SingleNodeEngine, UnifiedHttpHandler,
};
use serde_json::Value;
use tokio::net::TcpStream;

async fn send(addr: SocketAddr, method: Method, uri: &str, body: &str) -> (StatusCode, Value) {
    let stream = TcpStream::connect(addr).await.expect("connect");
    let (mut sender, conn) = hyper::client::conn::http1::handshake(TokioIo::new(stream))
        .await
        .expect("handshake");
    tokio::spawn(async move {
        let _ = conn.await;
    });
    let req = Request::builder()
        .method(method)
        .uri(uri)
        .header("host", "localhost")
        .header("content-type", "application/json")
        .body(FullBytesBody::new(Bytes::copy_from_slice(body.as_bytes())))
        .expect("request");
    let resp = sender.send_request(req).await.expect("send");
    let status = resp.status();
    let mut out = Vec::new();
    let mut incoming: Incoming = resp.into_body();
    let mut incoming = pin!(&mut incoming);
    while let Some(frame) = std::future::poll_fn(|cx| incoming.as_mut().poll_frame(cx)).await {
        if let Ok(chunk) = frame.expect("frame").into_data() {
            out.extend_from_slice(&chunk);
        }
    }
    let value = serde_json::from_slice(&out).unwrap_or(Value::Null);
    (status, value)
}

async fn run_jobs(engine: &Arc<SingleNodeEngine>, now_ms: u64) {
    let engine = Arc::clone(engine);
    tokio::task::spawn_blocking(move || quorix_http::job_runner::run_jobs_once(&engine, now_ms))
        .await
        .expect("job round");
}

fn now_ms() -> u64 {
    u64::try_from(
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .expect("clock")
            .as_millis(),
    )
    .expect("fits")
}

#[tokio::test]
async fn rollup_and_transform_created_over_http_fill_their_target_indices() {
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
        .expect("bind");
    let addr = server.local_addr();
    let handle = server.start(Arc::new(UnifiedHttpHandler::new(Arc::clone(&engine), info)));

    let (status, _) = send(
        addr,
        Method::PUT,
        "/sensors",
        r#"{"mappings":{"properties":{"ts":{"type":"date"},"host":{"type":"keyword"},"v":{"type":"long"}}}}"#,
    )
    .await;
    assert_eq!(status, StatusCode::OK);
    // Two hosts, one hour, three documents.
    for (id, host, value, ts) in [
        ("1", "a", 10, "2024-03-01T10:05:00Z"),
        ("2", "a", 20, "2024-03-01T10:35:00Z"),
        ("3", "b", 5, "2024-03-01T10:45:00Z"),
    ] {
        let (status, _) = send(
            addr,
            Method::PUT,
            &format!("/sensors/_doc/{id}?refresh=true"),
            &format!(r#"{{"ts":"{ts}","host":"{host}","v":{value}}}"#),
        )
        .await;
        assert!(status.is_success());
    }

    let (status, body) = send(
        addr,
        Method::PUT,
        "/_plugins/_rollup/jobs/by_host",
        r#"{"rollup":{"description":"d","source_index":"sensors","target_index":"sensors_rollup",
            "schedule":{"interval":{"period":1,"unit":"Minutes","start_time":1}},
            "enabled":true,"page_size":100,"delay":"0s","continuous":false,
            "dimensions":[{"date_histogram":{"source_field":"ts","fixed_interval":"1h"}},
                          {"terms":{"source_field":"host"}}],
            "metrics":[{"source_field":"v","metrics":[{"sum":{}}]}]}}"#,
    )
    .await;
    assert!(status.is_success(), "{body}");
    let (status, body) = send(
        addr,
        Method::PUT,
        "/_plugins/_transform/per_host",
        r#"{"transform":{"description":"d","source_index":"sensors","target_index":"sensors_by_host",
            "schedule":{"interval":{"period":1,"unit":"Minutes"}},
            "enabled":true,"continuous":false,"page_size":100,
            "data_selection_query":{"match_all":{}},
            "groups":[{"terms":{"source_field":"host","target_field":"host"}}],
            "aggregations":[{"sum":{"source_field":"v","target_field":"total"}}]}}"#,
    )
    .await;
    assert!(status.is_success(), "{body}");

    run_jobs(&engine, now_ms()).await;

    // A rollup index answers searches that ask for aggregations only.
    let (status, refused) = send(addr, Method::GET, "/sensors_rollup/_search", "").await;
    assert_eq!(status, StatusCode::BAD_REQUEST, "{refused}");
    let (status, rollup) = send(
        addr,
        Method::POST,
        "/sensors_rollup/_search",
        r#"{"size":0,"aggs":{"hosts":{"terms":{"field":"host"},"aggs":{"total":{"sum":{"field":"v"}}}}}}"#,
    )
    .await;
    assert_eq!(status, StatusCode::OK, "{rollup}");
    let mut sums: Vec<f64> = rollup["aggregations"]["hosts"]["buckets"]
        .as_array()
        .expect("buckets")
        .iter()
        .filter_map(|b| b["total"]["value"].as_f64())
        .collect();
    sums.sort_by(f64::total_cmp);
    assert_eq!(sums, vec![5.0, 30.0], "{rollup}");
    let (_, per_host) = send(addr, Method::GET, "/sensors_by_host/_search", "").await;
    assert_eq!(per_host["hits"]["total"]["value"], 2, "{per_host}");
    let mut totals: Vec<f64> = per_host["hits"]["hits"]
        .as_array()
        .expect("hits")
        .iter()
        .filter_map(|hit| hit["_source"]["total"].as_f64())
        .collect();
    totals.sort_by(f64::total_cmp);
    assert_eq!(totals, vec![5.0, 30.0]);

    let (_, explain) = send(
        addr,
        Method::GET,
        "/_plugins/_rollup/jobs/by_host/_explain",
        "",
    )
    .await;
    assert_eq!(
        explain["by_host"]["rollup_metadata"]["status"], "finished",
        "{explain}"
    );
    let (_, explain) = send(
        addr,
        Method::GET,
        "/_plugins/_transform/per_host/_explain",
        "",
    )
    .await;
    assert_eq!(
        explain["per_host"]["transform_metadata"]["status"], "finished",
        "{explain}"
    );

    handle.shutdown_handle().shutdown();
}

#[tokio::test]
async fn an_ism_rollover_created_over_http_moves_the_write_alias() {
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
        .expect("bind");
    let addr = server.local_addr();
    let handle = server.start(Arc::new(UnifiedHttpHandler::new(Arc::clone(&engine), info)));

    let (status, _) = send(
        addr,
        Method::PUT,
        "/_cluster/settings",
        r#"{"persistent":{"plugins.index_state_management.job_interval":1,"plugins.index_state_management.jitter":0}}"#,
    )
    .await;
    assert_eq!(status, StatusCode::OK);
    let (status, body) = send(
        addr,
        Method::PUT,
        "/_plugins/_ism/policies/roll",
        r#"{"policy":{"description":"d","default_state":"hot","states":[
            {"name":"hot","actions":[{"rollover":{"min_doc_count":2}}],"transitions":[]}]}}"#,
    )
    .await;
    assert!(status.is_success(), "{body}");
    let (status, _) = send(
        addr,
        Method::PUT,
        "/logs-000001",
        r#"{"settings":{"plugins.index_state_management.rollover_alias":"logs"},
            "aliases":{"logs":{"is_write_index":true}}}"#,
    )
    .await;
    assert_eq!(status, StatusCode::OK);
    for id in ["1", "2"] {
        let (status, _) = send(
            addr,
            Method::PUT,
            &format!("/logs-000001/_doc/{id}?refresh=true"),
            r#"{"a":1}"#,
        )
        .await;
        assert!(status.is_success());
    }
    let (_, added) = send(
        addr,
        Method::POST,
        "/_plugins/_ism/add/logs-000001",
        r#"{"policy_id":"roll"}"#,
    )
    .await;
    assert_eq!(added["updated_indices"], 1, "{added}");

    let start = now_ms();
    // Plans the job, initialises it, then runs the rollover step.
    for minute in 0..3 {
        run_jobs(&engine, start + minute * 60_000).await;
    }
    let (_, alias) = send(addr, Method::GET, "/_alias/logs", "").await;
    assert_eq!(
        alias["logs-000002"]["aliases"]["logs"]["is_write_index"], true,
        "{alias}"
    );
    assert_eq!(
        alias["logs-000001"]["aliases"]["logs"]["is_write_index"], false,
        "{alias}"
    );

    handle.shutdown_handle().shutdown();
}
