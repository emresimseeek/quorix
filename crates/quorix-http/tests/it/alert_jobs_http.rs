//! Monitors and detectors that a node runs by itself: created over HTTP, run for a slot of the
//! schedule, shown by the APIs. The clock of the runner is passed in, never waited for.

#![cfg(any(feature = "all-plugins", feature = "plugin-alerting"))]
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
    FullBytesBody, HttpServerConfig, QuorixHttpServer, ServerHandle, SingleNodeEngine,
    UnifiedHttpHandler,
};
use serde_json::Value;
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

async fn send(addr: SocketAddr, method: Method, uri: &str, body: &[u8]) -> (StatusCode, Bytes) {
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
        .header("content-type", "application/json")
        .body(FullBytesBody::new(Bytes::copy_from_slice(body)))
        .expect("request");
    let resp = sender.send_request(req).await.expect("send");
    let status = resp.status();
    let bytes = read_response_bytes(resp.into_body()).await;
    (status, bytes)
}

async fn spawn_server() -> (SocketAddr, ServerHandle, Arc<SingleNodeEngine>) {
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

fn json(bytes: &Bytes) -> Value {
    serde_json::from_slice(bytes).expect("valid JSON response")
}

async fn run_jobs(engine: &Arc<SingleNodeEngine>, now_ms: u64) {
    let engine = Arc::clone(engine);
    tokio::task::spawn_blocking(move || engine.run_scheduled_jobs(now_ms))
        .await
        .expect("round");
}

fn now_ms() -> u64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .expect("clock")
        .as_millis() as u64
}

async fn put_docs(addr: SocketAddr, index: &str, docs: &[Value]) {
    for (position, doc) in docs.iter().enumerate() {
        let uri = format!("/{index}/_doc/{position}");
        let (status, body) = send(addr, Method::PUT, &uri, doc.to_string().as_bytes()).await;
        assert!(status.is_success(), "{body:?}");
    }
    let (status, _) = send(addr, Method::POST, &format!("/{index}/_refresh"), b"").await;
    assert!(status.is_success());
}

fn monitor_body(index: &str, name: &str, condition: &str, destination: &str) -> String {
    serde_json::json!({
        "type": "monitor",
        "monitor_type": "query_level_monitor",
        "name": name,
        "enabled": true,
        "schedule": {"period": {"interval": 1, "unit": "MINUTES"}},
        "inputs": [{"search": {"indices": [index], "query": {"size": 0, "query": {"match_all": {}}}}}],
        "triggers": [{"query_level_trigger": {
            "name": "has-docs",
            "severity": "1",
            "condition": {"script": {"source": condition, "lang": "painless"}},
            "actions": [{
                "name": "notify",
                "destination_id": destination,
                "message_template": {"source": "monitor {{ctx.monitor.name}}"},
                "subject_template": {"source": "subject"},
                "throttle_enabled": false,
            }],
        }}],
    })
    .to_string()
}

async fn create_monitor(addr: SocketAddr, body: &str) -> (String, u64) {
    let (status, bytes) = send(
        addr,
        Method::POST,
        "/_plugins/_alerting/monitors",
        body.as_bytes(),
    )
    .await;
    assert_eq!(status, StatusCode::CREATED, "{bytes:?}");
    let created = json(&bytes);
    let id = created["_id"].as_str().expect("id").to_owned();
    let enabled = created["monitor"]["enabled_time"]
        .as_u64()
        .expect("enabled_time");
    (id, enabled)
}

#[tokio::test]
async fn a_monitor_runs_on_its_schedule_and_raises_an_alert() {
    let (addr, handle, engine) = spawn_server().await;
    put_docs(
        addr,
        "alert_docs",
        &[serde_json::json!({"n": 1}), serde_json::json!({"n": 2})],
    )
    .await;
    let (firing, enabled) = create_monitor(
        addr,
        &monitor_body(
            "alert_docs",
            "firing",
            "ctx.results[0].hits.total.value > 1",
            "missing-channel",
        ),
    )
    .await;
    let (quiet, _) = create_monitor(
        addr,
        &monitor_body(
            "alert_docs",
            "quiet",
            "ctx.results[0].hits.total.value > 100",
            "missing-channel",
        ),
    )
    .await;

    // Before the first period is over nothing runs.
    run_jobs(&engine, enabled + 59_000).await;
    let (_, bytes) = send(
        addr,
        Method::GET,
        "/_plugins/_alerting/monitors/alerts",
        b"",
    )
    .await;
    assert_eq!(json(&bytes)["totalAlerts"], 0);

    run_jobs(&engine, enabled + 60_000).await;
    let (_, bytes) = send(
        addr,
        Method::GET,
        "/_plugins/_alerting/monitors/alerts",
        b"",
    )
    .await;
    let alerts = json(&bytes);
    assert_eq!(alerts["totalAlerts"], 1, "{alerts}");
    let alert = &alerts["alerts"][0];
    assert_eq!(alert["monitor_id"], firing.as_str());
    assert_eq!(alert["state"], "ACTIVE");
    assert_ne!(alert["monitor_id"], quiet.as_str());
    // The channel does not exist: a manual run shows the failure of the action.
    let (_, bytes) = send(
        addr,
        Method::POST,
        &format!("/_plugins/_alerting/monitors/{firing}/_execute"),
        b"",
    )
    .await;
    assert!(
        json(&bytes)["trigger_results"]
            .to_string()
            .contains("Unable to find")
    );

    // The same slot is not run twice.
    run_jobs(&engine, enabled + 61_000).await;
    let (_, bytes) = send(
        addr,
        Method::GET,
        "/_plugins/_alerting/monitors/alerts",
        b"",
    )
    .await;
    assert_eq!(json(&bytes)["totalAlerts"], 1);

    let alert_id = alert["id"].as_str().expect("alert id").to_owned();
    let uri = format!("/_plugins/_alerting/monitors/{firing}/_acknowledge/alerts");
    let ack = serde_json::json!({"alerts": [alert_id]}).to_string();
    let (status, bytes) = send(addr, Method::POST, &uri, ack.as_bytes()).await;
    assert_eq!(status, StatusCode::OK, "{bytes:?}");
    assert_eq!(json(&bytes)["success"][0], alert_id.as_str());
    let (_, bytes) = send(
        addr,
        Method::GET,
        "/_plugins/_alerting/monitors/alerts",
        b"",
    )
    .await;
    assert_eq!(json(&bytes)["alerts"][0]["state"], "ACKNOWLEDGED");

    handle.shutdown_handle().shutdown();
}

#[tokio::test]
async fn a_workflow_raises_a_chained_alert_when_its_delegates_fire() {
    let (addr, handle, engine) = spawn_server().await;
    put_docs(addr, "wf_docs", &[serde_json::json!({"n": 1})]).await;
    let mut delegates = Vec::new();
    for name in ["first", "second"] {
        let mut body: Value = serde_json::from_str(&monitor_body(
            "wf_docs",
            name,
            "ctx.results[0].hits.total.value > 0",
            "x",
        ))
        .expect("body");
        body["enabled"] = Value::Bool(false);
        body["triggers"][0]["query_level_trigger"]["actions"] = Value::Array(Vec::new());
        let (status, bytes) = send(
            addr,
            Method::POST,
            "/_plugins/_alerting/monitors",
            body.to_string().as_bytes(),
        )
        .await;
        assert_eq!(status, StatusCode::CREATED, "{bytes:?}");
        delegates.push(json(&bytes)["_id"].as_str().expect("id").to_owned());
    }
    let workflow = serde_json::json!({
        "type": "workflow",
        "name": "chain",
        "enabled": true,
        "schedule": {"period": {"interval": 1, "unit": "MINUTES"}},
        "workflow_type": "composite",
        "inputs": [{"composite_input": {"sequence": {"delegates": [
            {"order": 1, "monitor_id": delegates[0]},
            {"order": 2, "monitor_id": delegates[1]},
        ]}}}],
        "triggers": [{"chained_alert_trigger": {
            "name": "both",
            "severity": "1",
            "condition": {"script": {
                "source": format!("monitor[id={}] && monitor[id={}]", delegates[0], delegates[1]),
                "lang": "painless",
            }},
            "actions": [],
        }}],
    });
    let (status, bytes) = send(
        addr,
        Method::POST,
        "/_plugins/_alerting/workflows",
        workflow.to_string().as_bytes(),
    )
    .await;
    assert_eq!(status, StatusCode::CREATED, "{bytes:?}");
    let created = json(&bytes);
    let enabled = created["workflow"]["enabled_time"]
        .as_u64()
        .expect("enabled_time");

    run_jobs(&engine, enabled + 60_000).await;
    let (_, bytes) = send(
        addr,
        Method::GET,
        "/_plugins/_alerting/monitors/alerts",
        b"",
    )
    .await;
    let alerts = json(&bytes);
    let chained: Vec<&Value> = alerts["alerts"]
        .as_array()
        .expect("alerts")
        .iter()
        .filter(|alert| alert["workflow_name"] == "chain")
        .collect();
    assert_eq!(chained.len(), 1, "{alerts}");
    assert_eq!(chained[0]["trigger_name"], "both");
    handle.shutdown_handle().shutdown();
}

#[tokio::test]
async fn a_failing_run_is_recorded_as_an_alert_in_error() {
    let (addr, handle, engine) = spawn_server().await;
    let (_, enabled) = create_monitor(
        addr,
        &monitor_body(
            "no_such_index",
            "broken",
            "ctx.results[0].hits.total.value > 0",
            "x",
        ),
    )
    .await;
    run_jobs(&engine, enabled + 60_000).await;
    let (_, bytes) = send(
        addr,
        Method::GET,
        "/_plugins/_alerting/monitors/alerts",
        b"",
    )
    .await;
    let alerts = json(&bytes);
    assert_eq!(alerts["totalAlerts"], 1, "{alerts}");
    assert_eq!(alerts["alerts"][0]["state"], "ERROR");
    assert!(alerts["alerts"][0]["error_message"].is_string(), "{alerts}");
    // The node goes on: the next period is tried again.
    run_jobs(&engine, enabled + 120_000).await;
    let (_, bytes) = send(
        addr,
        Method::GET,
        "/_plugins/_alerting/monitors/alerts",
        b"",
    )
    .await;
    assert_eq!(json(&bytes)["totalAlerts"], 1);
    handle.shutdown_handle().shutdown();
}

#[tokio::test]
async fn the_period_is_filled_into_the_search_of_a_monitor() {
    let (addr, handle, engine) = spawn_server().await;
    let started = now_ms();
    // Date math needs a date: without a mapping the numbers make `ts` a `long`, which refuses it.
    let mapping = br#"{"mappings":{"properties":{"ts":{"type":"date"}}}}"#;
    let (status, body) = send(addr, Method::PUT, "/period_docs", mapping).await;
    assert!(status.is_success(), "{body:?}");
    put_docs(
        addr,
        "period_docs",
        &[
            serde_json::json!({"ts": started, "n": 1}),
            serde_json::json!({"ts": started, "n": 2}),
            serde_json::json!({"ts": started - 86_400_000, "n": 3}),
        ],
    )
    .await;
    let body = serde_json::json!({
        "type": "monitor",
        "monitor_type": "query_level_monitor",
        "name": "recent",
        "enabled": true,
        "schedule": {"period": {"interval": 1, "unit": "MINUTES"}},
        "inputs": [{"search": {"indices": ["period_docs"], "query": {"size": 0, "query": {"bool": {"filter": [
            {"range": {"ts": {"gte": "{{period_end}}||-10m", "lte": "{{period_end}}", "format": "epoch_millis"}}}
        ]}}}}}],
        "triggers": [{"query_level_trigger": {
            "name": "two", "severity": "1",
            "condition": {"script": {"source": "ctx.results[0].hits.total.value == 2 && ctx.trigger.severity == '1'", "lang": "painless"}},
            "actions": [],
        }}],
    })
    .to_string();
    let (_, enabled) = create_monitor(addr, &body).await;
    run_jobs(&engine, enabled + 60_000).await;
    let (_, bytes) = send(
        addr,
        Method::GET,
        "/_plugins/_alerting/monitors/alerts",
        b"",
    )
    .await;
    let alerts = json(&bytes);
    assert_eq!(alerts["totalAlerts"], 1, "{alerts}");
    assert_eq!(alerts["alerts"][0]["state"], "ACTIVE", "{alerts}");
    handle.shutdown_handle().shutdown();
}

#[cfg(any(feature = "all-plugins", feature = "plugin-ad"))]
#[tokio::test]
async fn old_results_leave_the_default_result_index() {
    let (addr, handle, engine) = spawn_server().await;
    let detector = serde_json::json!({
        "name": "retention",
        "description": "",
        "time_field": "ts",
        "indices": ["retention_source"],
        "feature_attributes": [{
            "feature_name": "total",
            "feature_enabled": true,
            "aggregation_query": {"total": {"sum": {"field": "bytes"}}},
        }],
        "filter_query": {"match_all": {}},
        "detection_interval": {"period": {"interval": 1, "unit": "Minutes"}},
        "window_delay": {"period": {"interval": 0, "unit": "Minutes"}},
    });
    let (_, bytes) = send(
        addr,
        Method::POST,
        "/_plugins/_anomaly_detection/detectors",
        detector.to_string().as_bytes(),
    )
    .await;
    let id = json(&bytes)["_id"].as_str().expect("id").to_owned();
    send(
        addr,
        Method::POST,
        &format!("/_plugins/_anomaly_detection/detectors/{id}/_start"),
        b"{}",
    )
    .await;
    let fresh = now_ms();
    for (doc, executed) in [("old", 1_000_u64), ("fresh", fresh)] {
        let body = serde_json::json!({"detector_id": id, "execution_end_time": executed});
        let (status, _) = send(
            addr,
            Method::PUT,
            &format!("/.opendistro-anomaly-results/_doc/{doc}?refresh=true"),
            body.to_string().as_bytes(),
        )
        .await;
        assert!(status.is_success());
    }
    run_jobs(&engine, fresh).await;
    let (old, _) = send(
        addr,
        Method::GET,
        "/.opendistro-anomaly-results/_doc/old",
        b"",
    )
    .await;
    let (kept, _) = send(
        addr,
        Method::GET,
        "/.opendistro-anomaly-results/_doc/fresh",
        b"",
    )
    .await;
    assert_eq!(old, StatusCode::NOT_FOUND);
    assert_eq!(kept, StatusCode::OK);
    handle.shutdown_handle().shutdown();
}

#[cfg(any(feature = "all-plugins", feature = "plugin-ad"))]
#[tokio::test]
async fn a_historical_task_goes_on_where_the_last_round_stopped() {
    let (addr, handle, engine) = spawn_server().await;
    put_docs(
        addr,
        "hist_source",
        &[serde_json::json!({"ts": 1_000, "bytes": 1})],
    )
    .await;
    let detector = serde_json::json!({
        "name": "hist",
        "description": "",
        "time_field": "ts",
        "indices": ["hist_source"],
        "feature_attributes": [{
            "feature_name": "total",
            "feature_enabled": true,
            "aggregation_query": {"total": {"sum": {"field": "bytes"}}},
        }],
        "filter_query": {"match_all": {}},
        "detection_interval": {"period": {"interval": 1, "unit": "Minutes"}},
        "window_delay": {"period": {"interval": 0, "unit": "Minutes"}},
    });
    let (_, bytes) = send(
        addr,
        Method::POST,
        "/_plugins/_anomaly_detection/detectors",
        detector.to_string().as_bytes(),
    )
    .await;
    let id = json(&bytes)["_id"].as_str().expect("id").to_owned();
    // 150 windows of one minute; one round scores at most 100 of them.
    let range = serde_json::json!({"start_time": 0, "end_time": 150 * 60_000});
    let (status, bytes) = send(
        addr,
        Method::POST,
        &format!("/_plugins/_anomaly_detection/detectors/{id}/_start"),
        range.to_string().as_bytes(),
    )
    .await;
    assert_eq!(status, StatusCode::OK, "{bytes:?}");

    async fn scored(addr: SocketAddr) -> u64 {
        send(
            addr,
            Method::POST,
            "/.opendistro-anomaly-results/_refresh",
            b"",
        )
        .await;
        let (_, bytes) = send(
            addr,
            Method::POST,
            "/.opendistro-anomaly-results/_search",
            br#"{"size":0,"track_total_hits":true,"query":{"match_all":{}}}"#,
        )
        .await;
        json(&bytes)["hits"]["total"]["value"]
            .as_u64()
            .expect("total")
    }
    run_jobs(&engine, now_ms()).await;
    assert_eq!(scored(addr).await, 100);
    run_jobs(&engine, now_ms()).await;
    assert_eq!(scored(addr).await, 150);
    run_jobs(&engine, now_ms()).await;
    assert_eq!(scored(addr).await, 150);
    // The analysis of the past does not leave a real-time detector behind.
    let (_, bytes) = send(
        addr,
        Method::GET,
        &format!("/_plugins/_anomaly_detection/detectors/{id}/_profile"),
        b"",
    )
    .await;
    assert_eq!(json(&bytes)["state"], "DISABLED", "{bytes:?}");
    handle.shutdown_handle().shutdown();
}

#[tokio::test]
async fn a_node_without_jobs_does_nothing() {
    let (addr, handle, engine) = spawn_server().await;
    run_jobs(&engine, now_ms()).await;
    let (_, bytes) = send(
        addr,
        Method::GET,
        "/_plugins/_alerting/monitors/alerts",
        b"",
    )
    .await;
    assert_eq!(json(&bytes)["totalAlerts"], 0);
    handle.shutdown_handle().shutdown();
}

#[cfg(any(feature = "all-plugins", feature = "plugin-ad"))]
#[tokio::test]
async fn a_detector_scores_a_window_of_the_real_index() {
    let (addr, handle, engine) = spawn_server().await;
    let detector = serde_json::json!({
        "name": "bytes-detector",
        "description": "",
        "time_field": "ts",
        "indices": ["ad_source"],
        "feature_attributes": [{
            "feature_name": "total",
            "feature_enabled": true,
            "aggregation_query": {"total_bytes": {"sum": {"field": "bytes"}}},
        }],
        "filter_query": {"match_all": {}},
        "detection_interval": {"period": {"interval": 1, "unit": "Minutes"}},
        "window_delay": {"period": {"interval": 0, "unit": "Minutes"}},
    });
    let (status, bytes) = send(
        addr,
        Method::POST,
        "/_plugins/_anomaly_detection/detectors",
        detector.to_string().as_bytes(),
    )
    .await;
    assert_eq!(status, StatusCode::CREATED, "{bytes:?}");
    let id = json(&bytes)["_id"].as_str().expect("id").to_owned();
    let (status, bytes) = send(
        addr,
        Method::POST,
        &format!("/_plugins/_anomaly_detection/detectors/{id}/_start"),
        b"{}",
    )
    .await;
    assert_eq!(status, StatusCode::OK, "{bytes:?}");
    let started = now_ms();
    put_docs(
        addr,
        "ad_source",
        &[
            serde_json::json!({"ts": started, "bytes": 10}),
            serde_json::json!({"ts": started, "bytes": 32}),
        ],
    )
    .await;

    run_jobs(&engine, started + 60_000).await;
    send(
        addr,
        Method::POST,
        "/.opendistro-anomaly-results/_refresh",
        b"",
    )
    .await;
    let (status, bytes) = send(
        addr,
        Method::POST,
        "/.opendistro-anomaly-results/_search",
        br#"{"query":{"match_all":{}}}"#,
    )
    .await;
    assert_eq!(status, StatusCode::OK, "{bytes:?}");
    let found = json(&bytes);
    assert_eq!(found["hits"]["total"]["value"], 1, "{found}");
    assert_eq!(
        found["hits"]["hits"][0]["_source"]["feature_data"][0]["data"],
        42.0
    );

    // The same window is not scored twice.
    run_jobs(&engine, started + 61_000).await;
    send(
        addr,
        Method::POST,
        "/.opendistro-anomaly-results/_refresh",
        b"",
    )
    .await;
    let (_, bytes) = send(
        addr,
        Method::POST,
        "/.opendistro-anomaly-results/_search",
        br#"{"query":{"match_all":{}}}"#,
    )
    .await;
    assert_eq!(json(&bytes)["hits"]["total"]["value"], 1);
    handle.shutdown_handle().shutdown();
}
