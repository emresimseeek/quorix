//! End-to-end HTTP tests: OpenSearch 3.10 pull-based ingestion APIs
//! (`_ingestion/_state`, `_ingestion/_pause`, `_ingestion/_resume`).

#![deny(unsafe_code)]
#![cfg(not(miri))]

use std::net::{IpAddr, Ipv4Addr, SocketAddr};
use std::path::PathBuf;
use std::pin::pin;
use std::sync::Arc;
use std::time::Duration;

use hyper::body::{Body, Bytes, Incoming};
use hyper::header::{CONTENT_TYPE, HeaderValue};
use hyper::{HeaderMap, Method, Request, StatusCode};
use hyper_util::rt::TokioIo;
use quorix_cluster::remote_segments::{
    PutCasMode, QuorixObjectStore, SimObjectStore, SimStorageIo,
};
use quorix_cluster::{
    BackpressureSignal, IngestionErrorStrategy, ObjectStorePullSource, PollOutcome,
    PullIngestionConfig, PullIngestionSource,
};
use quorix_common::{BreakerLimits, CircuitBreakerRegistry, QuorixClock, SimClock};
use quorix_http::{
    FullBytesBody, HttpServerConfig, QuorixHttpServer, ServerHandle, SingleNodeEngine,
    UnifiedHttpHandler,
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
    headers: HeaderMap,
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

async fn start_node(engine: Arc<SingleNodeEngine>) -> Node {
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
    Node {
        addr,
        handle: Some(handle),
    }
}

impl Node {
    async fn send(&self, method: Method, uri: &str, body: Option<&str>) -> Reply {
        let stream = TcpStream::connect(self.addr).await.expect("connect");
        let io = TokioIo::new(stream);
        let (mut sender, conn) = hyper::client::conn::http1::handshake(io)
            .await
            .expect("http1 handshake");
        tokio::spawn(async move {
            let _ = conn.await;
        });

        let mut builder = Request::builder()
            .method(method)
            .uri(uri)
            .header("host", format!("127.0.0.1:{}", self.addr.port()));
        let bytes = match body {
            Some(s) => {
                builder =
                    builder.header(CONTENT_TYPE, HeaderValue::from_static("application/json"));
                Bytes::copy_from_slice(s.as_bytes())
            }
            None => Bytes::new(),
        };
        let req = builder.body(FullBytesBody::new(bytes)).expect("build req");
        let resp = sender.send_request(req).await.expect("send req");
        let status = resp.status();
        let headers = resp.headers().clone();
        let body = read_response_bytes(resp.into_body()).await;
        Reply {
            status,
            headers,
            body,
        }
    }

    async fn post(&self, uri: &str, body: &str) -> Reply {
        self.send(Method::POST, uri, Some(body)).await
    }

    async fn post_empty(&self, uri: &str) -> Reply {
        self.send(Method::POST, uri, None).await
    }

    async fn get(&self, uri: &str) -> Reply {
        self.send(Method::GET, uri, None).await
    }
}

impl Drop for Node {
    fn drop(&mut self) {
        if let Some(handle) = self.handle.take() {
            handle.shutdown_handle().shutdown();
        }
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn ingestion_pause_resume_state_and_index_not_found() {
    let clock: Arc<dyn QuorixClock> = Arc::new(SimClock::new(1_700_000_000_000));
    let sim = Arc::new(SimObjectStore::with_seed(Arc::clone(&clock), 152));
    let store: Arc<dyn QuorixObjectStore> = Arc::clone(&sim) as Arc<dyn QuorixObjectStore>;
    let mut data = String::new();
    for doc in 0..20 {
        data.push_str(&format!("{{\"id\":\"doc-{doc}\",\"seq\":{doc}}}\n"));
    }
    store
        .put_bytes(
            "logs/shard_0/part-00000.ndjson",
            data.into_bytes(),
            PutCasMode::Overwrite,
        )
        .await
        .expect("put ndjson");

    let engine = quorix_http::new_engine().expect("engine");
    engine
        .create_index(
            "logs",
            br#"{"settings":{"number_of_shards":1,"number_of_replicas":0}}"#,
        )
        .expect("create index");

    let io = Arc::new(SimStorageIo::new());
    let shard_dir = PathBuf::from("/pull_ingestion/logs/0");
    io.create_dir_all(&shard_dir).expect("create shard dir");
    let config = PullIngestionConfig::new("logs", 0)
        .with_prefix("logs")
        .with_poll_batch_size(5)
        .with_error_strategy(IngestionErrorStrategy::Drop);
    let source: Arc<dyn PullIngestionSource> = Arc::new(ObjectStorePullSource::from_config(
        Arc::clone(&store),
        &config,
    ));
    let poller = engine
        .register_pull_ingestion_poller(Arc::clone(&io), shard_dir.clone(), config, source)
        .await
        .expect("register poller");

    // Ingest a partial batch so pause happens mid-stream.
    match poller
        .poll_once(BackpressureSignal::default())
        .await
        .expect("poll batch")
    {
        PollOutcome::Polled { docs_ingested, .. } => assert_eq!(docs_ingested, 5),
        other => panic!("unexpected outcome {other:?}"),
    }

    let node = start_node(Arc::clone(&engine)).await;

    // Missing index must return OpenSearch 404 index_not_found_exception on all 3 routes.
    for (method, uri, body) in [
        (Method::GET, "/missing/ingestion/_state", None),
        (Method::POST, "/missing/ingestion/_pause", None),
        (Method::POST, "/missing/ingestion/_resume", Some("{}")),
    ] {
        let reply = node.send(method, uri, body).await;
        assert_eq!(reply.status, StatusCode::NOT_FOUND, "uri {uri}");
        let json = reply.json();
        assert_eq!(json["status"], json!(404));
        assert_eq!(json["error"]["type"], json!("index_not_found_exception"));
        assert!(
            json["error"]["reason"]
                .as_str()
                .unwrap_or_default()
                .contains("missing")
        );
        assert_eq!(json["error"]["index"], json!("missing"));
    }

    // Initial state.
    let state = node.get("/logs/ingestion/_state").await;
    assert_eq!(state.status, StatusCode::OK);
    assert_eq!(
        state
            .headers
            .get(CONTENT_TYPE)
            .and_then(|value| value.to_str().ok()),
        Some("application/json; charset=UTF-8")
    );
    let state_json = state.json();
    assert_eq!(state_json["_shards"]["total"], json!(1));
    assert_eq!(state_json["_shards"]["successful"], json!(1));
    assert_eq!(state_json["_shards"]["failed"], json!(0));
    let shards = state_json["ingestion_state"]["logs"]
        .as_array()
        .expect("logs state array");
    assert_eq!(shards.len(), 1);
    assert_eq!(shards[0]["shard"], json!(0));
    assert_eq!(shards[0]["poller_state"], json!("POLLING"));
    assert_eq!(shards[0]["error_policy"], json!("DROP"));
    assert_eq!(shards[0]["poller_paused"], json!(false));
    assert_eq!(shards[0]["poller_message"], json!(""));
    assert_eq!(shards[0]["write_block_enabled"], json!(false));

    // Pagination query parameters are accepted.
    let paged = node
        .get("/logs/ingestion/_state?size=1&next_page_token=0")
        .await;
    assert_eq!(paged.status, StatusCode::OK);
    let paged_json = paged.json();
    assert_eq!(
        paged_json["ingestion_state"]["logs"]
            .as_array()
            .unwrap()
            .len(),
        1
    );

    // Pause.
    let paused = node.post_empty("/logs/ingestion/_pause").await;
    assert_eq!(paused.status, StatusCode::OK);
    let paused_json = paused.json();
    assert_eq!(paused_json["acknowledged"], json!(true));
    assert_eq!(paused_json["shards_acknowledged"], json!(true));
    assert_eq!(
        paused_json["ingestion_state"]["logs"][0]["poller_state"],
        json!("PAUSED")
    );
    assert_eq!(
        paused_json["ingestion_state"]["logs"][0]["poller_paused"],
        json!(true)
    );
    let durable = poller
        .durable_checkpoint()
        .await
        .expect("durable checkpoint")
        .expect("checkpoint exists");
    assert!(durable.paused);

    // State reflects paused durable state.
    let paused_state = node.get("/logs/ingestion/_state").await.json();
    assert_eq!(
        paused_state["ingestion_state"]["logs"][0]["poller_state"],
        json!("PAUSED")
    );
    assert_eq!(
        paused_state["ingestion_state"]["logs"][0]["poller_paused"],
        json!(true)
    );
    // Polling while paused does not advance.
    assert_eq!(
        poller
            .poll_once(BackpressureSignal::default())
            .await
            .expect("poll paused"),
        PollOutcome::Paused
    );

    // Resume with reset settings body.
    let resumed = node
        .post(
            "/logs/ingestion/_resume",
            r#"{"reset_settings":[{"shard":0,"mode":"offset","value":"0"}]}"#,
        )
        .await;
    assert_eq!(resumed.status, StatusCode::OK);
    let resumed_json = resumed.json();
    assert_eq!(resumed_json["acknowledged"], json!(true));
    assert_eq!(resumed_json["shards_acknowledged"], json!(true));
    assert_eq!(
        resumed_json["ingestion_state"]["logs"][0]["poller_state"],
        json!("POLLING")
    );
    assert_eq!(
        resumed_json["ingestion_state"]["logs"][0]["poller_paused"],
        json!(false)
    );

    // Resume without body also works.
    let resumed_empty = node.post_empty("/logs/ingestion/_resume").await;
    assert_eq!(resumed_empty.status, StatusCode::OK);
    assert_eq!(resumed_empty.json()["acknowledged"], json!(true));

    // Poll to completion; all 20 documents are indexed via the engine sink exactly once.
    for _ in 0..20 {
        match poller
            .poll_once(BackpressureSignal::default())
            .await
            .expect("poll")
        {
            PollOutcome::Polled {
                docs_ingested,
                at_end,
                ..
            } => {
                if at_end && docs_ingested == 0 {
                    break;
                }
            }
            other => panic!("unexpected outcome {other:?}"),
        }
    }
    engine.refresh_index("logs").expect("refresh");
    let count = node.get("/logs/_count").await;
    assert_eq!(count.status, StatusCode::OK);
    assert_eq!(count.json()["count"], json!(20));

    // Invalid reset mode is rejected with 400.
    let bad = node
        .post(
            "/logs/ingestion/_resume",
            r#"{"reset_settings":[{"shard":0,"mode":"bogus","value":"1"}]}"#,
        )
        .await;
    assert_eq!(bad.status, StatusCode::BAD_REQUEST);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn pause_on_index_without_registered_pollers_returns_dormant_state() {
    let engine = quorix_http::new_engine().expect("engine");
    engine
        .create_index(
            "dormant",
            br#"{"settings":{"number_of_shards":1,"number_of_replicas":0}}"#,
        )
        .expect("create index");
    let node = start_node(engine).await;

    let initial = node.get("/dormant/ingestion/_state").await;
    assert_eq!(initial.status, StatusCode::OK);
    let initial_json = initial.json();
    assert_eq!(initial_json["_shards"]["total"], json!(1));
    assert_eq!(
        initial_json["ingestion_state"]["dormant"][0]["shard"],
        json!(0)
    );

    let paused = node.post_empty("/dormant/ingestion/_pause").await;
    assert_eq!(paused.status, StatusCode::OK);
    let paused_json = paused.json();
    assert_eq!(paused_json["acknowledged"], json!(true));
    assert_eq!(
        paused_json["ingestion_state"]["dormant"][0]["poller_state"],
        json!("PAUSED")
    );

    let resumed = node.post("/dormant/ingestion/_resume", "{}").await;
    assert_eq!(resumed.status, StatusCode::OK);
    assert_eq!(
        resumed.json()["ingestion_state"]["dormant"][0]["poller_state"],
        json!("POLLING")
    );
}
