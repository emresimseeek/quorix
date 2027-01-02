//! Ingest throughput, parallel `_bulk`, automatic segment compaction, and
//! `_forcemerge?max_num_segments=N` integration tests.

#![deny(unsafe_code)]
#![cfg(not(miri))]

use std::collections::BTreeSet;
use std::net::{IpAddr, Ipv4Addr, SocketAddr};
use std::path::PathBuf;
use std::pin::pin;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use hyper::body::{Body, Bytes, Incoming};
use hyper::header::{CONTENT_TYPE, HeaderValue};
use hyper::{Method, Request, StatusCode};
use hyper_util::rt::TokioIo;
use quorix_common::{
    BreakerLimits, CircuitBreakerRegistry, IndexUuid, LocalWalMetadataStore, QuorixError,
    QuorixResult, SegmentUlid, ShardKey, ThreadPoolRegistry,
};
use quorix_http::{
    DEFAULT_INDEXING_BUFFER_BYTES, FullBytesBody, HttpServerConfig, NodePersistence,
    QuorixHttpServer, ServerHandle, SingleNodeEngine, UnifiedHttpHandler, WalBatchEntry, WalOp,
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

struct TestPersistence {
    root: PathBuf,
    wal_batches: AtomicUsize,
    wal_records: AtomicUsize,
    max_batch: AtomicUsize,
    retired: Mutex<Vec<SegmentUlid>>,
    last_active: Mutex<Vec<SegmentUlid>>,
    segment_writes: AtomicU64,
}

impl TestPersistence {
    fn new(root: PathBuf) -> Self {
        let _ = std::fs::remove_dir_all(&root);
        std::fs::create_dir_all(&root).expect("create persistence root");
        Self {
            root,
            wal_batches: AtomicUsize::new(0),
            wal_records: AtomicUsize::new(0),
            max_batch: AtomicUsize::new(0),
            retired: Mutex::new(Vec::new()),
            last_active: Mutex::new(Vec::new()),
            segment_writes: AtomicU64::new(0),
        }
    }

    fn shard_dir(&self, index: &str, key: ShardKey) -> PathBuf {
        self.root.join(format!(
            "{index}_{}_{}",
            key.uuid.to_hyphenated_string(),
            key.shard
        ))
    }

    fn qseg_files(&self) -> Vec<PathBuf> {
        let mut out = Vec::new();
        let Ok(entries) = std::fs::read_dir(&self.root) else {
            return out;
        };
        for dir_entry in entries.flatten() {
            if !dir_entry.path().is_dir() {
                continue;
            }
            if let Ok(files) = std::fs::read_dir(dir_entry.path()) {
                for file in files.flatten() {
                    let path = file.path();
                    if path.extension().and_then(|e| e.to_str()) == Some("qseg") {
                        out.push(path);
                    }
                }
            }
        }
        out
    }
}

impl NodePersistence for TestPersistence {
    fn on_index_created(&self, index: &str, key: ShardKey) -> QuorixResult<()> {
        std::fs::create_dir_all(self.shard_dir(index, key))?;
        Ok(())
    }

    fn on_index_deleted(&self, index: &str, key: ShardKey) -> QuorixResult<()> {
        let _ = std::fs::remove_dir_all(self.shard_dir(index, key));
        Ok(())
    }

    fn on_wal_record(
        &self,
        _index: &str,
        _key: ShardKey,
        _expected_epoch: u64,
        _op: &WalOp<'_>,
    ) -> QuorixResult<()> {
        Ok(())
    }

    fn on_wal_records_batch(
        &self,
        _index: &str,
        _key: ShardKey,
        _expected_epoch: u64,
        _primary_term: u64,
        records: Vec<WalBatchEntry>,
    ) -> QuorixResult<()> {
        self.wal_batches.fetch_add(1, Ordering::SeqCst);
        self.wal_records.fetch_add(records.len(), Ordering::SeqCst);
        self.max_batch.fetch_max(records.len(), Ordering::SeqCst);
        Ok(())
    }

    fn on_segment_flushed(
        &self,
        index: &str,
        key: ShardKey,
        _expected_epoch: u64,
        ulid: SegmentUlid,
        _doc_count: u32,
        qseg_bytes: &[u8],
        _file_xxh3_128: u128,
        active_segments: &[(SegmentUlid, u32, u64, u128)],
        _max_seq_no: u64,
        _primary_term: u64,
    ) -> QuorixResult<()> {
        let dir = self.shard_dir(index, key);
        std::fs::create_dir_all(&dir)?;
        std::fs::write(dir.join(format!("seg_{ulid}.qseg")), qseg_bytes)?;
        self.last_active
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .clear();
        self.last_active
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .extend(active_segments.iter().map(|(u, ..)| *u));
        self.segment_writes.fetch_add(1, Ordering::SeqCst);
        Ok(())
    }

    fn on_segments_replaced(
        &self,
        _index: &str,
        _key: ShardKey,
        _expected_epoch: u64,
        active_segments: &[(SegmentUlid, u32, u64, u128)],
        _max_seq_no: u64,
        _primary_term: u64,
    ) -> QuorixResult<()> {
        let mut guard = self.last_active.lock().unwrap_or_else(|p| p.into_inner());
        guard.clear();
        guard.extend(active_segments.iter().map(|(u, ..)| *u));
        Ok(())
    }

    fn on_segments_retired(
        &self,
        index: &str,
        key: ShardKey,
        _expected_epoch: u64,
        ulids: &[SegmentUlid],
    ) -> QuorixResult<()> {
        let dir = self.shard_dir(index, key);
        for ulid in ulids {
            let path = dir.join(format!("seg_{ulid}.qseg"));
            match std::fs::remove_file(&path) {
                Ok(()) => {}
                Err(err) if err.kind() == std::io::ErrorKind::NotFound => {}
                Err(err) => {
                    return Err(QuorixError::Io {
                        reason: format!("remove {}: {err}", path.display()),
                        caused_by: None,
                    });
                }
            }
        }
        self.retired
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .extend_from_slice(ulids);
        Ok(())
    }
}

struct Node {
    addr: SocketAddr,
    conn: tokio::sync::Mutex<Option<hyper::client::conn::http1::SendRequest<FullBytesBody>>>,
    engine: Arc<SingleNodeEngine>,
    persistence: Arc<TestPersistence>,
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
}

fn breakers() -> CircuitBreakerRegistry {
    let limit = 512 * 1024 * 1024;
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

impl Node {
    async fn start(tag: &str) -> Self {
        let dir = std::env::temp_dir().join(format!(
            "quorix-ingest-test-{tag}-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map_or(0, |d| d.as_nanos())
        ));
        let persistence = Arc::new(TestPersistence::new(dir));
        let store = Arc::new(LocalWalMetadataStore::in_memory(
            IndexUuid::from_bytes([0xAB; 16]),
            "ingest-test",
        ));
        let pools = Arc::new(ThreadPoolRegistry::with_default_for_cores(4).expect("thread pools"));
        let engine = quorix_http::engine_with_store_and_persistence(
            store,
            pools,
            DEFAULT_INDEXING_BUFFER_BYTES,
            Some(Arc::clone(&persistence) as Arc<dyn NodePersistence>),
        )
        .expect("engine");
        let config = HttpServerConfig::default()
            .with_bind_addr(SocketAddr::new(IpAddr::V4(Ipv4Addr::LOCALHOST), 0))
            .with_header_read_timeout(Duration::from_secs(5));
        let info = config.handshake.clone();
        let server = QuorixHttpServer::bind(config, breakers())
            .await
            .expect("bind");
        let addr = server.local_addr();
        let handler = Arc::new(UnifiedHttpHandler::new(Arc::clone(&engine), info));
        let handle = server.start(handler);
        Self {
            addr,
            conn: tokio::sync::Mutex::new(None),
            engine,
            persistence,
            handle: Some(handle),
        }
    }

    async fn send(&self, method: Method, uri: &str, body: String, ndjson: bool) -> Reply {
        let mut conn = self.conn.lock().await;
        if let Some(sender) = conn.as_mut()
            && (sender.is_closed() || sender.ready().await.is_err())
        {
            *conn = None;
        }
        if conn.is_none() {
            let stream = TcpStream::connect(self.addr).await.expect("connect");
            let (sender, driver) = hyper::client::conn::http1::handshake(TokioIo::new(stream))
                .await
                .expect("handshake");
            tokio::spawn(async move {
                let _ = driver.await;
            });
            *conn = Some(sender);
        }
        let sender = conn.as_mut().expect("connection initialized");
        let mut builder = Request::builder().method(method).uri(uri);
        if !body.is_empty() {
            let content_type = if ndjson {
                "application/x-ndjson"
            } else {
                "application/json"
            };
            builder = builder.header(CONTENT_TYPE, HeaderValue::from_static(content_type));
        }
        let req = builder
            .body(FullBytesBody::new(Bytes::from(body.into_bytes())))
            .expect("req");
        let resp = sender.send_request(req).await.expect("send");
        let close = resp
            .headers()
            .get(hyper::header::CONNECTION)
            .is_some_and(|v| v.as_bytes().eq_ignore_ascii_case(b"close"));
        let status = resp.status();
        let body = read_response_bytes(resp.into_body()).await;
        if close {
            *conn = None;
        }
        Reply { status, body }
    }

    async fn call(&self, method: Method, uri: &str, body: &str) -> Reply {
        self.send(method, uri, body.to_owned(), false).await
    }

    async fn shutdown(mut self) {
        *self.conn.lock().await = None;
        if let Some(handle) = self.handle.take() {
            handle.shutdown_and_wait().await.expect("shutdown");
        }
    }
}

fn ids_from_hits(value: &Value) -> BTreeSet<String> {
    value["hits"]["hits"]
        .as_array()
        .expect("hits array")
        .iter()
        .map(|hit| hit["_id"].as_str().expect("_id").to_owned())
        .collect()
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn parallel_bulk_10k_docs_exact_count_and_single_wal_batch() {
    let node = Node::start("bulk10k").await;
    assert_eq!(
        node.call(
            Method::PUT,
            "/bulk10k",
            r#"{"mappings":{"properties":{"msg":{"type":"text"},"tag":{"type":"keyword"},"n":{"type":"long"}}}}"#
        )
        .await
        .status,
        StatusCode::OK
    );

    let mut body = String::with_capacity(10_000 * 130);
    for i in 0..10_000u64 {
        body.push_str(&format!(
            "{{\"index\":{{\"_id\":\"doc-{i}\"}}}}\n{{\"msg\":\"parallel ingest document {i} common token\",\"tag\":\"t{}\",\"n\":{i}}}\n",
            i % 17
        ));
    }

    let reply = node
        .send(Method::POST, "/bulk10k/_bulk?refresh=true", body, true)
        .await;
    assert_eq!(reply.status, StatusCode::OK, "bulk status");
    let json = reply.json();
    assert_eq!(json["errors"], false, "bulk errors: {json}");
    assert_eq!(json["items"].as_array().expect("items").len(), 10_000);
    let created = String::from_utf8_lossy(&reply.body)
        .matches("\"result\":\"created\"")
        .count();
    assert_eq!(created, 10_000);

    // One `_bulk` request targeting one index must group-commit in exactly one WAL batch.
    assert_eq!(node.persistence.wal_batches.load(Ordering::SeqCst), 1);
    assert_eq!(node.persistence.wal_records.load(Ordering::SeqCst), 10_000);
    assert_eq!(node.persistence.max_batch.load(Ordering::SeqCst), 10_000);

    let count = node
        .call(
            Method::POST,
            "/bulk10k/_search",
            r#"{"query":{"range":{"n":{"gte":0,"lt":10000}}},"size":0,"track_total_hits":true}"#,
        )
        .await;
    assert_eq!(count.status, StatusCode::OK);
    assert_eq!(count.json()["hits"]["total"]["value"], 10_000);

    let term = node
        .call(
            Method::POST,
            "/bulk10k/_search",
            r#"{"query":{"term":{"tag":"t7"}},"size":0,"track_total_hits":true}"#,
        )
        .await;
    assert_eq!(term.status, StatusCode::OK);
    assert_eq!(term.json()["hits"]["total"]["value"], 588);

    node.shutdown().await;
}

/// Unrefreshed documents of a pooled multi-chunk `_bulk` must be served by realtime GET from
/// their own bytes, and the per-item response order must match the request order.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn pooled_bulk_keeps_item_order_and_serves_realtime_get_before_refresh() {
    let node = Node::start("bulkpending").await;
    assert_eq!(
        node.call(
            Method::PUT,
            "/bulkpending",
            r#"{"mappings":{"properties":{"msg":{"type":"text"},"n":{"type":"long"}}}}"#
        )
        .await
        .status,
        StatusCode::OK
    );

    let total = 3_000u64;
    let mut body = String::with_capacity(total as usize * 90);
    for i in 0..total {
        body.push_str(&format!(
            "{{\"index\":{{\"_id\":\"p-{i}\"}}}}\n{{\"msg\":\"pending doc {i}\",\"n\":{i}}}\n"
        ));
    }
    // No `refresh` parameter: the documents stay pending (unrefreshed).
    let reply = node
        .send(Method::POST, "/bulkpending/_bulk", body, true)
        .await;
    assert_eq!(reply.status, StatusCode::OK, "bulk status");
    let json = reply.json();
    assert_eq!(json["errors"], false, "bulk errors: {json}");
    let items = json["items"].as_array().expect("items");
    assert_eq!(items.len(), total as usize);
    for (i, item) in items.iter().enumerate() {
        assert_eq!(item["index"]["_id"], format!("p-{i}"), "item order at {i}");
        assert_eq!(item["index"]["status"], 201);
    }

    for i in [0u64, 1, 127, 128, 1_499, 1_500, 2_999] {
        let got = node
            .call(Method::GET, &format!("/bulkpending/_doc/p-{i}"), "")
            .await;
        assert_eq!(got.status, StatusCode::OK, "realtime get p-{i}");
        let doc = got.json();
        assert_eq!(doc["found"], true);
        assert_eq!(doc["_source"]["n"], i);
        assert_eq!(doc["_source"]["msg"], format!("pending doc {i}"));
    }

    // After a refresh the same documents come from the segments and pending is released.
    assert_eq!(
        node.call(Method::POST, "/bulkpending/_refresh", "")
            .await
            .status,
        StatusCode::OK
    );
    let got = node.call(Method::GET, "/bulkpending/_doc/p-2999", "").await;
    assert_eq!(got.json()["_source"]["n"], 2_999);

    node.shutdown().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn forcemerge_reaches_max_num_segments_and_removes_retired_qseg_files() {
    let node = Node::start("forcemerge").await;
    assert_eq!(
        node.call(
            Method::PUT,
            "/fm",
            r#"{"mappings":{"properties":{"msg":{"type":"text"},"code":{"type":"keyword"},"n":{"type":"long"}}}}"#
        )
        .await
        .status,
        StatusCode::OK
    );

    for i in 0..16u64 {
        let reply = node
            .call(
                Method::PUT,
                &format!("/fm/_doc/{i}?refresh=true"),
                &format!(r#"{{"msg":"alpha segment {i}","code":"C{i}","n":{i}}}"#),
            )
            .await;
        assert_eq!(reply.status, StatusCode::CREATED, "doc {i}");
    }

    // Run `_forcemerge` directly: it claims exclusion from any background merge, so the test does
    // not poll or depend on background compaction timing.
    let before = node.engine.index_stats("fm").expect("stats");
    assert!(
        before.segments_count >= 2,
        "expected multiple segments before forcemerge, got {}",
        before.segments_count
    );

    let fm = node
        .send(
            Method::POST,
            "/fm/_forcemerge?max_num_segments=2",
            String::new(),
            false,
        )
        .await;
    assert_eq!(fm.status, StatusCode::OK, "forcemerge status");
    assert_eq!(fm.json()["_shards"]["successful"], 1);

    let after = node.engine.index_stats("fm").expect("stats");
    assert!(
        after.segments_count <= 2 && after.segments_count >= 1,
        "forcemerge must yield <= 2 segments, got {}",
        after.segments_count
    );

    let files_after = node.persistence.qseg_files();
    assert_eq!(files_after.len() as u64, after.segments_count);
    let retired = node
        .persistence
        .retired
        .lock()
        .unwrap_or_else(|p| p.into_inner())
        .clone();
    assert!(!retired.is_empty(), "expected retired segments");
    for ulid in &retired {
        for path in &files_after {
            assert!(
                !path.to_string_lossy().contains(&ulid.to_string()),
                "retired qseg {ulid} still on disk"
            );
        }
    }
    let last_active = node
        .persistence
        .last_active
        .lock()
        .unwrap_or_else(|p| p.into_inner())
        .clone();
    assert_eq!(last_active.len() as u64, after.segments_count);

    // Search parity: every document still searchable exactly once.
    let all = node
        .call(
            Method::POST,
            "/fm/_search",
            r#"{"query":{"match_all":{}},"size":20,"track_total_hits":true}"#,
        )
        .await;
    assert_eq!(all.status, StatusCode::OK);
    let all_json = all.json();
    assert_eq!(all_json["hits"]["total"]["value"], 16);
    let ids = ids_from_hits(&all_json);
    let expected: BTreeSet<String> = (0..16).map(|i| i.to_string()).collect();
    assert_eq!(ids, expected);

    let alpha = node
        .call(
            Method::POST,
            "/fm/_search",
            r#"{"query":{"match":{"msg":"alpha"}},"size":0,"track_total_hits":true}"#,
        )
        .await;
    assert_eq!(alpha.status, StatusCode::OK);
    assert_eq!(alpha.json()["hits"]["total"]["value"], 16);

    // Forcemerge down to a single segment remains idempotent and keeps files consistent.
    let fm1 = node
        .send(
            Method::POST,
            "/fm/_forcemerge?max_num_segments=1",
            String::new(),
            false,
        )
        .await;
    assert_eq!(fm1.status, StatusCode::OK);
    let final_stats = node.engine.index_stats("fm").expect("stats");
    assert_eq!(final_stats.segments_count, 1);
    assert_eq!(node.persistence.qseg_files().len(), 1);
    let final_search = node
        .call(
            Method::POST,
            "/fm/_search",
            r#"{"query":{"match_all":{}},"size":0,"track_total_hits":true}"#,
        )
        .await;
    assert_eq!(final_search.json()["hits"]["total"]["value"], 16);

    node.shutdown().await;
}
