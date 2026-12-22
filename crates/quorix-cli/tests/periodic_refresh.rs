//! Integration tests for the periodic background refresh scheduler and small-segment compaction.

#![deny(unsafe_code)]
#![cfg(not(miri))]

use std::net::{SocketAddr, TcpListener};
use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{Duration, Instant};

use quorix_cli::{NodeConfig, QuorixNode, http_request};
use serde_json::{Value, json};

struct TempDir {
    path: PathBuf,
}

impl TempDir {
    fn new(label: &str) -> Self {
        static COUNTER: AtomicU64 = AtomicU64::new(1);
        let id = COUNTER.fetch_add(1, Ordering::Relaxed);
        let path = std::env::temp_dir().join(format!(
            "quorix-periodic-refresh-test-{label}-{}-{id}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&path);
        std::fs::create_dir_all(&path).expect("create temp dir");
        Self { path }
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.path);
    }
}

fn free_port() -> u16 {
    let listener = TcpListener::bind("127.0.0.1:0").expect("bind ephemeral port");
    listener.local_addr().expect("local_addr").port()
}

async fn start_node(label: &str) -> (QuorixNode, TempDir, SocketAddr) {
    let tmp = TempDir::new(label);
    let port = free_port();
    let cfg = NodeConfig {
        cluster_name: format!("quorix-{label}"),
        node_name: format!("node-{label}"),
        path_data: vec![tmp.path.clone()],
        network_host: "127.0.0.1".to_owned(),
        http_port: port,
        ..NodeConfig::default()
    };
    let node = QuorixNode::start(cfg).await.expect("start node");
    let addr = node.local_addr();
    (node, tmp, addr)
}

async fn req_json(addr: SocketAddr, method: &str, path: &str, body: Option<Value>) -> (u16, Value) {
    let payload = body
        .map(|v| serde_json::to_string(&v).expect("serialize body"))
        .unwrap_or_default();
    let reply = http_request(addr, method, path, &payload)
        .await
        .expect("http_request");
    let parsed: Value = reply.json().unwrap_or(Value::Null);
    (reply.status, parsed)
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn doc_without_refresh_becomes_visible_within_2s() {
    let (node, _tmp, addr) = start_node("auto-refresh").await;

    let (status, _) = req_json(
        addr,
        "PUT",
        "/products/_doc/1",
        Some(json!({ "name": "widget" })),
    )
    .await;
    assert!(status == 200 || status == 201, "unexpected status {status}");

    let deadline = Instant::now() + Duration::from_secs(2);
    let mut visible = false;
    while Instant::now() < deadline {
        let (st, body) = req_json(addr, "GET", "/products/_search", None).await;
        if st == 200 && body["hits"]["total"]["value"].as_u64() == Some(1) {
            visible = true;
            break;
        }
        tokio::time::sleep(Duration::from_millis(50)).await;
    }
    assert!(
        visible,
        "document written without ?refresh=true was not auto-refreshed within 2s"
    );

    node.shutdown_gracefully(Duration::from_secs(5))
        .await
        .expect("shutdown");
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn checkpoint_index_compacts_tiny_segments() {
    let (node, _tmp, addr) = start_node("compact-checkpoint").await;

    for round in 0..15u64 {
        for slot in 0..3u64 {
            let path = format!("/meta_checkpoint/_doc/cp-{slot}");
            let body = json!({ "slot": slot, "lsn": round * 10 + slot });
            let (status, _) = req_json(addr, "PUT", &path, Some(body)).await;
            assert!(status == 200 || status == 201, "unexpected status {status}");
        }
    }
    let (status, _) = req_json(addr, "POST", "/meta_checkpoint/_refresh", None).await;
    assert_eq!(status, 200);

    let engine = node.engine().expect("engine");
    // Tiered compaction runs on a background thread, so give it a bounded window to catch up.
    let deadline = std::time::Instant::now() + Duration::from_secs(5);
    let stats = loop {
        let stats = engine
            .index_stats("meta_checkpoint")
            .expect("checkpoint stats");
        if stats.segments_count <= quorix_index::BACKGROUND_SEGMENTS_PER_TIER as u64
            || std::time::Instant::now() >= deadline
        {
            break stats;
        }
        tokio::time::sleep(Duration::from_millis(25)).await;
        let _ = req_json(addr, "POST", "/meta_checkpoint/_refresh", None).await;
    };
    assert_eq!(stats.docs_count, 3);
    assert!(
        stats.segments_count <= quorix_index::BACKGROUND_SEGMENTS_PER_TIER as u64,
        "expected tiny checkpoint index to stay within one tier (8 segments), got {}",
        stats.segments_count
    );

    node.shutdown_gracefully(Duration::from_secs(5))
        .await
        .expect("shutdown");
}
