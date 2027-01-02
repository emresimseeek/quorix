//! Seeded model test driving random single-doc writes, `_bulk`, deletes, refreshes, force merges,
//! injected WAL failures with reopen, and full node restarts against a simple reference model.

use std::collections::{BTreeMap, BTreeSet};
use std::fs::File;
use std::io;
use std::os::unix::fs::MetadataExt;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicU32, Ordering};
use std::time::Duration;

use quorix_cli::{NodeConfig, QuorixNode, http_request};
use quorix_common::durability::{Observer, observe};
use serde_json::Value;

use crate::cluster_support::{TempDir, WAIT};

struct FailingWalDisk {
    data: PathBuf,
    failing: AtomicU32,
}

fn is_shard_log(dir: &Path, inode: u64) -> bool {
    std::fs::read_dir(dir)
        .into_iter()
        .flatten()
        .flatten()
        .any(|entry| {
            let path = entry.path();
            if path.is_dir() {
                return path.file_name().is_some_and(|name| name != "_state")
                    && is_shard_log(&path, inode);
            }
            path.extension().is_some_and(|ext| ext == "qwal")
                && path.metadata().is_ok_and(|meta| meta.ino() == inode)
        })
}

impl Observer for FailingWalDisk {
    fn file_sync(&self, file: &File) -> io::Result<()> {
        if self.failing.load(Ordering::Acquire) > 0
            && is_shard_log(&self.data, file.metadata()?.ino())
        {
            self.failing.fetch_sub(1, Ordering::AcqRel);
            return Err(io::Error::from_raw_os_error(5));
        }
        file.sync_all()
    }

    fn dir_sync(&self, dir: &Path) -> io::Result<()> {
        File::open(dir)?.sync_all()
    }

    fn wal_segment_bytes(&self) -> u64 {
        16 * 1024
    }
}

struct Rng(u64);

impl Rng {
    fn next_u64(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.0 = x;
        x
    }
}

async fn send(node: &QuorixNode, method: &str, path: &str, body: &str) -> (u16, String) {
    let resp = tokio::time::timeout(WAIT, http_request(node.local_addr(), method, path, body))
        .await
        .expect("request timed out")
        .expect("request failed");
    (resp.status, resp.body)
}

async fn start_node(data: &Path) -> QuorixNode {
    QuorixNode::start(NodeConfig {
        path_data: vec![data.to_path_buf()],
        network_host: "127.0.0.1".to_owned(),
        http_port: 0,
        ..NodeConfig::default()
    })
    .await
    .expect("node should start cleanly")
}

async fn wait_for_reopen(node: &QuorixNode, next_val: &mut i64, model: &mut BTreeMap<String, i64>) {
    let deadline = tokio::time::Instant::now() + WAIT;
    loop {
        let v = *next_val;
        *next_val += 1;
        let body = format!(r#"{{"v":{v}}}"#);
        let (status, _) = send(node, "PUT", "/m/_doc/probe", &body).await;
        if status < 300 {
            model.insert("probe".to_owned(), v);
            return;
        }
        assert!(
            tokio::time::Instant::now() < deadline,
            "shard did not reopen after injected WAL failure (last status {status})"
        );
        tokio::task::yield_now().await;
    }
}

async fn verify_model(
    node: &QuorixNode,
    model: &BTreeMap<String, i64>,
    refused_values: &BTreeSet<i64>,
    keys: &[&str],
) {
    let (status, _) = send(node, "POST", "/m/_refresh", "").await;
    assert_eq!(status, 200, "refresh should succeed after reopen/restart");
    for &id in keys {
        let (status, body) = send(node, "GET", &format!("/m/_doc/{id}"), "").await;
        match model.get(id) {
            Some(&expected) => {
                assert_eq!(status, 200, "acked doc {id} missing after restart/reopen");
                let json: Value = serde_json::from_str(&body).expect("valid get json");
                let got = json["_source"]["v"].as_i64().expect("v field");
                assert_eq!(got, expected, "doc {id} value mismatch");
                assert!(
                    !refused_values.contains(&got),
                    "refused write value {got} appeared in doc {id}"
                );
            }
            None => {
                assert_eq!(status, 404, "doc {id} should be absent: {body}");
            }
        }
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn shard_replace_model_preserves_acked_and_rejects_refused_ops() {
    let dir = TempDir::new("shard-replace-model");
    let data = dir.0.canonicalize().expect("dir").join("data");
    std::fs::create_dir_all(&data).expect("data");
    let disk = Arc::new(FailingWalDisk {
        data: data.clone(),
        failing: AtomicU32::new(0),
    });
    observe(Some(Arc::clone(&disk) as Arc<dyn Observer>));

    let mut node = start_node(&data).await;
    let (status, body) = send(
        &node,
        "PUT",
        "/m",
        r#"{"settings":{"number_of_replicas":0,"refresh_interval":"-1"},"mappings":{"properties":{"v":{"type":"long"}}}}"#,
    )
    .await;
    assert_eq!(status, 200, "create index: {body}");

    let keys = ["k0", "k1", "k2", "k3", "k4", "k5", "probe"];
    let mut rng = Rng(0x5eed_f1f2_f500_0001);
    let mut model: BTreeMap<String, i64> = BTreeMap::new();
    let mut refused_values: BTreeSet<i64> = BTreeSet::new();
    let mut next_val = 1_i64;

    for step in 0..80_u32 {
        let choice = rng.next_u64() % 10;
        let id = keys[(rng.next_u64() as usize) % (keys.len() - 1)];
        match choice {
            // Single-doc write
            0..=2 => {
                let v = next_val;
                next_val += 1;
                let (status, _) = send(
                    &node,
                    "PUT",
                    &format!("/m/_doc/{id}"),
                    &format!(r#"{{"v":{v}}}"#),
                )
                .await;
                if status < 300 {
                    model.insert(id.to_owned(), v);
                } else {
                    refused_values.insert(v);
                }
            }
            // Multi-item _bulk
            3..=4 => {
                let mut ndjson = String::new();
                let mut sent: Vec<(String, i64)> = Vec::new();
                for _ in 0..3 {
                    let bid = keys[(rng.next_u64() as usize) % (keys.len() - 1)];
                    let v = next_val;
                    next_val += 1;
                    ndjson.push_str(&format!(
                        "{{\"index\":{{\"_index\":\"m\",\"_id\":\"{bid}\"}}}}\n{{\"v\":{v}}}\n"
                    ));
                    sent.push((bid.to_owned(), v));
                }
                let (status, body) = send(&node, "POST", "/_bulk", &ndjson).await;
                if status < 300 {
                    let parsed: Value = serde_json::from_str(&body).expect("bulk json");
                    let items = parsed["items"].as_array().expect("bulk items");
                    for ((bid, v), item) in sent.into_iter().zip(items) {
                        let item_status = item["index"]["status"].as_u64().unwrap_or(500);
                        if item_status < 300 {
                            model.insert(bid, v);
                        } else {
                            refused_values.insert(v);
                        }
                    }
                } else {
                    for (_, v) in sent {
                        refused_values.insert(v);
                    }
                }
            }
            // Delete
            5 => {
                let (status, _) = send(&node, "DELETE", &format!("/m/_doc/{id}"), "").await;
                if status < 300 || status == 404 {
                    model.remove(id);
                }
            }
            // Refresh
            6 => {
                let (status, _) = send(&node, "POST", "/m/_refresh", "").await;
                assert!(status == 200 || status == 503, "refresh status {status}");
            }
            // Force merge
            7 => {
                let (status, _) =
                    send(&node, "POST", "/m/_forcemerge?max_num_segments=1", "").await;
                assert!(status == 200 || status == 503, "merge status {status}");
            }
            // Injected WAL failure + reopen
            8 => {
                let fail_count = if step % 2 == 0 { 1 } else { 2 };
                disk.failing.store(fail_count, Ordering::Release);
                let v = next_val;
                next_val += 1;
                let (status, _) = send(
                    &node,
                    "PUT",
                    &format!("/m/_doc/{id}"),
                    &format!(r#"{{"v":{v}}}"#),
                )
                .await;
                assert!(
                    status >= 500,
                    "injected wal failure must fail write, got {status}"
                );
                refused_values.insert(v);
                disk.failing.store(0, Ordering::Release);
                wait_for_reopen(&node, &mut next_val, &mut model).await;
                verify_model(&node, &model, &refused_values, &keys).await;
            }
            // Full restart
            _ => {
                disk.failing.store(0, Ordering::Release);
                node.shutdown_gracefully(Duration::from_secs(5))
                    .await
                    .expect("shutdown");
                node = start_node(&data).await;
                verify_model(&node, &model, &refused_values, &keys).await;
            }
        }
    }

    disk.failing.store(0, Ordering::Release);
    node.shutdown_gracefully(Duration::from_secs(5))
        .await
        .expect("shutdown");
    let final_node = start_node(&data).await;
    verify_model(&final_node, &model, &refused_values, &keys).await;
    final_node
        .shutdown_gracefully(Duration::from_secs(5))
        .await
        .expect("final shutdown");
    observe(None);
}
