//! A shard whose files cannot be read at the start stays closed: the node starts, says red, keeps
//! the files as they are, and serves the other indices.

#![deny(unsafe_code)]
#![cfg(not(miri))]

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

use quorix_cli::{NodeConfig, QuorixNode, http_request};
use serde_json::{Value, json};

use crate::cluster_support::{TempDir, addr, stop, wait_for};

fn config(dir: &TempDir) -> NodeConfig {
    NodeConfig {
        node_name: "one".to_owned(),
        http_port: 0,
        transport_port: 0,
        transport_control_port: 0,
        path_data: vec![dir.0.join("data")],
        disk_watermarks: quorix_cli::DiskWatermarks::disabled_for_tests(),
        ..NodeConfig::default()
    }
}

async fn call(node: &QuorixNode, method: &str, path: &str, body: &str) -> (u16, Value) {
    let reply = http_request(addr(node), method, path, body)
        .await
        .expect("http request");
    let json = reply.json().unwrap_or(Value::String(reply.body.clone()));
    (reply.status, json)
}

/// Every file under `dir` with its bytes.
fn files(dir: &Path) -> BTreeMap<PathBuf, Vec<u8>> {
    let mut out = BTreeMap::new();
    let mut open = vec![dir.to_owned()];
    while let Some(next) = open.pop() {
        for entry in std::fs::read_dir(next).expect("read directory") {
            let path = entry.expect("entry").path();
            if path.is_dir() {
                open.push(path);
            } else {
                let bytes = std::fs::read(&path).expect("read file");
                out.insert(path, bytes);
            }
        }
    }
    out
}

/// The directory of the only index there is and the segment file in it.
fn only_index(dir: &TempDir) -> (PathBuf, PathBuf) {
    let mut found = std::fs::read_dir(dir.0.join("data/nodes/0/indices")).expect("indices");
    let index = found.next().expect("one index").expect("entry").path();
    let segment = files(&index)
        .into_keys()
        .find(|path| path.extension().is_some_and(|e| e == "qseg"))
        .expect("a segment");
    (index, segment)
}

#[tokio::test(flavor = "multi_thread")]
async fn a_damaged_shard_stays_closed_and_the_node_starts() {
    let dir = TempDir::new("damaged-shard");
    let node = QuorixNode::start(config(&dir)).await.expect("start");
    // "bad" first, while its directory is the only one.
    let mut closed = None;
    for index in ["bad", "good"] {
        let path = format!("/{index}/_doc/1?refresh=true");
        assert_eq!(call(&node, "PUT", &path, r#"{"t":"x"}"#).await.0, 201);
        let flush = format!("/{index}/_flush");
        assert_eq!(call(&node, "POST", &flush, "").await.0, 200);
        closed.get_or_insert_with(|| only_index(&dir));
    }
    let (index_dir, segment) = closed.expect("the files of bad");
    stop(node).await;
    let whole = std::fs::read(&segment).expect("segment");
    std::fs::write(&segment, &whole[..whole.len() / 2]).expect("damage");
    let damaged = files(&index_dir);

    let node = QuorixNode::start(config(&dir))
        .await
        .expect("start with it");
    let (_, health) = call(&node, "GET", "/_cluster/health?timeout=1s", "").await;
    assert_eq!(health["status"], "red", "{health}");
    let (_, rows) = call(
        &node,
        "GET",
        "/_cat/shards/bad?format=json&h=state,unassigned.reason",
        "",
    )
    .await;
    assert_eq!(
        rows[0],
        json!({"state": "UNASSIGNED", "unassigned.reason": "ALLOCATION_FAILED"})
    );
    let explain = r#"{"index":"bad","shard":0,"primary":true}"#;
    let (_, why) = call(&node, "POST", "/_cluster/allocation/explain", explain).await;
    assert_eq!(why["can_allocate"], "no", "{why}");
    assert_eq!(why["unassigned_info"]["reason"], "ALLOCATION_FAILED");
    assert!(why["unassigned_info"]["details"].is_string(), "{why}");
    let (status, stats) = call(&node, "GET", "/bad/_stats?level=shards", "").await;
    assert_eq!(
        (status, &stats["_shards"]["successful"]),
        (200, &json!(0)),
        "{stats}"
    );
    assert_eq!(stats["indices"]["bad"]["shards"], json!({}), "{stats}");

    let (status, reply) = call(&node, "PUT", "/bad/_doc/2", r#"{"t":"y"}"#).await;
    assert_eq!(status, 503);
    assert_eq!(reply["error"]["type"], "unavailable_shards_exception");
    let bulk = "{\"index\":{\"_index\":\"bad\",\"_id\":\"3\"}}\n{}\n{\"index\":{\"_index\":\"good\",\"_id\":\"3\"}}\n{}\n";
    let (_, reply) = call(&node, "POST", "/_bulk", bulk).await;
    assert_eq!(reply["items"][0]["index"]["status"], 503, "{reply}");
    assert_eq!(reply["items"][1]["index"]["status"], 201, "{reply}");
    let (_, found) = call(&node, "GET", "/bad,good/_search", "").await;
    assert_eq!(found["_shards"]["total"], 2, "{found}");
    assert_eq!(found["_shards"]["successful"], 1, "{found}");

    let reroute = r#"{"commands":[{"allocate_empty_primary":{"index":"bad","shard":0,"node":"one","accept_data_loss":true}}]}"#;
    let (status, reply) = call(&node, "POST", "/_cluster/reroute", reroute).await;
    assert_eq!(status, 400, "{reply}");
    assert!(reply.to_string().contains("could not be opened"), "{reply}");
    for request in ["/_flush", "/_refresh", "/_forcemerge"] {
        assert_eq!(call(&node, "POST", request, "").await.0, 200);
    }
    assert_eq!(files(&index_dir), damaged, "the files are left as they are");

    // With whole files again a request for another try opens the shard, without a restart.
    std::fs::write(&segment, &whole).expect("repair");
    let (status, reply) = call(&node, "POST", "/_cluster/reroute?retry_failed=true", "").await;
    assert_eq!(status, 200, "{reply}");
    let (_, health) = call(&node, "GET", "/_cluster/health?timeout=1s", "").await;
    assert_ne!(health["status"], "red", "{health}");
    assert_eq!(call(&node, "GET", "/bad/_doc/1", "").await.0, 200);
    assert_eq!(call(&node, "PUT", "/bad/_doc/2", "{}").await.0, 201);
    stop(node).await;

    // Deleting a closed index removes its files.
    std::fs::write(&segment, &whole[..whole.len() / 2]).expect("damage again");
    let node = QuorixNode::start(config(&dir)).await.expect("start again");
    assert_eq!(call(&node, "DELETE", "/bad", "").await.0, 200);
    assert!(
        files(index_dir.parent().expect("indices"))
            .keys()
            .all(|p| !p.starts_with(&index_dir))
    );
    let (_, health) = call(&node, "GET", "/_cluster/health?timeout=1s", "").await;
    assert_ne!(health["status"], "red", "{health}");
    stop(node).await;
}

#[tokio::test(flavor = "multi_thread")]
async fn a_shard_closed_by_a_passing_error_opens_by_itself() {
    let dir = TempDir::new("passing-error");
    let node = QuorixNode::start(config(&dir)).await.expect("start");
    for id in 1..=3 {
        let path = format!("/bad/_doc/{id}");
        assert_eq!(call(&node, "PUT", &path, r#"{"t":"x"}"#).await.0, 201);
    }
    let (index_dir, _) = {
        assert_eq!(call(&node, "POST", "/bad/_flush", "").await.0, 200);
        only_index(&dir)
    };
    stop(node).await;
    // The directory of the log cannot be opened, as with a disk that answers with errors.
    let wal = index_dir.join("0/wal");
    let away = index_dir.join("0/wal.away");
    std::fs::rename(&wal, &away).expect("move the log away");
    std::fs::write(&wal, b"").expect("a file in its place");

    let node = QuorixNode::start(config(&dir))
        .await
        .expect("start with it");
    let (_, health) = call(&node, "GET", "/_cluster/health?timeout=1s", "").await;
    assert_eq!(health["status"], "red", "{health}");
    let explain = r#"{"index":"bad","shard":0,"primary":true}"#;
    wait_for("another try", || async {
        let (_, why) = call(&node, "POST", "/_cluster/allocation/explain", explain).await;
        why["unassigned_info"]["failed_allocation_attempts"]
            .as_u64()
            .is_some_and(|tries| tries > 1)
    })
    .await;

    std::fs::remove_file(&wal).expect("remove the file");
    std::fs::rename(&away, &wal).expect("the log is back");
    wait_for("the shard open again", || async {
        let (_, health) = call(&node, "GET", "/_cluster/health?timeout=1s", "").await;
        health["status"] != "red"
    })
    .await;
    let (_, found) = call(&node, "GET", "/bad/_count", "").await;
    assert_eq!(found["count"], 3, "{found}");
    assert_eq!(call(&node, "PUT", "/bad/_doc/4", "{}").await.0, 201);
    stop(node).await;
}
