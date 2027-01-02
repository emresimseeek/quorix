//! The data path of snapshots on a node with files on disk: a snapshot copies the committed
//! files into the repository, a second one copies only what changed, and a restore gives an
//! index with the same documents, versions and routing.

#![deny(unsafe_code)]
#![cfg(not(miri))]

use std::net::SocketAddr;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Duration;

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
            "quorix-snapshot-data-{label}-{}-{id}",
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

async fn start_node(tmp: &TempDir) -> (QuorixNode, SocketAddr) {
    let repo_root = tmp.path.join("repos");
    std::fs::create_dir_all(&repo_root).expect("repo root");
    let cfg = NodeConfig {
        cluster_name: "snapshot-data".to_owned(),
        node_name: "snapshot-data-node".to_owned(),
        path_data: vec![tmp.path.join("data")],
        path_repo: vec![repo_root],
        network_host: "127.0.0.1".to_owned(),
        http_port: 0,
        disk_watermarks: quorix_cli::DiskWatermarks::disabled_for_tests(),
        ..NodeConfig::default()
    };
    let node = QuorixNode::start(cfg).await.expect("start node");
    let addr = node.local_addr();
    (node, addr)
}

async fn call(addr: SocketAddr, method: &str, path: &str, body: Value) -> (u16, Value) {
    let payload = if body.is_null() {
        String::new()
    } else {
        body.to_string()
    };
    let reply = http_request(addr, method, path, &payload)
        .await
        .expect("http_request");
    (reply.status, reply.json().unwrap_or(Value::Null))
}

fn blob_files(root: &Path) -> Vec<PathBuf> {
    let mut found = Vec::new();
    let mut stack = vec![root.to_path_buf()];
    while let Some(dir) = stack.pop() {
        for entry in std::fs::read_dir(&dir).expect("read dir").flatten() {
            let path = entry.path();
            if path.is_dir() {
                stack.push(path);
            } else if path
                .parent()
                .and_then(Path::file_name)
                .is_some_and(|n| n == "blobs")
            {
                found.push(path);
            }
        }
    }
    found.sort();
    found
}

async fn status_of(addr: SocketAddr, snapshot: &str) -> Value {
    let (st, body) = call(
        addr,
        "GET",
        &format!("/_snapshot/repo1/{snapshot}/_status"),
        Value::Null,
    )
    .await;
    assert_eq!(st, 200, "{body}");
    body["snapshots"][0]["stats"].clone()
}

async fn doc(addr: SocketAddr, index: &str, id: &str, routing: &str) -> Value {
    let (st, body) = call(
        addr,
        "GET",
        &format!("/{index}/_doc/{id}?routing={routing}"),
        Value::Null,
    )
    .await;
    assert_eq!(st, 200, "{body}");
    json!({
        "version": body["_version"],
        "seq_no": body["_seq_no"],
        "routing": body["_routing"],
        "source": body["_source"],
    })
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_restored_index_equals_the_snapshot_and_the_second_snapshot_copies_only_changes() {
    let tmp = TempDir::new("roundtrip");
    let (node, addr) = start_node(&tmp).await;

    let (st, body) = call(
        addr,
        "PUT",
        "/_snapshot/repo1",
        json!({"type": "fs", "settings": {"location": "repo1"}}),
    )
    .await;
    assert_eq!(st, 200, "{body}");

    let (st, body) = call(
        addr,
        "PUT",
        "/src",
        json!({
            "settings": {"index.knn": true, "number_of_replicas": 0},
            "mappings": {"properties": {
                "msg": {"type": "text"},
                "emb": {"type": "knn_vector", "dimension": 2},
                "items": {"type": "nested", "properties": {"k": {"type": "keyword"}}},
                "rel": {"type": "join", "relations": {"parent": "child"}}
            }}
        }),
    )
    .await;
    assert_eq!(st, 200, "{body}");
    for (id, routing, msg) in [("1", "a", "alpha"), ("2", "b", "beta")] {
        let (st, body) = call(
            addr,
            "PUT",
            &format!("/src/_doc/{id}?routing={routing}&refresh=true"),
            json!({"msg": msg, "emb": [1.0, 0.5], "items": [{"k": "x"}], "rel": "parent"}),
        )
        .await;
        assert!(st == 200 || st == 201, "{body}");
    }
    // Two more writes of document 1 make its version 3.
    for msg in ["alpha two", "alpha three"] {
        let (st, body) = call(
            addr,
            "PUT",
            "/src/_doc/1?routing=a&refresh=true",
            json!({"msg": msg, "emb": [1.0, 0.5], "items": [{"k": "x"}], "rel": "parent"}),
        )
        .await;
        assert!(st == 200 || st == 201, "{body}");
    }

    let (st, body) = call(
        addr,
        "PUT",
        "/_snapshot/repo1/s1?wait_for_completion=true",
        json!({"indices": "src"}),
    )
    .await;
    assert_eq!(st, 200, "{body}");
    assert_eq!(body["snapshot"]["state"], "SUCCESS", "{body}");
    assert_eq!(body["snapshot"]["shards"]["failed"], 0);
    let first = status_of(addr, "s1").await;
    assert!(first["total"]["file_count"].as_u64().expect("count") > 0);
    assert_eq!(first["incremental"], first["total"]);

    // A change adds files; the second snapshot copies only those.
    let (st, body) = call(
        addr,
        "PUT",
        "/src/_doc/3?routing=c&refresh=true",
        json!({"msg": "gamma", "emb": [0.0, 1.0], "items": [], "rel": "parent"}),
    )
    .await;
    assert!(st == 200 || st == 201, "{body}");
    let (st, body) = call(
        addr,
        "PUT",
        "/_snapshot/repo1/s2?wait_for_completion=true",
        json!({"indices": "src"}),
    )
    .await;
    assert_eq!(st, 200, "{body}");
    let second = status_of(addr, "s2").await;
    let incr = second["incremental"]["size_in_bytes"]
        .as_u64()
        .expect("size");
    let total = second["total"]["size_in_bytes"].as_u64().expect("size");
    assert!(incr > 0 && incr < total, "{second}");

    // Nothing changed since: no data is copied, only the commit is written.
    let blobs_s2 = blob_files(&tmp.path.join("repos"));
    let (st, body) = call(
        addr,
        "PUT",
        "/_snapshot/repo1/s3?wait_for_completion=true",
        json!({"indices": "src"}),
    )
    .await;
    assert_eq!(st, 200, "{body}");
    let third = status_of(addr, "s3").await;
    assert_eq!(third["incremental"]["file_count"], 1, "{third}");
    assert!(
        third["incremental"]["size_in_bytes"]
            .as_u64()
            .expect("size")
            < 1024
    );
    assert_eq!(blob_files(&tmp.path.join("repos")), blobs_s2);

    // The first snapshot goes; the second is restored in full.
    let blobs_before = blob_files(&tmp.path.join("repos")).len();
    let (st, _) = call(addr, "DELETE", "/_snapshot/repo1/s1", Value::Null).await;
    assert_eq!(st, 200);
    assert!(blob_files(&tmp.path.join("repos")).len() <= blobs_before);
    let (st, body) = call(
        addr,
        "POST",
        "/_snapshot/repo1/s2/_restore?wait_for_completion=true",
        json!({"rename_pattern": "src", "rename_replacement": "dst"}),
    )
    .await;
    assert_eq!(st, 200, "{body}");
    assert_eq!(body["snapshot"]["shards"]["failed"], 0, "{body}");

    for (id, routing) in [("1", "a"), ("2", "b"), ("3", "c")] {
        assert_eq!(
            doc(addr, "dst", id, routing).await,
            doc(addr, "src", id, routing).await,
            "document {id}"
        );
    }
    assert_eq!(doc(addr, "dst", "1", "a").await["version"], 3);
    let query = json!({"query": {"match": {"msg": "gamma"}}, "size": 10});
    let (_, src_hits) = call(addr, "POST", "/src/_search", query.clone()).await;
    let (_, dst_hits) = call(addr, "POST", "/dst/_search", query).await;
    assert_eq!(src_hits["hits"]["total"], dst_hits["hits"]["total"]);
    assert_eq!(dst_hits["hits"]["total"]["value"], 1);
    let nested =
        json!({"query": {"nested": {"path": "items", "query": {"term": {"items.k": "x"}}}}});
    let (_, n_src) = call(addr, "POST", "/src/_search", nested.clone()).await;
    let (_, n_dst) = call(addr, "POST", "/dst/_search", nested).await;
    assert_eq!(n_src["hits"]["total"], n_dst["hits"]["total"]);
    let knn = json!({"size": 3, "query": {"knn": {"emb": {"vector": [1.0, 0.5], "k": 3}}}});
    let (_, k_src) = call(addr, "POST", "/src/_search", knn.clone()).await;
    let (_, k_dst) = call(addr, "POST", "/dst/_search", knn).await;
    let ids = |v: &Value| -> Vec<String> {
        v["hits"]["hits"]
            .as_array()
            .map(|a| a.iter().map(|h| h["_id"].to_string()).collect())
            .unwrap_or_default()
    };
    assert_eq!(ids(&k_src), ids(&k_dst));

    // A restore over an open index is refused, and the index stays as it was.
    let (st, _) = call(
        addr,
        "POST",
        "/_snapshot/repo1/s2/_restore?wait_for_completion=true",
        json!({"rename_pattern": "src", "rename_replacement": "dst"}),
    )
    .await;
    assert!(st >= 400);
    assert_eq!(doc(addr, "dst", "1", "a").await["version"], 3);

    // A damaged blob is refused, and the restore leaves no index behind.
    let blobs = blob_files(&tmp.path.join("repos"));
    let victim = blobs.first().expect("a blob").clone();
    let original = std::fs::read(&victim).expect("read blob");
    let mut damaged = original.clone();
    damaged[0] ^= 0xff;
    std::fs::write(&victim, &damaged).expect("damage");
    let (st, body) = call(
        addr,
        "POST",
        "/_snapshot/repo1/s2/_restore?wait_for_completion=true",
        json!({"rename_pattern": "src", "rename_replacement": "dst2"}),
    )
    .await;
    assert_eq!(st, 500, "{body}");
    let (st, _) = call(addr, "GET", "/dst2", Value::Null).await;
    assert_eq!(st, 404);
    std::fs::write(&victim, &original).expect("repair");

    // A blob that no snapshot uses is removed by a cleanup, the others stay.
    let stray = victim.with_file_name("00000000000000000000000000000000");
    std::fs::write(&stray, b"left by an interrupted snapshot").expect("stray");
    let (st, body) = call(addr, "POST", "/_snapshot/repo1/_cleanup", Value::Null).await;
    assert_eq!(st, 200, "{body}");
    assert_eq!(body["results"]["deleted_blobs"], 1, "{body}");
    assert!(!stray.exists());
    let (st, body) = call(
        addr,
        "POST",
        "/_snapshot/repo1/s2/_restore?wait_for_completion=true",
        json!({"rename_pattern": "src", "rename_replacement": "dst3"}),
    )
    .await;
    assert_eq!(st, 200, "{body}");

    // _cat/snapshots lists what is in the repository.
    let reply = http_request(addr, "GET", "/_cat/snapshots/repo1?format=json", "")
        .await
        .expect("cat");
    let rows = reply.json().expect("json");
    assert_eq!(rows.as_array().map(Vec::len), Some(2), "{rows}");

    node.shutdown_gracefully(Duration::from_secs(30))
        .await
        .expect("shutdown");
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_closed_index_is_snapshotted_and_restored_closed() {
    let tmp = TempDir::new("closed");
    let (node, addr) = start_node(&tmp).await;
    let (st, _) = call(
        addr,
        "PUT",
        "/_snapshot/repo1",
        json!({"type": "fs", "settings": {"location": "repo1"}}),
    )
    .await;
    assert_eq!(st, 200);
    let (st, body) = call(
        addr,
        "PUT",
        "/shut/_doc/1?refresh=true",
        json!({"msg": "kept"}),
    )
    .await;
    assert!(st == 200 || st == 201, "{body}");
    let (st, _) = call(addr, "POST", "/shut/_close", Value::Null).await;
    assert_eq!(st, 200);
    let (st, body) = call(
        addr,
        "PUT",
        "/_snapshot/repo1/closed?wait_for_completion=true",
        json!({"indices": "shut"}),
    )
    .await;
    assert_eq!(st, 200, "{body}");
    assert_eq!(body["snapshot"]["state"], "SUCCESS", "{body}");
    let (st, body) = call(
        addr,
        "POST",
        "/_snapshot/repo1/closed/_restore?wait_for_completion=true",
        json!({"rename_pattern": "shut", "rename_replacement": "again"}),
    )
    .await;
    assert_eq!(st, 200, "{body}");
    let (st, _) = call(addr, "POST", "/again/_search", json!({})).await;
    assert_eq!(st, 400, "a restored closed index is closed");
    let (st, _) = call(addr, "POST", "/again/_open", Value::Null).await;
    assert_eq!(st, 200);
    let (st, body) = call(addr, "GET", "/again/_doc/1", Value::Null).await;
    assert_eq!(st, 200, "{body}");
    assert_eq!(body["_source"]["msg"], "kept");
    node.shutdown_gracefully(Duration::from_secs(30))
        .await
        .expect("shutdown");
}

async fn register_repo(addr: SocketAddr) {
    let (st, body) = call(
        addr,
        "PUT",
        "/_snapshot/repo1",
        json!({"type": "fs", "settings": {"location": "repo1"}}),
    )
    .await;
    assert_eq!(st, 200, "{body}");
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_data_stream_is_snapshotted_and_restored_with_all_backing_indices() {
    let tmp = TempDir::new("stream");
    let (node, addr) = start_node(&tmp).await;
    register_repo(addr).await;
    let (st, body) = call(
        addr,
        "PUT",
        "/_index_template/logs-t",
        json!({
            "index_patterns": ["logs*"],
            "data_stream": {},
            "template": {"mappings": {"properties": {"@timestamp": {"type": "date"}}}}
        }),
    )
    .await;
    assert_eq!(st, 200, "{body}");
    let (st, body) = call(addr, "PUT", "/_data_stream/logs", Value::Null).await;
    assert_eq!(st, 200, "{body}");
    let (st, body) = call(
        addr,
        "PUT",
        "/logs/_create/1?refresh=true",
        json!({"@timestamp": "2026-01-01T00:00:00Z", "m": "first"}),
    )
    .await;
    assert!(st == 200 || st == 201, "{body}");
    let (st, body) = call(addr, "POST", "/logs/_rollover", Value::Null).await;
    assert_eq!(st, 200, "{body}");
    let (st, body) = call(
        addr,
        "PUT",
        "/logs/_create/2?refresh=true",
        json!({"@timestamp": "2026-01-02T00:00:00Z", "m": "second"}),
    )
    .await;
    assert!(st == 200 || st == 201, "{body}");

    let (st, body) = call(
        addr,
        "PUT",
        "/_snapshot/repo1/all?wait_for_completion=true",
        json!({"indices": "_all"}),
    )
    .await;
    assert_eq!(st, 200, "{body}");
    assert_eq!(body["snapshot"]["state"], "SUCCESS", "{body}");
    assert_eq!(body["snapshot"]["data_streams"], json!(["logs"]), "{body}");
    assert_eq!(
        body["snapshot"]["indices"].as_array().map(Vec::len),
        Some(2),
        "{body}"
    );

    // The stream is gone, then comes back with both backing indices and all documents.
    let (st, _) = call(addr, "DELETE", "/_data_stream/logs", Value::Null).await;
    assert_eq!(st, 200);
    let (st, body) = call(
        addr,
        "POST",
        "/_snapshot/repo1/all/_restore?wait_for_completion=true",
        json!({}),
    )
    .await;
    assert_eq!(st, 200, "{body}");
    let (st, body) = call(addr, "GET", "/_data_stream/logs", Value::Null).await;
    assert_eq!(st, 200, "{body}");
    assert_eq!(
        body["data_streams"][0]["indices"].as_array().map(Vec::len),
        Some(2),
        "{body}"
    );
    let (st, body) = call(addr, "POST", "/logs/_search", json!({"size": 10})).await;
    assert_eq!(st, 200, "{body}");
    assert_eq!(body["hits"]["total"]["value"], 2, "{body}");
    // The restored stream takes writes into its last backing index.
    let (st, body) = call(
        addr,
        "PUT",
        "/logs/_create/3?refresh=true",
        json!({"@timestamp": "2026-01-03T00:00:00Z", "m": "third"}),
    )
    .await;
    assert!(st == 200 || st == 201, "{body}");

    // The stream exists now: a second restore under the same name is refused, under a new name
    // it works.
    let (st, body) = call(
        addr,
        "POST",
        "/_snapshot/repo1/all/_restore?wait_for_completion=true",
        json!({}),
    )
    .await;
    assert_eq!(st, 500, "{body}");
    let (st, body) = call(
        addr,
        "POST",
        "/_snapshot/repo1/all/_restore?wait_for_completion=true",
        json!({"indices": "logs", "rename_pattern": "logs", "rename_replacement": "logs2"}),
    )
    .await;
    assert_eq!(st, 200, "{body}");
    let (st, body) = call(addr, "POST", "/logs2/_search", json!({"size": 10})).await;
    assert_eq!(st, 200, "{body}");
    assert_eq!(body["hits"]["total"]["value"], 2, "{body}");
    node.shutdown_gracefully(Duration::from_secs(30))
        .await
        .expect("shutdown");
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_restore_that_cannot_read_a_blob_keeps_the_closed_index_it_would_replace() {
    let tmp = TempDir::new("keep");
    let (node, addr) = start_node(&tmp).await;
    register_repo(addr).await;
    let (st, body) = call(
        addr,
        "PUT",
        "/keep/_doc/1?refresh=true",
        json!({"msg": "kept"}),
    )
    .await;
    assert!(st == 200 || st == 201, "{body}");
    let (st, body) = call(
        addr,
        "PUT",
        "/_snapshot/repo1/s1?wait_for_completion=true",
        json!({"indices": "keep"}),
    )
    .await;
    assert_eq!(st, 200, "{body}");
    let (st, _) = call(addr, "POST", "/keep/_close", Value::Null).await;
    assert_eq!(st, 200);

    // A blob goes missing from the repository.
    let blobs = blob_files(&tmp.path.join("repos"));
    assert!(!blobs.is_empty());
    std::fs::remove_file(&blobs[0]).expect("remove blob");
    let (st, body) = call(
        addr,
        "POST",
        "/_snapshot/repo1/s1/_restore?wait_for_completion=true",
        json!({}),
    )
    .await;
    assert_ne!(st, 200, "{body}");

    // The closed index was not touched.
    let (st, _) = call(addr, "POST", "/keep/_open", Value::Null).await;
    assert_eq!(st, 200);
    let (st, body) = call(addr, "GET", "/keep/_doc/1", Value::Null).await;
    assert_eq!(st, 200, "{body}");
    assert_eq!(body["_source"]["msg"], "kept");
    node.shutdown_gracefully(Duration::from_secs(30))
        .await
        .expect("shutdown");
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn restored_high_term_index_accepts_writes_and_restarts_on_standalone() {
    let tmp = TempDir::new("standalone-term");
    let (node, addr) = start_node(&tmp).await;
    register_repo(addr).await;

    let (st, body) = call(addr, "PUT", "/books", json!({})).await;
    assert_eq!(st, 200, "{body}");
    let engine = node.engine().expect("engine");
    let uuid = engine.get_index_metadata("books").expect("meta").uuid;
    engine.set_primary_term(&uuid, 3).expect("raise term");
    let (st, body) = call(
        addr,
        "PUT",
        "/books/_doc/1?refresh=true",
        json!({"title": "old"}),
    )
    .await;
    assert!(st == 200 || st == 201, "{body}");
    assert_eq!(body["_primary_term"], 3, "{body}");
    let seq_no = body["_seq_no"].as_i64().expect("seq_no");
    engine.flush_index("books").expect("flush");

    let (st, body) = call(
        addr,
        "PUT",
        "/_snapshot/repo1/s1?wait_for_completion=true",
        json!({"indices": "books"}),
    )
    .await;
    assert_eq!(st, 200, "{body}");

    let (st, body) = call(
        addr,
        "POST",
        "/_snapshot/repo1/s1/_restore?wait_for_completion=true",
        json!({"rename_pattern": "books", "rename_replacement": "restored-books"}),
    )
    .await;
    assert_eq!(st, 200, "{body}");
    assert_eq!(
        engine
            .get_index_metadata("restored-books")
            .expect("restored meta")
            .allocation
            .primary_term,
        4
    );

    let (st, body) = call(
        addr,
        "PUT",
        &format!("/restored-books/_doc/1?if_seq_no={seq_no}&if_primary_term=3&refresh=true"),
        json!({"title": "updated"}),
    )
    .await;
    assert!(st == 200 || st == 201, "{body}");
    assert_eq!(body["_primary_term"], 4, "{body}");

    let (st, body) = call(
        addr,
        "PUT",
        "/restored-books/_doc/2?refresh=true",
        json!({"title": "new"}),
    )
    .await;
    assert!(st == 200 || st == 201, "{body}");
    assert_eq!(body["_primary_term"], 4, "{body}");
    node.shutdown_gracefully(Duration::from_secs(30))
        .await
        .expect("shutdown");

    // Restart the standalone node and confirm reads and writes keep term 4.
    let (node, addr) = start_node(&tmp).await;
    let engine = node.engine().expect("engine");
    assert_eq!(
        engine
            .get_index_metadata("restored-books")
            .expect("reopened meta")
            .allocation
            .primary_term,
        4
    );
    let (st, body) = call(addr, "GET", "/restored-books/_doc/1", Value::Null).await;
    assert_eq!(st, 200, "{body}");
    assert_eq!(body["_primary_term"], 4, "{body}");
    assert_eq!(body["_source"]["title"], "updated");
    let (st, body) = call(
        addr,
        "PUT",
        "/restored-books/_doc/3?refresh=true",
        json!({"title": "after-restart"}),
    )
    .await;
    assert!(st == 200 || st == 201, "{body}");
    assert_eq!(body["_primary_term"], 4, "{body}");
    node.shutdown_gracefully(Duration::from_secs(30))
        .await
        .expect("shutdown");
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn restored_split_index_keeps_per_unit_terms_and_accepts_writes() {
    let tmp = TempDir::new("split-term");
    let (node, addr) = start_node(&tmp).await;
    register_repo(addr).await;

    let (st, body) = call(
        addr,
        "PUT",
        "/split-src",
        json!({"settings": {"number_of_shards": 2, "number_of_replicas": 0}}),
    )
    .await;
    assert_eq!(st, 200, "{body}");
    let engine = node.engine().expect("engine");
    let meta = engine.get_index_metadata("split-src").expect("meta");
    assert!(meta.is_split());
    engine
        .set_primary_term_of(quorix_common::ShardKey::new(meta.uuid, 0), 2)
        .expect("term u0");
    engine
        .set_primary_term_of(quorix_common::ShardKey::new(meta.uuid, 1), 5)
        .expect("term u1");
    let math = quorix_common::ShardMath {
        routing_num_shards: meta.settings.routing_num_shards,
        routing_factor: meta.settings.routing_factor,
        partition_size: 1,
    };
    let id_for = |target: u32| {
        (0..10_000)
            .map(|i| format!("s-{i}"))
            .find(|s| math.doc_shard(s, None) == target)
            .expect("doc id")
    };
    let id0 = id_for(0);
    let id1 = id_for(1);
    for (id, want) in [(&id0, 2), (&id1, 5)] {
        let (st, body) = call(
            addr,
            "PUT",
            &format!("/split-src/_doc/{id}?refresh=true"),
            json!({"u": want}),
        )
        .await;
        assert!(st == 200 || st == 201, "{body}");
        assert_eq!(body["_primary_term"], want, "{body}");
    }
    engine.flush_index("split-src").expect("flush");

    let (st, body) = call(
        addr,
        "PUT",
        "/_snapshot/repo1/s1?wait_for_completion=true",
        json!({"indices": "split-src"}),
    )
    .await;
    assert_eq!(st, 200, "{body}");
    let (st, body) = call(
        addr,
        "POST",
        "/_snapshot/repo1/s1/_restore?wait_for_completion=true",
        json!({"rename_pattern": "split-src", "rename_replacement": "split-back"}),
    )
    .await;
    assert_eq!(st, 200, "{body}");
    let back = engine.get_index_metadata("split-back").expect("back meta");
    assert_eq!(back.allocation.primary_term, 3);
    assert_eq!(back.shard_allocations[0].primary_term, 6);

    for (id, want) in [(&id0, 3), (&id1, 6)] {
        let (st, body) = call(
            addr,
            "PUT",
            &format!("/split-back/_doc/{id}?refresh=true"),
            json!({"u": want, "after": true}),
        )
        .await;
        assert!(st == 200 || st == 201, "{body}");
        assert_eq!(body["_primary_term"], want, "{body}");
    }
    node.shutdown_gracefully(Duration::from_secs(30))
        .await
        .expect("shutdown");
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn restored_data_stream_keeps_backing_term_and_accepts_writes() {
    let tmp = TempDir::new("ds-term");
    let (node, addr) = start_node(&tmp).await;
    register_repo(addr).await;

    let (st, body) = call(
        addr,
        "PUT",
        "/_index_template/logs-tpl",
        json!({
            "index_patterns": ["logs*"],
            "data_stream": {},
            "template": {"mappings": {"properties": {"@timestamp": {"type": "date"}}}}
        }),
    )
    .await;
    assert_eq!(st, 200, "{body}");
    let (st, body) = call(addr, "PUT", "/_data_stream/logs", Value::Null).await;
    assert_eq!(st, 200, "{body}");

    let engine = node.engine().expect("engine");
    let backing = engine.get_data_streams(Some("logs"))[0].backing_indices[0].clone();
    let uuid = engine.get_index_metadata(&backing).expect("backing").uuid;
    engine
        .set_primary_term(&uuid, 3)
        .expect("raise backing term");
    let (st, body) = call(
        addr,
        "PUT",
        "/logs/_create/1?refresh=true",
        json!({"@timestamp": "2026-01-01T00:00:00Z", "m": "one"}),
    )
    .await;
    assert!(st == 200 || st == 201, "{body}");
    assert_eq!(body["_primary_term"], 3, "{body}");
    engine.flush_index(&backing).expect("flush backing");

    let (st, body) = call(
        addr,
        "PUT",
        "/_snapshot/repo1/s1?wait_for_completion=true",
        json!({"indices": "_all"}),
    )
    .await;
    assert_eq!(st, 200, "{body}");
    let (st, body) = call(addr, "DELETE", "/_data_stream/logs", Value::Null).await;
    assert_eq!(st, 200, "{body}");
    let (st, body) = call(
        addr,
        "POST",
        "/_snapshot/repo1/s1/_restore?wait_for_completion=true",
        json!({}),
    )
    .await;
    assert_eq!(st, 200, "{body}");

    let restored_backing = engine.get_data_streams(Some("logs"))[0].backing_indices[0].clone();
    assert_eq!(
        engine
            .get_index_metadata(&restored_backing)
            .expect("restored backing")
            .allocation
            .primary_term,
        4
    );
    let (st, body) = call(
        addr,
        "PUT",
        "/logs/_create/2?refresh=true",
        json!({"@timestamp": "2026-01-02T00:00:00Z", "m": "two"}),
    )
    .await;
    assert!(st == 200 || st == 201, "{body}");
    assert_eq!(body["_primary_term"], 4, "{body}");
    node.shutdown_gracefully(Duration::from_secs(30))
        .await
        .expect("shutdown");
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn restore_over_closed_index_takes_max_primary_term() {
    let tmp = TempDir::new("closed-term");
    let (node, addr) = start_node(&tmp).await;
    register_repo(addr).await;

    let (st, body) = call(addr, "PUT", "/src", json!({})).await;
    assert_eq!(st, 200, "{body}");
    let engine = node.engine().expect("engine");
    let src_uuid = engine.get_index_metadata("src").expect("src").uuid;
    engine.set_primary_term(&src_uuid, 3).expect("term 3");
    let (st, body) = call(addr, "PUT", "/src/_doc/1?refresh=true", json!({"n": 1})).await;
    assert!(st == 200 || st == 201, "{body}");
    engine.flush_index("src").expect("flush");
    let (st, body) = call(
        addr,
        "PUT",
        "/_snapshot/repo1/s3?wait_for_completion=true",
        json!({"indices": "src"}),
    )
    .await;
    assert_eq!(st, 200, "{body}");

    engine.set_primary_term(&src_uuid, 5).expect("term 5");
    engine.flush_index("src").expect("flush 5");
    let (st, body) = call(
        addr,
        "PUT",
        "/_snapshot/repo1/s5?wait_for_completion=true",
        json!({"indices": "src"}),
    )
    .await;
    assert_eq!(st, 200, "{body}");

    // Restore s5 into target-high so its cluster state holds term 6 (5 + 1), then close it.
    let (st, body) = call(
        addr,
        "POST",
        "/_snapshot/repo1/s5/_restore?wait_for_completion=true",
        json!({"indices": "src", "rename_pattern": "src", "rename_replacement": "target-high"}),
    )
    .await;
    assert_eq!(st, 200, "{body}");
    assert_eq!(
        engine
            .get_index_metadata("target-high")
            .expect("target-high")
            .allocation
            .primary_term,
        6
    );
    let (st, body) = call(addr, "POST", "/target-high/_close", Value::Null).await;
    assert_eq!(st, 200, "{body}");

    // Create target-low at term 1 and close it.
    let (st, body) = call(addr, "PUT", "/target-low", json!({})).await;
    assert_eq!(st, 200, "{body}");
    let (st, body) = call(addr, "POST", "/target-low/_close", Value::Null).await;
    assert_eq!(st, 200, "{body}");

    // Restoring term-3 snapshot over term-6 bumps max(3,6)+1=7; over term-1 bumps max(3,1)+1=4.
    for (name, expected_term) in [("target-high", 7u64), ("target-low", 4)] {
        let (st, body) = call(
            addr,
            "POST",
            "/_snapshot/repo1/s3/_restore?wait_for_completion=true",
            json!({"indices": "src", "rename_pattern": "src", "rename_replacement": name}),
        )
        .await;
        assert_eq!(st, 200, "{body}");
        assert_eq!(
            engine
                .get_index_metadata(name)
                .expect("restored")
                .allocation
                .primary_term,
            expected_term
        );
        let (st, body) = call(
            addr,
            "PUT",
            &format!("/{name}/_doc/after?refresh=true"),
            json!({"n": 2}),
        )
        .await;
        assert!(st == 200 || st == 201, "{body}");
        assert_eq!(body["_primary_term"], expected_term, "{body}");
    }
    node.shutdown_gracefully(Duration::from_secs(30))
        .await
        .expect("shutdown");
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn data_stream_is_snapshotted_and_restored_by_stream_name() {
    let tmp = TempDir::new("ds-by-name");
    let (node, addr) = start_node(&tmp).await;
    register_repo(addr).await;
    let (st, body) = call(
        addr,
        "PUT",
        "/_index_template/logs-tpl",
        json!({
            "index_patterns": ["logs*"],
            "data_stream": {},
            "template": {"mappings": {"properties": {"@timestamp": {"type": "date"}}}}
        }),
    )
    .await;
    assert_eq!(st, 200, "{body}");
    let (st, body) = call(addr, "PUT", "/_data_stream/logs", Value::Null).await;
    assert_eq!(st, 200, "{body}");
    let (st, body) = call(
        addr,
        "PUT",
        "/logs/_create/1?refresh=true",
        json!({"@timestamp": "2026-01-01T00:00:00Z", "m": "one"}),
    )
    .await;
    assert!(st == 200 || st == 201, "{body}");
    let (st, body) = call(
        addr,
        "PUT",
        "/other/_doc/1?refresh=true",
        json!({"m": "other"}),
    )
    .await;
    assert!(st == 200 || st == 201, "{body}");

    // Snapshot created with the data stream name directly.
    let (st, body) = call(
        addr,
        "PUT",
        "/_snapshot/repo1/ds_only?wait_for_completion=true",
        json!({"indices": "logs"}),
    )
    .await;
    assert_eq!(st, 200, "{body}");
    assert_eq!(body["snapshot"]["data_streams"], json!(["logs"]), "{body}");

    // Snapshot of all indices, then restore only the data stream by name (without rename).
    let (st, body) = call(
        addr,
        "PUT",
        "/_snapshot/repo1/with_other?wait_for_completion=true",
        json!({"indices": "_all"}),
    )
    .await;
    assert_eq!(st, 200, "{body}");
    let (st, _) = call(addr, "DELETE", "/_data_stream/logs", Value::Null).await;
    assert_eq!(st, 200);
    let (st, _) = call(addr, "DELETE", "/other", Value::Null).await;
    assert_eq!(st, 200);

    let (st, body) = call(
        addr,
        "POST",
        "/_snapshot/repo1/ds_only/_restore?wait_for_completion=true",
        json!({"indices": "logs"}),
    )
    .await;
    assert_eq!(st, 200, "{body}");
    let (st, body) = call(addr, "POST", "/logs/_search", json!({"size": 10})).await;
    assert_eq!(st, 200, "{body}");
    assert_eq!(body["hits"]["total"]["value"], 1, "{body}");
    assert_eq!(call(addr, "GET", "/other", Value::Null).await.0, 404);

    // Restore from the multi-index snapshot with `_all` and exclusion `-other`.
    let (st, _) = call(addr, "DELETE", "/_data_stream/logs", Value::Null).await;
    assert_eq!(st, 200);
    let (st, body) = call(
        addr,
        "POST",
        "/_snapshot/repo1/with_other/_restore?wait_for_completion=true",
        json!({"indices": "_all,-other"}),
    )
    .await;
    assert_eq!(st, 200, "{body}");
    let (st, body) = call(addr, "POST", "/logs/_search", json!({"size": 10})).await;
    assert_eq!(st, 200, "{body}");
    assert_eq!(body["hits"]["total"]["value"], 1, "{body}");
    assert_eq!(call(addr, "GET", "/other", Value::Null).await.0, 404);

    node.shutdown_gracefully(Duration::from_secs(30))
        .await
        .expect("shutdown");
}
