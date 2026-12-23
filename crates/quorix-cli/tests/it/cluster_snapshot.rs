//! Snapshots in a cluster: a node that holds no copy takes the request, the copy of each index
//! is read on a node that has one, and a restored index is written on the node that becomes
//! its primary; the replicas then recover from it the normal way.

use serde_json::{Value, json};

use super::cluster_support::{Cluster, wait_for};

async fn expect(cluster: &Cluster, via: &str, method: &str, path: &str, body: Value) -> Value {
    let payload = if body.is_null() {
        String::new()
    } else {
        body.to_string()
    };
    let reply = cluster.http(via, method, path, &payload).await;
    assert_eq!(reply.status, 200, "{method} {path}: {}", reply.body);
    reply.json().expect("json")
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_snapshot_is_taken_from_a_copy_and_restored_through_the_new_primary() {
    let cluster = Cluster::start("snapshot").await;
    std::fs::create_dir_all(cluster.dir.0.join("repos")).expect("repo root");

    cluster.create("a", "idx", 1).await;
    cluster.wait_in_sync("idx", 2).await;
    let ids: Vec<String> = (0..20).map(|i| format!("d{i}")).collect();
    for id in &ids {
        assert!(cluster.put("a", "idx", id, r#"{"n":1}"#).await, "{id}");
    }
    // A second write of each document gives it version 2.
    for id in &ids {
        assert!(cluster.put("a", "idx", id, r#"{"n":2}"#).await, "{id}");
    }

    expect(
        &cluster,
        "a",
        "PUT",
        "/_snapshot/r",
        json!({"type": "fs", "settings": {"location": "r1"}}),
    )
    .await;
    for name in cluster.alive() {
        wait_for("the repository on every node", || async {
            cluster
                .node(name)
                .engine()
                .is_some_and(|e| e.snapshot_engine().repositories().get("r").is_ok())
        })
        .await;
    }

    // Ask a node that holds no copy of the index.
    let (_, alloc) = cluster.allocation("a", "idx").expect("allocation");
    let holders: Vec<&str> = cluster
        .alive()
        .into_iter()
        .filter(|n| alloc.in_sync.contains(&cluster.id(n)))
        .collect();
    let via = cluster
        .alive()
        .into_iter()
        .find(|n| !holders.contains(n))
        .expect("a node without a copy");
    let snap = expect(
        &cluster,
        via,
        "PUT",
        "/_snapshot/r/s1?wait_for_completion=true",
        json!({"indices": "idx"}),
    )
    .await;
    assert_eq!(snap["snapshot"]["state"], "SUCCESS", "{snap}");
    assert_eq!(snap["snapshot"]["shards"]["failed"], 0);
    let status = expect(&cluster, via, "GET", "/_snapshot/r/s1/_status", Value::Null).await;
    assert!(status["snapshots"][0]["stats"]["total"]["file_count"].as_u64() > Some(0));

    // Restore through another node, with a replica; both copies equal the original.
    let restored = expect(
        &cluster,
        via,
        "POST",
        "/_snapshot/r/s1/_restore?wait_for_completion=true",
        json!({"rename_pattern": "idx", "rename_replacement": "back"}),
    )
    .await;
    assert_eq!(restored["snapshot"]["shards"]["failed"], 0, "{restored}");
    let primary = cluster.wait_in_sync("back", 2).await;
    let original_primary = cluster.agreed_primary("idx").expect("primary");
    let (_, back) = cluster.allocation("a", "back").expect("allocation");
    let copy_holders: Vec<&str> = cluster
        .alive()
        .into_iter()
        .filter(|n| back.in_sync.contains(&cluster.id(n)))
        .collect();
    assert_eq!(copy_holders.len(), 2);
    assert!(copy_holders.contains(&primary));
    for id in &ids {
        let want = cluster
            .doc_on(original_primary, "idx", id)
            .expect("source doc");
        assert_eq!(want.0, 2, "version of {id}");
        for holder in &copy_holders {
            let got = cluster.doc_on(holder, "back", id).expect("restored doc");
            assert_eq!(
                (got.0, got.1, got.3.clone()),
                (want.0, want.1, want.3.clone())
            );
        }
    }
    cluster.shutdown().await;
}
