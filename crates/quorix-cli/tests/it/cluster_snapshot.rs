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

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn repository_verification_checks_every_node_and_cleans_up() {
    let cluster = Cluster::start("repo-verify").await;
    let shared_repo = cluster.dir.0.join("repos");
    std::fs::create_dir_all(&shared_repo).expect("repo root");

    // 1. Registering with default verify=true succeeds across all three nodes.
    expect(
        &cluster,
        "a",
        "PUT",
        "/_snapshot/shared",
        json!({"type": "fs", "settings": {"location": "shared"}}),
    )
    .await;
    for name in cluster.alive() {
        wait_for("the repository on every node", || async {
            cluster
                .node(name)
                .engine()
                .is_some_and(|e| e.snapshot_engine().repositories().get("shared").is_ok())
        })
        .await;
    }

    // 2. POST /_snapshot/shared/_verify lists all three nodes with their real ids and names.
    let verified = expect(
        &cluster,
        "b",
        "POST",
        "/_snapshot/shared/_verify",
        Value::Null,
    )
    .await;
    let nodes = verified["nodes"].as_object().expect("nodes object");
    assert_eq!(nodes.len(), 3, "{verified}");
    for name in ["a", "b", "c"] {
        let id = cluster.id(name);
        let entry = nodes.get(id.as_str()).expect("node entry present");
        assert_eq!(entry["name"], name, "node name for {name}: {verified}");
    }
    let test_dirs: Vec<_> = std::fs::read_dir(shared_repo.join("shared"))
        .expect("read shared repo dir")
        .filter_map(Result::ok)
        .filter(|e| e.file_name().to_string_lossy().starts_with("tests-"))
        .collect();
    assert!(test_dirs.is_empty(), "leftover test dirs: {test_dirs:?}");

    // 3. Read-only repository verification checks listing and writes nothing.
    let ro_dir = shared_repo.join("ro");
    std::fs::create_dir_all(&ro_dir).expect("ro dir");
    expect(
        &cluster,
        "a",
        "PUT",
        "/_snapshot/ro",
        json!({"type": "fs", "settings": {"location": "ro", "readonly": true}}),
    )
    .await;
    for name in cluster.alive() {
        wait_for("the ro repository on every node", || async {
            cluster
                .node(name)
                .engine()
                .is_some_and(|e| e.snapshot_engine().repositories().get("ro").is_ok())
        })
        .await;
    }
    let ro_verified = expect(&cluster, "a", "POST", "/_snapshot/ro/_verify", Value::Null).await;
    assert_eq!(ro_verified["nodes"].as_object().expect("nodes").len(), 3);
    assert_eq!(
        std::fs::read_dir(&ro_dir).expect("read ro dir").count(),
        0,
        "read-only verify must write nothing"
    );

    // 4. Registering with verify=false skips the check even when node c uses another root.
    let other_root = cluster.dir.0.join("other-c");
    std::fs::create_dir_all(&other_root).expect("other root");
    cluster
        .node("c")
        .engine()
        .expect("engine c")
        .snapshot_engine()
        .set_allowed_repo_paths([other_root]);
    expect(
        &cluster,
        "a",
        "PUT",
        "/_snapshot/skipped?verify=false",
        json!({"type": "fs", "settings": {"location": "shared"}}),
    )
    .await;

    // 5. PUT with default verify=true fails when node c cannot see the shared master.dat,
    // names node c, and removes the tests-<seed> directory.
    let fail = cluster
        .http(
            "a",
            "PUT",
            "/_snapshot/broken",
            &json!({"type": "fs", "settings": {"location": "shared"}}).to_string(),
        )
        .await;
    assert_eq!(fail.status, 500, "{}", fail.body);
    let err = fail.json().expect("json");
    assert_eq!(err["error"]["type"], "repository_verification_exception");
    let reason = err["error"]["reason"].as_str().unwrap_or("");
    assert!(
        reason.contains("c") || reason.contains(cluster.id("c").as_str()),
        "error should name node c: {reason}"
    );
    let leftover: Vec<_> = std::fs::read_dir(shared_repo.join("shared"))
        .expect("read shared repo dir after fail")
        .filter_map(Result::ok)
        .filter(|e| e.file_name().to_string_lossy().starts_with("tests-"))
        .collect();
    assert!(
        leftover.is_empty(),
        "leftover test dirs after failed verify: {leftover:?}"
    );

    cluster.shutdown().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn restoring_a_promoted_index_keeps_its_term_and_syncs_replicas() {
    let mut cluster = Cluster::start("restore-term").await;
    std::fs::create_dir_all(cluster.dir.0.join("repos")).expect("repo root");

    cluster.create("a", "books", 1).await;
    cluster.wait_in_sync("books", 2).await;
    let mut ids: Vec<String> = (0..10).map(|i| format!("b{i}")).collect();
    for id in &ids {
        assert!(cluster.put("a", "books", id, r#"{"v":1}"#).await, "{id}");
    }
    for id in &ids {
        assert!(cluster.put("a", "books", id, r#"{"v":2}"#).await, "{id}");
    }
    let first_primary = cluster.wait_in_sync("books", 2).await;
    let (_, before_stop) = cluster.allocation(first_primary, "books").expect("alloc");
    assert_eq!(before_stop.primary_term, 1);

    // Orderly stop of the primary promotes the replica to primary term 2.
    cluster.stop(first_primary).await;
    let promoted = cluster.wait_in_sync("books", 1).await;
    let (_, after_stop) = cluster.allocation(promoted, "books").expect("alloc");
    let books_term = after_stop.primary_term;
    assert!(
        books_term >= 2,
        "expected promoted term >= 2, got {books_term}"
    );
    ids.push("b_term2".to_owned());
    assert!(
        cluster
            .put(promoted, "books", "b_term2", r#"{"v":3}"#)
            .await
    );
    let doc_term2 = cluster
        .doc_on(promoted, "books", "b_term2")
        .expect("doc written in promoted term");
    assert_eq!(doc_term2.2, books_term);

    cluster.restart(first_primary).await;
    cluster.wait_formed().await;
    cluster.wait_in_sync("books", 2).await;

    expect(
        &cluster,
        "a",
        "PUT",
        "/_snapshot/r",
        json!({"type": "fs", "settings": {"location": "r-term"}}),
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

    let snap = expect(
        &cluster,
        "a",
        "PUT",
        "/_snapshot/r/s1?wait_for_completion=true",
        json!({"indices": "books"}),
    )
    .await;
    assert_eq!(snap["snapshot"]["state"], "SUCCESS", "{snap}");

    let restored = expect(
        &cluster,
        "a",
        "POST",
        "/_snapshot/r/s1/_restore?wait_for_completion=true",
        json!({"rename_pattern": "books", "rename_replacement": "restored-books"}),
    )
    .await;
    assert_eq!(restored["snapshot"]["shards"]["failed"], 0, "{restored}");

    let restored_primary = cluster.wait_in_sync("restored-books", 2).await;
    let (_, restored_alloc) = cluster
        .allocation("a", "restored-books")
        .expect("restored alloc");
    assert!(
        restored_alloc.primary_term > books_term,
        "restored index term {} must exceed snapshot term {books_term}",
        restored_alloc.primary_term
    );
    let holders: Vec<&str> = cluster
        .alive()
        .into_iter()
        .filter(|n| restored_alloc.in_sync.contains(&cluster.id(n)))
        .collect();
    assert_eq!(holders.len(), 2);
    cluster.assert_copies_equal(&holders, "restored-books", &ids);

    // Conditional update with the restored document's seq_no and primary_term must succeed.
    let cond_path = format!(
        "/restored-books/_doc/b_term2?if_seq_no={}&if_primary_term={}",
        doc_term2.1, doc_term2.2
    );
    let cond = cluster.http("a", "PUT", &cond_path, r#"{"v":4}"#).await;
    assert!(
        cond.status == 200 || cond.status == 201,
        "conditional update failed: {} {}",
        cond.status,
        cond.body
    );

    ids.push("b_after".to_owned());
    assert!(
        cluster
            .put("a", "restored-books", "b_after", r#"{"v":5}"#)
            .await
    );
    cluster.assert_copies_equal(&holders, "restored-books", &ids);
    let after_doc = cluster
        .doc_on(restored_primary, "restored-books", "b_after")
        .expect("after doc");
    assert_eq!(after_doc.2, restored_alloc.primary_term);

    // Stopping the restored primary promotes the replica and preserves every document.
    cluster.stop(restored_primary).await;
    let survivor = cluster.wait_in_sync("restored-books", 1).await;
    for id in &ids {
        assert!(
            cluster.doc_on(survivor, "restored-books", id).is_some(),
            "missing [{id}] after promotion to {survivor}"
        );
    }
    assert!(
        cluster
            .put(survivor, "restored-books", "b_post_promo", r#"{"v":6}"#)
            .await
    );
    cluster.shutdown().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_stuck_restored_index_heals_its_primary_term_in_cluster_state() {
    let cluster = Cluster::start("heal-term").await;

    cluster.create("a", "stuck", 0).await;
    let primary = cluster.wait_in_sync("stuck", 1).await;
    let ids: Vec<String> = (0..5).map(|i| format!("s{i}")).collect();
    for id in &ids {
        assert!(
            cluster.put(primary, "stuck", id, r#"{"k":1}"#).await,
            "{id}"
        );
    }
    let (uuid, before) = cluster.allocation(primary, "stuck").expect("alloc");
    assert_eq!(before.primary_term, 1);

    // Simulate an index restored by an older version: on-disk commit and engine know term 4
    // while cluster state is still stuck at term 1.
    let engine = cluster.node(primary).engine().expect("engine");
    engine
        .set_primary_term(&uuid, 4)
        .expect("raise engine term");
    engine.flush_index("stuck").expect("flush term 4 commit");

    // Adding a replica triggers state reconciliation on the primary, which raises cluster state
    // to term 4 so primary writes and replica recovery both succeed.
    expect(
        &cluster,
        "a",
        "PUT",
        "/stuck/_settings",
        json!({"index": {"number_of_replicas": 1}}),
    )
    .await;
    let healed_primary = cluster.wait_in_sync("stuck", 2).await;
    let (_, healed) = cluster.allocation("a", "stuck").expect("healed alloc");
    assert!(
        healed.primary_term >= 4,
        "expected healed term >= 4, got {}",
        healed.primary_term
    );
    let holders: Vec<&str> = cluster
        .alive()
        .into_iter()
        .filter(|n| healed.in_sync.contains(&cluster.id(n)))
        .collect();
    assert_eq!(holders.len(), 2);
    cluster.assert_copies_equal(&holders, "stuck", &ids);
    let mut all_ids = ids;
    all_ids.push("s_after".to_owned());
    assert!(
        cluster
            .put(healed_primary, "stuck", "s_after", r#"{"k":2}"#)
            .await
    );
    cluster.assert_copies_equal(&holders, "stuck", &all_ids);
    cluster.shutdown().await;
}
