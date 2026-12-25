//! Cluster refresh behavior while a replica is still recovering.

use quorix_cli::cluster::repl_wire::PREFIX_RECOVERY;
use serde_json::Value;

use super::cluster_support::{Cluster, Kind, NAMES, WAIT};

fn is_synced(cluster: &Cluster, index: &str, copies: usize) -> bool {
    cluster.agreed_primary(index).is_some()
        && cluster.alive().iter().all(|name| {
            cluster.allocation(name, index).is_some_and(|(_, alloc)| {
                alloc.in_sync.len() == copies && alloc.recovering.is_empty()
            })
        })
}

fn has_recovering(cluster: &Cluster, index: &str) -> bool {
    cluster.alive().iter().all(|name| {
        cluster
            .allocation(name, index)
            .is_some_and(|(_, alloc)| alloc.primary.is_some() && !alloc.recovering.is_empty())
    })
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn refresh_returns_200_from_creation_until_replica_is_in_sync() {
    let cluster = Cluster::start("refresh-recovering").await;
    cluster.create("a", "good", 2).await;
    cluster.wait_in_sync("good", 3).await;
    assert!(cluster.put("a", "good", "g1", r#"{"ok":true}"#).await);

    for from in NAMES {
        for to in NAMES {
            if from != to {
                cluster.net.set(
                    &cluster.id(from),
                    &cluster.id(to),
                    PREFIX_RECOVERY,
                    Kind::Hold,
                );
            }
        }
    }

    cluster.create("a", "with_rep", 1).await;
    for i in 0..3 {
        assert!(
            cluster
                .put(
                    "a",
                    "with_rep",
                    &format!("r-{i}"),
                    &format!(r#"{{"id":{i}}}"#)
                )
                .await
        );
    }

    // Refresh in a loop right from creation while recovery is held and then after releasing it,
    // waiting on cluster state rather than sleeping.
    let mut saw_recovering = false;
    let mut seen_calls = 0usize;
    let mut lifted = false;
    let mut va = cluster
        .node("a")
        .cluster_core()
        .expect("core")
        .raft
        .subscribe_state_version();
    let mut vb = cluster
        .node("b")
        .cluster_core()
        .expect("core")
        .raft
        .subscribe_state_version();
    let mut vc = cluster
        .node("c")
        .cluster_core()
        .expect("core")
        .raft
        .subscribe_state_version();
    // Wait until every node's cluster state knows `with_rep` exists so followers do not return
    // a transient 404 before observing the create delta.
    tokio::time::timeout(WAIT, async {
        loop {
            va.borrow_and_update();
            vb.borrow_and_update();
            vc.borrow_and_update();
            if cluster
                .alive()
                .iter()
                .all(|name| cluster.allocation(name, "with_rep").is_some())
            {
                break;
            }
            tokio::select! {
                _ = va.changed() => {}
                _ = vb.changed() => {}
                _ = vc.changed() => {}
            }
        }
    })
    .await
    .expect("with_rep visible on all nodes");
    loop {
        va.borrow_and_update();
        vb.borrow_and_update();
        vc.borrow_and_update();
        if has_recovering(&cluster, "with_rep") {
            saw_recovering = true;
        }
        for via in NAMES {
            let reply = cluster.http(via, "POST", "/_refresh", "").await;
            assert_eq!(reply.status, 200, "{via} /_refresh: {}", reply.body);
            let body: Value = serde_json::from_str(&reply.body).expect("json");
            assert_eq!(body["_shards"]["total"], 5, "{via}: {body}");
            assert_eq!(body["_shards"]["failed"], 0, "{via}: {body}");
            let ok_count = body["_shards"]["successful"].as_u64().expect("successful");
            assert!(
                (4..=5).contains(&ok_count),
                "{via}: expected 4..=5 successful shards, got {body}"
            );

            let idx_reply = cluster.http(via, "POST", "/with_rep/_refresh", "").await;
            assert_eq!(
                idx_reply.status, 200,
                "{via} /with_rep/_refresh: {}",
                idx_reply.body
            );
            let idx_body: Value = serde_json::from_str(&idx_reply.body).expect("json");
            assert_eq!(idx_body["_shards"]["total"], 2, "{via}: {idx_body}");
            assert_eq!(idx_body["_shards"]["failed"], 0, "{via}: {idx_body}");
            let idx_ok = idx_body["_shards"]["successful"]
                .as_u64()
                .expect("successful");
            assert!(
                (1..=2).contains(&idx_ok),
                "{via}: expected 1..=2 successful shards, got {idx_body}"
            );
            seen_calls += 2;
        }
        if saw_recovering && !lifted {
            // While with_rep is still recovering, other maintenance endpoints also succeed.
            let (_, alloc) = cluster.allocation("a", "with_rep").expect("alloc");
            let recovering = cluster.name_of(&alloc.recovering[0]);
            for path in ["/_flush", "/_forcemerge", "/_cache/clear"] {
                let reply = cluster.http(recovering, "POST", path, "").await;
                assert_eq!(reply.status, 200, "{recovering} {path}: {}", reply.body);
                let body: Value = serde_json::from_str(&reply.body).expect("json");
                assert_eq!(body["_shards"]["total"], 5, "{path}: {body}");
                assert_eq!(body["_shards"]["successful"], 4, "{path}: {body}");
                assert_eq!(body["_shards"]["failed"], 0, "{path}: {body}");
            }
            cluster.net.lift_all();
            lifted = true;
            continue;
        }
        if is_synced(&cluster, "with_rep", 2) {
            break;
        }
        // Wait for the next cluster state change on any node rather than sleeping.
        tokio::time::timeout(WAIT, async {
            tokio::select! {
                _ = va.changed() => {}
                _ = vb.changed() => {}
                _ = vc.changed() => {}
            }
        })
        .await
        .expect("cluster state did not advance to in_sync");
    }

    assert!(saw_recovering, "expected to observe recovering replica");
    assert!(seen_calls >= 6);

    let final_reply = cluster.http("a", "POST", "/with_rep/_refresh", "").await;
    assert_eq!(final_reply.status, 200, "{}", final_reply.body);
    let final_body: Value = serde_json::from_str(&final_reply.body).expect("json");
    assert_eq!(final_body["_shards"]["total"], 2, "{final_body}");
    assert_eq!(final_body["_shards"]["successful"], 2, "{final_body}");
    assert_eq!(final_body["_shards"]["failed"], 0, "{final_body}");

    let (_, alloc) = cluster.allocation("a", "with_rep").expect("alloc");
    assert_eq!(alloc.in_sync.len(), 2);
    for holder in &alloc.in_sync {
        let name = cluster.name_of(holder);
        let search = cluster
            .http(
                name,
                "POST",
                "/with_rep/_search?preference=_only_local",
                r#"{"query":{"match_all":{}}}"#,
            )
            .await;
        assert_eq!(search.status, 200, "{name}: {}", search.body);
        let body: Value = serde_json::from_str(&search.body).expect("json");
        assert_eq!(body["hits"]["total"]["value"], 3, "{name}: {body}");
    }

    cluster.shutdown().await;
}
