//! Where the copies of the indices are placed: a node that joins takes its share while writes
//! run, a node that is excluded is emptied, a copy can be moved by hand.

use std::collections::BTreeMap;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};

use quorix_cli::http_request;

use super::cluster_support::{Cluster, addr, wait_for};

/// How many copies of the indices each node of the state lists, by node name.
fn copies_per_node(
    cluster: &Cluster,
    via: &str,
    indices: &[String],
) -> BTreeMap<&'static str, usize> {
    let mut counts = BTreeMap::new();
    for index in indices {
        if let Some((_, alloc)) = cluster.allocation(via, index) {
            for node in &alloc.in_sync {
                *counts.entry(cluster.name_of(node)).or_insert(0) += 1;
            }
        }
    }
    counts
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_node_that_joins_takes_copies_while_writes_run() {
    let mut cluster = Cluster::start_two("spread-join").await;
    let indices: Vec<String> = (0..6).map(|i| format!("spread-{i}")).collect();
    for index in &indices {
        cluster.create("a", index, 1).await;
    }
    for index in &indices {
        cluster.wait_in_sync(index, 2).await;
    }

    // Writes go on while the third node joins and the copies move.
    let acked: Arc<Mutex<Vec<(String, String)>>> = Arc::default();
    let stop = Arc::new(AtomicBool::new(false));
    let writer = {
        let (acked, stop, indices) = (Arc::clone(&acked), Arc::clone(&stop), indices.clone());
        let target = addr(cluster.node("a"));
        tokio::spawn(async move {
            let mut n = 0usize;
            while !stop.load(Ordering::Relaxed) {
                let index = &indices[n % indices.len()];
                let id = n.to_string();
                let reply = http_request(
                    target,
                    "PUT",
                    &format!("/{index}/_doc/{id}"),
                    &format!(r#"{{"n":{n}}}"#),
                )
                .await;
                if reply.is_ok_and(|r| r.status == 200 || r.status == 201) {
                    acked.lock().expect("lock").push((index.clone(), id));
                }
                n += 1;
                tokio::task::yield_now().await;
            }
        })
    };
    let acked_before = loop {
        let seen = acked.lock().expect("lock").len();
        if seen > 0 {
            break seen;
        }
        tokio::task::yield_now().await;
    };

    cluster.add_third().await;
    // Twelve copies on three nodes: four each, every index with two copies in sync.
    wait_for("four copies on every node", || async {
        let counts = copies_per_node(&cluster, "a", &indices);
        counts.len() == 3
            && counts.values().all(|n| *n == 4)
            && indices.iter().all(|index| {
                cluster.allocation("a", index).is_some_and(|(_, alloc)| {
                    alloc.recovering.is_empty() && alloc.in_sync.len() == 2
                })
            })
    })
    .await;
    let acked_after = acked.lock().expect("lock").len();
    assert!(
        acked_after > acked_before,
        "no write ran while the copies moved"
    );

    stop.store(true, Ordering::Relaxed);
    writer.await.expect("writer");

    // Every acknowledged write is on every copy of its index.
    let acked = acked.lock().expect("lock").clone();
    for index in &indices {
        let ids: Vec<String> = acked
            .iter()
            .filter(|(i, _)| i == index)
            .map(|(_, id)| id.clone())
            .collect();
        let (_, alloc) = cluster.allocation("a", index).expect("index");
        let holders: Vec<&str> = alloc.in_sync.iter().map(|n| cluster.name_of(n)).collect();
        let present = cluster.assert_copies_equal(&holders, index, &ids);
        assert_eq!(
            present,
            ids.len(),
            "{index}: an acknowledged write is missing"
        );
    }
    cluster.shutdown().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn an_excluded_node_is_emptied() {
    let cluster = Cluster::start("spread-exclude").await;
    let indices: Vec<String> = (0..3).map(|i| format!("drain-{i}")).collect();
    let mut ids = Vec::new();
    for index in &indices {
        cluster.create("a", index, 1).await;
        cluster.wait_in_sync(index, 2).await;
        for n in 0..5 {
            assert!(cluster.put("a", index, &n.to_string(), r#"{"v":1}"#).await);
            ids.push(n.to_string());
        }
    }
    let on_b = indices
        .iter()
        .filter(|index| {
            cluster
                .allocation("a", index)
                .is_some_and(|(_, alloc)| alloc.in_sync.contains(&cluster.id("b")))
        })
        .count();
    assert!(on_b > 0, "the node b holds no copy to move");

    let reply = cluster
        .http(
            "a",
            "PUT",
            "/_cluster/settings",
            r#"{"persistent":{"cluster.routing.allocation.exclude._name":"b"}}"#,
        )
        .await;
    assert_eq!(reply.status, 200, "{}", reply.body);

    let b = cluster.id("b");
    wait_for("no copy left on b, two in sync elsewhere", || async {
        indices.iter().all(|index| {
            cluster.allocation("a", index).is_some_and(|(_, alloc)| {
                !alloc.in_sync.contains(&b)
                    && !alloc.wanted.contains(&b)
                    && alloc.recovering.is_empty()
                    && alloc.in_sync.len() == 2
            })
        })
    })
    .await;
    for index in &indices {
        cluster.wait_health("a", index, "green").await;
        let present = cluster.assert_copies_equal(&["a", "c"], index, &ids[..5]);
        assert_eq!(present, 5);
    }
    let shards = cluster
        .http("a", "GET", "/_cat/shards?format=json", "")
        .await;
    let rows = shards.json().expect("json");
    assert!(
        rows.as_array()
            .expect("rows")
            .iter()
            .all(|row| row["node"] != "b"),
        "{}",
        shards.body
    );
    cluster.shutdown().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_copy_can_be_moved_by_hand() {
    let cluster = Cluster::start("spread-move").await;
    cluster.create("a", "mv", 0).await;
    let from = cluster.wait_in_sync("mv", 1).await;
    assert!(cluster.put("a", "mv", "1", r#"{"v":1}"#).await);
    let to = ["a", "b", "c"]
        .into_iter()
        .find(|name| *name != from)
        .expect("another node");

    let body = format!(
        r#"{{"commands":[{{"move":{{"index":"mv","shard":0,"from_node":"{from}","to_node":"{to}"}}}}]}}"#
    );
    let reply = cluster.http("a", "POST", "/_cluster/reroute", &body).await;
    assert_eq!(reply.status, 200, "{}", reply.body);

    let to_id = cluster.id(to);
    wait_for("the copy on the new node", || async {
        cluster.allocation("a", "mv").is_some_and(|(_, alloc)| {
            alloc.primary.as_ref() == Some(&to_id)
                && alloc.in_sync == vec![to_id.clone()]
                && alloc.recovering.is_empty()
        })
    })
    .await;
    assert_eq!(
        cluster.assert_copies_equal(&[to], "mv", &["1".to_owned()]),
        1
    );
    cluster.shutdown().await;
}

/// Every report that needs no id in its path, over indices of which no node holds all.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn reports_answer_when_the_indices_are_on_different_nodes() {
    let cluster = Cluster::start("spread-reports").await;
    for i in 0..6 {
        let index = format!("rep-{i}");
        cluster.create("a", &index, 0).await;
        cluster.wait_in_sync(&index, 1).await;
        assert!(cluster.put("a", &index, "1", r#"{"v":1}"#).await);
    }

    let mut failed = Vec::new();
    let routes = quorix_http::router::OPENAPI_ROUTES.iter().filter(|route| {
        route.param_names.is_empty()
            && (route.method == quorix_http::router::HttpMethod::Get
                || route.operation_group == "indices.upgrade")
    });
    for route in routes {
        let method = if route.operation_group == "indices.upgrade" {
            "POST"
        } else {
            "GET"
        };
        for node in ["a", "b", "c"] {
            let reply = cluster.http(node, method, route.path_template, "").await;
            if reply.body.contains("no_shard_available_action_exception") {
                failed.push(format!("{node} {method} {}", route.path_template));
            }
        }
    }
    assert!(failed.is_empty(), "{failed:#?}");

    for node in ["a", "b", "c"] {
        let reply = cluster.http(node, "GET", "/_cat/count?h=count", "").await;
        assert_eq!(reply.body.trim(), "6", "{node}");
        let reply = cluster.http(node, "POST", "/_refresh", "").await;
        let body: serde_json::Value = serde_json::from_str(&reply.body).expect("json");
        assert_eq!(
            (&body["_shards"]["total"], &body["_shards"]["successful"]),
            (&6.into(), &6.into()),
            "{node}: {}",
            reply.body
        );
        let reply = cluster
            .http(node, "GET", "/_cat/segments?h=index", "")
            .await;
        for i in 0..6 {
            assert!(
                reply.body.contains(&format!("rep-{i}")),
                "{node}: {}",
                reply.body
            );
        }
    }
    cluster.shutdown().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn allocate_empty_primary_discards_returning_old_primary_and_allocate_replica_works() {
    let mut cluster = Cluster::start("reroute-alloc").await;
    cluster.create("a", "lost", 0).await;
    let old_primary = cluster.wait_in_sync("lost", 1).await;
    for i in 0..5 {
        assert!(
            cluster
                .put("a", "lost", &format!("old-{i}"), r#"{"gen":"old"}"#)
                .await
        );
    }
    let survivor = ["a", "b", "c"]
        .into_iter()
        .find(|n| *n != old_primary)
        .expect("survivor");
    let third = ["a", "b", "c"]
        .into_iter()
        .find(|n| *n != old_primary && *n != survivor)
        .expect("third");
    let before = cluster.allocation(survivor, "lost").expect("alloc").1;

    // Stop the sole primary; cluster has no active primary for `lost`.
    cluster.stop(old_primary).await;
    wait_for("primary unassigned", || async {
        cluster
            .allocation(survivor, "lost")
            .is_some_and(|(_, alloc)| alloc.primary.is_none())
    })
    .await;

    // Refused without accept_data_loss: true, leaving cluster state unchanged.
    let no_accept = format!(
        r#"{{"commands":[{{"allocate_empty_primary":{{"index":"lost","shard":0,"node":"{survivor}"}}}}]}}"#
    );
    let refused = cluster
        .http(survivor, "POST", "/_cluster/reroute", &no_accept)
        .await;
    assert_eq!(refused.status, 400, "{}", refused.body);
    assert!(
        cluster
            .allocation(survivor, "lost")
            .is_some_and(|(_, alloc)| alloc.primary.is_none())
    );

    // dry_run=true reports the planned allocation without changing state.
    let accept = format!(
        r#"{{"commands":[{{"allocate_empty_primary":{{"index":"lost","shard":0,"node":"{survivor}","accept_data_loss":true}}}}]}}"#
    );
    let dry = cluster
        .http(
            survivor,
            "POST",
            "/_cluster/reroute?dry_run=true&explain=true",
            &accept,
        )
        .await;
    assert_eq!(dry.status, 200, "{}", dry.body);
    let dry_json = dry.json().expect("json");
    assert_eq!(
        dry_json["explanations"][0]["decisions"][0]["decision"],
        "YES"
    );
    assert!(
        cluster
            .allocation(survivor, "lost")
            .is_some_and(|(_, alloc)| alloc.primary.is_none())
    );

    // Execute allocate_empty_primary on `survivor`.
    let applied = cluster
        .http(survivor, "POST", "/_cluster/reroute", &accept)
        .await;
    assert_eq!(applied.status, 200, "{}", applied.body);
    let survivor_id = cluster.id(survivor);
    wait_for("new empty primary active", || async {
        cluster
            .allocation(survivor, "lost")
            .is_some_and(|(_, alloc)| {
                alloc.primary.as_ref() == Some(&survivor_id)
                    && alloc.in_sync == vec![survivor_id.clone()]
                    && alloc.primary_term > before.primary_term
                    && alloc.history_id > 0
                    && !alloc.empty_primary
            })
    })
    .await;

    // Write a single new doc (lower seq_no than old_primary's lost docs).
    assert!(
        cluster
            .put(survivor, "lost", "new-0", r#"{"gen":"new"}"#)
            .await
    );
    let refreshed = cluster.http(survivor, "POST", "/lost/_refresh", "").await;
    assert_eq!(refreshed.status, 200, "{}", refreshed.body);

    // Bring old_primary back: it must NOT reclaim primary and its old docs must NOT return.
    cluster.restart(old_primary).await;
    cluster.wait_formed().await;
    let after_return = cluster.allocation(old_primary, "lost").expect("alloc").1;
    assert_eq!(after_return.primary.as_ref(), Some(&survivor_id));
    assert_eq!(after_return.in_sync, vec![survivor_id.clone()]);
    assert!(after_return.history_id > 0);
    // No client sees the old documents, also before the node has thrown its old files away.
    for id in ["old-0", "old-4"] {
        let path = format!("/lost/_doc/{id}");
        let got = cluster.http(old_primary, "GET", &path, "").await;
        assert_eq!(got.status, 404, "{}", got.body);
    }
    let search = cluster.http(old_primary, "GET", "/lost/_search", "").await;
    assert_eq!(search.status, 200, "{}", search.body);
    let sj = search.json().expect("json");
    assert_eq!(sj["hits"]["total"]["value"], 1, "{}", search.body);
    assert_eq!(sj["hits"]["hits"][0]["_id"], "new-0", "{}", search.body);
    wait_for("the old copy is thrown away", || async {
        ["old-0", "old-4"]
            .iter()
            .all(|id| cluster.doc_on(old_primary, "lost", id).is_none())
    })
    .await;

    // Also verify allocate_replica places a missing replica onto `third`.
    let scale = cluster
        .http(
            survivor,
            "PUT",
            "/lost/_settings",
            r#"{"index":{"number_of_replicas":1}}"#,
        )
        .await;
    assert_eq!(scale.status, 200, "{}", scale.body);
    cluster.wait_in_sync("lost", 2).await;
    let cur = cluster.allocation(survivor, "lost").expect("alloc").1;
    let rep_node = cur
        .in_sync
        .iter()
        .find(|n| **n != survivor_id)
        .map(|n| cluster.name_of(n))
        .expect("replica");
    let spare = [old_primary, third]
        .into_iter()
        .find(|n| *n != rep_node)
        .expect("spare");
    cluster.stop(rep_node).await;
    wait_for("replica missing", || async {
        cluster
            .allocation(survivor, "lost")
            .is_some_and(|(_, alloc)| alloc.in_sync.len() == 1 && alloc.recovering.is_empty())
    })
    .await;
    let alloc_rep = format!(
        r#"{{"commands":[{{"allocate_replica":{{"index":"lost","shard":0,"node":"{spare}"}}}}]}}"#
    );
    let rep_reply = cluster
        .http(survivor, "POST", "/_cluster/reroute", &alloc_rep)
        .await;
    assert_eq!(rep_reply.status, 200, "{}", rep_reply.body);
    let spare_id = cluster.id(spare);
    wait_for("allocated replica in sync", || async {
        cluster
            .allocation(survivor, "lost")
            .is_some_and(|(_, alloc)| alloc.in_sync.contains(&spare_id))
    })
    .await;
    assert_eq!(
        cluster.assert_copies_equal(&[survivor, spare], "lost", &["new-0".to_owned()]),
        1
    );

    cluster.shutdown().await;
}
