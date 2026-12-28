//! Integration tests for cross-cluster `scroll` and `point_in_time` when the local side is a
//! three-node cluster (covering non-coordinator local shards, cross-node `m.` local cursors,
//! owner forwarding on `POST`/`DELETE /_search/scroll`, and clean teardown of all contexts).

use std::collections::BTreeSet;

use quorix_cli::QuorixNode;
use quorix_cluster::RemoteClusterConfig;
use serde_json::{Value, json};

use super::cluster_search::{ok, send};
use super::cluster_support::{Ports, TempDir, addr, config, formed, seed_of, stop, wait_for};

async fn start_remote_node(dir: &TempDir) -> QuorixNode {
    let mut cfg = config("r", dir, Vec::new(), Ports::default());
    cfg.cluster_name = "remote-cluster".to_owned();
    cfg.initial_cluster_manager_nodes = vec!["r".to_owned()];
    QuorixNode::start(cfg).await.expect("start remote node")
}

async fn start_local_cluster(
    dir: &TempDir,
    remote_addr: String,
) -> (QuorixNode, QuorixNode, QuorixNode) {
    let attach = |mut cfg: quorix_cli::NodeConfig| {
        cfg.remote_cluster_allowlist = vec!["127.0.0.1:*".to_owned()];
        cfg.remote_clusters.insert(
            "rem".to_owned(),
            RemoteClusterConfig::new("rem", vec![remote_addr.clone()]),
        );
        cfg
    };
    let a = QuorixNode::start(attach(config("a", dir, Vec::new(), Ports::default())))
        .await
        .expect("start a");
    let seed = seed_of(&a);
    let b = QuorixNode::start(attach(config(
        "b",
        dir,
        vec![seed.clone()],
        Ports::default(),
    )))
    .await
    .expect("start b");
    let c = QuorixNode::start(attach(config("c", dir, vec![seed], Ports::default())))
        .await
        .expect("start c");
    // Auto-raise stops at HISTORY_PLACEMENT_VERSION (4); version 5 is raised only at first resize.
    let wanted_placement = quorix_common::HISTORY_PLACEMENT_VERSION;
    wait_for("three local nodes formed", || async {
        [&a, &b, &c].iter().all(|via| {
            let state = via.cluster_core().expect("cluster").state();
            formed(via, 3)
                && state.placement_version >= wanted_placement
                && [&a, &b, &c].iter().all(|node| {
                    let own = node.cluster_core().expect("cluster").describe();
                    state
                        .nodes
                        .get(&own.id)
                        .is_some_and(|known| known.process_id == own.process_id)
                })
        })
    })
    .await;
    (a, b, c)
}

async fn create_and_fill(node: &QuorixNode, index: &str, prefix: &str, start_n: i64, count: i64) {
    let mapping = json!({
        "settings": {"number_of_shards": 1, "number_of_replicas": 0},
        "mappings": {"properties": {"n": {"type": "long"}, "k": {"type": "keyword"}}},
    });
    ok(
        node,
        None,
        "PUT",
        &format!("/{index}"),
        &mapping.to_string(),
    )
    .await;
    let mut bulk = String::new();
    for i in 0..count {
        bulk.push_str(&format!(
            "{{\"index\":{{\"_id\":\"{prefix}_{i}\"}}}}\n{{\"n\":{},\"k\":\"g{}\"}}\n",
            start_n + i * 3,
            i % 3
        ));
    }
    let done = ok(
        node,
        None,
        "POST",
        &format!("/{index}/_bulk?refresh=true"),
        &bulk,
    )
    .await;
    assert_eq!(done["errors"], false, "{done}");
}

async fn assert_no_leftover_contexts(nodes: [&QuorixNode; 3], remote: &QuorixNode) {
    let (ls, lv) = send(nodes[0], None, "DELETE", "/_search/scroll/_all", "", &[]).await;
    assert_eq!(ls, 404, "local scroll context leaked: {lv}");
    let (rs, rv) = send(remote, None, "DELETE", "/_search/scroll/_all", "", &[]).await;
    assert_eq!(rs, 404, "remote scroll context leaked: {rv}");
    for node in nodes {
        let pits = ok(node, None, "GET", "/_search/point_in_time/_all", "").await;
        assert_eq!(
            pits["pits"].as_array().map_or(0, Vec::len),
            0,
            "local pit leaked: {pits}"
        );
    }
    let rpits = ok(remote, None, "GET", "/_search/point_in_time/_all", "").await;
    assert_eq!(
        rpits["pits"].as_array().map_or(0, Vec::len),
        0,
        "remote pit leaked: {rpits}"
    );
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn remote_scroll_and_pit_work_across_three_local_nodes() {
    let remote_dir = TempDir::new("rem-cursors-remote");
    let local_dir = TempDir::new("rem-cursors-local");
    let remote = start_remote_node(&remote_dir).await;
    let (a, b, c) = start_local_cluster(&local_dir, addr(&remote).to_string()).await;
    let nodes = [&a, &b, &c];

    // Create two single-shard local indices placed on different nodes, plus one remote index.
    create_and_fill(&a, "l-a", "la", 0, 6).await;
    create_and_fill(&a, "l-b", "lb", 1, 6).await;
    create_and_fill(&remote, "r-a", "ra", 2, 6).await;
    wait_for("l-a and l-b placed", || async {
        let st = a.cluster_core().expect("cluster").state();
        ["l-a", "l-b"].into_iter().all(|name| {
            st.index_by_name(name)
                .is_some_and(|meta| meta.allocation.primary.is_some())
        })
    })
    .await;
    let primaries: BTreeSet<String> = {
        let st = a.cluster_core().expect("cluster").state();
        ["l-a", "l-b"]
            .into_iter()
            .filter_map(|name| st.index_by_name(name))
            .filter_map(|meta| meta.allocation.primary.as_ref())
            .map(|id| id.as_str().to_owned())
            .collect()
    };
    assert!(
        primaries.len() > 1,
        "expected l-a and l-b on different nodes: {primaries:?}"
    );

    // 1) Scroll over single local index + remote started on every local node (covers both
    //    local holder and non-holder nodes needing `node~id` prefixing and owner forwarding).
    let expected_single: Vec<String> = (0..6)
        .flat_map(|i| [format!("la_{i}"), format!("ra_{i}")])
        .collect();
    for start_idx in 0..3 {
        let p1 = ok(
            nodes[start_idx],
            None,
            "POST",
            "/l-a,rem:r-a/_search?scroll=2m",
            r#"{"size":2,"sort":[{"n":"asc"}]}"#,
        )
        .await;
        let mut sid = p1["_scroll_id"].as_str().expect("scroll_id").to_owned();
        let mut seen: Vec<String> = p1["hits"]["hits"]
            .as_array()
            .expect("hits")
            .iter()
            .map(|h| h["_id"].as_str().expect("id").to_owned())
            .collect();
        let mut turn = start_idx + 1;
        loop {
            let page = ok(
                nodes[turn % 3],
                None,
                "POST",
                "/_search/scroll",
                &json!({"scroll_id": sid, "scroll": "2m"}).to_string(),
            )
            .await;
            turn += 1;
            let hits = page["hits"]["hits"].as_array().expect("hits");
            if hits.is_empty() {
                break;
            }
            seen.extend(
                hits.iter()
                    .map(|h| h["_id"].as_str().expect("id").to_owned()),
            );
            sid = page["_scroll_id"].as_str().expect("scroll_id").to_owned();
        }
        assert_eq!(seen, expected_single);
        let del = ok(
            nodes[(start_idx + 2) % 3],
            None,
            "DELETE",
            "/_search/scroll",
            &json!({"scroll_id": [sid]}).to_string(),
        )
        .await;
        assert_eq!(del["succeeded"], true, "{del}");
        assert_no_leftover_contexts(nodes, &remote).await;
    }

    // 2) Scroll over both local indices (`m.` cross-node local cursor) + remote, rotated across
    //    all three nodes and deleted through a third node.
    let expected_all: Vec<String> = (0..6)
        .flat_map(|i| [format!("la_{i}"), format!("lb_{i}"), format!("ra_{i}")])
        .collect();
    let p1 = ok(
        &a,
        None,
        "POST",
        "/l-a,l-b,rem:r-a/_search?scroll=2m",
        r#"{"size":2,"sort":[{"n":"asc"}]}"#,
    )
    .await;
    let mut sid = p1["_scroll_id"].as_str().expect("scroll_id").to_owned();
    let mut seen: Vec<String> = p1["hits"]["hits"]
        .as_array()
        .expect("hits")
        .iter()
        .map(|h| h["_id"].as_str().expect("id").to_owned())
        .collect();
    let mut turn = 1usize;
    loop {
        let page = ok(
            nodes[turn % 3],
            None,
            "POST",
            "/_search/scroll",
            &json!({"scroll_id": sid, "scroll": "2m"}).to_string(),
        )
        .await;
        turn += 1;
        let hits = page["hits"]["hits"].as_array().expect("hits");
        if hits.is_empty() {
            break;
        }
        seen.extend(
            hits.iter()
                .map(|h| h["_id"].as_str().expect("id").to_owned()),
        );
        sid = page["_scroll_id"].as_str().expect("scroll_id").to_owned();
    }
    assert_eq!(seen, expected_all);
    let del = ok(
        &c,
        None,
        "DELETE",
        "/_search/scroll",
        &json!({"scroll_id": [sid]}).to_string(),
    )
    .await;
    assert_eq!(del["succeeded"], true, "{del}");
    assert_no_leftover_contexts(nodes, &remote).await;

    // 3) PIT over single local index + remote (opened on each node) and over both local indices
    //    + remote (`m.` cross-node local PIT), paginated across nodes and deleted via another node.
    for (expr, expected) in [
        ("l-a,rem:r-a", &expected_single),
        ("l-a,l-b,rem:r-a", &expected_all),
    ] {
        let created = ok(
            &b,
            None,
            "POST",
            &format!("/{expr}/_search/point_in_time?keep_alive=2m"),
            "",
        )
        .await;
        let pit_id = created["pit_id"].as_str().expect("pit_id").to_owned();
        let mut after: Option<Value> = None;
        let mut got = Vec::new();
        let mut turn = 0usize;
        loop {
            let mut body = json!({
                "size": 3,
                "pit": {"id": pit_id, "keep_alive": "2m"},
                "sort": [{"n": "asc"}],
            });
            if let Some(sa) = &after {
                body["search_after"] = sa.clone();
            }
            let page = ok(nodes[turn % 3], None, "POST", "/_search", &body.to_string()).await;
            turn += 1;
            let hits = page["hits"]["hits"].as_array().expect("hits");
            if hits.is_empty() {
                break;
            }
            got.extend(
                hits.iter()
                    .map(|h| h["_id"].as_str().expect("id").to_owned()),
            );
            after = hits.last().and_then(|h| h.get("sort")).cloned();
        }
        assert_eq!(&got, expected, "pit mismatch for {expr}");
        let del = ok(
            &c,
            None,
            "DELETE",
            "/_search/point_in_time",
            &json!({"pit_id": [pit_id]}).to_string(),
        )
        .await;
        assert_eq!(del["pits"][0]["successful"], true, "{del}");
        assert_no_leftover_contexts(nodes, &remote).await;
    }

    stop(a).await;
    stop(b).await;
    stop(c).await;
    stop(remote).await;
}
