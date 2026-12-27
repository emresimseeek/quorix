//! Integration tests for `preference` routing and error semantics across cluster read paths.

use std::collections::BTreeMap;
use std::sync::atomic::Ordering;
use std::time::Duration;

use quorix_cli::cluster::write_gate::check_lease;
use serde_json::{Value, json};

use crate::cluster_support::{Cluster, wait_for};

fn shard_search_counts(stats: &Value, index: &str, shard: u32) -> BTreeMap<String, u64> {
    let mut out = BTreeMap::new();
    let key = shard.to_string();
    let Some(entries) = stats["indices"][index]["shards"][&key].as_array() else {
        return out;
    };
    for entry in entries {
        if let Some(node) = entry["routing"]["node"].as_str() {
            let total = entry["search"]["query_total"].as_u64().unwrap_or(0);
            out.insert(node.to_owned(), total);
        }
    }
    out
}

fn shard_get_counts(stats: &Value, index: &str, shard: u32) -> BTreeMap<String, u64> {
    let mut out = BTreeMap::new();
    let key = shard.to_string();
    let Some(entries) = stats["indices"][index]["shards"][&key].as_array() else {
        return out;
    };
    for entry in entries {
        if let Some(node) = entry["routing"]["node"].as_str() {
            let exists = entry["get"]["exists_total"].as_u64().unwrap_or(0);
            let missing = entry["get"]["missing_total"].as_u64().unwrap_or(0);
            out.insert(node.to_owned(), exists + missing);
        }
    }
    out
}

async fn read_stats(cluster: &Cluster, via: &str, index: &str) -> Value {
    let reply = cluster
        .http(via, "GET", &format!("/{index}/_stats?level=shards"), "")
        .await;
    assert_eq!(reply.status, 200, "stats {index}: {}", reply.body);
    reply.json().expect("json")
}

fn node_delta(
    cluster: &Cluster,
    before: &BTreeMap<String, u64>,
    after: &BTreeMap<String, u64>,
) -> BTreeMap<&'static str, u64> {
    let mut out = BTreeMap::new();
    for (id_str, &after_val) in after {
        let before_val = before.get(id_str).copied().unwrap_or(0);
        let diff = after_val.saturating_sub(before_val);
        if diff > 0 {
            let id = quorix_common::NodeId::new(id_str.clone()).expect("node id");
            out.insert(cluster.name_of(&id), diff);
        }
    }
    out
}

async fn wait_split_ready(cluster: &Cluster, index: &str, shards: u32, copies: usize) {
    wait_for(&format!("{index} split copies ready"), || async {
        cluster.alive().iter().all(|name| {
            let Some(core) = cluster.node(name).cluster_core() else {
                return false;
            };
            let state = core.state();
            let Some(meta) = state.index_by_name(index) else {
                return false;
            };
            (0..shards).all(|unit| {
                let Some(alloc) = meta.unit_allocation(unit) else {
                    return false;
                };
                alloc.primary.is_some()
                    && alloc.in_sync.len() == copies
                    && alloc.recovering.is_empty()
            })
        })
    })
    .await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn preference_routes_reads_and_fails_only_local_without_lease() {
    let cluster = Cluster::start("preference").await;

    // 1. Whole index with 1 replica (2 holders, 1 non-holder) + 0-replica index.
    cluster.create("a", "orders", 1).await;
    cluster.create("a", "solo", 0).await;
    assert!(cluster.put("a", "orders", "1", r#"{"item":"book"}"#).await);
    assert!(cluster.put("a", "solo", "1", r#"{"item":"pen"}"#).await);
    let primary = cluster.wait_in_sync("orders", 2).await;
    let solo_primary = cluster.wait_in_sync("solo", 1).await;
    let (_, alloc) = cluster.allocation("a", "orders").expect("orders alloc");
    let replica = alloc
        .in_sync
        .iter()
        .map(|id| cluster.name_of(id))
        .find(|name| *name != primary)
        .expect("replica holder");
    let absent = ["a", "b", "c"]
        .into_iter()
        .find(|name| *name != primary && *name != replica)
        .expect("node without orders copy");

    let refresh = cluster.http("a", "POST", "/orders,solo/_refresh", "").await;
    assert_eq!(refresh.status, 200, "{}", refresh.body);

    // _only_local / _onlyLocal on holders execute locally; absent node fails 503 without forwarding.
    for pref in ["_only_local", "_onlyLocal"] {
        for holder in [primary, replica] {
            let before =
                shard_search_counts(&read_stats(&cluster, "a", "orders").await, "orders", 0);
            let reply = cluster
                .http(
                    holder,
                    "GET",
                    &format!("/orders/_search?preference={pref}"),
                    "",
                )
                .await;
            assert_eq!(reply.status, 200, "{holder} {pref}: {}", reply.body);
            let after =
                shard_search_counts(&read_stats(&cluster, "a", "orders").await, "orders", 0);
            let delta = node_delta(&cluster, &before, &after);
            assert_eq!(
                delta,
                BTreeMap::from([(holder, 1)]),
                "{holder} {pref} delta"
            );
        }

        let before = shard_search_counts(&read_stats(&cluster, "a", "orders").await, "orders", 0);
        let reply = cluster
            .http(
                absent,
                "GET",
                &format!("/orders/_search?preference={pref}"),
                "",
            )
            .await;
        assert_eq!(reply.status, 503, "{absent} {pref}: {}", reply.body);
        assert!(
            reply.body.contains("no_shard_available_action_exception"),
            "{}",
            reply.body
        );
        let after = shard_search_counts(&read_stats(&cluster, "a", "orders").await, "orders", 0);
        assert!(node_delta(&cluster, &before, &after).is_empty());
    }

    // _primary, _primary_first, _primaryFirst sent to replica hit primary.
    for pref in ["_primary", "_primary_first", "_primaryFirst"] {
        let before = shard_search_counts(&read_stats(&cluster, "a", "orders").await, "orders", 0);
        let reply = cluster
            .http(
                replica,
                "GET",
                &format!("/orders/_search?preference={pref}"),
                "",
            )
            .await;
        assert_eq!(reply.status, 200, "{pref}: {}", reply.body);
        let after = shard_search_counts(&read_stats(&cluster, "a", "orders").await, "orders", 0);
        assert_eq!(
            node_delta(&cluster, &before, &after),
            BTreeMap::from([(primary, 1)]),
            "{pref}"
        );
    }

    // _replica, _replica_first, _replicaFirst sent to primary hit replica.
    for pref in ["_replica", "_replica_first", "_replicaFirst"] {
        let before = shard_search_counts(&read_stats(&cluster, "a", "orders").await, "orders", 0);
        let reply = cluster
            .http(
                primary,
                "GET",
                &format!("/orders/_search?preference={pref}"),
                "",
            )
            .await;
        assert_eq!(reply.status, 200, "{pref}: {}", reply.body);
        let after = shard_search_counts(&read_stats(&cluster, "a", "orders").await, "orders", 0);
        assert_eq!(
            node_delta(&cluster, &before, &after),
            BTreeMap::from([(replica, 1)]),
            "{pref}"
        );
    }

    // _replica on 0-replica index fails 503; _replica_first falls back to primary.
    let before = shard_search_counts(&read_stats(&cluster, "a", "solo").await, "solo", 0);
    let rep_miss = cluster
        .http(solo_primary, "GET", "/solo/_search?preference=_replica", "")
        .await;
    assert_eq!(rep_miss.status, 503, "{}", rep_miss.body);
    assert!(
        rep_miss
            .body
            .contains("no_shard_available_action_exception")
    );
    let after = shard_search_counts(&read_stats(&cluster, "a", "solo").await, "solo", 0);
    assert!(node_delta(&cluster, &before, &after).is_empty());

    let before = shard_search_counts(&read_stats(&cluster, "a", "solo").await, "solo", 0);
    let rep_first = cluster
        .http(
            solo_primary,
            "GET",
            "/solo/_search?preference=_replica_first",
            "",
        )
        .await;
    assert_eq!(rep_first.status, 200, "{}", rep_first.body);
    let after = shard_search_counts(&read_stats(&cluster, "a", "solo").await, "solo", 0);
    assert_eq!(
        node_delta(&cluster, &before, &after),
        BTreeMap::from([(solo_primary, 1)])
    );

    // _local prefers local holder and falls back when absent.
    let before = shard_search_counts(&read_stats(&cluster, "a", "orders").await, "orders", 0);
    let reply = cluster
        .http(replica, "GET", "/orders/_search?preference=_local", "")
        .await;
    assert_eq!(reply.status, 200, "{}", reply.body);
    let after = shard_search_counts(&read_stats(&cluster, "a", "orders").await, "orders", 0);
    assert_eq!(
        node_delta(&cluster, &before, &after),
        BTreeMap::from([(replica, 1)])
    );

    let reply = cluster
        .http(absent, "GET", "/orders/_search?preference=_local", "")
        .await;
    assert_eq!(reply.status, 200, "{}", reply.body);

    // _only_nodes and _prefer_nodes.
    let before = shard_search_counts(&read_stats(&cluster, "a", "orders").await, "orders", 0);
    let reply = cluster
        .http(
            primary,
            "GET",
            &format!("/orders/_search?preference=_only_nodes:_name:{replica}"),
            "",
        )
        .await;
    assert_eq!(reply.status, 200, "{}", reply.body);
    let after = shard_search_counts(&read_stats(&cluster, "a", "orders").await, "orders", 0);
    assert_eq!(
        node_delta(&cluster, &before, &after),
        BTreeMap::from([(replica, 1)])
    );

    let bad_nodes = cluster
        .http(
            primary,
            "GET",
            "/orders/_search?preference=_only_nodes:no-such-node",
            "",
        )
        .await;
    assert_eq!(bad_nodes.status, 400, "{}", bad_nodes.body);
    assert!(
        bad_nodes
            .body
            .contains("no data nodes with criteria [no-such-node] found for shard:"),
        "{}",
        bad_nodes.body
    );

    let no_data = cluster
        .http(
            primary,
            "GET",
            "/orders/_search?preference=_only_nodes:data:false",
            "",
        )
        .await;
    assert_eq!(no_data.status, 400, "{}", no_data.body);

    let before = shard_search_counts(&read_stats(&cluster, "a", "orders").await, "orders", 0);
    let reply = cluster
        .http(
            primary,
            "GET",
            &format!("/orders/_search?preference=_prefer_nodes:{replica}"),
            "",
        )
        .await;
    assert_eq!(reply.status, 200, "{}", reply.body);
    let after = shard_search_counts(&read_stats(&cluster, "a", "orders").await, "orders", 0);
    assert_eq!(
        node_delta(&cluster, &before, &after),
        BTreeMap::from([(replica, 1)])
    );

    let reply = cluster
        .http(
            primary,
            "GET",
            "/orders/_search?preference=_prefer_nodes:no-such-node",
            "",
        )
        .await;
    assert_eq!(reply.status, 200, "{}", reply.body);

    // _search_replica fails 503 because Quorix allocates no search-only replicas.
    let before = shard_search_counts(&read_stats(&cluster, "a", "orders").await, "orders", 0);
    let sr = cluster
        .http(
            primary,
            "GET",
            "/orders/_search?preference=_search_replica",
            "",
        )
        .await;
    assert_eq!(sr.status, 503, "{}", sr.body);
    assert!(sr.body.contains("no_shard_available_action_exception"));
    let after = shard_search_counts(&read_stats(&cluster, "a", "orders").await, "orders", 0);
    assert!(node_delta(&cluster, &before, &after).is_empty());

    // Custom string routes deterministically from any coordinator.
    let before = shard_search_counts(&read_stats(&cluster, "a", "orders").await, "orders", 0);
    let r1 = cluster
        .http(primary, "GET", "/orders/_search?preference=session-42", "")
        .await;
    assert_eq!(r1.status, 200, "{}", r1.body);
    let mid = shard_search_counts(&read_stats(&cluster, "a", "orders").await, "orders", 0);
    let first_delta = node_delta(&cluster, &before, &mid);
    assert_eq!(first_delta.len(), 1);
    let r2 = cluster
        .http(replica, "GET", "/orders/_search?preference=session-42", "")
        .await;
    assert_eq!(r2.status, 200, "{}", r2.body);
    let after = shard_search_counts(&read_stats(&cluster, "a", "orders").await, "orders", 0);
    assert_eq!(node_delta(&cluster, &mid, &after), first_delta);

    // Unknown/malformed preferences return 400.
    for (pref, expected) in [
        ("_randomize", "no Preference for [_randomize]"),
        ("_bogus", "no Preference for [_bogus]"),
        ("_shards:0|session-42", "no Preference for [session-42]"),
        ("_shards:0|_shards:1", "unknown preference [SHARDS]"),
        ("_shards:x", "For input string: \"x\""),
    ] {
        let reply = cluster
            .http(
                primary,
                "GET",
                &format!("/orders/_search?preference={pref}"),
                "",
            )
            .await;
        assert_eq!(reply.status, 400, "{pref}: {}", reply.body);
        let reason = reply.json().expect("json")["error"]["reason"]
            .as_str()
            .unwrap_or("")
            .to_owned();
        assert!(reason.contains(expected), "{pref}: {reason}");
    }

    // _count obeys preference on whole index.
    let before = shard_search_counts(&read_stats(&cluster, "a", "orders").await, "orders", 0);
    let count = cluster
        .http(primary, "GET", "/orders/_count?preference=_replica", "")
        .await;
    assert_eq!(count.status, 200, "{}", count.body);
    assert_eq!(count.json().expect("json")["count"], 1);
    let after = shard_search_counts(&read_stats(&cluster, "a", "orders").await, "orders", 0);
    assert_eq!(
        node_delta(&cluster, &before, &after),
        BTreeMap::from([(replica, 1)])
    );

    // Initial scroll honors preference.
    let before = shard_search_counts(&read_stats(&cluster, "a", "orders").await, "orders", 0);
    let scroll = cluster
        .http(
            primary,
            "POST",
            "/orders/_search?scroll=1m&preference=_replica",
            r#"{"size":1,"query":{"match_all":{}}}"#,
        )
        .await;
    assert_eq!(scroll.status, 200, "{}", scroll.body);
    let scroll_id = scroll.json().expect("json")["_scroll_id"]
        .as_str()
        .expect("scroll id")
        .to_owned();
    let after = shard_search_counts(&read_stats(&cluster, "a", "orders").await, "orders", 0);
    assert_eq!(
        node_delta(&cluster, &before, &after),
        BTreeMap::from([(replica, 1)])
    );
    let _ = cluster
        .http(
            primary,
            "DELETE",
            "/_search/scroll",
            &json!({"scroll_id": scroll_id}).to_string(),
        )
        .await;

    // _msearch: per-item preferences route independently and fail _only_local on absent node.
    let before = shard_search_counts(&read_stats(&cluster, "a", "orders").await, "orders", 0);
    let msearch_body = concat!(
        r#"{"index":"orders","preference":"_replica"}"#,
        "\n",
        r#"{"query":{"match_all":{}}}"#,
        "\n",
        r#"{"index":"orders","preference":"_primary"}"#,
        "\n",
        r#"{"query":{"match_all":{}}}"#,
        "\n",
    );
    let ms = cluster
        .http(primary, "POST", "/_msearch", msearch_body)
        .await;
    assert_eq!(ms.status, 200, "{}", ms.body);
    let ms_json = ms.json().expect("json");
    assert_eq!(ms_json["responses"][0]["status"], 200);
    assert_eq!(ms_json["responses"][1]["status"], 200);
    let after = shard_search_counts(&read_stats(&cluster, "a", "orders").await, "orders", 0);
    assert_eq!(
        node_delta(&cluster, &before, &after),
        BTreeMap::from([(primary, 1), (replica, 1)])
    );

    let ms_absent = cluster
        .http(
            absent,
            "POST",
            "/orders/_msearch",
            "{\"index\":\"orders\",\"preference\":\"_only_local\"}\n{}\n",
        )
        .await;
    assert_eq!(ms_absent.status, 200, "{}", ms_absent.body);
    assert_eq!(
        ms_absent.json().expect("json")["responses"][0]["status"],
        503
    );

    // _search_shards matches preference filtering.
    let ss_local_absent = cluster
        .http(
            absent,
            "GET",
            "/orders/_search_shards?preference=_only_local",
            "",
        )
        .await;
    assert_eq!(ss_local_absent.status, 200, "{}", ss_local_absent.body);
    assert_eq!(
        ss_local_absent.json().expect("json")["shards"][0]
            .as_array()
            .unwrap()
            .len(),
        0
    );

    let ss_primary = cluster
        .http(
            replica,
            "GET",
            "/orders/_search_shards?preference=_primary",
            "",
        )
        .await;
    assert_eq!(ss_primary.status, 200, "{}", ss_primary.body);
    let p_shards = ss_primary.json().expect("json")["shards"][0]
        .as_array()
        .unwrap()
        .clone();
    assert_eq!(p_shards.len(), 1);
    assert_eq!(p_shards[0]["primary"], true);
    assert_eq!(p_shards[0]["node"], cluster.id(primary).as_str());

    let ss_replica = cluster
        .http(
            primary,
            "GET",
            "/orders/_search_shards?preference=_replica",
            "",
        )
        .await;
    assert_eq!(ss_replica.status, 200, "{}", ss_replica.body);
    let r_shards = ss_replica.json().expect("json")["shards"][0]
        .as_array()
        .unwrap()
        .clone();
    assert_eq!(r_shards.len(), 1);
    assert_eq!(r_shards[0]["primary"], false);
    assert_eq!(r_shards[0]["node"], cluster.id(replica).as_str());

    let ss_sr = cluster
        .http(
            primary,
            "GET",
            "/orders/_search_shards?preference=_search_replica",
            "",
        )
        .await;
    assert_eq!(ss_sr.status, 200, "{}", ss_sr.body);
    assert_eq!(
        ss_sr.json().expect("json")["shards"][0]
            .as_array()
            .unwrap()
            .len(),
        0
    );

    let ss_bad = cluster
        .http(
            primary,
            "GET",
            "/orders/_search_shards?preference=_only_nodes:no-such-node",
            "",
        )
        .await;
    assert_eq!(ss_bad.status, 400, "{}", ss_bad.body);

    // _get and _mget obey preference.
    let before = shard_get_counts(&read_stats(&cluster, "a", "orders").await, "orders", 0);
    let get_rep = cluster
        .http(primary, "GET", "/orders/_doc/1?preference=_replica", "")
        .await;
    assert_eq!(get_rep.status, 200, "{}", get_rep.body);
    let after = shard_get_counts(&read_stats(&cluster, "a", "orders").await, "orders", 0);
    assert_eq!(
        node_delta(&cluster, &before, &after),
        BTreeMap::from([(replica, 1)])
    );

    let get_absent = cluster
        .http(absent, "GET", "/orders/_doc/1?preference=_only_local", "")
        .await;
    assert_eq!(get_absent.status, 503, "{}", get_absent.body);

    let before = shard_get_counts(&read_stats(&cluster, "a", "orders").await, "orders", 0);
    let mget = cluster
        .http(
            primary,
            "POST",
            "/orders/_mget?preference=_replica",
            r#"{"ids":["1"]}"#,
        )
        .await;
    assert_eq!(mget.status, 200, "{}", mget.body);
    assert_eq!(mget.json().expect("json")["docs"][0]["found"], true);
    let after = shard_get_counts(&read_stats(&cluster, "a", "orders").await, "orders", 0);
    assert_eq!(
        node_delta(&cluster, &before, &after),
        BTreeMap::from([(replica, 1)])
    );

    let mget_absent = cluster
        .http(
            absent,
            "POST",
            "/orders/_mget?preference=_only_local",
            r#"{"ids":["1"]}"#,
        )
        .await;
    assert_eq!(mget_absent.status, 200, "{}", mget_absent.body);
    assert_eq!(
        mget_absent.json().expect("json")["docs"][0]["error"]["type"],
        "no_shard_available_action_exception"
    );

    // PIT creation honors preference; PIT search rejects preference.
    let pit_absent = cluster
        .http(
            absent,
            "POST",
            "/orders/_search/point_in_time?keep_alive=1m&preference=_only_local",
            "",
        )
        .await;
    assert_eq!(pit_absent.status, 503, "{}", pit_absent.body);

    let pit_ok = cluster
        .http(
            primary,
            "POST",
            "/orders/_search/point_in_time?keep_alive=1m&preference=_replica",
            "",
        )
        .await;
    assert_eq!(pit_ok.status, 200, "{}", pit_ok.body);
    let pit_id = pit_ok.json().expect("json")["pit_id"]
        .as_str()
        .expect("pit id")
        .to_owned();
    let pit_pref = cluster
        .http(
            primary,
            "POST",
            "/_search?preference=_local",
            &json!({"pit": {"id": pit_id, "keep_alive": "1m"}}).to_string(),
        )
        .await;
    assert_eq!(pit_pref.status, 400, "{}", pit_pref.body);
    assert!(
        pit_pref
            .body
            .contains("[preference] cannot be used with point in time"),
        "{}",
        pit_pref.body
    );
    let _ = cluster
        .http(
            primary,
            "DELETE",
            "/_search/point_in_time",
            &json!({"pit_id": [pit_id]}).to_string(),
        )
        .await;

    // Split index + _shards:|combined + alias + multi-index.
    let split_body = r#"{"settings":{"number_of_shards":2,"number_of_replicas":1}}"#;
    let create_split = cluster.http("a", "PUT", "/logs", split_body).await;
    assert_eq!(create_split.status, 200, "{}", create_split.body);
    assert!(cluster.put("a", "logs", "1", r#"{"msg":"one"}"#).await);
    assert!(cluster.put("a", "logs", "2", r#"{"msg":"two"}"#).await);
    wait_split_ready(&cluster, "logs", 2, 2).await;
    let refresh = cluster.http("a", "POST", "/logs/_refresh", "").await;
    assert_eq!(refresh.status, 200, "{}", refresh.body);

    let state = cluster.node("a").cluster_core().expect("core").state();
    let logs_meta = state.index_by_name("logs").expect("logs");
    let u0 = logs_meta.unit_allocation(0).expect("u0");
    let u0_pri = cluster.name_of(u0.primary.as_ref().expect("u0 pri"));
    let u0_rep = u0
        .in_sync
        .iter()
        .map(|id| cluster.name_of(id))
        .find(|n| *n != u0_pri)
        .expect("u0 rep");
    let before = shard_search_counts(&read_stats(&cluster, "a", "logs").await, "logs", 0);
    let sh_rep = cluster
        .http(
            u0_pri,
            "GET",
            "/logs/_search?preference=_shards:0|_replica",
            "",
        )
        .await;
    assert_eq!(sh_rep.status, 200, "{}", sh_rep.body);
    let after = shard_search_counts(&read_stats(&cluster, "a", "logs").await, "logs", 0);
    assert_eq!(
        node_delta(&cluster, &before, &after),
        BTreeMap::from([(u0_rep, 1)])
    );

    let alias_resp = cluster
        .http(
            "a",
            "POST",
            "/_aliases",
            r#"{"actions":[{"add":{"index":"orders","alias":"read_all"}},{"add":{"index":"solo","alias":"read_all"}}]}"#,
        )
        .await;
    assert_eq!(alias_resp.status, 200, "{}", alias_resp.body);
    wait_for("read_all alias visible everywhere", || async {
        cluster.alive().iter().all(|name| {
            cluster
                .node(name)
                .cluster_core()
                .is_some_and(|core| core.state().alias("read_all").is_some())
        })
    })
    .await;
    let multi_absent = cluster
        .http(
            absent,
            "GET",
            "/read_all/_search?preference=_only_local&allow_partial_search_results=false",
            "",
        )
        .await;
    assert_eq!(multi_absent.status, 503, "{}", multi_absent.body);
    let multi_search = cluster
        .http(
            primary,
            "GET",
            "/orders,solo/_search?preference=_only_local&allow_partial_search_results=false",
            "",
        )
        .await;
    let multi_count = cluster
        .http(
            primary,
            "GET",
            "/orders,solo/_count?preference=_only_local",
            "",
        )
        .await;
    if primary == solo_primary {
        assert_eq!(multi_search.status, 200, "{}", multi_search.body);
        assert_eq!(multi_count.status, 200, "{}", multi_count.body);
    } else {
        assert_eq!(multi_search.status, 503, "{}", multi_search.body);
        assert_eq!(multi_count.status, 200, "{}", multi_count.body);
        assert_eq!(
            multi_count.json().expect("json")["_shards"]["failed"],
            1,
            "{}",
            multi_count.body
        );
    }

    // Follower holds an in-sync copy of `orders` but has NO lease: `_only_local` must fail 503
    // and must NOT forward to the other copy.
    let leader_id = cluster
        .node("a")
        .cluster_core()
        .expect("core")
        .leader_id()
        .expect("leader");
    let leader = cluster.name_of(&leader_id);
    let no_lease_holder = [primary, replica]
        .into_iter()
        .find(|n| *n != leader)
        .expect("follower copy holder");
    let other_holder = if no_lease_holder == primary {
        replica
    } else {
        primary
    };

    let before = shard_search_counts(&read_stats(&cluster, "a", "orders").await, "orders", 0);
    let before_get = shard_get_counts(&read_stats(&cluster, "a", "orders").await, "orders", 0);

    // Cut heartbeats between leader and follower, then zero the follower's contact timestamp.
    let follower_core = cluster.node(no_lease_holder).cluster_core().expect("core");
    let leader_nid = cluster.id(leader);
    let follower_nid = cluster.id(no_lease_holder);
    let other_nid = cluster.id(other_holder);
    cluster.net.cut_both(&leader_nid, &follower_nid);
    cluster.net.cut_both(&other_nid, &follower_nid);
    follower_core
        .raft
        .leader_contact_handle()
        .store(0, Ordering::Release);
    let lease = Duration::from_millis(follower_core.settings.raft_timing.election_timeout_max_ms);
    assert!(
        check_lease(follower_core, lease).is_err(),
        "follower lease must be absent"
    );

    // All at once: each of them waits for the lease before it is refused.
    let (r_search, r_count, r_msearch, r_get, r_mget, r_pit) = tokio::join!(
        cluster.http(
            no_lease_holder,
            "GET",
            "/orders/_search?preference=_only_local",
            "",
        ),
        cluster.http(
            no_lease_holder,
            "GET",
            "/orders/_count?preference=_only_local",
            "",
        ),
        cluster.http(
            no_lease_holder,
            "POST",
            "/orders/_msearch",
            "{\"index\":\"orders\",\"preference\":\"_only_local\"}\n{}\n",
        ),
        cluster.http(
            no_lease_holder,
            "GET",
            "/orders/_doc/1?preference=_only_local",
            "",
        ),
        cluster.http(
            no_lease_holder,
            "POST",
            "/orders/_mget?preference=_only_local",
            r#"{"ids":["1"]}"#,
        ),
        cluster.http(
            no_lease_holder,
            "POST",
            "/orders/_search/point_in_time?keep_alive=1m&preference=_only_local",
            "",
        ),
    );
    assert_eq!(r_search.status, 503, "search: {}", r_search.body);
    assert!(
        r_search
            .body
            .contains("no_shard_available_action_exception")
    );
    assert_eq!(r_count.status, 503, "count: {}", r_count.body);
    assert_eq!(r_msearch.status, 200, "msearch: {}", r_msearch.body);
    assert_eq!(
        r_msearch.json().expect("json")["responses"][0]["status"],
        503
    );
    assert_eq!(r_get.status, 503, "get: {}", r_get.body);
    assert_eq!(r_mget.status, 200, "mget: {}", r_mget.body);
    assert_eq!(
        r_mget.json().expect("json")["docs"][0]["error"]["type"],
        "no_shard_available_action_exception"
    );
    assert_eq!(r_pit.status, 503, "pit: {}", r_pit.body);

    cluster.net.lift_all();
    wait_for("follower lease restored", || async {
        follower_core.is_caught_up() && check_lease(follower_core, lease).is_ok()
    })
    .await;

    let after = shard_search_counts(&read_stats(&cluster, "a", "orders").await, "orders", 0);
    let after_get = shard_get_counts(&read_stats(&cluster, "a", "orders").await, "orders", 0);
    assert!(
        node_delta(&cluster, &before, &after).is_empty(),
        "no node may run _only_local search when follower lacks lease: {:?}",
        node_delta(&cluster, &before, &after)
    );
    assert!(
        node_delta(&cluster, &before_get, &after_get).is_empty(),
        "no node may run _only_local get when follower lacks lease: {:?}",
        node_delta(&cluster, &before_get, &after_get)
    );

    // The node that was cut off may have started an election. It has to be over before the next
    // checks, because without a leader a refusal is right.
    for index in ["orders", "logs"] {
        cluster.wait_health(no_lease_holder, index, "green").await;
    }

    // Right after a break of the network the last contact is too old until the next message of
    // the leader arrives. `_only_local` waits for it.
    follower_core
        .raft
        .leader_contact_handle()
        .store(0, Ordering::Release);
    let r_back = cluster
        .http(
            no_lease_holder,
            "GET",
            "/orders/_search?preference=_only_local",
            "",
        )
        .await;
    assert_eq!(
        r_back.status, 200,
        "a node whose connection is back must answer _only_local: {}",
        r_back.body
    );

    // When a healthy follower has not yet recorded its first heartbeat (`heard_leader == false`),
    // `_only_local` waits briefly for Raft progress rather than immediately returning 503.
    follower_core.heard_leader.store(false, Ordering::Release);
    let r_rejoin = cluster
        .http(
            no_lease_holder,
            "GET",
            "/orders/_search?preference=_only_local",
            "",
        )
        .await;
    assert_eq!(
        r_rejoin.status, 200,
        "healthy follower waiting for heartbeat must answer _only_local: {}",
        r_rejoin.body
    );

    cluster.shutdown().await;
}
