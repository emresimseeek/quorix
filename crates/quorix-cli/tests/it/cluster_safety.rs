//! Gaps of the cluster that were found by reading and then proven by a test here: the cluster
//! uuid on a node that joined, a closed index as the source of a recovery, and transient
//! settings across a full restart.

use std::sync::Arc;

use quorix_cli::cluster::membership::handle_join;
use quorix_cli::cluster::repl_wire::{PREFIX_RECOVERY, PREFIX_REPLICA};
use quorix_cli::cluster::takeover;
use quorix_cli::cluster::wire::JoinRequest;
use quorix_cli::config::metadata_state_dir;
use quorix_cli::{QuorixNode, http_request};
use quorix_common::{ClusterNode, ClusterStateDelta, NodeId};
use quorix_http::ReplicatedOp;
use quorix_transport::CallPeer;

use super::cluster_support::{
    Cluster, Kind, NAMES, Ports, TempDir, addr, config, formed, reserved_port, stop, wait_for,
};

fn uuid_of(json: &serde_json::Value, path: &[&str]) -> String {
    path.iter()
        .fold(json, |at, key| &at[*key])
        .as_str()
        .unwrap_or_default()
        .to_owned()
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn every_node_reports_the_uuid_of_the_cluster() {
    let cluster = Cluster::start("uuid").await;
    let expected = cluster
        .node("a")
        .cluster_core()
        .expect("core")
        .state()
        .cluster_uuid
        .to_hyphenated_string();
    for name in NAMES {
        let root = cluster.http(name, "GET", "/", "").await;
        assert_eq!(
            uuid_of(&root.json().expect("json"), &["cluster_uuid"]),
            expected
        );
        let state = cluster.http(name, "GET", "/_cluster/state", "").await;
        let state = state.json().expect("json");
        assert_eq!(
            uuid_of(&state, &["cluster_uuid"]),
            expected,
            "state of {name}"
        );
        assert_eq!(
            uuid_of(&state, &["metadata", "cluster_uuid"]),
            expected,
            "state metadata of {name}"
        );
        let stats = cluster.http(name, "GET", "/_cluster/stats", "").await;
        assert_eq!(
            uuid_of(&stats.json().expect("json"), &["cluster_uuid"]),
            expected,
            "stats of {name}"
        );
        let reroute = cluster.http(name, "POST", "/_cluster/reroute", "").await;
        assert_eq!(
            uuid_of(&reroute.json().expect("json"), &["state", "cluster_uuid"]),
            expected,
            "reroute of {name}"
        );
    }
    cluster.shutdown().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_closed_index_is_the_source_of_a_recovery() {
    let mut cluster = Cluster::start("closed").await;
    cluster.create("a", "shut", 2).await;
    cluster.wait_in_sync("shut", 3).await;
    for i in 0..5 {
        assert!(
            cluster
                .put("a", "shut", &format!("d{i}"), r#"{"n":1}"#)
                .await
        );
    }
    let closed = cluster.http("a", "POST", "/shut/_close", "").await;
    assert_eq!(closed.status, 200, "{}", closed.body);
    // Every copy has to be recovered from the closed primary.
    let primary = cluster.agreed_primary("shut").expect("primary");
    let other = NAMES
        .iter()
        .copied()
        .find(|n| *n != primary)
        .expect("other");
    cluster.stop(other).await;
    cluster.restart(other).await;
    cluster.wait_formed().await;
    cluster.wait_in_sync("shut", 3).await;
    cluster.shutdown().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn transient_settings_are_gone_after_a_full_restart() {
    let mut cluster = Cluster::start("transient").await;
    let body = r#"{"persistent":{"cluster.max_shards_per_node":"1111"},"transient":{"cluster.routing.allocation.enable":"all"}}"#;
    let reply = cluster.http("a", "PUT", "/_cluster/settings", body).await;
    assert_eq!(reply.status, 200, "{}", reply.body);
    for name in NAMES.iter().rev() {
        cluster.stop(name).await;
    }
    for name in NAMES {
        cluster.restart(name).await;
    }
    cluster.wait_formed().await;
    wait_for("the transient settings dropped on every node", || async {
        for name in NAMES {
            let reply = cluster.http(name, "GET", "/_cluster/settings", "").await;
            let json = reply.json().expect("json");
            if !json["transient"].as_object().is_some_and(|o| o.is_empty()) {
                return false;
            }
            if json["persistent"]["cluster"]["max_shards_per_node"] != "1111" {
                return false;
            }
        }
        true
    })
    .await;
    cluster.shutdown().await;
}

/// A primary applies a write that its copies never confirm, and is deposed meanwhile. When it
/// returns, its copy and the others end equal; a write that was acknowledged is on all of them.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_write_the_deposed_primary_could_not_confirm_does_not_make_the_copies_differ() {
    let cluster = Cluster::start("deposed").await;
    cluster.create("a", "ledger", 2).await;
    let old = cluster.wait_in_sync("ledger", 3).await;
    let rest: Vec<&'static str> = NAMES.iter().copied().filter(|n| *n != old).collect();
    assert!(cluster.put(rest[0], "ledger", "before", "{}").await);

    for name in &rest {
        cluster.net.set(
            &cluster.id(old),
            &cluster.id(name),
            PREFIX_REPLICA,
            Kind::Hold,
        );
    }
    let addr = cluster.node(old).local_addr();
    let write = tokio::spawn(async move {
        http_request(addr, "PUT", "/ledger/_doc/inflight", r#"{"n":1}"#).await
    });
    for name in &rest {
        cluster
            .net
            .wait_held(&cluster.id(name), PREFIX_REPLICA)
            .await;
    }
    for name in &rest {
        cluster.net.cut_both(&cluster.id(old), &cluster.id(name));
    }
    let old_id = cluster.id(old);
    wait_for("a new primary among the others", || async {
        rest.iter().all(|name| {
            cluster
                .allocation(name, "ledger")
                .is_some_and(|(_, alloc)| {
                    alloc.primary.as_ref().is_some_and(|p| *p != old_id) && alloc.in_sync.len() == 2
                })
        })
    })
    .await;
    assert!(cluster.put(rest[1], "ledger", "after", "{}").await);

    cluster.net.lift_all();
    let reply = write.await.expect("write task").expect("reply");
    cluster.wait_in_sync("ledger", 3).await;
    let ids = [
        "before".to_owned(),
        "after".to_owned(),
        "inflight".to_owned(),
    ];
    let existing = cluster.assert_copies_equal(&NAMES, "ledger", &ids);
    if reply.status == 200 || reply.status == 201 {
        assert_eq!(existing, 3, "an acknowledged write is on every copy");
    } else {
        assert!(existing >= 2);
    }
    cluster.shutdown().await;
}

/// A primary whose process starts again before the cluster noticed gets a new term, so a write
/// its former life sent does not reach another copy any more.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_late_write_from_before_a_restart_is_refused() {
    let cluster = Cluster::start("relived").await;
    cluster.create("a", "ledger", 2).await;
    let primary = cluster.wait_in_sync("ledger", 3).await;
    let replica = NAMES
        .into_iter()
        .find(|name| *name != primary)
        .expect("a replica");
    wait_for("the placement version", || async {
        NAMES.iter().all(|name| {
            let core = cluster.node(name).cluster_core().expect("core");
            core.state().placement_version > 0
        })
    })
    .await;
    assert!(cluster.put(primary, "ledger", "before", "{}").await);
    let (uuid, alloc) = cluster.allocation(replica, "ledger").expect("index");
    let former = alloc.primary_term;

    // What the restarted process announces: the same node with another process id.
    let node = cluster.node(primary);
    let mut relived = node.cluster_core().expect("core").describe();
    relived.process_id = "another".to_owned();
    let engine = node.engine().expect("engine");
    engine
        .metadata_store()
        .apply_delta_sync(ClusterStateDelta::NodeJoined { node: relived })
        .expect("joins again");

    let engine = cluster.node(replica).engine().expect("engine");
    wait_for("the replica to know the new term", || async {
        engine
            .checkpoints(&uuid)
            .is_ok_and(|known| known.primary_term > former)
    })
    .await;
    let late = engine
        .apply_replicated_ops(&uuid, former, vec![ReplicatedOp::no_op(1, former)], false)
        .expect_err("a write of the former life");
    assert!(late.to_string().contains("term"), "{late}");
    let (_, now) = cluster.allocation(replica, "ledger").expect("index");
    assert_eq!(
        cluster.name_of(now.primary.as_ref().expect("primary")),
        primary
    );
    assert!(cluster.put(replica, "ledger", "after", "{}").await);
    cluster.shutdown().await;
}

/// Writes that one request makes into more than one index run on every node, also where the
/// node is not the primary of the index it writes to.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn writes_to_another_index_work_on_a_node_that_is_not_its_primary() {
    let cluster = Cluster::start("elsewhere").await;
    cluster.create("a", "src", 2).await;
    cluster.create("a", "dst", 2).await;
    let src_primary = cluster.wait_in_sync("src", 3).await;
    let dst_primary = cluster.wait_in_sync("dst", 3).await;
    // Whatever the placement, the node that is the primary of `src` and not of `dst`, and the
    // node that is the primary of neither, are both used when they exist.
    let neither: Vec<&'static str> = NAMES
        .iter()
        .copied()
        .filter(|n| *n != src_primary && *n != dst_primary)
        .collect();
    let mut vias = vec![src_primary, dst_primary];
    vias.extend(neither);
    for via in vias {
        for i in 0..3 {
            assert!(
                cluster
                    .put(via, "src", &format!("{via}{i}"), r#"{"n":1}"#)
                    .await
            );
        }
        let update = cluster
            .http(
                via,
                "POST",
                &format!("/src/_update/{via}0?refresh=true"),
                r#"{"doc":{"n":2}}"#,
            )
            .await;
        assert_eq!(update.status, 200, "update on {via}: {}", update.body);
        let ubq = cluster
            .http(
                via,
                "POST",
                "/src/_update_by_query?refresh=true&conflicts=proceed",
                r#"{"script":{"source":"ctx._source.n = ctx._source.n + 10","lang":"painless"}}"#,
            )
            .await;
        assert_eq!(ubq.status, 200, "update_by_query on {via}: {}", ubq.body);
        assert_eq!(ubq.json().expect("json")["failures"], serde_json::json!([]));
        let reindex = cluster
            .http(
                via,
                "POST",
                "/_reindex?refresh=true",
                r#"{"source":{"index":"src"},"dest":{"index":"dst"}}"#,
            )
            .await;
        assert_eq!(reindex.status, 200, "reindex on {via}: {}", reindex.body);
        assert_eq!(
            reindex.json().expect("json")["failures"],
            serde_json::json!([]),
            "reindex on {via}"
        );
        let dbq = cluster
            .http(
                via,
                "POST",
                "/dst/_delete_by_query?refresh=true&conflicts=proceed",
                r#"{"query":{"match_all":{}}}"#,
            )
            .await;
        assert_eq!(dbq.status, 200, "delete_by_query on {via}: {}", dbq.body);
        assert_eq!(dbq.json().expect("json")["failures"], serde_json::json!([]));
    }
    let ids: Vec<String> = NAMES
        .iter()
        .flat_map(|n| (0..3).map(move |i| format!("{n}{i}")))
        .collect();
    assert_eq!(cluster.assert_copies_equal(&NAMES, "src", &ids), ids.len());
    assert_eq!(cluster.assert_copies_equal(&NAMES, "dst", &ids), 0);

    // A pipeline that sends the document to another index.
    let pipeline = cluster
        .http(
            "a",
            "PUT",
            "/_ingest/pipeline/redirect",
            r#"{"processors":[{"set":{"field":"_index","value":"dst"}}]}"#,
        )
        .await;
    assert_eq!(pipeline.status, 200, "{}", pipeline.body);
    for via in NAMES {
        let put = cluster
            .http(
                via,
                "PUT",
                &format!("/src/_doc/p-{via}?pipeline=redirect"),
                r#"{"n":1}"#,
            )
            .await;
        assert!(
            put.status == 200 || put.status == 201,
            "pipeline write on {via}: {} {}",
            put.status,
            put.body
        );
    }
    let routed: Vec<String> = NAMES.iter().map(|n| format!("p-{n}")).collect();
    assert_eq!(cluster.assert_copies_equal(&NAMES, "dst", &routed), 3);
    cluster.shutdown().await;
}

/// Reports and requests that name several indices answer for the whole cluster from every node,
/// also when the indices have their only copy on different nodes.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn cluster_wide_answers_come_from_every_node() {
    let cluster = Cluster::start("wide").await;
    cluster.create("a", "s1", 0).await;
    cluster.create("a", "s2", 0).await;
    cluster.wait_in_sync("s1", 1).await;
    cluster.wait_in_sync("s2", 1).await;
    for index in ["s1", "s2"] {
        let put = cluster
            .http(
                "a",
                "PUT",
                &format!("/{index}/_doc/1?refresh=true"),
                r#"{"n":1}"#,
            )
            .await;
        assert!(put.status == 200 || put.status == 201, "{}", put.body);
    }
    let mut problems = Vec::new();
    for via in NAMES {
        for path in [
            "/_stats",
            "/_segments",
            "/_recovery",
            "/_cat/recovery?format=json",
            "/_cat/indices?format=json",
        ] {
            let reply = cluster.http(via, "GET", path, "").await;
            for index in ["s1", "s2"] {
                if reply.status != 200 || !reply.body.contains(index) {
                    problems.push(format!("{via} {path} lacks {index} ({})", reply.status));
                }
            }
        }
        // Maintenance over all indices works on a node that lacks some of them.
        for (method, path) in [
            ("POST", "/_refresh"),
            ("POST", "/_flush"),
            ("POST", "/_forcemerge"),
            ("POST", "/_cache/clear"),
        ] {
            let reply = cluster.http(via, method, path, "").await;
            if reply.status != 200 {
                problems.push(format!(
                    "{via} {method} {path}: {} {}",
                    reply.status, reply.body
                ));
            }
        }
        let tasks = cluster.http(via, "GET", "/_tasks", "").await;
        if tasks.status != 200 {
            problems.push(format!("{via} /_tasks {}", tasks.status));
        }
        let mget = cluster
            .http(
                via,
                "POST",
                "/_mget",
                r#"{"docs":[{"_index":"s1","_id":"1"},{"_index":"s2","_id":"1"}]}"#,
            )
            .await;
        let found = mget.body.matches("\"found\":true").count();
        if mget.status != 200 || found != 2 {
            problems.push(format!("{via} _mget found {found}: {}", mget.body));
        }
        let msearch = cluster
            .http(
                via,
                "POST",
                "/_msearch",
                "{\"index\":\"s1\"}\n{\"query\":{\"match_all\":{}}}\n{\"index\":\"s2\"}\n{\"query\":{\"match_all\":{}}}\n",
            )
            .await;
        let hits = msearch.body.matches("\"_id\":\"1\"").count();
        if msearch.status != 200 || hits != 2 {
            problems.push(format!("{via} _msearch hits {hits}: {}", msearch.body));
        }
    }
    assert!(problems.is_empty(), "{problems:#?}");
    cluster.shutdown().await;
}

/// The settings of SQL are kept in the cluster state: a change reaches every node.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn sql_settings_reach_every_node() {
    let cluster = Cluster::start("sqlset").await;
    cluster.create("a", "sqlt", 2).await;
    cluster.wait_in_sync("sqlt", 3).await;
    assert!(cluster.put("a", "sqlt", "1", r#"{"n":1}"#).await);
    let query = r#"{"query":"SELECT * FROM sqlt"}"#;
    for name in NAMES {
        let reply = cluster.http(name, "POST", "/_plugins/_sql", query).await;
        assert_eq!(reply.status, 200, "{name}: {}", reply.body);
    }
    let off = cluster
        .http(
            "b",
            "PUT",
            "/_plugins/_sql/settings",
            r#"{"transient":{"plugins.sql.enabled":false}}"#,
        )
        .await;
    assert_eq!(off.status, 200, "{}", off.body);
    wait_for("sql refused on every node", || async {
        for name in NAMES {
            let reply = cluster.http(name, "POST", "/_plugins/_sql", query).await;
            if reply.status == 200 {
                return false;
            }
        }
        true
    })
    .await;
    cluster.shutdown().await;
}

/// The buckets of a histogram come in the order of the request also when the indices have their
/// only copy on different nodes, whose answers are added up.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn histograms_over_several_nodes_keep_their_order() {
    let mut cluster = Cluster::start("histo").await;
    cluster.create("a", "h1", 0).await;
    let home = cluster.wait_in_sync("h1", 1).await;
    // The sums are 5 for x = 1, 2 for x = 2 and 9 for x = 3, which both nodes have a part of.
    let docs = [
        ("/h1/_doc/1?refresh=true", r#"{"x":1,"n":5}"#),
        ("/h1/_doc/2?refresh=true", r#"{"x":3,"n":4}"#),
        ("/h2/_doc/1?refresh=true", r#"{"x":2,"n":2}"#),
        ("/h2/_doc/2?refresh=true", r#"{"x":3,"n":5}"#),
    ];
    for (path, body) in &docs[..2] {
        let put = cluster.http(home, "PUT", path, body).await;
        assert_eq!(put.status, 201, "{}", put.body);
    }

    // An index that is made while the home of the first one is away goes to another node, and
    // stays there as long as its files cannot be copied back.
    let home_id = cluster.id(home);
    cluster.stop(home).await;
    let via = cluster.alive()[0];
    wait_for("the home of h1 to be missed", || async {
        cluster.alive().iter().all(|name| {
            let core = cluster.node(name).cluster_core().expect("core");
            core.state().nodes.get(&home_id).is_some_and(|n| !n.present)
        })
    })
    .await;
    cluster.create(via, "h2", 0).await;
    let other = cluster.wait_in_sync("h2", 1).await;
    for (path, body) in &docs[2..] {
        let put = cluster.http(other, "PUT", path, body).await;
        assert_eq!(put.status, 201, "{}", put.body);
    }
    cluster
        .net
        .set(&home_id, &cluster.id(other), PREFIX_RECOVERY, Kind::Cut);
    cluster.restart(home).await;
    cluster.wait_formed().await;
    wait_for("both indices on every node", || async {
        for name in NAMES {
            let count = cluster.http(name, "GET", "/h1,h2/_count", "").await;
            if count.status != 200 || !count.body.contains(r#""count":4"#) {
                return false;
            }
        }
        true
    })
    .await;

    let body = |order: &str| {
        format!(
            r#"{{"size":0,"aggs":{{"h":{{"histogram":{{"field":"x","interval":1,"order":{order}}},
                "aggs":{{"s":{{"sum":{{"field":"n"}}}},"a":{{"avg":{{"field":"n"}}}}}}}}}}}}"#
        )
    };
    for via in NAMES {
        for (order, expected) in [
            (r#"{"s":"desc"}"#, [3.0, 1.0, 2.0]),
            (r#"{"s":"asc"}"#, [2.0, 1.0, 3.0]),
            // The averages are 5, 2 and 4.5.
            (r#"{"a":"desc"}"#, [1.0, 3.0, 2.0]),
            (r#"[{"_count":"desc"},{"_key":"desc"}]"#, [3.0, 2.0, 1.0]),
        ] {
            let reply = cluster
                .http(via, "POST", "/h1,h2/_search", &body(order))
                .await;
            assert_eq!(reply.status, 200, "{via} {order}: {}", reply.body);
            let answer: serde_json::Value = serde_json::from_str(&reply.body).expect("json");
            let keys: Vec<f64> = answer["aggregations"]["h"]["buckets"]
                .as_array()
                .expect("buckets")
                .iter()
                .filter_map(|bucket| bucket["key"].as_f64())
                .collect();
            assert_eq!(keys, expected, "{via} {order}: {}", reply.body);
        }
        let reply = cluster
            .http(via, "POST", "/h1,h2/_search", &body(r#"{"nope":"desc"}"#))
            .await;
        assert_eq!(reply.status, 500, "{via}: {}", reply.body);
        assert!(
            reply.body.contains(
                "Invalid aggregation order path [nope]. The provided aggregation [nope] either does not exist"
            ),
            "{via}: {}",
            reply.body
        );
    }
    let (_, allocation) = cluster.allocation(home, "h2").expect("h2");
    assert_eq!(allocation.in_sync, [cluster.id(other)], "h2 moved");
    cluster.shutdown().await;
}

/// A standalone node with data that grows into a three-node cluster keeps its primary and its
/// documents readable on every node (#110).
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_single_node_that_grows_keeps_its_documents() {
    let dir = TempDir::new("grow");
    let a_ports = Ports {
        control: reserved_port(),
        data: reserved_port(),
    };
    let b_ports = Ports {
        control: reserved_port(),
        data: reserved_port(),
    };
    let c_ports = Ports {
        control: reserved_port(),
        data: reserved_port(),
    };

    let mut solo_cfg = config("a", &dir, Vec::new(), a_ports);
    solo_cfg.initial_cluster_manager_nodes = Vec::new();
    let solo = QuorixNode::start(solo_cfg).await.expect("start solo");
    let state_dir = metadata_state_dir(&[dir.0.join("a")]);
    let created = http_request(
        addr(&solo),
        "PUT",
        "/books",
        r#"{"settings":{"number_of_shards":1,"number_of_replicas":0}}"#,
    )
    .await
    .expect("create books");
    assert_eq!(created.status, 200, "{}", created.body);
    let put = http_request(
        addr(&solo),
        "PUT",
        "/books/_doc/1?refresh=true",
        r#"{"title":"kept"}"#,
    )
    .await
    .expect("put doc");
    assert!(
        put.status == 200 || put.status == 201,
        "{} {}",
        put.status,
        put.body
    );
    let found = http_request(addr(&solo), "GET", "/books/_doc/1", "")
        .await
        .expect("get doc");
    assert_eq!(found.json().expect("json")["found"], true, "{}", found.body);
    stop(solo).await;
    assert!(takeover::has_untaken_metadata(&state_dir));

    let seeds = vec![
        format!("127.0.0.1:{}", a_ports.control),
        format!("127.0.0.1:{}", b_ports.control),
        format!("127.0.0.1:{}", c_ports.control),
    ];
    let (a_res, b_res, c_res) = tokio::join!(
        QuorixNode::start(config("a", &dir, seeds.clone(), a_ports)),
        QuorixNode::start(config("b", &dir, seeds.clone(), b_ports)),
        QuorixNode::start(config("c", &dir, seeds, c_ports)),
    );
    let a = a_res.expect("start a");
    let b = b_res.expect("start b");
    let c = c_res.expect("start c");

    let a_id = a.cluster_core().expect("core").node_id.clone();
    wait_for("three voters and books healthy", || async {
        for node in [&a, &b, &c] {
            let core = node.cluster_core().expect("core");
            let state = core.state();
            if !(formed(node, 3)
                && core.voters().len() == 3
                && state.placement_version > 0
                && state.index_by_name("books").is_some_and(|meta| {
                    meta.allocation.primary.is_some()
                        && meta.allocation.in_sync.len() == 1
                        && meta.allocation.recovering.is_empty()
                }))
            {
                return false;
            }
            let Ok(health) = http_request(addr(node), "GET", "/_cluster/health/books", "").await
            else {
                return false;
            };
            if health.status != 200 || health.json().ok().is_none_or(|v| v["status"] != "green") {
                return false;
            }
        }
        true
    })
    .await;

    for node in [&a, &b, &c] {
        let state = node.cluster_core().expect("core").state();
        let meta = state.index_by_name("books").expect("books");
        assert_eq!(meta.allocation.primary.as_ref(), Some(&a_id));
        let got = http_request(addr(node), "GET", "/books/_doc/1", "")
            .await
            .expect("get doc");
        assert_eq!(got.status, 200, "{}", got.body);
        let json = got.json().expect("json");
        assert_eq!(json["found"], true, "{}", got.body);
        assert_eq!(json["_source"]["title"], "kept", "{}", got.body);
    }
    assert!(!takeover::has_untaken_metadata(&state_dir));
    assert!(!takeover::local_metadata_path(&state_dir).exists());

    stop(c).await;
    stop(b).await;
    stop(a).await;
}

/// A standalone node with a two-generation data stream grows into a three-node cluster, keeps
/// both generations readable through the stream name, and accepts writes and rollover (#111).
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_single_node_with_data_streams_grows_into_a_cluster() {
    let dir = TempDir::new("grow-ds");
    let a_ports = Ports {
        control: reserved_port(),
        data: reserved_port(),
    };
    let b_ports = Ports {
        control: reserved_port(),
        data: reserved_port(),
    };
    let c_ports = Ports {
        control: reserved_port(),
        data: reserved_port(),
    };

    let mut solo_cfg = config("a", &dir, Vec::new(), a_ports);
    solo_cfg.initial_cluster_manager_nodes = Vec::new();
    let solo = QuorixNode::start(solo_cfg).await.expect("start solo");
    let state_dir = metadata_state_dir(&[dir.0.join("a")]);
    let tpl = http_request(
        addr(&solo),
        "PUT",
        "/_index_template/logs-tpl",
        r#"{"index_patterns":["logs*"],"data_stream":{},"template":{"settings":{"number_of_shards":1,"number_of_replicas":0},"mappings":{"properties":{"@timestamp":{"type":"date"}}}}}"#,
    )
    .await
    .expect("create template");
    assert_eq!(tpl.status, 200, "{}", tpl.body);
    let created = http_request(addr(&solo), "PUT", "/_data_stream/logs", "")
        .await
        .expect("create data stream");
    assert_eq!(created.status, 200, "{}", created.body);
    let put1 = http_request(
        addr(&solo),
        "PUT",
        "/logs/_create/1?refresh=true",
        r#"{"@timestamp":"2026-01-01T00:00:00Z","m":"first"}"#,
    )
    .await
    .expect("put doc 1");
    assert!(
        put1.status == 200 || put1.status == 201,
        "{} {}",
        put1.status,
        put1.body
    );
    let rolled = http_request(addr(&solo), "POST", "/logs/_rollover", "")
        .await
        .expect("rollover");
    assert_eq!(rolled.status, 200, "{}", rolled.body);
    let put2 = http_request(
        addr(&solo),
        "PUT",
        "/logs/_create/2?refresh=true",
        r#"{"@timestamp":"2026-01-02T00:00:00Z","m":"second"}"#,
    )
    .await
    .expect("put doc 2");
    assert!(
        put2.status == 200 || put2.status == 201,
        "{} {}",
        put2.status,
        put2.body
    );
    let solo_ds = http_request(addr(&solo), "GET", "/_data_stream/logs", "")
        .await
        .expect("get solo stream")
        .json()
        .expect("json");
    let expected_backings: Vec<String> = solo_ds["data_streams"][0]["indices"]
        .as_array()
        .expect("indices")
        .iter()
        .map(|entry| entry["index_name"].as_str().expect("name").to_owned())
        .collect();
    assert_eq!(expected_backings.len(), 2, "{solo_ds}");
    assert_eq!(solo_ds["data_streams"][0]["generation"], 2, "{solo_ds}");
    stop(solo).await;
    assert!(takeover::has_untaken_metadata(&state_dir));

    let seeds = vec![
        format!("127.0.0.1:{}", a_ports.control),
        format!("127.0.0.1:{}", b_ports.control),
        format!("127.0.0.1:{}", c_ports.control),
    ];
    let (a_res, b_res, c_res) = tokio::join!(
        QuorixNode::start(config("a", &dir, seeds.clone(), a_ports)),
        QuorixNode::start(config("b", &dir, seeds.clone(), b_ports)),
        QuorixNode::start(config("c", &dir, seeds, c_ports)),
    );
    let a = a_res.expect("start a");
    let b = b_res.expect("start b");
    let c = c_res.expect("start c");

    wait_for(
        "three voters and both data stream generations healthy",
        || async {
            for node in [&a, &b, &c] {
                let core = node.cluster_core().expect("core");
                let state = core.state();
                if !(formed(node, 3)
                    && core.voters().len() == 3
                    && state.placement_version >= quorix_common::HISTORY_PLACEMENT_VERSION
                    && state.data_stream("logs").is_some_and(|ds| {
                        ds.generation == 2
                            && ds.backing_indices == expected_backings
                            && ds.backing_indices.iter().all(|name| {
                                state.index_by_name(name).is_some_and(|meta| {
                                    meta.allocation.primary.is_some()
                                        && meta.allocation.in_sync.len() == 1
                                        && meta.allocation.recovering.is_empty()
                                        && meta.allocation.moves.is_empty()
                                })
                            })
                    }))
                {
                    return false;
                }
                for name in &expected_backings {
                    let Ok(health) =
                        http_request(addr(node), "GET", &format!("/_cluster/health/{name}"), "")
                            .await
                    else {
                        return false;
                    };
                    if health.status != 200
                        || health.json().ok().is_none_or(|v| v["status"] != "green")
                    {
                        return false;
                    }
                }
            }
            true
        },
    )
    .await;

    for node in [&a, &b, &c] {
        let info = http_request(addr(node), "GET", "/_data_stream/logs", "")
            .await
            .expect("get stream")
            .json()
            .expect("json");
        let ds = &info["data_streams"][0];
        assert_eq!(ds["generation"], 2, "{info}");
        assert_eq!(ds["template"], "logs-tpl", "{info}");
        assert_eq!(ds["timestamp_field"]["name"], "@timestamp", "{info}");
        let got_backings: Vec<String> = ds["indices"]
            .as_array()
            .expect("indices")
            .iter()
            .map(|entry| entry["index_name"].as_str().expect("name").to_owned())
            .collect();
        assert_eq!(got_backings, expected_backings, "{info}");
        let search = http_request(addr(node), "POST", "/logs/_search", r#"{"size":10}"#)
            .await
            .expect("search");
        assert_eq!(search.status, 200, "{}", search.body);
        let hits = search.json().expect("json");
        assert_eq!(hits["hits"]["total"]["value"], 2, "{}", search.body);
    }

    let put3 = http_request(
        addr(&b),
        "PUT",
        "/logs/_create/3?refresh=true",
        r#"{"@timestamp":"2026-01-03T00:00:00Z","m":"third"}"#,
    )
    .await
    .expect("put doc 3");
    assert!(
        put3.status == 200 || put3.status == 201,
        "{} {}",
        put3.status,
        put3.body
    );
    let dry_met = http_request(
        addr(&c),
        "POST",
        "/logs/_rollover?dry_run=true",
        r#"{"conditions":{"max_docs":2}}"#,
    )
    .await
    .expect("cluster rollover dry_run met");
    assert_eq!(dry_met.status, 200, "{}", dry_met.body);
    assert_eq!(
        dry_met.json().expect("json")["conditions"]["[max_docs: 2]"],
        true
    );
    let dry_unmet = http_request(
        addr(&c),
        "POST",
        "/logs/_rollover?dry_run=true",
        r#"{"conditions":{"max_docs":3}}"#,
    )
    .await
    .expect("cluster rollover dry_run unmet");
    assert_eq!(dry_unmet.status, 200, "{}", dry_unmet.body);
    assert_eq!(
        dry_unmet.json().expect("json")["conditions"]["[max_docs: 3]"],
        false
    );
    let rolled = http_request(addr(&c), "POST", "/logs/_rollover", "")
        .await
        .expect("cluster rollover");
    assert_eq!(rolled.status, 200, "{}", rolled.body);
    wait_for("third data stream generation healthy", || async {
        for node in [&a, &b, &c] {
            let state = node.cluster_core().expect("core").state();
            let Some(ds) = state.data_stream("logs") else {
                return false;
            };
            if !(ds.generation == 3
                && ds.backing_indices.len() == 3
                && ds.backing_indices[..2] == expected_backings[..]
                && ds.backing_indices.iter().all(|name| {
                    state.index_by_name(name).is_some_and(|meta| {
                        meta.allocation.primary.is_some()
                            && meta.allocation.in_sync.len() == 1
                            && meta.allocation.recovering.is_empty()
                            && meta.allocation.moves.is_empty()
                    })
                }))
            {
                return false;
            }
            for name in &ds.backing_indices {
                let Ok(health) =
                    http_request(addr(node), "GET", &format!("/_cluster/health/{name}"), "").await
                else {
                    return false;
                };
                if health.status != 200 || health.json().ok().is_none_or(|v| v["status"] != "green")
                {
                    return false;
                }
            }
        }
        true
    })
    .await;
    let put4 = http_request(
        addr(&a),
        "PUT",
        "/logs/_create/4?refresh=true",
        r#"{"@timestamp":"2026-01-04T00:00:00Z","m":"fourth"}"#,
    )
    .await
    .expect("put doc 4");
    assert!(
        put4.status == 200 || put4.status == 201,
        "{} {}",
        put4.status,
        put4.body
    );

    for node in [&a, &b, &c] {
        let search = http_request(addr(node), "POST", "/logs/_search", r#"{"size":10}"#)
            .await
            .expect("search all");
        assert_eq!(search.status, 200, "{}", search.body);
        let hits = search.json().expect("json");
        assert_eq!(hits["hits"]["total"]["value"], 4, "{}", search.body);
        let mut messages: Vec<String> = hits["hits"]["hits"]
            .as_array()
            .expect("hits")
            .iter()
            .map(|h| h["_source"]["m"].as_str().expect("m").to_owned())
            .collect();
        messages.sort();
        assert_eq!(messages, ["first", "fourth", "second", "third"]);
    }
    assert!(!takeover::has_untaken_metadata(&state_dir));
    assert!(!takeover::local_metadata_path(&state_dir).exists());

    stop(c).await;
    stop(b).await;
    stop(a).await;
}

/// An empty node whose join reaches the leader before standalone metadata is taken over gets a
/// retryable 503 and is kept out of the cluster until adoption marks itself done (#110).
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn joins_wait_until_standalone_metadata_is_taken_over() {
    let mut cluster = Cluster::start_two("adopt-gate").await;
    let leader = ["a", "b"]
        .into_iter()
        .find(|name| cluster.node(name).cluster_core().expect("core").is_leader())
        .expect("leader");
    let core = Arc::clone(cluster.node(leader).cluster_core().expect("core"));
    let state_dir = core.state_dir.clone();
    std::fs::write(takeover::local_metadata_path(&state_dir), b"untaken").expect("write metadata");

    let c_id = NodeId::new("node-c-join").expect("id");
    let joining = ClusterNode {
        id: c_id.clone(),
        raft_id: ClusterNode::raft_id_for(&c_id),
        name: "c".to_owned(),
        control_addr: "127.0.0.1:9403".to_owned(),
        data_addr: "127.0.0.1:9303".to_owned(),
        http_addr: "127.0.0.1:9203".to_owned(),
        roles: vec!["cluster_manager".to_owned(), "data".to_owned()],
        version: "1".to_owned(),
        attributes: Default::default(),
        present: true,
        placement_version: quorix_common::PLACEMENT_VERSION,
        process_id: "p-c".to_owned(),
    };
    let peer = CallPeer {
        node_id: c_id.clone(),
        node_name: "c".to_owned(),
        authenticated: false,
        addr: "127.0.0.1:9403".parse().expect("addr"),
        certificate_subject: None,
    };
    let err = handle_join(
        &core,
        JoinRequest {
            node: joining.clone(),
        },
        &peer,
    )
    .await
    .expect_err("join must be refused while standalone metadata is untaken");
    assert_eq!(err.status, 503);
    assert_eq!(err.error_type, "cluster_manager_not_discovered_exception");
    assert!(err.reason.contains("standalone metadata"), "{}", err.reason);
    assert!(!err.may_have_executed);
    assert!(core.state().node(&c_id).is_none());
    assert!(!core.raft_members().contains(&joining.raft_id));

    std::fs::write(state_dir.join("standalone_adopted"), b"1").expect("write adopted");
    cluster.add_third().await;
    // The cluster state knows a node before the Raft group takes it as a voter.
    wait_for("the third node votes", || async {
        core.voters().len() == 3
    })
    .await;
    drop(core);
    cluster.shutdown().await;
}

/// While a growing node has adopted its standalone index into the cluster state but has not
/// opened its shard files yet, health/cat/readiness/GET must not report the index as ready.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn growing_node_reports_initializing_and_not_ready_while_opening() {
    use quorix_cli::cluster::engine_port::{SHARD_OPEN_HOLD, ShardOpenHold};

    struct ResetHold(Option<Arc<(std::sync::Mutex<bool>, std::sync::Condvar)>>);
    impl Drop for ResetHold {
        fn drop(&mut self) {
            if let Some(release) = self.0.take() {
                let (lock, cv) = &*release;
                *lock.lock().unwrap_or_else(|p| p.into_inner()) = true;
                cv.notify_all();
            }
            *SHARD_OPEN_HOLD.lock().unwrap_or_else(|p| p.into_inner()) = None;
        }
    }

    let dir = TempDir::new("grow-hold");
    let a_ports = Ports {
        control: reserved_port(),
        data: reserved_port(),
    };
    let b_ports = Ports {
        control: reserved_port(),
        data: reserved_port(),
    };
    let c_ports = Ports {
        control: reserved_port(),
        data: reserved_port(),
    };

    let mut solo_cfg = config("a", &dir, Vec::new(), a_ports);
    solo_cfg.initial_cluster_manager_nodes = Vec::new();
    let solo = QuorixNode::start(solo_cfg).await.expect("start solo");
    let created = http_request(
        addr(&solo),
        "PUT",
        "/books",
        r#"{"settings":{"number_of_shards":1,"number_of_replicas":0}}"#,
    )
    .await
    .expect("create books");
    assert_eq!(created.status, 200, "{}", created.body);
    let put = http_request(
        addr(&solo),
        "PUT",
        "/books/_doc/1?refresh=true",
        r#"{"title":"kept"}"#,
    )
    .await
    .expect("put doc");
    assert!(put.status == 200 || put.status == 201, "{}", put.body);
    let books_uuid = solo
        .engine()
        .expect("solo engine")
        .metadata_store()
        .current_state()
        .index_by_name("books")
        .expect("books")
        .uuid;
    stop(solo).await;

    let (entered_tx, mut entered_rx) = tokio::sync::watch::channel(false);
    let release = Arc::new((std::sync::Mutex::new(false), std::sync::Condvar::new()));
    *SHARD_OPEN_HOLD.lock().unwrap_or_else(|p| p.into_inner()) = Some(ShardOpenHold {
        index_uuid: books_uuid,
        entered: entered_tx,
        release: Arc::clone(&release),
    });
    let mut hold_guard = ResetHold(Some(Arc::clone(&release)));

    let seeds = vec![
        format!("127.0.0.1:{}", a_ports.control),
        format!("127.0.0.1:{}", b_ports.control),
        format!("127.0.0.1:{}", c_ports.control),
    ];
    let (a_res, b_res, c_res) = tokio::join!(
        QuorixNode::start(config("a", &dir, seeds.clone(), a_ports)),
        QuorixNode::start(config("b", &dir, seeds.clone(), b_ports)),
        QuorixNode::start(config("c", &dir, seeds, c_ports)),
    );
    let a = a_res.expect("start a");
    let b = b_res.expect("start b");
    let c = c_res.expect("start c");

    tokio::time::timeout(
        std::time::Duration::from_secs(30),
        entered_rx.wait_for(|v| *v),
    )
    .await
    .expect("node a must hit SHARD_OPEN_HOLD")
    .expect("watch open");

    wait_for("three voters and books allocated", || async {
        [&a, &b, &c].iter().all(|node| {
            let core = node.cluster_core().expect("core");
            let state = core.state();
            formed(node, 3)
                && core.voters().len() == 3
                && state.placement_version > 0
                && state.index_by_name("books").is_some_and(|meta| {
                    meta.allocation.primary.is_some()
                        && meta.allocation.in_sync.len() == 1
                        && meta.allocation.recovering.is_empty()
                })
        })
    })
    .await;

    wait_for("all nodes report books red and initializing", || async {
        for node in [&a, &b, &c] {
            let Ok(h) = http_request(addr(node), "GET", "/_cluster/health/books", "").await else {
                return false;
            };
            let Ok(s) = http_request(addr(node), "GET", "/_cat/shards/books?format=json", "").await
            else {
                return false;
            };
            let h_ok = h.status == 200
                && h.json().is_ok_and(|v| {
                    v["status"] == "red" && v["initializing_shards"].as_u64() == Some(1)
                });
            let s_ok = s.status == 200
                && s.json().is_ok_and(|v| {
                    v.as_array()
                        .is_some_and(|arr| arr.iter().any(|row| row["state"] == "INITIALIZING"))
                });
            if !h_ok || !s_ok {
                return false;
            }
        }
        true
    })
    .await;

    // The founder holding the unopened standalone index must not report ready yet.
    let ready_a = http_request(addr(&a), "GET", "/_quorix/ready", "")
        .await
        .expect("ready on a");
    assert_eq!(
        ready_a.status, 503,
        "node a must not report ready before books opens: {}",
        ready_a.body
    );

    // GET answers 503 no_shard_available_action_exception immediately on every node while the
    // primary initializes (matching OpenSearch), instead of waiting for shard open.
    for (name, node) in [("a", &a), ("b", &b), ("c", &c)] {
        let got = tokio::time::timeout(
            std::time::Duration::from_secs(5),
            http_request(addr(node), "GET", "/books/_doc/1", ""),
        )
        .await
        .unwrap_or_else(|_| panic!("GET on {name} must not hang while primary initializes"))
        .expect("get doc");
        assert_eq!(got.status, 503, "{name}: {}", got.body);
        assert_eq!(
            got.json().expect("json")["error"]["type"],
            "no_shard_available_action_exception",
            "{name}: {}",
            got.body
        );
    }

    if let Some(rel) = hold_guard.0.take() {
        let (lock, cv) = &*rel;
        *lock.lock().unwrap_or_else(|p| p.into_inner()) = true;
        cv.notify_all();
    }
    *SHARD_OPEN_HOLD.lock().unwrap_or_else(|p| p.into_inner()) = None;

    for (name, node) in [("a", &a), ("b", &b), ("c", &c)] {
        let h = http_request(
            addr(node),
            "GET",
            "/_cluster/health/books?wait_for_status=green&timeout=15s",
            "",
        )
        .await
        .expect("wait green");
        assert_eq!(h.status, 200, "{name}: {}", h.body);
        assert_eq!(
            h.json().expect("json")["status"],
            "green",
            "{name}: {}",
            h.body
        );
        let g = http_request(addr(node), "GET", "/books/_doc/1", "")
            .await
            .expect("get after green");
        assert_eq!(g.status, 200, "{name}: {}", g.body);
        let json = g.json().expect("json");
        assert_eq!(json["found"], true, "{name}: {}", g.body);
        assert_eq!(json["_source"]["title"], "kept", "{name}: {}", g.body);
    }

    wait_for("node a reports ready after books opens", || async {
        http_request(addr(&a), "GET", "/_quorix/ready", "")
            .await
            .is_ok_and(|r| r.status == 200)
    })
    .await;

    stop(c).await;
    stop(b).await;
    stop(a).await;
}
