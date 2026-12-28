//! Cluster tests verifying that requests succeed on any node, including nodes without a shard
//! copy, plus bulk parity and by-query 429 retry behavior.

use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::{Duration, Instant};

use quorix_cli::cluster::repl_wire::PREFIX_REPLICA;
use quorix_cli::{HttpReply, NodeConfig, QuorixNode};
use serde_json::{Value, json};

use crate::cluster_support::{
    Cluster, Kind, Ports, TempDir, addr, config_with_roles, formed, seed_of, start_cluster, stop,
    wait_for,
};

const HTTP_CALLS: &str = "cluster.http";

async fn http_request(
    addr: std::net::SocketAddr,
    method: &str,
    path: &str,
    body: &str,
) -> HttpReply {
    quorix_cli::http_request(addr, method, path, body)
        .await
        .expect("http request")
}

async fn wait_cluster_ready(nodes: &[&QuorixNode]) {
    wait_for("three nodes formed with a leader", || async {
        nodes.iter().all(|n| formed(n, nodes.len()))
    })
    .await;
}

fn node_roles_by_name(nodes: &[(&str, &QuorixNode)]) -> (&'static str, usize, usize, usize) {
    let leader_idx = nodes
        .iter()
        .position(|(_, n)| {
            let core = n.cluster_core().expect("cluster core");
            core.leader_id().as_ref() == Some(&core.node_id)
        })
        .expect("leader present");
    let non_leaders: Vec<usize> = (0..nodes.len()).filter(|i| *i != leader_idx).collect();
    let holder_idx = non_leaders[0];
    let other_idx = non_leaders[1];
    let holder_name = match nodes[holder_idx].0 {
        "a" => "a",
        "b" => "b",
        _ => "c",
    };
    (holder_name, leader_idx, holder_idx, other_idx)
}

async fn wait_index_seen_on_all(nodes: &[&QuorixNode], index: &str) {
    wait_for("index present on all nodes", || async {
        nodes.iter().all(|n| {
            n.cluster_core()
                .expect("core")
                .state()
                .index_by_name(index)
                .is_some()
        })
    })
    .await;
}

async fn wait_index_closed_on_all(nodes: &[&QuorixNode], index: &str, closed: bool) {
    wait_for("index closed state on all nodes", || async {
        nodes.iter().all(|n| {
            n.cluster_core()
                .expect("core")
                .state()
                .index_by_name(index)
                .is_some_and(|m| {
                    (m.settings.extra.get("index.state").map(String::as_str) == Some("close"))
                        == closed
                })
        })
    })
    .await;
}

async fn wait_green(node: &QuorixNode, index: &str) {
    let path = format!("/_cluster/health/{index}?wait_for_status=green&timeout=10s");
    let reply = http_request(addr(node), "GET", &path, "").await;
    assert_eq!(reply.status, 200, "{}", reply.body);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn writes_with_pipelines_create_missing_indices_through_any_node() {
    let dir = TempDir::new("any-node-pipe");
    let (a, b, c) = start_cluster(&dir).await;
    let nodes = [&a, &b, &c];
    wait_cluster_ready(&nodes).await;
    let named = [("a", &a), ("b", &b), ("c", &c)];
    let (holder_name, leader_idx, holder_idx, other_idx) = node_roles_by_name(&named);

    let put_pipe = |name: &'static str, body: &'static str| {
        let p_addr = addr(nodes[leader_idx]);
        async move {
            let reply =
                http_request(p_addr, "PUT", &format!("/_ingest/pipeline/{name}"), body).await;
            assert_eq!(reply.status, 200, "{name}: {}", reply.body);
        }
    };
    put_pipe(
        "p_set",
        r#"{"processors":[{"set":{"field":"p","value":"ran"}}]}"#,
    )
    .await;
    put_pipe(
        "p_fin",
        r#"{"processors":[{"set":{"field":"f","value":"ran"}}]}"#,
    )
    .await;
    put_pipe("p_drop", r#"{"processors":[{"drop":{}}]}"#).await;
    put_pipe(
        "p_route",
        r#"{"processors":[{"set":{"field":"_routing","value":"r1"}}]}"#,
    )
    .await;
    put_pipe(
        "p_redir",
        r#"{"processors":[{"set":{"field":"_index","value":"redir_dst"}}]}"#,
    )
    .await;

    let tpl_def = format!(
        r#"{{"index_patterns":["tp_def_*"],"template":{{"settings":{{"number_of_shards":1,"number_of_replicas":0,"index.default_pipeline":"p_set","index.final_pipeline":"p_fin","index.routing.allocation.include._name":"{holder_name}"}}}}}}"#
    );
    let r = http_request(
        addr(nodes[leader_idx]),
        "PUT",
        "/_index_template/tp_def",
        &tpl_def,
    )
    .await;
    assert_eq!(r.status, 200, "{}", r.body);

    let tpl_ds = format!(
        r#"{{"index_patterns":["dsp_*"],"priority":10,"data_stream":{{}},"template":{{"settings":{{"number_of_shards":1,"number_of_replicas":0,"index.routing.allocation.include._name":"{holder_name}"}}}}}}"#
    );
    let r = http_request(
        addr(nodes[leader_idx]),
        "PUT",
        "/_index_template/tp_ds",
        &tpl_ds,
    )
    .await;
    assert_eq!(r.status, 200, "{}", r.body);

    for (label, idx) in [
        ("leader", leader_idx),
        ("holder", holder_idx),
        ("other", other_idx),
    ] {
        let port_addr = addr(nodes[idx]);
        // Bulk write with per-item pipeline to a new index.
        let b_idx = format!("bp_{label}");
        let body = format!(
            "{{\"index\":{{\"_index\":\"{b_idx}\",\"_id\":\"1\",\"pipeline\":\"p_set\"}}}}\n{{\"a\":1}}\n"
        );
        let r = http_request(port_addr, "POST", "/_bulk?refresh=true", &body).await;
        assert_eq!(r.status, 200, "{b_idx}: {}", r.body);
        let v: Value = r.json().expect("json");
        assert_eq!(v["errors"], false, "{b_idx}: {}", r.body);
        assert_eq!(v["items"][0]["index"]["status"], 201, "{b_idx}: {}", r.body);
        wait_index_seen_on_all(&nodes, &b_idx).await;
        let g = http_request(
            addr(nodes[other_idx]),
            "GET",
            &format!("/{b_idx}/_doc/1"),
            "",
        )
        .await;
        assert_eq!(g.status, 200, "{b_idx} get: {}", g.body);
        assert_eq!(g.json().expect("json")["_source"]["p"], "ran");

        // Single-doc write with request pipeline to a new index.
        let s_idx = format!("sp_{label}");
        let r = http_request(
            port_addr,
            "PUT",
            &format!("/{s_idx}/_doc/1?pipeline=p_set&refresh=true"),
            r#"{"a":2}"#,
        )
        .await;
        assert_eq!(r.status, 201, "{s_idx}: {}", r.body);
        let g = http_request(
            addr(nodes[leader_idx]),
            "GET",
            &format!("/{s_idx}/_doc/1"),
            "",
        )
        .await;
        assert_eq!(g.status, 200, "{s_idx} get: {}", g.body);
        assert_eq!(g.json().expect("json")["_source"]["p"], "ran");

        // Template default_pipeline + final_pipeline, and pipeline=_none skipping default only.
        let td_idx = format!("tp_def_{label}");
        let r = http_request(
            port_addr,
            "POST",
            "/_bulk?refresh=true",
            &format!("{{\"index\":{{\"_index\":\"{td_idx}\",\"_id\":\"1\"}}}}\n{{\"a\":3}}\n"),
        )
        .await;
        assert_eq!(r.status, 200, "{td_idx}: {}", r.body);
        let gv = http_request(
            addr(nodes[holder_idx]),
            "GET",
            &format!("/{td_idx}/_doc/1"),
            "",
        )
        .await
        .json()
        .expect("json");
        assert_eq!(gv["_source"]["p"], "ran", "{td_idx}: {gv}");
        assert_eq!(gv["_source"]["f"], "ran", "{td_idx}: {gv}");

        let tn_idx = format!("tp_def_none_{label}");
        let r = http_request(
            port_addr,
            "POST",
            "/_bulk?refresh=true",
            &format!(
                "{{\"index\":{{\"_index\":\"{tn_idx}\",\"_id\":\"1\",\"pipeline\":\"_none\"}}}}\n{{\"a\":4}}\n"
            ),
        )
        .await;
        assert_eq!(r.status, 200, "{tn_idx}: {}", r.body);
        let gv = http_request(
            addr(nodes[holder_idx]),
            "GET",
            &format!("/{tn_idx}/_doc/1"),
            "",
        )
        .await
        .json()
        .expect("json");
        assert!(gv["_source"].get("p").is_none(), "{tn_idx}: {gv}");
        assert_eq!(gv["_source"]["f"], "ran", "{tn_idx}: {gv}");

        // Pipeline redirecting _index must not create the source index.
        let src_redir = format!("redir_src_{label}");
        let r = http_request(
            port_addr,
            "PUT",
            &format!("/{src_redir}/_doc/r_{label}?pipeline=p_redir&refresh=true"),
            r#"{"a":5}"#,
        )
        .await;
        assert!(
            r.status == 200 || r.status == 201,
            "{src_redir}: {}",
            r.body
        );
        let ex_src = http_request(
            addr(nodes[leader_idx]),
            "HEAD",
            &format!("/{src_redir}"),
            "",
        )
        .await;
        assert_eq!(ex_src.status, 404, "{src_redir} must not be created");
        let g_dst = http_request(
            addr(nodes[other_idx]),
            "GET",
            &format!("/redir_dst/_doc/r_{label}"),
            "",
        )
        .await;
        assert_eq!(g_dst.status, 200, "redir_dst: {}", g_dst.body);

        // Pipeline dropping doc must not create the index.
        let src_drop = format!("drop_src_{label}");
        let r = http_request(
            port_addr,
            "POST",
            "/_bulk",
            &format!(
                "{{\"index\":{{\"_index\":\"{src_drop}\",\"_id\":\"1\",\"pipeline\":\"p_drop\"}}}}\n{{\"a\":6}}\n"
            ),
        )
        .await;
        assert_eq!(r.status, 200, "{src_drop}: {}", r.body);
        assert_eq!(r.json().expect("json")["errors"], false);
        let ex_drop =
            http_request(addr(nodes[leader_idx]), "HEAD", &format!("/{src_drop}"), "").await;
        assert_eq!(ex_drop.status, 404, "{src_drop} must not be created");

        // Pipeline rewriting _routing on a new index.
        let rt_idx = format!("rt_{label}");
        let r = http_request(
            port_addr,
            "POST",
            "/_bulk?refresh=true",
            &format!(
                "{{\"index\":{{\"_index\":\"{rt_idx}\",\"_id\":\"1\",\"pipeline\":\"p_route\"}}}}\n{{\"a\":7}}\n"
            ),
        )
        .await;
        assert_eq!(r.status, 200, "{rt_idx}: {}", r.body);
        assert_eq!(r.json().expect("json")["errors"], false, "{}", r.body);
        let g_rt = http_request(
            addr(nodes[other_idx]),
            "GET",
            &format!("/{rt_idx}/_doc/1"),
            "",
        )
        .await;
        assert_eq!(g_rt.status, 200, "{rt_idx}: {}", g_rt.body);

        // Missing data stream created via create + pipeline on any node.
        let ds_idx = format!("dsp_{label}");
        let r = http_request(
            port_addr,
            "POST",
            "/_bulk?refresh=true",
            &format!(
                "{{\"create\":{{\"_index\":\"{ds_idx}\",\"_id\":\"1\",\"pipeline\":\"p_set\"}}}}\n{{\"@timestamp\":\"2026-01-01T00:00:00Z\"}}\n"
            ),
        )
        .await;
        assert_eq!(r.status, 200, "{ds_idx}: {}", r.body);
        let v: Value = r.json().expect("json");
        assert_eq!(v["errors"], false, "{ds_idx}: {}", r.body);
        assert_eq!(
            v["items"][0]["create"]["status"], 201,
            "{ds_idx}: {}",
            r.body
        );
    }

    stop(a).await;
    stop(b).await;
    stop(c).await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn close_open_and_resize_work_through_any_node() {
    let dir = TempDir::new("any-node-close");
    let (a, b, c) = start_cluster(&dir).await;
    let nodes = [&a, &b, &c];
    wait_cluster_ready(&nodes).await;
    let named = [("a", &a), ("b", &b), ("c", &c)];
    let (holder_name, leader_idx, holder_idx, other_idx) = node_roles_by_name(&named);

    for (label, node_idx) in [
        ("leader", leader_idx),
        ("holder", holder_idx),
        ("other", other_idx),
    ] {
        let name = format!("cl_{label}");
        let create = format!(
            r#"{{"settings":{{"number_of_shards":1,"number_of_replicas":0,"index.routing.allocation.include._name":"{holder_name}"}}}}"#
        );
        let r = http_request(addr(nodes[leader_idx]), "PUT", &format!("/{name}"), &create).await;
        assert_eq!(r.status, 200, "{name}: {}", r.body);
        wait_green(nodes[leader_idx], &name).await;
        wait_index_seen_on_all(&nodes, &name).await;
        // Write without refresh so close must preserve buffered documents.
        let r = http_request(
            addr(nodes[node_idx]),
            "PUT",
            &format!("/{name}/_doc/1"),
            r#"{"k":"kept"}"#,
        )
        .await;
        assert_eq!(r.status, 201, "{name} put: {}", r.body);

        let r = http_request(
            addr(nodes[node_idx]),
            "POST",
            &format!("/{name}/_close"),
            "",
        )
        .await;
        assert_eq!(r.status, 200, "{name} close via {label}: {}", r.body);
        wait_index_closed_on_all(&nodes, &name, true).await;

        for (op_label, n_idx) in [
            ("leader", leader_idx),
            ("holder", holder_idx),
            ("other", other_idx),
        ] {
            for (method, path, body) in [
                ("POST", format!("/{name}/_refresh"), ""),
                (
                    "POST",
                    format!("/{name}/_search"),
                    r#"{"query":{"match_all":{}}}"#,
                ),
                ("GET", format!("/{name}/_count"), ""),
                (
                    "POST",
                    format!("/{name}/_delete_by_query"),
                    r#"{"query":{"match_all":{}}}"#,
                ),
                (
                    "POST",
                    format!("/{name}/_update_by_query"),
                    r#"{"script":{"source":"ctx._source.k='x'"}}"#,
                ),
            ] {
                let rr = http_request(addr(nodes[n_idx]), method, &path, body).await;
                assert_eq!(
                    rr.status, 400,
                    "{name} {method} {path} on {op_label}: {}",
                    rr.body
                );
                assert_eq!(
                    rr.json().expect("json")["error"]["type"],
                    "index_closed_exception",
                    "{name} {method} {path} on {op_label}: {}",
                    rr.body
                );
            }
            let rdx = http_request(
                addr(nodes[n_idx]),
                "POST",
                "/_reindex",
                &format!(r#"{{"source":{{"index":"{name}"}},"dest":{{"index":"{name}_dst"}}}}"#),
            )
            .await;
            assert_eq!(
                rdx.status, 400,
                "{name} reindex on {op_label}: {}",
                rdx.body
            );
            assert_eq!(
                rdx.json().expect("json")["error"]["type"],
                "index_closed_exception",
                "{name} reindex on {op_label}: {}",
                rdx.body
            );
        }

        let r = http_request(addr(nodes[node_idx]), "POST", &format!("/{name}/_open"), "").await;
        assert_eq!(r.status, 200, "{name} open via {label}: {}", r.body);
        wait_index_closed_on_all(&nodes, &name, false).await;
        let g = http_request(
            addr(nodes[other_idx]),
            "GET",
            &format!("/{name}/_doc/1"),
            "",
        )
        .await;
        assert_eq!(g.status, 200, "{name} doc after reopen: {}", g.body);
        assert_eq!(g.json().expect("json")["_source"]["k"], "kept");
    }

    // Immediate clone on a follower right after setting index.blocks.write=true must not read stale state.
    let src = "rs_src";
    let r = http_request(
        addr(nodes[leader_idx]),
        "PUT",
        &format!("/{src}"),
        &format!(
            r#"{{"settings":{{"number_of_shards":1,"number_of_replicas":0,"index.routing.allocation.include._name":"{holder_name}"}}}}"#
        ),
    )
    .await;
    assert_eq!(r.status, 200, "{}", r.body);
    wait_green(nodes[leader_idx], src).await;
    let r = http_request(
        addr(nodes[holder_idx]),
        "PUT",
        &format!("/{src}/_settings"),
        r#"{"index.blocks.write":true}"#,
    )
    .await;
    assert_eq!(r.status, 200, "{}", r.body);
    let r = http_request(
        addr(nodes[other_idx]),
        "PUT",
        &format!("/{src}/_clone/rs_dst"),
        "{}",
    )
    .await;
    assert_eq!(r.status, 200, "clone via follower: {}", r.body);

    stop(a).await;
    stop(b).await;
    stop(c).await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn bulk_answers_match_opensearch_on_single_and_cluster_nodes() {
    let s_dir = TempDir::new("any-node-bulk-single");
    let mut s_cfg = NodeConfig {
        node_name: "solo".to_owned(),
        http_port: 0,
        path_data: vec![s_dir.0.join("data")],
        path_repo: vec![s_dir.0.join("repo")],
        ..NodeConfig::default()
    };
    s_cfg.discovery_seed_hosts.clear();
    s_cfg.initial_cluster_manager_nodes.clear();
    let solo = QuorixNode::start(s_cfg).await.expect("start solo");

    let c_dir = TempDir::new("any-node-bulk-cluster");
    let (a, b, c) = start_cluster(&c_dir).await;
    let nodes = [&a, &b, &c];
    wait_cluster_ready(&nodes).await;
    let named = [("a", &a), ("b", &b), ("c", &c)];
    let (holder_name, leader_idx, holder_idx, other_idx) = node_roles_by_name(&named);

    let targets = [
        ("solo", addr(&solo)),
        ("leader", addr(nodes[leader_idx])),
        ("holder", addr(nodes[holder_idx])),
        ("other", addr(nodes[other_idx])),
    ];
    for (label, target_addr) in targets {
        let ok_idx = format!("ok164_{label}");
        let is_cluster = label != "solo";
        let settings = if is_cluster {
            format!(
                r#"{{"settings":{{"number_of_shards":1,"number_of_replicas":0,"index.routing.allocation.include._name":"{holder_name}"}}}}"#
            )
        } else {
            r#"{"settings":{"number_of_shards":1,"number_of_replicas":0}}"#.to_owned()
        };
        let setup_addr = if is_cluster {
            addr(nodes[leader_idx])
        } else {
            target_addr
        };
        let r = http_request(setup_addr, "PUT", &format!("/{ok_idx}"), &settings).await;
        assert_eq!(r.status, 200, "{label}: {}", r.body);
        if is_cluster {
            wait_green(nodes[leader_idx], &ok_idx).await;
            wait_index_seen_on_all(&nodes, &ok_idx).await;
        }

        // 1. Invalid uppercase index name fails only that item.
        let body = format!(
            "{{\"index\":{{\"_index\":\"INVALID_UPPER\",\"_id\":\"1\"}}}}\n{{\"a\":1}}\n{{\"index\":{{\"_index\":\"{ok_idx}\",\"_id\":\"2\"}}}}\n{{\"a\":2}}\n"
        );
        let r = http_request(target_addr, "POST", "/_bulk?refresh=true", &body).await;
        assert_eq!(r.status, 200, "{label} #1: {}", r.body);
        let v: Value = r.json().expect("json");
        assert_eq!(v["errors"], true, "{label} #1: {}", r.body);
        assert_eq!(v["items"][0]["index"]["status"], 400);
        assert_eq!(
            v["items"][0]["index"]["error"]["type"],
            "invalid_index_name_exception"
        );
        assert!(
            v["items"][0]["index"]["error"].get("root_cause").is_none(),
            "{label} #1 bulk item error must not carry root_cause: {}",
            r.body
        );
        assert_eq!(v["items"][1]["index"]["status"], 201);
        let g = http_request(target_addr, "GET", &format!("/{ok_idx}/_doc/2"), "").await;
        assert_eq!(g.status, 200, "{label} #1 get: {}", g.body);

        // 2. Missing trailing newline returns 400 illegal_argument_exception.
        let r = http_request(
            target_addr,
            "POST",
            "/_bulk",
            &format!("{{\"index\":{{\"_index\":\"{ok_idx}\",\"_id\":\"3\"}}}}\n{{\"a\":3}}"),
        )
        .await;
        assert_eq!(r.status, 400, "{label} #2: {}", r.body);
        assert_eq!(
            r.json().expect("json")["error"]["type"],
            "illegal_argument_exception"
        );

        // 3. Delete with external version on missing index creates it and returns 404 not_found with errors:false.
        for vt in ["external", "external_gte"] {
            let ext_idx = format!("ext164_{label}_{vt}");
            let r = http_request(
                target_addr,
                "POST",
                "/_bulk",
                &format!(
                    "{{\"delete\":{{\"_index\":\"{ext_idx}\",\"_id\":\"1\",\"version\":5,\"version_type\":\"{vt}\"}}}}\n"
                ),
            )
            .await;
            assert_eq!(r.status, 200, "{label} #3 {vt}: {}", r.body);
            let v: Value = r.json().expect("json");
            assert_eq!(v["errors"], false, "{label} #3 {vt}: {}", r.body);
            assert_eq!(v["items"][0]["delete"]["status"], 404);
            assert_eq!(v["items"][0]["delete"]["result"], "not_found");
            assert_eq!(v["items"][0]["delete"]["_version"], 5);
        }

        // 4. Broken JSON document line gives mapper_parsing_exception with failed to parse.
        let bad_missing = format!("bad164_{label}");
        let r = http_request(
            target_addr,
            "POST",
            "/_bulk",
            &format!("{{\"index\":{{\"_index\":\"{bad_missing}\",\"_id\":\"1\"}}}}\n{{broken\n"),
        )
        .await;
        assert_eq!(r.status, 200, "{label} #4: {}", r.body);
        let v: Value = r.json().expect("json");
        assert_eq!(v["errors"], true);
        assert_eq!(
            v["items"][0]["index"]["error"]["type"], "mapper_parsing_exception",
            "{label} #4: {}",
            r.body
        );
        assert_eq!(v["items"][0]["index"]["error"]["reason"], "failed to parse");

        // 5. require_alias=true allows delete on a real index.
        let r = http_request(
            target_addr,
            "POST",
            "/_bulk?require_alias=true",
            &format!("{{\"delete\":{{\"_index\":\"{ok_idx}\",\"_id\":\"2\"}}}}\n"),
        )
        .await;
        assert_eq!(r.status, 200, "{label} #5 url: {}", r.body);
        let v: Value = r.json().expect("json");
        assert_eq!(v["errors"], false, "{label} #5 url: {}", r.body);
        assert_eq!(v["items"][0]["delete"]["result"], "deleted");

        let r = http_request(
            target_addr,
            "POST",
            "/_bulk",
            &format!(
                "{{\"delete\":{{\"_index\":\"{ok_idx}\",\"_id\":\"2\",\"require_alias\":true}}}}\n"
            ),
        )
        .await;
        assert_eq!(r.status, 200, "{label} #5 item: {}", r.body);
        assert_eq!(r.json().expect("json")["errors"], false);
    }

    stop(solo).await;
    stop(a).await;
    stop(b).await;
    stop(c).await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn by_query_and_reindex_retry_429_until_block_is_cleared() {
    let dir = TempDir::new("any-node-429");
    let (a, b, c) = start_cluster(&dir).await;
    let nodes = [&a, &b, &c];
    wait_cluster_ready(&nodes).await;
    let named = [("a", &a), ("b", &b), ("c", &c)];
    let (holder_name, leader_idx, holder_idx, other_idx) = node_roles_by_name(&named);

    // Exercise both local execution (holder) and cross-node execution (other).
    for (label, req_idx) in [("holder", holder_idx), ("other", other_idx)] {
        let src = format!("ro_src_{label}");
        let dst = format!("ro_dst_{label}");
        let create = format!(
            r#"{{"settings":{{"number_of_shards":1,"number_of_replicas":0,"index.routing.allocation.include._name":"{holder_name}"}}}}"#
        );
        for name in [&src, &dst] {
            let r =
                http_request(addr(nodes[leader_idx]), "PUT", &format!("/{name}"), &create).await;
            assert_eq!(r.status, 200, "{}", r.body);
            wait_green(nodes[leader_idx], name).await;
        }
        let r = http_request(
            addr(nodes[holder_idx]),
            "PUT",
            &format!("/{src}/_doc/1?refresh=true"),
            r#"{"n":1}"#,
        )
        .await;
        assert_eq!(r.status, 201, "{}", r.body);
        wait_index_seen_on_all(&nodes, &src).await;
        wait_index_seen_on_all(&nodes, &dst).await;

        for (op, path, body, block_idx) in [
            (
                "reindex",
                "/_reindex?wait_for_completion=false&refresh=true".to_owned(),
                format!(r#"{{"source":{{"index":"{src}"}},"dest":{{"index":"{dst}"}}}}"#),
                dst.clone(),
            ),
            (
                "ubq",
                format!("/{src}/_update_by_query?wait_for_completion=false&refresh=true"),
                r#"{"script":{"source":"ctx._source.n = 2"}}"#.to_owned(),
                src.clone(),
            ),
            (
                "dbq",
                format!("/{src}/_delete_by_query?wait_for_completion=false&refresh=true"),
                r#"{"query":{"match_all":{}}}"#.to_owned(),
                src.clone(),
            ),
        ] {
            let r = http_request(
                addr(nodes[leader_idx]),
                "PUT",
                &format!("/{block_idx}/_settings"),
                r#"{"index.blocks.read_only_allow_delete":true}"#,
            )
            .await;
            assert_eq!(r.status, 200, "{label} {op} block: {}", r.body);
            wait_for("block applied on all nodes", || async {
                nodes.iter().all(|n| {
                    n.cluster_core()
                        .expect("core")
                        .state()
                        .index_by_name(&block_idx)
                        .is_some_and(|m| {
                            m.settings
                                .extra
                                .get("index.blocks.read_only_allow_delete")
                                .map(String::as_str)
                                == Some("true")
                        })
                })
            })
            .await;

            let start = http_request(addr(nodes[req_idx]), "POST", &path, &body).await;
            assert_eq!(start.status, 200, "{label} {op} start: {}", start.body);
            let task_id = start.json().expect("json")["task"]
                .as_str()
                .expect("task id")
                .to_owned();

            // Wait deterministically for the task to record at least one bulk retry on 429 before
            // releasing the block; fail immediately if it stops without retrying.
            wait_for(&format!("{label} {op} records bulk retry"), || async {
                let st = http_request(
                    addr(nodes[req_idx]),
                    "GET",
                    &format!("/_tasks/{task_id}"),
                    "",
                )
                .await;
                let v: Value = st.json().expect("json");
                let retries = v["task"]["status"]["retries"]["bulk"].as_u64().unwrap_or(0);
                if v["completed"].as_bool() == Some(true) && retries == 0 {
                    panic!("{label} {op} finished without retrying 429: {v}");
                }
                retries >= 1
            })
            .await;

            let r = http_request(
                addr(nodes[leader_idx]),
                "PUT",
                &format!("/{block_idx}/_settings"),
                r#"{"index.blocks.read_only_allow_delete":null}"#,
            )
            .await;
            assert_eq!(r.status, 200, "{label} {op} unblock: {}", r.body);

            let deadline = tokio::time::Instant::now() + std::time::Duration::from_secs(30);
            let final_json = loop {
                let st = http_request(
                    addr(nodes[req_idx]),
                    "GET",
                    &format!("/_tasks/{task_id}"),
                    "",
                )
                .await;
                let v: Value = st.json().expect("json");
                if v["completed"].as_bool() == Some(true) {
                    break v;
                }
                assert!(
                    tokio::time::Instant::now() < deadline,
                    "gave up waiting for: {label} {op} completes (last={v})"
                );
                tokio::time::sleep(std::time::Duration::from_millis(50)).await;
            };
            assert_eq!(
                final_json["response"]["failures"],
                serde_json::json!([]),
                "{label} {op}: {final_json}"
            );
            assert!(
                final_json["response"]["retries"]["bulk"]
                    .as_u64()
                    .unwrap_or(0)
                    >= 1,
                "{label} {op}: {final_json}"
            );
        }
    }

    stop(a).await;
    stop(b).await;
    stop(c).await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn writes_wait_for_new_leader_on_primary_node_and_respect_timeout() {
    let mut cluster = Cluster::start("any-node-168").await;
    let leader = cluster
        .alive()
        .into_iter()
        .find(|n| {
            let core = cluster.node(n).cluster_core().expect("core");
            core.leader_id().as_ref() == Some(&core.node_id)
        })
        .expect("leader present");
    let survivors: Vec<&'static str> = cluster
        .alive()
        .into_iter()
        .filter(|n| *n != leader)
        .collect();
    let create = json!({
        "settings": {
            "number_of_shards": 1,
            "number_of_replicas": 1,
            "index.routing.allocation.exclude._name": leader,
        }
    });
    let r = cluster
        .http(leader, "PUT", "/w168", &create.to_string())
        .await;
    assert_eq!(r.status, 200, "{}", r.body);
    cluster.wait_in_sync("w168", 2).await;
    let primary = cluster.agreed_primary("w168").expect("primary");
    assert_ne!(primary, leader, "primary must survive leader stop");
    let replica = survivors
        .into_iter()
        .find(|n| *n != primary)
        .expect("replica");

    let stop_flag = Arc::new(AtomicBool::new(false));
    let mut handles = Vec::new();
    for (slot, target_name) in [primary, replica].into_iter().enumerate() {
        let target_addr = addr(cluster.node(target_name));
        let stop_flag = Arc::clone(&stop_flag);
        handles.push(tokio::spawn(async move {
            let mut seq = 0usize;
            let mut acked = 0usize;
            let mut bad = Vec::new();
            while !stop_flag.load(Ordering::Relaxed) {
                seq += 1;
                let id = format!("s{slot}_{seq}");
                let (method, path, body) = match seq % 3 {
                    0 => (
                        "POST",
                        "/_bulk?timeout=15s".to_owned(),
                        format!(
                            "{{\"create\":{{\"_index\":\"w168\",\"_id\":\"{id}\"}}}}\n{{\"n\":{seq}}}\n"
                        ),
                    ),
                    1 => (
                        "PUT",
                        format!("/w168/_create/{id}?timeout=15s"),
                        format!(r#"{{"n":{seq}}}"#),
                    ),
                    _ => (
                        "POST",
                        format!("/w168/_update/{id}?timeout=15s"),
                        format!(r#"{{"doc":{{"n":{seq}}},"doc_as_upsert":true}}"#),
                    ),
                };
                match quorix_cli::http_request(target_addr, method, &path, &body).await {
                    Ok(reply) if reply.status == 200 || reply.status == 201 => {
                        if method == "POST" && path.starts_with("/_bulk") {
                            let v: Value = reply.json().expect("bulk json");
                            if v["errors"] == false {
                                acked += 1;
                            } else {
                                bad.push(format!("{target_name} {id}: {}", reply.body));
                            }
                        } else {
                            acked += 1;
                        }
                    }
                    Ok(reply) => {
                        bad.push(format!(
                            "{target_name} {method} {path}: {} {}",
                            reply.status, reply.body
                        ));
                    }
                    Err(err) => {
                        bad.push(format!("{target_name} {method} {path}: {err}"));
                    }
                }
            }
            (acked, bad)
        }));
    }

    wait_for("writers started before stopping leader", || async {
        let ref_r = cluster.http(primary, "POST", "/w168/_refresh", "").await;
        if ref_r.status != 200 {
            return false;
        }
        cluster
            .http(primary, "GET", "/w168/_count", "")
            .await
            .json()
            .ok()
            .and_then(|v| v["count"].as_u64())
            .is_some_and(|c| c > 0)
    })
    .await;
    cluster.stop(leader).await;
    wait_for("new leader elected on survivors", || async {
        [primary, replica].into_iter().all(|name| {
            let core = cluster.node(name).cluster_core().expect("core");
            core.leader_id().is_some_and(|id| id != cluster.id(leader))
        })
    })
    .await;
    stop_flag.store(true, Ordering::Relaxed);

    let mut total_acked = 0usize;
    let mut failures = Vec::new();
    for handle in handles {
        let (acked, bad) = handle.await.expect("writer join");
        total_acked += acked;
        failures.extend(bad);
    }
    assert!(
        failures.is_empty(),
        "writes failed during leader stop: {failures:#?}"
    );
    assert!(total_acked > 0, "expected acknowledged writes");

    let ref_r = cluster.http(primary, "POST", "/w168/_refresh", "").await;
    assert_eq!(ref_r.status, 200, "{}", ref_r.body);
    let cnt = cluster
        .http(primary, "GET", "/w168/_count", "")
        .await
        .json()
        .expect("count json");
    assert_eq!(
        cnt["count"].as_u64(),
        Some(total_acked as u64),
        "acked={total_acked}, count={cnt}"
    );

    // Stop the second node so no quorum exists, wait for the lease to expire, and check that
    // a 1s write timeout ends promptly with 503.
    cluster.stop(replica).await;
    wait_for("primary lease expired without quorum", || async {
        let core = cluster.node(primary).cluster_core().expect("core");
        let lease = Duration::from_millis(core.settings.raft_timing.election_timeout_max_ms);
        quorix_cli::cluster::write_gate::check_lease(core, lease).is_err()
    })
    .await;
    let started = Instant::now();
    let timed = cluster
        .http(primary, "PUT", "/w168/_doc/t1?timeout=1s", r#"{"n":0}"#)
        .await;
    let elapsed = started.elapsed();
    assert_eq!(
        timed.status, 503,
        "expected 503 without quorum: {}",
        timed.body
    );
    assert!(
        elapsed < Duration::from_secs(5),
        "timeout=1s write took {elapsed:?}: {}",
        timed.body
    );

    cluster.shutdown().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn restored_index_keeps_replica_in_sync_when_primary_restarts() {
    let mut cluster = Cluster::start("any-node-169").await;
    std::fs::create_dir_all(cluster.dir.0.join("repos")).expect("repo root");
    cluster.create("a", "src169", 1).await;
    cluster.wait_in_sync("src169", 2).await;
    assert!(cluster.put("a", "src169", "d1", r#"{"v":1}"#).await);

    let r = cluster
        .http(
            "a",
            "PUT",
            "/_snapshot/r169",
            &json!({"type": "fs", "settings": {"location": "r169"}}).to_string(),
        )
        .await;
    assert_eq!(r.status, 200, "{}", r.body);
    for name in cluster.alive() {
        wait_for("repo on node", || async {
            cluster
                .node(name)
                .engine()
                .is_some_and(|e| e.snapshot_engine().repositories().get("r169").is_ok())
        })
        .await;
    }
    let r = cluster
        .http(
            "a",
            "PUT",
            "/_snapshot/r169/s1?wait_for_completion=true",
            &json!({"indices": "src169"}).to_string(),
        )
        .await;
    assert_eq!(r.status, 200, "{}", r.body);
    let r = cluster.http("a", "DELETE", "/src169", "").await;
    assert_eq!(r.status, 200, "{}", r.body);

    let restore = json!({
        "indices": "src169",
        "rename_pattern": "src169",
        "rename_replacement": "rest169",
        "index_settings": {"index.number_of_replicas": 1},
    });
    let r = cluster
        .http(
            "a",
            "POST",
            "/_snapshot/r169/s1/_restore?wait_for_completion=true",
            &restore.to_string(),
        )
        .await;
    assert_eq!(r.status, 200, "{}", r.body);
    cluster.wait_in_sync("rest169", 2).await;
    cluster.wait_health("a", "rest169", "green").await;

    // Case A: no writes after restore -> both copies know global_checkpoint == 0 immediately
    // (never -1), so a primary restart keeps operations retained without OpsNotRetained.
    let (uuid, alloc_a) = cluster.allocation("a", "rest169").expect("alloc A");
    let prim_a = cluster.name_of(alloc_a.primary.as_ref().expect("primary A"));
    let rep_a = cluster
        .alive()
        .into_iter()
        .find(|n| *n != prim_a && alloc_a.in_sync.contains(&cluster.id(n)))
        .expect("replica A");
    for holder in [prim_a, rep_a] {
        let cp = cluster
            .node(holder)
            .engine()
            .expect("engine")
            .checkpoints(&uuid)
            .expect("checkpoints");
        assert_eq!(cp.local, 0, "{holder} local cp: {cp:?}");
        assert_eq!(cp.max_seq_no, 0, "{holder} max_seq_no: {cp:?}");
        assert_eq!(cp.global, 0, "{holder} global cp before write: {cp:?}");
    }
    let term_a = alloc_a.primary_term;
    cluster.stop(prim_a).await;
    wait_for("replica promoted after primary stop (no write)", || async {
        cluster.allocation(rep_a, "rest169").is_some_and(|(_, al)| {
            al.primary.as_ref() == Some(&cluster.id(rep_a)) && al.primary_term > term_a
        })
    })
    .await;
    let rep_cp_a = cluster
        .node(rep_a)
        .engine()
        .expect("engine")
        .checkpoints(&uuid)
        .expect("rep checkpoints A");
    assert_eq!(
        rep_cp_a.global, 0,
        "rep global after promotion: {rep_cp_a:?}"
    );
    cluster.restart(prim_a).await;
    cluster.wait_in_sync("rest169", 2).await;
    let prim_cp_a = cluster
        .node(prim_a)
        .engine()
        .expect("engine")
        .checkpoints(&uuid)
        .expect("prim checkpoints A");
    assert_eq!(
        prim_cp_a.global, 0,
        "restarted primary must retain global checkpoint 0: {prim_cp_a:?}"
    );
    assert!(
        cluster
            .node(rep_a)
            .engine()
            .expect("engine")
            .ops_above(&uuid, 0)
            .is_ok(),
        "ops_above(0) must succeed without OpsNotRetained"
    );

    // Case B: after one write, stop and restart the current primary -> global_checkpoint rises
    // to 1 and both docs survive cleanly on both copies.
    assert!(cluster.put(rep_a, "rest169", "d2", r#"{"v":2}"#).await);
    cluster.wait_in_sync("rest169", 2).await;
    let (_, alloc_b) = cluster.allocation(rep_a, "rest169").expect("alloc B");
    let prim_b = cluster.name_of(alloc_b.primary.as_ref().expect("primary B"));
    let rep_b = cluster
        .alive()
        .into_iter()
        .find(|n| *n != prim_b && alloc_b.in_sync.contains(&cluster.id(n)))
        .expect("replica B");
    let term_b = alloc_b.primary_term;
    cluster.stop(prim_b).await;
    wait_for(
        "replica promoted after primary stop (one write)",
        || async {
            cluster.allocation(rep_b, "rest169").is_some_and(|(_, al)| {
                al.primary.as_ref() == Some(&cluster.id(rep_b)) && al.primary_term > term_b
            })
        },
    )
    .await;
    cluster.restart(prim_b).await;
    cluster.wait_in_sync("rest169", 2).await;
    for holder in [prim_b, rep_b] {
        let cp = cluster
            .node(holder)
            .engine()
            .expect("engine")
            .checkpoints(&uuid)
            .expect("checkpoints B");
        assert_eq!(cp.global, 1, "{holder} global cp after one write: {cp:?}");
    }
    let g1 = cluster.http(rep_b, "GET", "/rest169/_doc/d1", "").await;
    let g2 = cluster.http(rep_b, "GET", "/rest169/_doc/d2", "").await;
    assert_eq!(g1.status, 200, "{}", g1.body);
    assert_eq!(g2.status, 200, "{}", g2.body);

    cluster.shutdown().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn shrink_and_dbq_work_on_cluster_manager_only_node() {
    let dir = TempDir::new("any-node-cm-only");
    let a = QuorixNode::start(config_with_roles(
        "a",
        &dir,
        Vec::new(),
        Ports::default(),
        &["cluster_manager"],
    ))
    .await
    .expect("start manager");
    let seed = seed_of(&a);
    let b = QuorixNode::start(config_with_roles(
        "b",
        &dir,
        vec![seed.clone()],
        Ports::default(),
        &["data", "ingest"],
    ))
    .await
    .expect("start b");
    let c = QuorixNode::start(config_with_roles(
        "c",
        &dir,
        vec![seed.clone()],
        Ports::default(),
        &["data", "ingest"],
    ))
    .await
    .expect("start c");
    let d = QuorixNode::start(config_with_roles(
        "d",
        &dir,
        vec![seed],
        Ports::default(),
        &["data", "ingest"],
    ))
    .await
    .expect("start d");
    let nodes = [&a, &b, &c, &d];
    wait_cluster_ready(&nodes).await;

    // A rollup job causes `core_handler::steps::plan` to invoke `rollup_search::prepare`.
    let rollup = json!({
        "rollup": {
            "enabled": false,
            "schedule": {"interval": {"period": 1, "unit": "Minutes", "start_time": 0}},
            "description": "r",
            "source_index": "cm_src",
            "target_index": "cm_rolled",
            "page_size": 100,
            "delay": 0,
            "continuous": false,
            "dimensions": [{"date_histogram": {"source_field": "ts", "fixed_interval": "1d"}}],
            "metrics": [{"source_field": "num", "metrics": [{"sum": {}}]}],
        }
    });
    let r = http_request(
        addr(&a),
        "PUT",
        "/_plugins/_rollup/jobs/cm_rollup",
        &rollup.to_string(),
    )
    .await;
    assert!(r.status == 200 || r.status == 201, "{}", r.body);

    let settings = json!({
        "settings": {
            "number_of_shards": 3,
            "number_of_replicas": 0,
            "index.routing.allocation.exclude._name": "a",
        }
    });
    let r = http_request(addr(&b), "PUT", "/cm_src", &settings.to_string()).await;
    assert_eq!(r.status, 200, "{}", r.body);
    wait_green(&a, "cm_src").await;
    for i in 1..=6 {
        let r = http_request(
            addr(&b),
            "PUT",
            &format!("/cm_src/_doc/{i}?refresh=true"),
            &format!(r#"{{"n":{i}}}"#),
        )
        .await;
        assert_eq!(r.status, 201, "{}", r.body);
    }
    let r = http_request(
        addr(&b),
        "PUT",
        "/cm_src/_settings",
        r#"{"index.blocks.write":true}"#,
    )
    .await;
    assert_eq!(r.status, 200, "{}", r.body);
    wait_for("write block on manager", || async {
        a.cluster_core()
            .expect("core")
            .state()
            .index_by_name("cm_src")
            .is_some_and(|m| {
                m.settings
                    .extra
                    .get("index.blocks.write")
                    .map(String::as_str)
                    == Some("true")
            })
    })
    .await;

    let shrink = http_request(
        addr(&a),
        "PUT",
        "/cm_src/_shrink/cm_dst",
        r#"{"settings":{"index.number_of_shards":1}}"#,
    )
    .await;
    assert_eq!(
        shrink.status, 200,
        "shrink on manager-only: {}",
        shrink.body
    );
    let cnt = http_request(addr(&a), "GET", "/cm_dst/_count", "")
        .await
        .json()
        .expect("count json");
    assert_eq!(cnt["count"].as_u64(), Some(6), "cm_dst count: {cnt}");

    let r = http_request(addr(&b), "PUT", "/cm_dbq", &settings.to_string()).await;
    assert_eq!(r.status, 200, "{}", r.body);
    wait_green(&a, "cm_dbq").await;
    for i in 1..=6 {
        let r = http_request(
            addr(&b),
            "PUT",
            &format!("/cm_dbq/_doc/{i}?refresh=true"),
            &format!(r#"{{"n":{i}}}"#),
        )
        .await;
        assert_eq!(r.status, 201, "{}", r.body);
    }
    let dbq = http_request(
        addr(&a),
        "POST",
        "/cm_dbq/_delete_by_query?refresh=true",
        r#"{"query":{"match_all":{}}}"#,
    )
    .await;
    assert_eq!(dbq.status, 200, "dbq on manager-only: {}", dbq.body);
    let dbq_v: Value = dbq.json().expect("dbq json");
    assert_eq!(dbq_v["deleted"].as_u64(), Some(6), "dbq: {dbq_v}");
    assert_eq!(dbq_v["failures"], json!([]), "dbq: {dbq_v}");

    stop(d).await;
    stop(c).await;
    stop(b).await;
    stop(a).await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn escaped_script_is_not_retried_single_or_bulk() {
    let cluster = Cluster::start("any-node-esc-script").await;
    cluster.create("a", "esc", 2).await;
    let primary = cluster.wait_in_sync("esc", 3).await;
    let via = ["a", "b", "c"]
        .into_iter()
        .find(|n| *n != primary)
        .expect("other node");
    assert!(cluster.put(via, "esc", "d1", r#"{"n":1}"#).await);

    cluster.net.set(
        &cluster.id(via),
        &cluster.id(primary),
        HTTP_CALLS,
        Kind::BreakOnce,
    );
    let single = cluster
        .http(
            via,
            "POST",
            "/esc/_update/d1",
            r#"{"\u0073cript":"ctx._source.n += 1"}"#,
        )
        .await;
    assert!(
        single.status >= 500,
        "escaped single script must not retry: {} {}",
        single.status,
        single.body
    );

    cluster.net.set(
        &cluster.id(via),
        &cluster.id(primary),
        HTTP_CALLS,
        Kind::BreakOnce,
    );
    let bulk_body = "{\"update\":{\"_index\":\"esc\",\"_id\":\"d1\"}}\n{\"\\u0073cript\":\"ctx._source.n += 1\"}\n";
    let bulk = cluster.http(via, "POST", "/_bulk", bulk_body).await;
    let bulk_json = bulk.json().expect("bulk json");
    let status = bulk_json["items"][0]["update"]["status"]
        .as_u64()
        .expect("item status");
    assert!(
        status >= 500,
        "escaped bulk script must not retry: {}",
        bulk.body
    );

    let doc = cluster
        .http(via, "GET", "/esc/_doc/d1", "")
        .await
        .json()
        .expect("doc json");
    assert_eq!(doc["_source"]["n"], 1, "doc: {doc}");
    assert_eq!(doc["_version"], 1, "doc: {doc}");
    cluster.shutdown().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn unclear_retry_with_conditions_does_not_report_false_409() {
    let cluster = Cluster::start("any-node-unclear-409").await;
    cluster.create("a", "c4", 2).await;
    let primary = cluster.wait_in_sync("c4", 3).await;
    let via = ["a", "b", "c"]
        .into_iter()
        .find(|n| *n != primary)
        .expect("other node");
    let break_next = || {
        cluster.net.set(
            &cluster.id(via),
            &cluster.id(primary),
            HTTP_CALLS,
            Kind::BreakOnce,
        );
    };

    // Pre-apply the state that an unclear first attempt leaves on the primary, then cut the
    // first call so the retry sees the 409 produced by our own earlier write.
    assert!(cluster.put(primary, "c4", "d1", r#"{"v":"init"}"#).await);
    let init_doc = cluster
        .http(primary, "GET", "/c4/_doc/d1", "")
        .await
        .json()
        .expect("init doc");
    let seq = init_doc["_seq_no"].as_i64().expect("seq");
    let term = init_doc["_primary_term"].as_u64().expect("term");
    assert!(cluster.put(primary, "c4", "d1", r#"{"v":"seq_new"}"#).await);
    let after_d1 = cluster
        .http(primary, "GET", "/c4/_doc/d1", "")
        .await
        .json()
        .expect("after d1");
    assert_eq!(after_d1["_seq_no"], seq + 1);
    assert_eq!(after_d1["_version"], 2);

    // if_seq_no single write: current == sent + 1 may be our own write -> 503.
    break_next();
    let r1 = cluster
        .http(
            via,
            "PUT",
            &format!("/c4/_doc/d1?if_seq_no={seq}&if_primary_term={term}"),
            r#"{"v":"seq_new"}"#,
        )
        .await;
    assert_eq!(r1.status, 503, "if_seq_no must be 503: {}", r1.body);

    // When a later write moved seq_no beyond sent + 1, an unclear retry still cannot prove
    // whether our first try executed, so 409 becomes 503.
    assert!(
        cluster
            .put(primary, "c4", "d1", r#"{"v":"seq_other"}"#)
            .await
    );
    break_next();
    let r1_gen = cluster
        .http(
            via,
            "PUT",
            &format!("/c4/_doc/d1?if_seq_no={seq}&if_primary_term={term}"),
            r#"{"v":"seq_new"}"#,
        )
        .await;
    assert_eq!(
        r1_gen.status, 503,
        "any if_seq_no 409 after unclear retry must be 503: {}",
        r1_gen.body
    );
    assert!(
        r1_gen.body.contains("may have been executed"),
        "expected unclear message: {}",
        r1_gen.body
    );

    // op_type=create single write: 409 may be our own write -> 503.
    assert!(cluster.put(primary, "c4", "c1", r#"{"v":"created"}"#).await);
    break_next();
    let r2 = cluster
        .http(via, "PUT", "/c4/_create/c1", r#"{"v":"created"}"#)
        .await;
    assert_eq!(r2.status, 503, "create must be 503: {}", r2.body);

    // external version single write: current == sent may be our own write -> 503; higher stays 409.
    assert_eq!(
        cluster
            .http(
                primary,
                "PUT",
                "/c4/_doc/e1?version=5&version_type=external",
                r#"{"v":"ext5"}"#,
            )
            .await
            .status,
        201
    );
    break_next();
    let r3 = cluster
        .http(
            via,
            "PUT",
            "/c4/_doc/e1?version=5&version_type=external",
            r#"{"v":"ext5"}"#,
        )
        .await;
    assert_eq!(r3.status, 503, "external must be 503: {}", r3.body);
    assert_eq!(
        cluster
            .http(
                primary,
                "PUT",
                "/c4/_doc/e1?version=6&version_type=external",
                r#"{"v":"ext6"}"#,
            )
            .await
            .status,
        200
    );
    break_next();
    let r3_gen = cluster
        .http(
            via,
            "PUT",
            "/c4/_doc/e1?version=5&version_type=external",
            r#"{"v":"ext5"}"#,
        )
        .await;
    assert_eq!(
        r3_gen.status, 503,
        "any external 409 after unclear retry must be 503: {}",
        r3_gen.body
    );
    assert!(
        r3_gen.body.contains("may have been executed"),
        "expected unclear message: {}",
        r3_gen.body
    );

    // external_gte is naturally idempotent when equal, and 409 after unclear retry becomes 503.
    assert_eq!(
        cluster
            .http(
                primary,
                "PUT",
                "/c4/_doc/g1?version=5&version_type=external_gte",
                r#"{"v":"extgte5"}"#,
            )
            .await
            .status,
        201
    );
    break_next();
    let r4 = cluster
        .http(
            via,
            "PUT",
            "/c4/_doc/g1?version=5&version_type=external_gte",
            r#"{"v":"extgte5"}"#,
        )
        .await;
    assert!(
        r4.status == 200 || r4.status == 201,
        "external_gte must succeed: {} {}",
        r4.status,
        r4.body
    );
    assert_eq!(
        cluster
            .http(
                primary,
                "PUT",
                "/c4/_doc/g1?version=6&version_type=external_gte",
                r#"{"v":"extgte6"}"#,
            )
            .await
            .status,
        200
    );
    break_next();
    let r4_higher = cluster
        .http(
            via,
            "PUT",
            "/c4/_doc/g1?version=5&version_type=external_gte",
            r#"{"v":"extgte5"}"#,
        )
        .await;
    assert_eq!(
        r4_higher.status, 503,
        "external_gte 409 after unclear retry must be 503: {}",
        r4_higher.body
    );

    // Bulk create + if_seq_no + external with given ids: all items must be 503, not false 409.
    let bc_pre = cluster
        .http(primary, "PUT", "/c4/_create/bc1", r#"{"v":"bc"}"#)
        .await;
    assert_eq!(bc_pre.status, 201, "{}", bc_pre.body);
    let bs_init = cluster
        .http(primary, "PUT", "/c4/_create/bs1", r#"{"v":"bs0"}"#)
        .await
        .json()
        .expect("bs0");
    let bs_seq = bs_init["_seq_no"].as_i64().expect("bs seq");
    let bs_term = bs_init["_primary_term"].as_u64().expect("bs term");
    assert_eq!(
        cluster
            .http(primary, "PUT", "/c4/_doc/bs1", r#"{"v":"bs1"}"#)
            .await
            .status,
        200
    );
    assert_eq!(
        cluster
            .http(
                primary,
                "PUT",
                "/c4/_doc/be1?version=7&version_type=external",
                r#"{"v":"be"}"#,
            )
            .await
            .status,
        201
    );
    let bulk_body = format!(
        "{{\"create\":{{\"_index\":\"c4\",\"_id\":\"bc1\"}}}}\n{{\"v\":\"bc\"}}\n\
         {{\"index\":{{\"_index\":\"c4\",\"_id\":\"bs1\",\"if_seq_no\":{bs_seq},\"if_primary_term\":{bs_term}}}}}\n{{\"v\":\"bs1\"}}\n\
         {{\"index\":{{\"_index\":\"c4\",\"_id\":\"be1\",\"version\":7,\"version_type\":\"external\"}}}}\n{{\"v\":\"be\"}}\n"
    );
    break_next();
    let r5 = cluster.http(via, "POST", "/_bulk", &bulk_body).await;
    let b5 = r5.json().expect("bulk json");
    assert_eq!(b5["items"][0]["create"]["status"], 503, "{}", r5.body);
    assert_eq!(b5["items"][1]["index"]["status"], 503, "{}", r5.body);
    assert_eq!(b5["items"][2]["index"]["status"], 503, "{}", r5.body);

    cluster.shutdown().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn generated_id_retry_does_not_overwrite_concurrent_update() {
    let mut cluster = Cluster::start("any-node-gen-id-cond").await;
    cluster.create("a", "c5", 2).await;
    let primary = cluster.wait_in_sync("c5", 3).await;
    let (uuid, _) = cluster.allocation("a", "c5").expect("alloc");
    let others: Vec<&'static str> = ["a", "b", "c"]
        .into_iter()
        .filter(|n| *n != primary)
        .collect();
    let via = others[0];
    let third = others[1];

    cluster.net.set(
        &cluster.id(primary),
        &cluster.id(via),
        PREFIX_REPLICA,
        Kind::Hold,
    );
    cluster
        .net
        .set(&cluster.id(via), &cluster.id(third), HTTP_CALLS, Kind::Hold);
    let via_addr = cluster.node(via).local_addr();
    let write = tokio::spawn(async move {
        quorix_cli::http_request(via_addr, "POST", "/c5/_doc", r#"{"v":"initial"}"#).await
    });
    cluster
        .net
        .wait_held(&cluster.id(via), PREFIX_REPLICA)
        .await;
    wait_for("third received generated-id doc", || async {
        cluster
            .node(third)
            .engine()
            .expect("engine")
            .checkpoints(&uuid)
            .is_ok_and(|cp| cp.local >= 0)
    })
    .await;
    assert!(
        !write.is_finished(),
        "generated-id write must still be waiting before cutting primary"
    );
    cluster
        .node(primary)
        .cluster_core()
        .expect("core")
        .transport
        .shutdown()
        .await;
    cluster
        .net
        .lift(&cluster.id(primary), &cluster.id(via), PREFIX_REPLICA);
    cluster.stop(primary).await;
    wait_for("third promoted as new primary", || async {
        cluster.agreed_primary("c5") == Some(third)
    })
    .await;

    // Find the generated doc id on `third` and update it before `via`'s retry arrives.
    assert_eq!(
        cluster.http(third, "POST", "/c5/_refresh", "").await.status,
        200
    );
    let search = cluster
        .http(third, "GET", "/c5/_search", "")
        .await
        .json()
        .expect("search");
    let gen_id = search["hits"]["hits"][0]["_id"]
        .as_str()
        .expect("generated id")
        .to_owned();
    let upd = cluster
        .http(
            third,
            "PUT",
            &format!("/c5/_doc/{gen_id}"),
            r#"{"v":"concurrent_update"}"#,
        )
        .await;
    assert_eq!(upd.status, 200, "concurrent update: {}", upd.body);
    let upd_json = upd.json().expect("upd json");
    let upd_seq = upd_json["_seq_no"].as_i64().expect("seq");
    let upd_term = upd_json["_primary_term"].as_u64().expect("term");
    assert!(
        !write.is_finished(),
        "retry must still be held until concurrent update completes"
    );
    cluster.net.lift_all();

    let reply = write.await.expect("write join").expect("reply");
    assert_eq!(
        reply.status, 503,
        "must not spoof 201 created: {}",
        reply.body
    );
    assert!(
        reply.body.contains("may have been executed"),
        "expected unclear message: {}",
        reply.body
    );
    let after = cluster
        .http(third, "GET", &format!("/c5/_doc/{gen_id}"), "")
        .await
        .json()
        .expect("after doc");
    assert_eq!(
        after["_source"]["v"], "concurrent_update",
        "generated-id retry must not overwrite concurrent update: {after}"
    );
    assert_eq!(after["_version"], 2, "after: {after}");
    assert_eq!(after["_seq_no"], upd_seq, "after: {after}");
    assert_eq!(after["_primary_term"], upd_term, "after: {after}");

    cluster.shutdown().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn resize_bulk_refuses_replaced_target_uuid() {
    let cluster = Cluster::start("any-node-resize-uuid").await;
    cluster.create("a", "rsrc", 0).await;
    cluster.wait_in_sync("rsrc", 1).await;
    assert_eq!(
        cluster
            .http(
                "a",
                "PUT",
                "/rsrc/_settings",
                r#"{"index.blocks.write":true}"#,
            )
            .await
            .status,
        200
    );
    let engine = cluster.node("a").engine().expect("engine");
    let (old_meta, _) = engine
        .prepare_resize_index(
            "rsrc",
            "rtgt",
            b"{}",
            quorix_http::indices_ops::TransformMode::Clone,
        )
        .expect("prepare resize");
    let old_uuid = old_meta.uuid;

    // Replace the target index under the same name with a new UUID (no write block).
    assert_eq!(cluster.http("a", "DELETE", "/rtgt", "").await.status, 200);
    assert_eq!(
        cluster
            .http(
                "a",
                "PUT",
                "/rtgt",
                r#"{"settings":{"number_of_shards":1,"number_of_replicas":0}}"#,
            )
            .await
            .status,
        200
    );
    let target_node = cluster.wait_in_sync("rtgt", 1).await;
    let core = cluster.node(target_node).cluster_core().expect("core");
    let req = quorix_http::cluster_service::NodeHttpRequest {
        method: "POST".to_owned(),
        path: "/_bulk?refresh=true".to_owned(),
        headers: vec![
            ("content-type".to_owned(), "application/x-ndjson".to_owned()),
            (
                quorix_http::cluster_service::RESIZE_COPY_HEADER.to_owned(),
                old_uuid.to_string(),
            ),
        ],
        body: b"{\"index\":{\"_index\":\"rtgt\",\"_id\":\"1\"}}\n{\"k\":\"leaked\"}\n"
            .as_slice()
            .into(),
        timeout: Duration::from_secs(10),
        node_identity: true,
    };
    let reply = quorix_cli::cluster::service::call_node_http(core, &core.node_id, req)
        .await
        .expect("bulk call");
    let parsed: Value = serde_json::from_slice(&reply.body).expect("bulk json");
    assert_eq!(
        parsed["errors"], true,
        "stale resize uuid must refuse batch: {parsed}"
    );
    let count = cluster
        .http(target_node, "GET", "/rtgt/_count", "")
        .await
        .json()
        .expect("count");
    assert_eq!(count["count"], 0, "user replacement index must stay empty");
    cluster.shutdown().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn generated_id_retry_checks_source_against_external_gte_version_1() {
    let mut cluster = Cluster::start("any-node-gen-id-src").await;
    cluster.create("a", "c6s", 2).await;
    cluster.wait_in_sync("c6s", 3).await;

    // Single write replaced by external_gte version=1 (keeps _version == 1).
    let primary = cluster.wait_in_sync("c6s", 3).await;
    let (uuid, _) = cluster.allocation("a", "c6s").expect("alloc");
    let others: Vec<&'static str> = ["a", "b", "c"]
        .into_iter()
        .filter(|n| *n != primary)
        .collect();
    let (via, third) = (others[0], others[1]);

    cluster.net.set(
        &cluster.id(primary),
        &cluster.id(via),
        PREFIX_REPLICA,
        Kind::Hold,
    );
    cluster
        .net
        .set(&cluster.id(via), &cluster.id(third), HTTP_CALLS, Kind::Hold);
    let via_addr = cluster.node(via).local_addr();
    let write = tokio::spawn(async move {
        quorix_cli::http_request(via_addr, "POST", "/c6s/_doc", r#"{"v":"ours"}"#).await
    });
    cluster
        .net
        .wait_held(&cluster.id(via), PREFIX_REPLICA)
        .await;
    wait_for("third received generated-id doc", || async {
        cluster
            .node(third)
            .engine()
            .expect("engine")
            .checkpoints(&uuid)
            .is_ok_and(|cp| cp.local >= 0)
    })
    .await;
    cluster
        .node(primary)
        .cluster_core()
        .expect("core")
        .transport
        .shutdown()
        .await;
    cluster
        .net
        .lift(&cluster.id(primary), &cluster.id(via), PREFIX_REPLICA);
    cluster.stop(primary).await;
    wait_for("third promoted", || async {
        cluster.agreed_primary("c6s") == Some(third)
    })
    .await;
    assert_eq!(
        cluster
            .http(third, "POST", "/c6s/_refresh", "")
            .await
            .status,
        200
    );
    let search = cluster
        .http(third, "GET", "/c6s/_search", "")
        .await
        .json()
        .expect("search");
    let gen_id = search["hits"]["hits"][0]["_id"]
        .as_str()
        .expect("id")
        .to_owned();
    let ext = cluster
        .http(
            third,
            "PUT",
            &format!("/c6s/_doc/{gen_id}?version_type=external_gte&version=1"),
            r#"{"v":"other"}"#,
        )
        .await;
    assert_eq!(ext.status, 200, "external_gte replace: {}", ext.body);
    assert_eq!(ext.json().expect("ext json")["_version"], 1);
    cluster.net.lift_all();

    let reply = write.await.expect("join").expect("reply");
    assert_eq!(
        reply.status, 503,
        "must not accept external_gte version=1 replacement as own write: {}",
        reply.body
    );
    assert!(
        reply.body.contains("may have been executed"),
        "expected unclear message: {}",
        reply.body
    );
    let after = cluster
        .http(third, "GET", &format!("/c6s/_doc/{gen_id}"), "")
        .await
        .json()
        .expect("after");
    assert_eq!(after["_source"]["v"], "other");
    assert_eq!(after["_version"], 1);

    cluster.shutdown().await;

    // Bulk write replaced by external_gte version=1 (keeps _version == 1).
    let mut cluster = Cluster::start("any-node-gen-id-src-bulk").await;
    cluster.create("a", "c6b", 2).await;
    let primary = cluster.wait_in_sync("c6b", 3).await;
    let (uuid, _) = cluster.allocation("a", "c6b").expect("alloc");
    let others: Vec<&'static str> = ["a", "b", "c"]
        .into_iter()
        .filter(|n| *n != primary)
        .collect();
    let (via, third) = (others[0], others[1]);

    cluster.net.set(
        &cluster.id(primary),
        &cluster.id(via),
        PREFIX_REPLICA,
        Kind::Hold,
    );
    cluster
        .net
        .set(&cluster.id(via), &cluster.id(third), HTTP_CALLS, Kind::Hold);
    let via_addr = cluster.node(via).local_addr();
    let write = tokio::spawn(async move {
        quorix_cli::http_request(
            via_addr,
            "POST",
            "/_bulk",
            "{\"index\":{\"_index\":\"c6b\"}}\n{\"v\":\"ours\"}\n",
        )
        .await
    });
    cluster
        .net
        .wait_held(&cluster.id(via), PREFIX_REPLICA)
        .await;
    wait_for("third received bulk generated-id doc", || async {
        cluster
            .node(third)
            .engine()
            .expect("engine")
            .checkpoints(&uuid)
            .is_ok_and(|cp| cp.local >= 0)
    })
    .await;
    cluster
        .node(primary)
        .cluster_core()
        .expect("core")
        .transport
        .shutdown()
        .await;
    cluster
        .net
        .lift(&cluster.id(primary), &cluster.id(via), PREFIX_REPLICA);
    cluster.stop(primary).await;
    wait_for("third promoted for c6b", || async {
        cluster.agreed_primary("c6b") == Some(third)
    })
    .await;
    assert_eq!(
        cluster
            .http(third, "POST", "/c6b/_refresh", "")
            .await
            .status,
        200
    );
    let search = cluster
        .http(third, "GET", "/c6b/_search", "")
        .await
        .json()
        .expect("search");
    let gen_id = search["hits"]["hits"][0]["_id"]
        .as_str()
        .expect("id")
        .to_owned();
    let ext = cluster
        .http(
            third,
            "PUT",
            &format!("/c6b/_doc/{gen_id}?version_type=external_gte&version=1"),
            r#"{"v":"other"}"#,
        )
        .await;
    assert_eq!(ext.status, 200, "external_gte replace: {}", ext.body);
    assert_eq!(ext.json().expect("ext json")["_version"], 1);
    cluster.net.lift_all();

    let reply = write.await.expect("join").expect("reply");
    assert_eq!(reply.status, 200, "bulk status: {}", reply.body);
    let bulk_json = reply.json().expect("bulk json");
    assert_eq!(
        bulk_json["items"][0]["index"]["status"], 503,
        "bulk must not accept external_gte version=1 replacement: {bulk_json}"
    );
    let reason = bulk_json["items"][0]["index"]["error"]["reason"]
        .as_str()
        .unwrap_or("");
    assert!(
        reason.contains("may have been executed"),
        "expected unclear message: {bulk_json}"
    );
    let after = cluster
        .http(third, "GET", &format!("/c6b/_doc/{gen_id}"), "")
        .await
        .json()
        .expect("after");
    assert_eq!(after["_source"]["v"], "other");
    assert_eq!(after["_version"], 1);
    cluster.shutdown().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn generated_id_probe_preserves_encoded_routing() {
    let cluster = Cluster::start("any-node-enc-routing").await;
    let create = cluster
        .http(
            "a",
            "PUT",
            "/c7",
            r#"{"settings":{"number_of_shards":8,"number_of_replicas":2}}"#,
        )
        .await;
    assert_eq!(create.status, 200, "{}", create.body);
    let pipe = cluster
        .http(
            "a",
            "PUT",
            "/_ingest/pipeline/p_enc",
            r#"{"processors":[{"set":{"field":"p","value":"ok"}}]}"#,
        )
        .await;
    assert_eq!(pipe.status, 200, "{}", pipe.body);
    wait_for("c7 has 3 in-sync copies", || async {
        let state = cluster.node("a").cluster_core().expect("core").state();
        let Some(meta) = state.index_by_name("c7") else {
            return false;
        };
        meta.unit_allocations().all(|(_, u)| u.in_sync.len() == 3)
    })
    .await;

    let raw_routing = "a/b c%ü";
    let encoded_routing = "a%2Fb%20c%25%C3%BC";
    // Running an ingest pipeline triggers rewrite_doc_path on the split target path.
    let put = cluster
        .http(
            "b",
            "PUT",
            &format!("/c7/_doc/1?routing={encoded_routing}&pipeline=p_enc&refresh=true"),
            r#"{"v":"routed"}"#,
        )
        .await;
    assert_eq!(put.status, 201, "split routed put: {}", put.body);
    let get = cluster
        .http(
            "c",
            "GET",
            &format!("/c7/_doc/1?routing={encoded_routing}"),
            "",
        )
        .await;
    assert_eq!(get.status, 200, "split routed get: {}", get.body);
    let doc = get.json().expect("doc json");
    assert_eq!(
        doc["_routing"], raw_routing,
        "routing was double-encoded: {doc}"
    );
    cluster.shutdown().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn scripted_update_counter_is_not_retried_single_or_bulk() {
    // Single scripted update.
    let mut cluster = Cluster::start("any-node-script-single").await;
    cluster.create("a", "cnt", 2).await;
    let primary = cluster.wait_in_sync("cnt", 3).await;
    let (uuid, _) = cluster.allocation("a", "cnt").expect("alloc");
    let seed = cluster
        .http(primary, "PUT", "/cnt/_doc/1?refresh=true", r#"{"n":0}"#)
        .await;
    assert_eq!(seed.status, 201, "seed: {}", seed.body);
    let seed_seq = seed.json().expect("seed json")["_seq_no"]
        .as_i64()
        .expect("seq");
    let others: Vec<&'static str> = ["a", "b", "c"]
        .into_iter()
        .filter(|n| *n != primary)
        .collect();
    let (via, third) = (others[0], others[1]);

    cluster.net.set(
        &cluster.id(primary),
        &cluster.id(via),
        PREFIX_REPLICA,
        Kind::Hold,
    );
    cluster
        .net
        .set(&cluster.id(via), &cluster.id(third), HTTP_CALLS, Kind::Hold);
    let via_addr = cluster.node(via).local_addr();
    let write = tokio::spawn(async move {
        quorix_cli::http_request(
            via_addr,
            "POST",
            "/cnt/_update/1",
            r#"{"script":{"lang":"painless","source":"ctx._source.n += 1"}}"#,
        )
        .await
    });
    cluster
        .net
        .wait_held(&cluster.id(via), PREFIX_REPLICA)
        .await;
    wait_for("third received scripted update", || async {
        cluster
            .node(third)
            .engine()
            .expect("engine")
            .checkpoints(&uuid)
            .is_ok_and(|cp| cp.local > seed_seq)
    })
    .await;
    cluster
        .node(primary)
        .cluster_core()
        .expect("core")
        .transport
        .shutdown()
        .await;
    cluster
        .net
        .lift(&cluster.id(primary), &cluster.id(via), PREFIX_REPLICA);
    cluster.stop(primary).await;
    wait_for("third promoted for cnt", || async {
        cluster.agreed_primary("cnt") == Some(third)
    })
    .await;
    cluster.net.lift_all();

    let reply = write.await.expect("join").expect("reply");
    assert!(
        reply.status >= 500,
        "unclear scripted update must fail without retrying: {} {}",
        reply.status,
        reply.body
    );
    let after = cluster
        .http(third, "GET", "/cnt/_doc/1", "")
        .await
        .json()
        .expect("after");
    assert_eq!(after["_source"]["n"], 1, "counter raised twice: {after}");
    assert_eq!(after["_version"], 2, "unexpected version: {after}");
    cluster.shutdown().await;

    // Bulk scripted update.
    let mut cluster = Cluster::start("any-node-script-bulk").await;
    cluster.create("a", "cntb", 2).await;
    let primary = cluster.wait_in_sync("cntb", 3).await;
    let (uuid, _) = cluster.allocation("a", "cntb").expect("alloc");
    let seed = cluster
        .http(primary, "PUT", "/cntb/_doc/1?refresh=true", r#"{"n":0}"#)
        .await;
    assert_eq!(seed.status, 201, "seed: {}", seed.body);
    let seed_seq = seed.json().expect("seed json")["_seq_no"]
        .as_i64()
        .expect("seq");
    let others: Vec<&'static str> = ["a", "b", "c"]
        .into_iter()
        .filter(|n| *n != primary)
        .collect();
    let (via, third) = (others[0], others[1]);

    cluster.net.set(
        &cluster.id(primary),
        &cluster.id(via),
        PREFIX_REPLICA,
        Kind::Hold,
    );
    cluster
        .net
        .set(&cluster.id(via), &cluster.id(third), HTTP_CALLS, Kind::Hold);
    let via_addr = cluster.node(via).local_addr();
    let write = tokio::spawn(async move {
        quorix_cli::http_request(
            via_addr,
            "POST",
            "/_bulk",
            "{\"update\":{\"_index\":\"cntb\",\"_id\":\"1\"}}\n{\"script\":{\"lang\":\"painless\",\"source\":\"ctx._source.n += 1\"}}\n",
        )
        .await
    });
    cluster
        .net
        .wait_held(&cluster.id(via), PREFIX_REPLICA)
        .await;
    wait_for("third received bulk scripted update", || async {
        cluster
            .node(third)
            .engine()
            .expect("engine")
            .checkpoints(&uuid)
            .is_ok_and(|cp| cp.local > seed_seq)
    })
    .await;
    cluster
        .node(primary)
        .cluster_core()
        .expect("core")
        .transport
        .shutdown()
        .await;
    cluster
        .net
        .lift(&cluster.id(primary), &cluster.id(via), PREFIX_REPLICA);
    cluster.stop(primary).await;
    wait_for("third promoted for cntb", || async {
        cluster.agreed_primary("cntb") == Some(third)
    })
    .await;
    cluster.net.lift_all();

    let reply = write.await.expect("join").expect("reply");
    assert_eq!(reply.status, 200, "bulk envelope: {}", reply.body);
    let json = reply.json().expect("bulk json");
    let item_status = json["items"][0]["update"]["status"].as_u64().unwrap_or(0);
    assert!(
        item_status >= 500,
        "unclear bulk scripted update must fail without retrying: {json}"
    );
    let after = cluster
        .http(third, "GET", "/cntb/_doc/1", "")
        .await
        .json()
        .expect("after");
    assert_eq!(after["_source"]["n"], 1, "counter raised twice: {after}");
    assert_eq!(after["_version"], 2, "unexpected version: {after}");
    cluster.shutdown().await;
}
