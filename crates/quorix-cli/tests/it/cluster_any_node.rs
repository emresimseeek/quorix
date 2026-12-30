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

async fn pin_extra_primaries(cluster: &Cluster, node: &str, prefix: &str) {
    // Give `node` strictly more primaries than any other single survivor (even if `.tasks` sits
    // on either survivor) so failover deterministically promotes the other survivor.
    for i in 0..3 {
        let name = format!("{prefix}_{i}");
        let body = json!({
            "settings": {
                "number_of_shards": 1,
                "number_of_replicas": 0,
                "index.routing.allocation.include._name": node,
            }
        });
        let r = cluster
            .http(node, "PUT", &format!("/{name}"), &body.to_string())
            .await;
        assert_eq!(r.status, 200, "pin {name}: {}", r.body);
        cluster.wait_in_sync(&name, 1).await;
    }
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
    pin_extra_primaries(&cluster, via, "pin_c5").await;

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
    let old_uuid = quorix_common::IndexUuid::from_bytes([0x55; 16]);
    let old_guard = engine.begin_resize(old_uuid);
    let (old_meta, _) = engine
        .prepare_resize_index_with_owner(
            "rsrc",
            "rtgt",
            b"{}",
            quorix_http::indices_ops::TransformMode::Clone,
            Some(old_uuid),
            None,
        )
        .expect("prepare resize");
    assert_eq!(old_meta.uuid, old_uuid);

    // Replace the target index under the same name with a new UUID (no write block).
    assert_eq!(cluster.http("a", "DELETE", "/rtgt", "").await.status, 200);
    drop(old_guard);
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
    pin_extra_primaries(&cluster, via, "pin_c6s").await;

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
    pin_extra_primaries(&cluster, via, "pin_c6b").await;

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
    pin_extra_primaries(&cluster, via, "pin_cnt").await;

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
    pin_extra_primaries(&cluster, via, "pin_cntb").await;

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

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn owner_node_killed_during_resize_cleans_up_target() {
    let mut cluster = Cluster::start("resize-owner-killed").await;
    assert_eq!(
        cluster
            .http(
                "a",
                "PUT",
                "/rsrc_o",
                r#"{"settings":{"number_of_shards":3,"number_of_replicas":1}}"#,
            )
            .await
            .status,
        200
    );
    wait_for("rsrc_o in sync", || async {
        let state = cluster.node("a").cluster_core().expect("core").state();
        state
            .index_by_name("rsrc_o")
            .is_some_and(|m| m.unit_allocations().all(|(_, u)| u.in_sync.len() >= 2))
    })
    .await;
    for i in 1..=3 {
        assert_eq!(
            cluster
                .http(
                    "b",
                    "PUT",
                    &format!("/rsrc_o/_doc/{i}?refresh=true"),
                    &format!(r#"{{"n":{i}}}"#),
                )
                .await
                .status,
            201
        );
    }
    assert_eq!(
        cluster
            .http(
                "a",
                "PUT",
                "/rsrc_o/_settings",
                r#"{"index.blocks.write":true}"#,
            )
            .await
            .status,
        200
    );
    let leader = ["a", "b", "c"]
        .into_iter()
        .find(|n| {
            let core = cluster.node(n).cluster_core().expect("core");
            core.leader_id().as_ref() == Some(&core.node_id)
        })
        .expect("leader");
    let survivors: Vec<&'static str> = ["a", "b", "c"]
        .into_iter()
        .filter(|n| *n != leader)
        .collect();
    for s in &survivors {
        cluster
            .net
            .set(&cluster.id(leader), &cluster.id(s), HTTP_CALLS, Kind::Hold);
    }
    let start = cluster
        .http(
            leader,
            "POST",
            "/rsrc_o/_shrink/rtgt_o?wait_for_completion=false",
            r#"{"settings":{"index.number_of_shards":1,"index.number_of_replicas":0}}"#,
        )
        .await;
    assert_eq!(start.status, 200, "start shrink: {}", start.body);
    wait_for(
        "rtgt_o exists with owner and marker on survivor",
        || async {
            let state = cluster
                .node(survivors[0])
                .cluster_core()
                .expect("core")
                .state();
            state.index_by_name("rtgt_o").is_some_and(|m| {
                m.settings.extra.contains_key("__quorix_resize_in_progress")
                    && state
                        .custom_value(
                            quorix_common::RESIZE_OWNER_CUSTOM_KIND,
                            &m.uuid.to_hyphenated_string(),
                        )
                        .is_some()
            })
        },
    )
    .await;
    // Wait until the copy request is genuinely held back on a survivor before stopping the owner.
    let s0 = cluster.id(survivors[0]);
    let s1 = cluster.id(survivors[1]);
    tokio::select! {
        () = cluster.net.wait_held(&s0, HTTP_CALLS) => {}
        () = cluster.net.wait_held(&s1, HTTP_CALLS) => {}
    }
    // Target is visible in _cat/indices while blocked.
    let cat = cluster
        .http(survivors[0], "GET", "/_cat/indices/rtgt_o", "")
        .await;
    assert_eq!(cat.status, 200, "cat during resize: {}", cat.body);

    // Stop the owner/leader while the copy is still blocked.
    cluster.stop(leader).await;
    cluster.net.lift_all();
    wait_for("new leader removes orphaned rtgt_o", || async {
        let state = cluster
            .node(survivors[0])
            .cluster_core()
            .expect("core")
            .state();
        state.index_by_name("rtgt_o").is_none()
    })
    .await;

    // Retrying shrink with the same target name must now succeed.
    let retry = cluster
        .http(
            survivors[0],
            "POST",
            "/rsrc_o/_shrink/rtgt_o",
            r#"{"settings":{"index.number_of_shards":1,"index.number_of_replicas":0}}"#,
        )
        .await;
    assert_eq!(retry.status, 200, "retry shrink: {}", retry.body);
    wait_for("rtgt_o read block lifted on survivor", || async {
        let state = cluster
            .node(survivors[1])
            .cluster_core()
            .expect("core")
            .state();
        state.index_by_name("rtgt_o").is_some_and(|m| {
            !m.settings.extra.contains_key("index.blocks.read")
                && state
                    .custom_value(
                        quorix_common::RESIZE_OWNER_CUSTOM_KIND,
                        &m.uuid.to_hyphenated_string(),
                    )
                    .is_none()
        })
    })
    .await;
    let count = cluster
        .http(survivors[1], "GET", "/rtgt_o/_count", "")
        .await
        .json()
        .expect("count");
    assert_eq!(count["count"], 3, "shrunk count: {count}");
    cluster.shutdown().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn live_resize_owner_and_legacy_marker_survive_manager_change() {
    let mut cluster = Cluster::start("resize-owner-survive").await;
    cluster.create("a", "src_s", 0).await;
    cluster.wait_in_sync("src_s", 1).await;
    assert_eq!(
        cluster
            .http(
                "a",
                "PUT",
                "/src_s/_settings",
                r#"{"index.blocks.write":true}"#,
            )
            .await
            .status,
        200
    );
    let leader = ["a", "b", "c"]
        .into_iter()
        .find(|n| {
            let core = cluster.node(n).cluster_core().expect("core");
            core.leader_id().as_ref() == Some(&core.node_id)
        })
        .expect("leader");
    let survivors: Vec<&'static str> = ["a", "b", "c"]
        .into_iter()
        .filter(|n| *n != leader)
        .collect();
    let owner_node = survivors[0];
    let other_node = survivors[1];

    // Legacy 1.1.1-style target carrying only the marker and no owner record.
    let legacy_eng = cluster.node(leader).engine().expect("engine");
    let legacy_uuid = quorix_common::IndexUuid::from_bytes([0x66; 16]);
    let mut legacy_settings = quorix_common::IndexSettings::new(1, 0);
    legacy_settings
        .extra
        .insert("__quorix_resize_in_progress".to_owned(), "true".to_owned());
    legacy_settings
        .extra
        .insert("index.blocks.write".to_owned(), "true".to_owned());
    legacy_settings
        .extra
        .insert("index.blocks.read".to_owned(), "true".to_owned());
    legacy_eng
        .metadata_store()
        .apply_delta_sync(quorix_common::ClusterStateDelta::CreateIndex {
            uuid: legacy_uuid,
            name: "legacy_t".to_owned(),
            settings: legacy_settings,
            mapping: quorix_common::IndexMapping::default(),
            shards: Vec::new(),
            primary_terms: Vec::new(),
        })
        .expect("inject legacy target");
    let legacy_meta = legacy_eng
        .metadata_store()
        .current_state()
        .index_by_uuid(&legacy_uuid)
        .cloned()
        .expect("legacy meta");

    // Tracked target owned by live survivor `owner_node`.
    let owner_core = cluster.node(owner_node).cluster_core().expect("core");
    let owner_eng = cluster.node(owner_node).engine().expect("engine");
    wait_for("owner_node sees write block on src_s", || async {
        owner_core
            .applied_state()
            .and_then(|s| s.index_by_name("src_s").cloned())
            .is_some_and(|m| {
                m.settings
                    .extra
                    .get("index.blocks.write")
                    .map(String::as_str)
                    == Some("true")
            })
    })
    .await;
    let src_uuid = owner_eng.get_index_metadata("src_s").expect("src").uuid;
    let spec = quorix_http::engine::ResizeOwnerSpec {
        source_uuid: src_uuid,
        owner_node_id: owner_core.node_id.clone(),
        owner_process_id: owner_core.describe().process_id,
        started_at_ms: 1,
    };
    // Before the first resize, placement_version stays at 4 so rollback to 1.1.1 remains open.
    assert_eq!(
        owner_core.state().placement_version,
        quorix_common::HISTORY_PLACEMENT_VERSION,
        "upgrade alone must not raise placement_version past 4"
    );
    let live_uuid = quorix_common::IndexUuid::from_bytes([0x67; 16]);
    let _live_guard = owner_eng.begin_resize(live_uuid);
    let (live_meta, live_blocks) = owner_eng
        .prepare_resize_index_with_owner(
            "src_s",
            "live_t",
            b"{}",
            quorix_http::indices_ops::TransformMode::Clone,
            Some(live_uuid),
            Some(spec),
        )
        .expect("live prepare");
    assert_eq!(
        owner_core.state().placement_version,
        quorix_common::RESIZE_OWNER_PLACEMENT_VERSION,
        "first resize raises placement_version to 5 when all members support it"
    );

    // Stop the old leader; `other_node` or `owner_node` becomes the new leader and runs orphan sweep.
    cluster.stop(leader).await;
    wait_for("new leader elected among survivors", || async {
        survivors.iter().any(|n| {
            let core = cluster.node(n).cluster_core().expect("core");
            core.leader_id().as_ref() == Some(&core.node_id)
        })
    })
    .await;
    // Trigger a state change on the new leader so its sweep runs at least one full round.
    assert_eq!(
        cluster
            .http(other_node, "PUT", "/probe_done", "{}")
            .await
            .status,
        200
    );
    let state = cluster
        .node(other_node)
        .cluster_core()
        .expect("core")
        .state();
    assert!(
        state.indices.contains_key(&legacy_meta.uuid),
        "legacy marker-only target must never be removed"
    );
    assert!(
        state.indices.contains_key(&live_meta.uuid),
        "live owner target must survive leader change"
    );
    assert!(
        state
            .custom_value(
                quorix_common::RESIZE_OWNER_CUSTOM_KIND,
                &live_meta.uuid.to_hyphenated_string(),
            )
            .is_some()
    );

    // Live owner finishes cleanly after manager change; owner entry is removed.
    cluster
        .node(owner_node)
        .engine()
        .expect("engine")
        .finish_resize_blocks_by_uuid(live_meta.uuid, live_blocks)
        .expect("finish live resize");
    wait_for("other_node observes cleared resize_owner", || async {
        let after = cluster
            .node(other_node)
            .cluster_core()
            .expect("core")
            .state();
        after.indices.contains_key(&live_meta.uuid)
            && after
                .custom_value(
                    quorix_common::RESIZE_OWNER_CUSTOM_KIND,
                    &live_meta.uuid.to_hyphenated_string(),
                )
                .is_none()
    })
    .await;
    cluster.shutdown().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn v4_member_refuses_resize_without_creating_target() {
    let cluster = Cluster::start("resize-v4-refuse").await;
    cluster.create("a", "src_v4", 0).await;
    cluster.wait_in_sync("src_v4", 1).await;
    assert_eq!(
        cluster
            .http(
                "a",
                "PUT",
                "/src_v4/_settings",
                r#"{"index.blocks.write":true}"#
            )
            .await
            .status,
        200
    );
    let leader_name = ["a", "b", "c"]
        .into_iter()
        .find(|n| {
            let core = cluster.node(n).cluster_core().expect("core");
            core.leader_id().as_ref() == Some(&core.node_id)
        })
        .expect("leader");
    let old_id = quorix_common::NodeId::new("old-v4-node").expect("id");
    let old_node = quorix_common::ClusterNode {
        id: old_id.clone(),
        raft_id: quorix_common::ClusterNode::raft_id_for(&old_id),
        name: "old-v4-node".to_owned(),
        control_addr: "127.0.0.1:29999".to_owned(),
        data_addr: "127.0.0.1:29998".to_owned(),
        http_addr: "127.0.0.1:29997".to_owned(),
        roles: vec!["data".to_owned()],
        version: "1.1.1".to_owned(),
        attributes: std::collections::BTreeMap::new(),
        present: false,
        placement_version: quorix_common::HISTORY_PLACEMENT_VERSION,
        process_id: "old-1".to_owned(),
    };
    cluster
        .node(leader_name)
        .engine()
        .expect("engine")
        .metadata_store()
        .apply_delta_sync(quorix_common::ClusterStateDelta::NodeJoined { node: old_node })
        .expect("join absent v4 member");
    let res = cluster
        .http("a", "POST", "/src_v4/_clone/dst_v4", "{}")
        .await;
    assert_eq!(res.status, 503, "expected 503 with v4 member: {}", res.body);
    assert!(
        res.body.contains("old-v4-node"),
        "expected lagging member name in error: {}",
        res.body
    );
    let state = cluster.node("a").cluster_core().expect("core").state();
    assert!(
        state.index_by_name("dst_v4").is_none(),
        "dst_v4 must not be created when v4 member blocks placement version 5"
    );
    cluster.shutdown().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn late_create_after_timeout_is_removed_by_owner_reconciler() {
    let cluster = Cluster::start("resize-late-create").await;
    cluster.create("a", "src_lc", 0).await;
    cluster.wait_in_sync("src_lc", 1).await;
    assert_eq!(
        cluster
            .http(
                "a",
                "PUT",
                "/src_lc/_settings",
                r#"{"index.blocks.write":true}"#
            )
            .await
            .status,
        200
    );
    let core_b = cluster.node("b").cluster_core().expect("core b");
    let eng_b = cluster.node("b").engine().expect("eng b");
    // Raise to v5 using a real clone so CreateResizeTarget is allowed.
    let res = cluster
        .http("a", "POST", "/src_lc/_clone/warm_lc", "{}")
        .await;
    assert_eq!(res.status, 200, "warm clone: {}", res.body);

    // Simulate a CreateResizeTarget that committed after the client timed out while owner `b`
    // stays alive and is NOT running any resize for `tgt_uuid`.
    let src_uuid = eng_b.get_index_metadata("src_lc").expect("src").uuid;
    let tgt_uuid = quorix_common::IndexUuid::from_bytes([0x77; 16]);
    let mut settings = quorix_common::IndexSettings::new(1, 0);
    settings
        .extra
        .insert("__quorix_resize_in_progress".to_owned(), "true".to_owned());
    settings
        .extra
        .insert("index.blocks.write".to_owned(), "true".to_owned());
    settings
        .extra
        .insert("index.blocks.read".to_owned(), "true".to_owned());
    let delta = quorix_common::ClusterStateDelta::CreateResizeTarget {
        uuid: tgt_uuid,
        name: "tgt_lc".to_owned(),
        settings,
        mapping: quorix_common::IndexMapping::default(),
        split: false,
        owner: quorix_common::ResizeOwner {
            target_uuid: tgt_uuid,
            source_uuid: src_uuid,
            owner_node_id: core_b.node_id.clone(),
            owner_process_id: core_b.describe().process_id,
            started_at_ms: 1,
        },
    };
    eng_b
        .metadata_store()
        .apply_delta_sync(delta)
        .expect("inject late create");

    wait_for("owner reconciler removes late_create target", || async {
        let state = core_b.state();
        !state.indices.contains_key(&tgt_uuid)
            && state
                .custom_value(
                    quorix_common::RESIZE_OWNER_CUSTOM_KIND,
                    &tgt_uuid.to_hyphenated_string(),
                )
                .is_none()
    })
    .await;
    cluster.shutdown().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn single_node_reopen_removes_unfinished_resize_target() {
    let dir = TempDir::new("resize-single-reopen");
    let cfg = || NodeConfig {
        cluster_name: "standalone-resize".to_owned(),
        node_name: "solo".to_owned(),
        http_port: 0,
        path_data: vec![dir.0.clone()],
        ..NodeConfig::default()
    };
    let node1 = QuorixNode::start(cfg()).await.expect("start solo 1");
    let eng1 = node1.engine().expect("engine 1");
    eng1.create_index(
        "src_sn",
        br#"{"settings":{"number_of_shards":1,"number_of_replicas":0,"index.blocks.write":true}}"#,
    )
    .expect("create src_sn");
    let tgt_uuid = quorix_common::IndexUuid::from_bytes([0x88; 16]);
    let guard1 = eng1.begin_resize(tgt_uuid);
    let (tgt_meta, _blocks) = eng1
        .prepare_resize_index_with_owner(
            "src_sn",
            "dst_sn",
            b"{}",
            quorix_http::indices_ops::TransformMode::Clone,
            Some(tgt_uuid),
            None,
        )
        .expect("prepare dst_sn");
    assert!(eng1.exists_index("dst_sn"));
    // Stop node1 while the resize guard is still held, simulating a crash between create and finish.
    stop(node1).await;
    drop(guard1);

    let node2 = QuorixNode::start(cfg()).await.expect("start solo 2");
    let eng2 = node2.engine().expect("engine 2");
    wait_for("standalone restart removes unfinished dst_sn", || async {
        let state = eng2.metadata_store().current_state();
        !state.indices.contains_key(&tgt_meta.uuid)
            && state
                .custom_value(
                    quorix_common::RESIZE_OWNER_CUSTOM_KIND,
                    &tgt_meta.uuid.to_hyphenated_string(),
                )
                .is_none()
    })
    .await;
    stop(node2).await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn real_child_kill_9_cleans_up_unfinished_resize_target() {
    struct KillGuard(std::process::Child);
    impl Drop for KillGuard {
        fn drop(&mut self) {
            let _ = self.0.kill();
            let _ = self.0.wait();
        }
    }

    let dir = TempDir::new("resize-kill9");
    let ports_a = Ports {
        control: crate::cluster_support::reserved_port(),
        data: crate::cluster_support::reserved_port(),
    };
    let ports_b = Ports {
        control: crate::cluster_support::reserved_port(),
        data: crate::cluster_support::reserved_port(),
    };
    let ports_c = Ports {
        control: crate::cluster_support::reserved_port(),
        data: crate::cluster_support::reserved_port(),
    };
    let seed_c = format!("127.0.0.1:{}", ports_c.control);
    let cfg_path = dir.0.join("c.yml");
    let data_c = dir.0.join("c");
    std::fs::write(
        &cfg_path,
        format!(
            "cluster.name: test-cluster\n\
node.name: c\n\
http.port: 0\n\
transport.port: {}\n\
transport.control_port: {}\n\
path.data: {}\n\
cluster.initial_cluster_manager_nodes: [\"c\"]\n\
cluster.follower_check.interval: 200ms\n\
cluster.follower_check.timeout: 500ms\n\
cluster.follower_check.retry_count: 2\n",
            ports_c.data,
            ports_c.control,
            data_c.display(),
        ),
    )
    .expect("write c.yml");
    // Start real child `c` first as founding leader so it deterministically owns the HTTP shrink.
    let (child_c, port_c) = crate::server_process::start(&cfg_path);
    let mut guard_c = KillGuard(child_c);
    let addr_c: std::net::SocketAddr = format!("127.0.0.1:{port_c}").parse().expect("addr c");
    wait_for("child c ready", || async {
        quorix_cli::http_request(addr_c, "GET", "/_cluster/health", "")
            .await
            .is_ok_and(|r| r.status == 200)
    })
    .await;

    let net = crate::cluster_support::Net::new();
    let mut cfg_a = config_with_roles("a", &dir, vec![seed_c.clone()], ports_a, &[]);
    cfg_a.initial_cluster_manager_nodes = Vec::new();
    let mut cfg_b = config_with_roles("b", &dir, vec![seed_c.clone()], ports_b, &[]);
    cfg_b.initial_cluster_manager_nodes = Vec::new();
    let a = QuorixNode::start(cfg_a).await.expect("start a");
    let b = QuorixNode::start(cfg_b).await.expect("start b");
    let id_a = a.cluster_core().expect("core a").node_id.clone();
    let id_b = b.cluster_core().expect("core b").node_id.clone();
    let _ = a
        .cluster_core()
        .expect("core a")
        .gate
        .set(net.gate_for(id_a.clone()));
    let _ = b
        .cluster_core()
        .expect("core b")
        .gate
        .set(net.gate_for(id_b.clone()));

    wait_for("3 nodes formed with real child c as leader", || async {
        formed(&a, 3) && formed(&b, 3)
    })
    .await;
    let id_c = a
        .cluster_core()
        .expect("core a")
        .state()
        .nodes
        .values()
        .find(|n| n.name == "c")
        .expect("node c")
        .id
        .clone();
    assert_eq!(
        a.cluster_core().expect("core a").leader_id().as_ref(),
        Some(&id_c),
        "real child c must be leader so it owns the resize"
    );

    assert_eq!(
        http_request(
            addr(&a),
            "PUT",
            "/ksrc",
            r#"{"settings":{"number_of_shards":2,"number_of_replicas":1}}"#,
        )
        .await
        .status,
        200
    );
    let green = http_request(
        addr(&a),
        "GET",
        "/_cluster/health/ksrc?wait_for_status=green&timeout=30s",
        "",
    )
    .await;
    assert_eq!(green.status, 200, "ksrc green: {}", green.body);
    for i in 0..3 {
        assert_eq!(
            http_request(
                addr(&a),
                "PUT",
                &format!("/ksrc/_doc/{i}?refresh=true"),
                &format!(r#"{{"n":{i}}}"#),
            )
            .await
            .status,
            201
        );
    }
    assert_eq!(
        http_request(
            addr(&a),
            "PUT",
            "/ksrc/_settings",
            r#"{"index.blocks.write":true}"#,
        )
        .await
        .status,
        200
    );

    // Hold copy calls from child c to a and b so c cannot finish before SIGKILL.
    net.set(&id_c, &id_a, HTTP_CALLS, Kind::Hold);
    net.set(&id_c, &id_b, HTTP_CALLS, Kind::Hold);
    let start = http_request(
        addr_c,
        "POST",
        "/ksrc/_shrink/ktgt?wait_for_completion=false",
        r#"{"settings":{"index.number_of_shards":1,"index.number_of_replicas":0}}"#,
    )
    .await;
    assert_eq!(start.status, 200, "start shrink on child c: {}", start.body);
    let task_id = start.json().expect("task json")["task"]
        .as_str()
        .expect("task id")
        .to_owned();
    wait_for("ktgt created with owner c in state", || async {
        let state = a.cluster_core().expect("core a").state();
        if state.index_by_name("ktgt").is_some_and(|m| {
            state
                .custom_value(
                    quorix_common::RESIZE_OWNER_CUSTOM_KIND,
                    &m.uuid.to_hyphenated_string(),
                )
                .is_some()
        }) {
            return true;
        }
        let task = http_request(addr_c, "GET", &format!("/_tasks/{task_id}"), "").await;
        if let Ok(json) = task.json()
            && json["completed"] == true
        {
            panic!("shrink task ended before ktgt owner was seen: {json}");
        }
        false
    })
    .await;
    tokio::select! {
        () = net.wait_held(&id_a, HTTP_CALLS) => {}
        () = net.wait_held(&id_b, HTTP_CALLS) => {}
    }

    // Real SIGKILL on child process c.
    let _ = guard_c.0.kill();
    let _ = guard_c.0.wait();
    net.lift_all();

    wait_for(
        "surviving leader removes orphaned ktgt after SIGKILL",
        || async {
            a.cluster_core()
                .expect("core a")
                .state()
                .index_by_name("ktgt")
                .is_none()
        },
    )
    .await;
    stop(a).await;
    stop(b).await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn async_resize_refuses_immediately_with_503_when_v4_member_present() {
    let cluster = Cluster::start("resize-async-v4-refuse").await;
    cluster.create("a", "src_av4", 0).await;
    cluster.wait_in_sync("src_av4", 1).await;
    assert_eq!(
        cluster
            .http(
                "a",
                "PUT",
                "/src_av4/_settings",
                r#"{"index.blocks.write":true}"#
            )
            .await
            .status,
        200
    );
    let leader_name = ["a", "b", "c"]
        .into_iter()
        .find(|n| {
            let core = cluster.node(n).cluster_core().expect("core");
            core.leader_id().as_ref() == Some(&core.node_id)
        })
        .expect("leader");
    let old_id = quorix_common::NodeId::new("old-async-v4").expect("id");
    let old_node = quorix_common::ClusterNode {
        id: old_id.clone(),
        raft_id: quorix_common::ClusterNode::raft_id_for(&old_id),
        name: "old-async-v4".to_owned(),
        control_addr: "127.0.0.1:29996".to_owned(),
        data_addr: "127.0.0.1:29995".to_owned(),
        http_addr: "127.0.0.1:29994".to_owned(),
        roles: vec!["data".to_owned()],
        version: "1.1.1".to_owned(),
        attributes: std::collections::BTreeMap::new(),
        present: false,
        placement_version: quorix_common::HISTORY_PLACEMENT_VERSION,
        process_id: "old-a-1".to_owned(),
    };
    cluster
        .node(leader_name)
        .engine()
        .expect("engine")
        .metadata_store()
        .apply_delta_sync(quorix_common::ClusterStateDelta::NodeJoined { node: old_node })
        .expect("join absent v4 member");

    let res = cluster
        .http(
            "a",
            "POST",
            "/src_av4/_clone/dst_av4?wait_for_completion=false",
            "{}",
        )
        .await;
    assert_eq!(
        res.status, 503,
        "async resize must refuse with 503 before creating task: {}",
        res.body
    );
    assert!(
        res.body.contains("old-async-v4"),
        "expected lagging member name: {}",
        res.body
    );
    assert!(
        cluster
            .node("a")
            .cluster_core()
            .expect("core")
            .state()
            .index_by_name("dst_av4")
            .is_none()
    );
    cluster.shutdown().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn ism_shrink_does_not_write_block_source_while_v4_member_present() {
    let cluster = Cluster::start("resize-ism-v4").await;
    cluster.create("a", "src_ism", 0).await;
    cluster.wait_in_sync("src_ism", 1).await;
    let leader_name = ["a", "b", "c"]
        .into_iter()
        .find(|n| {
            let core = cluster.node(n).cluster_core().expect("core");
            core.leader_id().as_ref() == Some(&core.node_id)
        })
        .expect("leader");
    let old_id = quorix_common::NodeId::new("old-ism-v4").expect("id");
    let old_node = quorix_common::ClusterNode {
        id: old_id.clone(),
        raft_id: quorix_common::ClusterNode::raft_id_for(&old_id),
        name: "old-ism-v4".to_owned(),
        control_addr: "127.0.0.1:29993".to_owned(),
        data_addr: "127.0.0.1:29992".to_owned(),
        http_addr: "127.0.0.1:29991".to_owned(),
        roles: vec!["data".to_owned()],
        version: "1.1.1".to_owned(),
        attributes: std::collections::BTreeMap::new(),
        present: false,
        placement_version: quorix_common::HISTORY_PLACEMENT_VERSION,
        process_id: "old-i-1".to_owned(),
    };
    cluster
        .node(leader_name)
        .engine()
        .expect("engine")
        .metadata_store()
        .apply_delta_sync(quorix_common::ClusterStateDelta::NodeJoined { node: old_node })
        .expect("join v4");

    let policy = r#"{
        "policy": {
            "description": "shrink test",
            "default_state": "shrink_state",
            "states": [{
                "name": "shrink_state",
                "actions": [{
                    "retry": {"count": 1, "backoff": "constant", "delay": "1s"},
                    "shrink": {
                        "num_new_shards": 1,
                        "target_index_name_template": {"source": "{{ctx.index}}_shrunk"}
                    }
                }],
                "transitions": []
            }]
        }
    }"#;
    assert_eq!(
        cluster
            .http("a", "PUT", "/_plugins/_ism/policies/p_shrink", policy)
            .await
            .status,
        201
    );
    assert_eq!(
        cluster
            .http(
                "a",
                "POST",
                "/_plugins/_ism/add/src_ism",
                r#"{"policy_id":"p_shrink"}"#,
            )
            .await
            .status,
        200
    );
    let leader_eng = cluster.node(leader_name).engine().expect("eng");
    let now = quorix_common::QuorixClock::now_unix_ms(&quorix_common::SystemClock::new());
    // Run ISM rounds (10 min apart to clear the default 5 min job interval) until shrink
    // evaluates `attempt_move_shards_step` (condition_not_met).
    for step in 0..5 {
        quorix_http::job_runner::run_jobs_once(leader_eng, now + step * 600_000);
    }
    let explain = cluster
        .http("a", "GET", "/_plugins/_ism/explain/src_ism", "")
        .await
        .body;
    assert!(
        explain.contains("requires placement version [5]") || explain.contains("condition_not_met"),
        "expected ISM shrink to wait at placement version check: {explain}"
    );
    let src_meta = leader_eng.get_index_metadata("src_ism").expect("src_ism");
    assert_ne!(
        src_meta
            .settings
            .extra
            .get("index.blocks.write")
            .map(String::as_str),
        Some("true"),
        "ISM must NOT put index.blocks.write on source while placement version < 5"
    );
    cluster.shutdown().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn gone_v4_member_release_unblocks_after_index_deleted() {
    let dir = TempDir::new("resize-v4-release");
    let ports_a = Ports {
        control: crate::cluster_support::reserved_port(),
        data: crate::cluster_support::reserved_port(),
    };
    let ports_b = Ports {
        control: crate::cluster_support::reserved_port(),
        data: crate::cluster_support::reserved_port(),
    };
    let ports_c = Ports {
        control: crate::cluster_support::reserved_port(),
        data: crate::cluster_support::reserved_port(),
    };
    let seed_a = format!("127.0.0.1:{}", ports_a.control);
    let seed_b = format!("127.0.0.1:{}", ports_b.control);
    let mut cfg_a = config_with_roles("a", &dir, vec![seed_b.clone()], ports_a, &[]);
    cfg_a.node_left_delay = Duration::from_millis(200);
    let mut cfg_b = config_with_roles("b", &dir, vec![seed_a.clone()], ports_b, &[]);
    cfg_b.node_left_delay = Duration::from_millis(200);
    let mut cfg_c = config_with_roles("c", &dir, vec![seed_a.clone()], ports_c, &[]);
    cfg_c.node_left_delay = Duration::from_millis(200);

    let a = QuorixNode::start(cfg_a).await.expect("start a");
    let b = QuorixNode::start(cfg_b).await.expect("start b");
    let c = QuorixNode::start(cfg_c).await.expect("start c");
    wait_cluster_ready(&[&a, &b, &c]).await;

    // Create `only_c` placed strictly on `c`, and `healthy` on `a`/`b`.
    assert_eq!(
        http_request(
            addr(&a),
            "PUT",
            "/only_c",
            r#"{"settings":{"number_of_shards":1,"number_of_replicas":0,"index.routing.allocation.include._name":"c"}}"#,
        )
        .await
        .status,
        200
    );
    assert_eq!(
        http_request(
            addr(&a),
            "PUT",
            "/healthy",
            r#"{"settings":{"number_of_shards":1,"number_of_replicas":0,"index.routing.allocation.exclude._name":"c","index.blocks.write":true}}"#,
        )
        .await
        .status,
        200
    );
    wait_for("only_c in sync on c", || async {
        let id_c = c.cluster_core().expect("c").node_id.clone();
        a.cluster_core()
            .expect("a")
            .state()
            .index_by_name("only_c")
            .is_some_and(|m| m.allocation.in_sync.contains(&id_c))
    })
    .await;
    let id_c = c.cluster_core().expect("c").node_id.clone();
    let old_c = quorix_common::ClusterNode {
        placement_version: quorix_common::HISTORY_PLACEMENT_VERSION,
        present: false,
        ..c.cluster_core().expect("c").describe()
    };
    stop(c).await;
    // Wait until `c` is absent and mark it as v4 (simulating a permanently gone 1.1.1 node).
    wait_for("c marked absent", || async {
        a.cluster_core()
            .expect("a")
            .state()
            .nodes
            .get(&id_c)
            .is_some_and(|n| !n.present)
    })
    .await;
    let leader_node = if a.cluster_core().expect("a").is_leader() {
        &a
    } else {
        &b
    };
    leader_node
        .engine()
        .expect("eng")
        .metadata_store()
        .apply_delta_sync(quorix_common::ClusterStateDelta::NodeJoined { node: old_c })
        .expect("set c to v4");
    // Wait until leader has attempted and been blocked from releasing `c`.
    assert_eq!(
        http_request(addr(&a), "POST", "/healthy/_clone/healthy_try1", "{}")
            .await
            .status,
        503
    );
    // Wait for the leader to actually attempt and be refused releasing `c`.
    wait_for("leader release of c blocked", || async {
        leader_node
            .cluster_core()
            .expect("leader")
            .release_blocked_count
            .load(std::sync::atomic::Ordering::Acquire)
            >= 1
    })
    .await;
    assert!(
        leader_node
            .cluster_core()
            .expect("leader")
            .state()
            .nodes
            .contains_key(&id_c),
        "c must still be blocked while only_c exists"
    );

    // Follow deploy/README.md: delete the index whose sole copy sat on `c`.
    assert_eq!(
        http_request(addr(&a), "DELETE", "/only_c", "").await.status,
        200
    );
    // Same leader must re-evaluate release eligibility and forget `c`.
    wait_for(
        "gone v4 member c released after deleting only_c",
        || async {
            !leader_node
                .cluster_core()
                .expect("leader")
                .state()
                .nodes
                .contains_key(&id_c)
        },
    )
    .await;
    let ok = http_request(addr(&a), "POST", "/healthy/_clone/healthy_clone", "{}").await;
    assert_eq!(
        ok.status, 200,
        "resize of healthy index must work after deleting blocking index: {}",
        ok.body
    );
    stop(a).await;
    stop(b).await;
}

async fn wait_task_batch_waiting(
    cluster: &Cluster,
    via: &str,
    task_id: &str,
    expected_batches: u64,
) -> Value {
    let deadline = tokio::time::Instant::now() + std::time::Duration::from_secs(15);
    loop {
        let st = cluster
            .http(via, "GET", &format!("/_tasks/{task_id}"), "")
            .await;
        assert_eq!(st.status, 200, "task status: {}", st.body);
        let v: Value = st.json().expect("json");
        if v["completed"].as_bool() == Some(true) {
            panic!("task finished before pausing at batch {expected_batches}: {v}");
        }
        let batches = v["task"]["status"]["batches"].as_u64().unwrap_or(0);
        let until = v["task"]["status"]["throttled_until_millis"]
            .as_u64()
            .unwrap_or(0);
        if batches >= expected_batches && until > 0 {
            return v;
        }
        assert!(
            tokio::time::Instant::now() < deadline,
            "timed out waiting for batch {expected_batches} throttle wait: {v}"
        );
        tokio::time::sleep(std::time::Duration::from_millis(20)).await;
    }
}

async fn wait_task_done(cluster: &Cluster, via: &str, task_id: &str) -> Value {
    let deadline = tokio::time::Instant::now() + std::time::Duration::from_secs(30);
    loop {
        let st = cluster
            .http(via, "GET", &format!("/_tasks/{task_id}"), "")
            .await;
        assert_eq!(st.status, 200, "task final status: {}", st.body);
        let v: Value = st.json().expect("json");
        if v["completed"].as_bool() == Some(true) {
            return v;
        }
        assert!(
            tokio::time::Instant::now() < deadline,
            "timed out waiting for task completion: {v}"
        );
        tokio::time::sleep(std::time::Duration::from_millis(25)).await;
    }
}

async fn seed_numbered_docs(cluster: &Cluster, via: &str, index: &str, count: usize) {
    let mut bulk = String::new();
    for i in 0..count {
        bulk.push_str(&format!(
            r#"{{"index":{{"_index":"{index}","_id":"d{i}"}}}}
{{"n":1,"idx":{i}}}
"#
        ));
    }
    let r = cluster
        .http(via, "POST", "/_bulk?refresh=true", &bulk)
        .await;
    assert_eq!(r.status, 200, "seed bulk: {}", r.body);
    let v: Value = r.json().expect("json");
    assert_eq!(v["errors"], false, "seed bulk errors: {v}");
}

async fn wait_node_dropped_copy(cluster: &Cluster, node: &str, index: &str) {
    let nid = cluster.id(node);
    wait_for(&format!("{node} dropped copy of {index}"), || async {
        cluster.allocation(node, index).is_some_and(|(_, alloc)| {
            alloc.primary.as_ref() != Some(&nid)
                && !alloc.in_sync.contains(&nid)
                && !alloc.recovering.contains(&nid)
        })
    })
    .await;
}

async fn wait_replica_node(cluster: &Cluster, index: &str) -> (&'static str, &'static str) {
    let primary = cluster.wait_in_sync(index, 2).await;
    let (_, alloc) = cluster.allocation(primary, index).expect("alloc");
    let primary_id = cluster.id(primary);
    let replica = alloc
        .in_sync
        .iter()
        .find(|id| **id != primary_id)
        .map(|id| cluster.name_of(id))
        .expect("replica");
    (primary, replica)
}

async fn reroute_move(cluster: &Cluster, via: &str, index: &str, from: &str, to: &str) {
    let body = format!(
        r#"{{"commands":[{{"move":{{"index":"{index}","shard":0,"from_node":"{from}","to_node":"{to}"}}}}]}}"#
    );
    let r = cluster.http(via, "POST", "/_cluster/reroute", &body).await;
    assert_eq!(r.status, 200, "reroute {index} {from}->{to}: {}", r.body);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn update_by_query_completes_when_copy_moves_or_replica_drops() {
    let cluster = Cluster::start("bq-move-ubq").await;
    let mut failures = Vec::new();

    // Case 1: sole copy moves away mid-task, plus one concurrent update to verify conflict count.
    let src = "ubq_move";
    cluster.create("a", src, 0).await;
    let from = cluster.wait_in_sync(src, 1).await;
    let to = ["a", "b", "c"]
        .into_iter()
        .find(|n| *n != from)
        .expect("other node");
    seed_numbered_docs(&cluster, from, src, 6).await;

    let start = cluster
        .http(
            from,
            "POST",
            &format!(
                "/{src}/_update_by_query?wait_for_completion=false&scroll_size=2&requests_per_second=0.001&conflicts=proceed&refresh=true"
            ),
            r#"{"script":{"source":"ctx._source.n += 1","lang":"painless"}}"#,
        )
        .await;
    assert_eq!(start.status, 200, "ubq move start: {}", start.body);
    let task_id = start.json().expect("json")["task"]
        .as_str()
        .expect("task")
        .to_owned();
    wait_task_batch_waiting(&cluster, from, &task_id, 1).await;

    reroute_move(&cluster, to, src, from, to).await;
    wait_node_dropped_copy(&cluster, from, src).await;
    cluster.wait_in_sync(src, 1).await;

    // Pick one doc not yet touched by batch 1 and modify it externally to provoke a version conflict.
    let mut untouched = None;
    for i in 0..6 {
        let id = format!("d{i}");
        let r = cluster
            .http(to, "GET", &format!("/{src}/_doc/{id}"), "")
            .await;
        assert_eq!(r.status, 200, "{id}: {}", r.body);
        if r.json().expect("json")["_source"]["n"].as_u64() == Some(1) {
            untouched = Some(id);
            break;
        }
    }
    let conflict_id = untouched.expect("at least one untouched doc after batch 1");
    let ext = cluster
        .http(
            to,
            "PUT",
            &format!("/{src}/_doc/{conflict_id}?refresh=true"),
            r#"{"n":100,"idx":99}"#,
        )
        .await;
    assert_eq!(ext.status, 200, "external update: {}", ext.body);

    let rt = cluster
        .http(
            from,
            "POST",
            &format!("/_update_by_query/{task_id}/_rethrottle?requests_per_second=-1"),
            "",
        )
        .await;
    assert_eq!(rt.status, 200, "rethrottle: {}", rt.body);
    let done = wait_task_done(&cluster, from, &task_id).await;
    if done.get("error").is_some()
        || done["response"]["failures"] != json!([])
        || done["response"]["updated"].as_u64() != Some(5)
        || done["response"]["version_conflicts"].as_u64() != Some(1)
        || done["response"]["batches"].as_u64() != Some(3)
    {
        failures.push(format!("ubq move: {done}"));
    } else {
        for i in 0..6 {
            let id = format!("d{i}");
            let r = cluster
                .http(to, "GET", &format!("/{src}/_doc/{id}"), "")
                .await;
            let got = r.json().expect("json")["_source"]["n"].as_u64();
            let want = if id == conflict_id { 100 } else { 2 };
            if got != Some(want) {
                failures.push(format!("ubq move doc {id}: want n={want}, got {got:?}"));
            }
        }
    }

    // Case 2: started on replica node, replica removed mid-task.
    let rsrc = "ubq_rep";
    cluster.create("a", rsrc, 1).await;
    let (primary, replica) = wait_replica_node(&cluster, rsrc).await;
    seed_numbered_docs(&cluster, primary, rsrc, 6).await;

    let start = cluster
        .http(
            replica,
            "POST",
            &format!(
                "/{rsrc}/_update_by_query?wait_for_completion=false&scroll_size=2&requests_per_second=0.001&refresh=true"
            ),
            r#"{"script":{"source":"ctx._source.n += 1","lang":"painless"}}"#,
        )
        .await;
    if start.status != 200 {
        failures.push(format!(
            "ubq replica start {}: {}",
            start.status, start.body
        ));
    } else {
        let task_id = start.json().expect("json")["task"]
            .as_str()
            .expect("task")
            .to_owned();
        wait_task_batch_waiting(&cluster, replica, &task_id, 1).await;
        let shrink_rep = cluster
            .http(
                primary,
                "PUT",
                &format!("/{rsrc}/_settings"),
                &json!({
                    "index.number_of_replicas": 0,
                    "index.routing.allocation.include._name": primary,
                })
                .to_string(),
            )
            .await;
        assert_eq!(shrink_rep.status, 200, "{}", shrink_rep.body);
        wait_node_dropped_copy(&cluster, replica, rsrc).await;
        let rt = cluster
            .http(
                replica,
                "POST",
                &format!("/_update_by_query/{task_id}/_rethrottle?requests_per_second=-1"),
                "",
            )
            .await;
        assert_eq!(rt.status, 200, "rethrottle: {}", rt.body);
        let done = wait_task_done(&cluster, replica, &task_id).await;
        if done.get("error").is_some()
            || done["response"]["failures"] != json!([])
            || done["response"]["updated"].as_u64() != Some(6)
            || done["response"]["batches"].as_u64() != Some(3)
        {
            failures.push(format!("ubq replica: {done}"));
        } else {
            for i in 0..6 {
                let id = format!("d{i}");
                let r = cluster
                    .http(primary, "GET", &format!("/{rsrc}/_doc/{id}"), "")
                    .await;
                let got = r.json().expect("json")["_source"]["n"].as_u64();
                if got != Some(2) {
                    failures.push(format!("ubq replica doc {id}: want n=2, got {got:?}"));
                }
            }
        }
    }

    cluster.shutdown().await;
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn delete_by_query_completes_when_copy_moves_or_replica_drops() {
    let cluster = Cluster::start("bq-move-dbq").await;
    let mut failures = Vec::new();

    // Case 1: sole copy moves away mid-task.
    let src = "dbq_move";
    cluster.create("a", src, 0).await;
    let from = cluster.wait_in_sync(src, 1).await;
    let to = ["a", "b", "c"]
        .into_iter()
        .find(|n| *n != from)
        .expect("other node");
    seed_numbered_docs(&cluster, from, src, 6).await;

    let start = cluster
        .http(
            from,
            "POST",
            &format!(
                "/{src}/_delete_by_query?wait_for_completion=false&scroll_size=2&requests_per_second=0.001&refresh=true"
            ),
            r#"{"query":{"match_all":{}}}"#,
        )
        .await;
    assert_eq!(start.status, 200, "dbq move start: {}", start.body);
    let task_id = start.json().expect("json")["task"]
        .as_str()
        .expect("task")
        .to_owned();
    wait_task_batch_waiting(&cluster, from, &task_id, 1).await;

    reroute_move(&cluster, to, src, from, to).await;
    wait_node_dropped_copy(&cluster, from, src).await;
    cluster.wait_in_sync(src, 1).await;

    let rt = cluster
        .http(
            from,
            "POST",
            &format!("/_delete_by_query/{task_id}/_rethrottle?requests_per_second=-1"),
            "",
        )
        .await;
    assert_eq!(rt.status, 200, "rethrottle: {}", rt.body);
    let done = wait_task_done(&cluster, from, &task_id).await;
    let cnt = cluster
        .http(to, "GET", &format!("/{src}/_count"), "")
        .await
        .json()
        .expect("json")["count"]
        .as_u64();
    if done.get("error").is_some()
        || done["response"]["failures"] != json!([])
        || done["response"]["deleted"].as_u64() != Some(6)
        || done["response"]["batches"].as_u64() != Some(3)
        || cnt != Some(0)
    {
        failures.push(format!("dbq move (count={cnt:?}): {done}"));
    }

    // Case 2: started on replica node, replica removed mid-task.
    let rsrc = "dbq_rep";
    cluster.create("a", rsrc, 1).await;
    let (primary, replica) = wait_replica_node(&cluster, rsrc).await;
    seed_numbered_docs(&cluster, primary, rsrc, 6).await;

    let start = cluster
        .http(
            replica,
            "POST",
            &format!(
                "/{rsrc}/_delete_by_query?wait_for_completion=false&scroll_size=2&requests_per_second=0.001&refresh=true"
            ),
            r#"{"query":{"match_all":{}}}"#,
        )
        .await;
    if start.status != 200 {
        failures.push(format!(
            "dbq replica start {}: {}",
            start.status, start.body
        ));
    } else {
        let task_id = start.json().expect("json")["task"]
            .as_str()
            .expect("task")
            .to_owned();
        wait_task_batch_waiting(&cluster, replica, &task_id, 1).await;
        let shrink_rep = cluster
            .http(
                primary,
                "PUT",
                &format!("/{rsrc}/_settings"),
                &json!({
                    "index.number_of_replicas": 0,
                    "index.routing.allocation.include._name": primary,
                })
                .to_string(),
            )
            .await;
        assert_eq!(shrink_rep.status, 200, "{}", shrink_rep.body);
        wait_node_dropped_copy(&cluster, replica, rsrc).await;
        let rt = cluster
            .http(
                replica,
                "POST",
                &format!("/_delete_by_query/{task_id}/_rethrottle?requests_per_second=-1"),
                "",
            )
            .await;
        assert_eq!(rt.status, 200, "rethrottle: {}", rt.body);
        let done = wait_task_done(&cluster, replica, &task_id).await;
        let cnt = cluster
            .http(primary, "GET", &format!("/{rsrc}/_count"), "")
            .await
            .json()
            .expect("json")["count"]
            .as_u64();
        if done.get("error").is_some()
            || done["response"]["failures"] != json!([])
            || done["response"]["deleted"].as_u64() != Some(6)
            || done["response"]["batches"].as_u64() != Some(3)
            || cnt != Some(0)
        {
            failures.push(format!("dbq replica (count={cnt:?}): {done}"));
        }
    }

    cluster.shutdown().await;
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn reindex_completes_when_copy_moves_or_replica_drops() {
    let cluster = Cluster::start("bq-move-ri").await;
    let mut failures = Vec::new();

    // Case 1: sole copies of src and dst move away mid-task.
    let src = "ri_move_src";
    let dst = "ri_move_dst";
    let from = "b";
    let to = "c";
    for idx in [src, dst] {
        let create = json!({
            "settings": {
                "number_of_shards": 1,
                "number_of_replicas": 0,
                "index.routing.allocation.include._name": from,
            }
        });
        let r = cluster
            .http(from, "PUT", &format!("/{idx}"), &create.to_string())
            .await;
        assert_eq!(r.status, 200, "create {idx}: {}", r.body);
        cluster.wait_in_sync(idx, 1).await;
    }
    seed_numbered_docs(&cluster, from, src, 6).await;

    let body = json!({
        "source": {"index": src, "size": 2},
        "dest": {"index": dst}
    });
    let start = cluster
        .http(
            from,
            "POST",
            "/_reindex?wait_for_completion=false&requests_per_second=0.001&refresh=true",
            &body.to_string(),
        )
        .await;
    assert_eq!(start.status, 200, "reindex move start: {}", start.body);
    let task_id = start.json().expect("json")["task"]
        .as_str()
        .expect("task")
        .to_owned();
    wait_task_batch_waiting(&cluster, from, &task_id, 1).await;

    for idx in [src, dst] {
        let r = cluster
            .http(
                to,
                "PUT",
                &format!("/{idx}/_settings"),
                &json!({"index.routing.allocation.include._name": to}).to_string(),
            )
            .await;
        assert_eq!(r.status, 200, "move include {idx}: {}", r.body);
        wait_node_dropped_copy(&cluster, from, idx).await;
        cluster.wait_in_sync(idx, 1).await;
    }

    let rt = cluster
        .http(
            from,
            "POST",
            &format!("/_reindex/{task_id}/_rethrottle?requests_per_second=-1"),
            "",
        )
        .await;
    assert_eq!(rt.status, 200, "rethrottle: {}", rt.body);
    let done = wait_task_done(&cluster, from, &task_id).await;
    let cnt = cluster
        .http(to, "GET", &format!("/{dst}/_count"), "")
        .await
        .json()
        .expect("json")["count"]
        .as_u64();
    if done.get("error").is_some()
        || done["response"]["failures"] != json!([])
        || done["response"]["created"].as_u64() != Some(6)
        || done["response"]["batches"].as_u64() != Some(3)
        || cnt != Some(6)
    {
        failures.push(format!("reindex move (count={cnt:?}): {done}"));
    }

    // Case 2: started on replica node of src (and dst), replicas removed mid-task.
    let rsrc = "ri_rep_src";
    let rdst = "ri_rep_dst";
    cluster.create("a", rsrc, 1).await;
    let (primary, replica) = wait_replica_node(&cluster, rsrc).await;
    let create_rdst = json!({
        "settings": {
            "number_of_shards": 1,
            "number_of_replicas": 0,
            "index.routing.allocation.include._name": primary,
        }
    });
    let r = cluster
        .http(
            primary,
            "PUT",
            &format!("/{rdst}"),
            &create_rdst.to_string(),
        )
        .await;
    assert_eq!(r.status, 200, "create rdst: {}", r.body);
    cluster.wait_in_sync(rdst, 1).await;
    let r = cluster
        .http(
            primary,
            "PUT",
            &format!("/{rdst}/_settings"),
            &json!({
                "index.routing.allocation.include._name": format!("{primary},{replica}"),
                "index.number_of_replicas": 1,
            })
            .to_string(),
        )
        .await;
    assert_eq!(r.status, 200, "add replica rdst: {}", r.body);
    cluster.wait_in_sync(rdst, 2).await;
    seed_numbered_docs(&cluster, primary, rsrc, 6).await;

    let body = json!({
        "source": {"index": rsrc, "size": 2},
        "dest": {"index": rdst}
    });
    let start = cluster
        .http(
            replica,
            "POST",
            "/_reindex?wait_for_completion=false&requests_per_second=0.001&refresh=true",
            &body.to_string(),
        )
        .await;
    if start.status != 200 {
        failures.push(format!(
            "reindex replica start {}: {}",
            start.status, start.body
        ));
    } else {
        let task_id = start.json().expect("json")["task"]
            .as_str()
            .expect("task")
            .to_owned();
        wait_task_batch_waiting(&cluster, replica, &task_id, 1).await;
        for idx in [rsrc, rdst] {
            let r = cluster
                .http(
                    primary,
                    "PUT",
                    &format!("/{idx}/_settings"),
                    &json!({
                        "index.number_of_replicas": 0,
                        "index.routing.allocation.include._name": primary,
                    })
                    .to_string(),
                )
                .await;
            assert_eq!(r.status, 200, "drop replica {idx}: {}", r.body);
            wait_node_dropped_copy(&cluster, replica, idx).await;
        }
        let rt = cluster
            .http(
                replica,
                "POST",
                &format!("/_reindex/{task_id}/_rethrottle?requests_per_second=-1"),
                "",
            )
            .await;
        assert_eq!(rt.status, 200, "rethrottle: {}", rt.body);
        let done = wait_task_done(&cluster, replica, &task_id).await;
        let cnt = cluster
            .http(primary, "GET", &format!("/{rdst}/_count"), "")
            .await
            .json()
            .expect("json")["count"]
            .as_u64();
        if done.get("error").is_some()
            || done["response"]["failures"] != json!([])
            || done["response"]["created"].as_u64() != Some(6)
            || done["response"]["batches"].as_u64() != Some(3)
            || cnt != Some(6)
        {
            failures.push(format!("reindex replica (count={cnt:?}): {done}"));
        }
    }

    cluster.shutdown().await;
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn fresh_cluster_starts_at_placement_version_1_and_honors_include_immediately() {
    let dir = TempDir::new("any-node-pv1");
    let (a, b, c) = start_cluster(&dir).await;
    let nodes = [&a, &b, &c];
    wait_cluster_ready(&nodes).await;
    let named = [("a", &a), ("b", &b), ("c", &c)];
    let (holder_name, leader_idx, holder_idx, other_idx) = node_roles_by_name(&named);

    for node in nodes {
        let state = node.cluster_core().expect("core").state();
        assert!(
            state.placement_version >= quorix_common::PLACEMENT_VERSION,
            "fresh cluster must start at placement_version >= 1, got {}",
            state.placement_version
        );
        for member in state.nodes.values() {
            assert!(
                !member.process_id.is_empty(),
                "member {} must keep non-empty process_id",
                member.name
            );
        }
    }

    let create = format!(
        r#"{{"settings":{{"number_of_shards":1,"number_of_replicas":0,"index.routing.allocation.include._name":"{holder_name}"}}}}"#
    );
    let r = http_request(addr(nodes[leader_idx]), "PUT", "/pv1_idx", &create).await;
    assert_eq!(r.status, 200, "create: {}", r.body);
    wait_green(nodes[leader_idx], "pv1_idx").await;
    wait_index_seen_on_all(&nodes, "pv1_idx").await;
    let put = http_request(
        addr(nodes[other_idx]),
        "PUT",
        "/pv1_idx/_doc/1",
        r#"{"ok":true}"#,
    )
    .await;
    assert_eq!(put.status, 201, "put: {}", put.body);
    let (_, alloc) = nodes[holder_idx]
        .cluster_core()
        .expect("core")
        .state()
        .index_by_name("pv1_idx")
        .map(|m| (m.uuid, m.allocation.clone()))
        .expect("alloc");
    assert_eq!(
        alloc.primary.as_ref(),
        Some(&nodes[holder_idx].cluster_core().expect("core").node_id)
    );
    assert_eq!(
        alloc.primary_term, 1,
        "no spurious term bump on fresh cluster"
    );

    stop(a).await;
    stop(b).await;
    stop(c).await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn index_creation_waits_for_placement_version_1_during_founding() {
    use quorix_cli::cluster::discovery::{PLACEMENT_V1_HOLD, PlacementV1Hold};
    use std::sync::atomic::AtomicBool;

    struct ResetHold(Option<tokio::sync::watch::Sender<bool>>);
    impl Drop for ResetHold {
        fn drop(&mut self) {
            if let Some(tx) = self.0.take() {
                let _ = tx.send(true);
            }
            *PLACEMENT_V1_HOLD.lock().unwrap_or_else(|p| p.into_inner()) = None;
        }
    }

    let (entered_tx, mut entered_rx) = tokio::sync::watch::channel(false);
    let (release_tx, release_rx) = tokio::sync::watch::channel(false);
    let (waiters_tx, mut waiters_rx) = tokio::sync::watch::channel(0usize);
    *PLACEMENT_V1_HOLD.lock().unwrap_or_else(|p| p.into_inner()) = Some(PlacementV1Hold {
        entered: entered_tx,
        release: release_rx,
        waiters: waiters_tx,
        fail_once: Arc::new(AtomicBool::new(false)),
    });
    let mut hold_guard = ResetHold(Some(release_tx));

    let dir = TempDir::new("any-node-pv1-hold");
    let (a, b, c) = start_cluster(&dir).await;
    let nodes = [&a, &b, &c];

    tokio::time::timeout(Duration::from_secs(30), entered_rx.wait_for(|v| *v))
        .await
        .expect("founder should reach SetPlacementVersion(1)")
        .expect("entered watch open");

    let core_a = a.cluster_core().expect("core a");
    assert_eq!(
        core_a.state().placement_version,
        0,
        "placement_version must still be 0 while held"
    );
    assert!(core_a.state().indices.is_empty());

    let addr_a = addr(&a);
    let addr_b = addr(&b);
    let direct_a = tokio::spawn(async move {
        http_request(
            addr_a,
            "PUT",
            "/held_direct",
            r#"{"settings":{"number_of_shards":1,"number_of_replicas":1}}"#,
        )
        .await
    });
    let auto_a = tokio::spawn(async move {
        http_request(addr_a, "PUT", "/held_auto/_doc/1", r#"{"ok":true}"#).await
    });
    let from_b = tokio::spawn(async move {
        http_request(
            addr_b,
            "PUT",
            "/held_from_b",
            r#"{"settings":{"number_of_shards":1,"number_of_replicas":1}}"#,
        )
        .await
    });

    // Wait deterministically until all three create requests have entered wait_for_placement_v1.
    tokio::time::timeout(Duration::from_secs(30), waiters_rx.wait_for(|n| *n >= 3))
        .await
        .expect("all three create requests must reach wait_for_placement_v1")
        .expect("waiters watch open");
    assert!(
        core_a.state().indices.is_empty(),
        "no index may be committed at placement version 0"
    );
    assert!(!direct_a.is_finished(), "held_direct must stay waiting");
    assert!(!auto_a.is_finished(), "held_auto must stay waiting");
    assert!(!from_b.is_finished(), "held_from_b must stay waiting");

    // Release SetPlacementVersion(1) and wait for every creation to finish.
    if let Some(tx) = hold_guard.0.take() {
        let _ = tx.send(true);
    }
    *PLACEMENT_V1_HOLD.lock().unwrap_or_else(|p| p.into_inner()) = None;

    let r_direct = direct_a.await.expect("join direct_a");
    let r_auto = auto_a.await.expect("join auto_a");
    let r_b = from_b.await.expect("join from_b");
    assert_eq!(r_direct.status, 200, "direct_a: {}", r_direct.body);
    assert_eq!(r_auto.status, 201, "auto_a: {}", r_auto.body);
    assert_eq!(r_b.status, 200, "from_b: {}", r_b.body);

    wait_cluster_ready(&nodes).await;
    for node in nodes {
        let state = node.cluster_core().expect("core").state();
        assert!(state.placement_version >= quorix_common::PLACEMENT_VERSION);
        for member in state.nodes.values() {
            assert!(
                !member.process_id.is_empty(),
                "empty pid for {}",
                member.name
            );
        }
    }
    for name in ["held_direct", "held_auto", "held_from_b"] {
        wait_green(&a, name).await;
        wait_index_seen_on_all(&nodes, name).await;
        let put = http_request(
            addr(&c),
            "PUT",
            &format!("/{name}/_doc/w1"),
            r#"{"written":true}"#,
        )
        .await;
        assert_eq!(put.status, 201, "{name} write: {}", put.body);
    }

    stop(a).await;
    stop(b).await;
    stop(c).await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn single_node_takeover_retries_failed_placement_v1_before_adopting() {
    use quorix_cli::cluster::discovery::{PLACEMENT_V1_HOLD, PlacementV1Hold};
    use std::sync::atomic::{AtomicBool, Ordering};

    struct ResetHold;
    impl Drop for ResetHold {
        fn drop(&mut self) {
            *PLACEMENT_V1_HOLD.lock().unwrap_or_else(|p| p.into_inner()) = None;
        }
    }

    let dir = TempDir::new("any-node-takeover-v1-retry");
    let mut solo_cfg =
        crate::cluster_support::config_with("a", &dir, Vec::new(), Ports::default(), &[], false);
    solo_cfg.initial_cluster_manager_nodes.clear();
    let solo = QuorixNode::start(solo_cfg).await.expect("start solo");
    let create = http_request(
        addr(&solo),
        "PUT",
        "/solo_idx",
        r#"{"settings":{"number_of_shards":1,"number_of_replicas":0}}"#,
    )
    .await;
    assert_eq!(create.status, 200, "solo create: {}", create.body);
    let r = http_request(addr(&solo), "PUT", "/solo_idx/_doc/1", r#"{"kept":true}"#).await;
    assert_eq!(r.status, 201, "solo write: {}", r.body);
    stop(solo).await;

    let fail_once = Arc::new(AtomicBool::new(true));
    let (entered_tx, _entered_rx) = tokio::sync::watch::channel(false);
    let (_release_tx, release_rx) = tokio::sync::watch::channel(true);
    let (waiters_tx, _waiters_rx) = tokio::sync::watch::channel(0usize);
    *PLACEMENT_V1_HOLD.lock().unwrap_or_else(|p| p.into_inner()) = Some(PlacementV1Hold {
        entered: entered_tx,
        release: release_rx,
        waiters: waiters_tx,
        fail_once: Arc::clone(&fail_once),
    });
    let _guard = ResetHold;

    let mut cluster_cfg =
        crate::cluster_support::config_with("a", &dir, Vec::new(), Ports::default(), &[], false);
    cluster_cfg.initial_cluster_manager_nodes = vec!["a".to_owned()];
    let node = QuorixNode::start(cluster_cfg)
        .await
        .expect("start cluster founder");
    let core = node.cluster_core().expect("core");
    wait_for("takeover completed after placement v1 retry", || async {
        let state = core.state();
        state.placement_version >= quorix_common::PLACEMENT_VERSION
            && state.index_by_name("solo_idx").is_some()
            && !quorix_cli::cluster::takeover::has_untaken_metadata(&core.state_dir)
    })
    .await;
    assert!(
        !fail_once.load(Ordering::Acquire),
        "injected failure must have triggered and been retried"
    );
    let state = core.state();
    for member in state.nodes.values() {
        assert!(
            !member.process_id.is_empty(),
            "empty pid for {}",
            member.name
        );
    }
    wait_green(&node, "solo_idx").await;
    // `wait_green` checks cluster state; wait until the restarted node's local shard finishes
    // opening after takeover before reading the document.
    wait_for("solo_idx readable after takeover", || async {
        let doc = http_request(addr(&node), "GET", "/solo_idx/_doc/1", "").await;
        doc.status == 200 && doc.json().is_ok_and(|v| v["_source"]["kept"] == true)
    })
    .await;

    stop(node).await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn health_waits_while_restarted_primary_files_are_opening() {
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

    let dir = TempDir::new("any-node-health-open");
    let mut solo_cfg =
        crate::cluster_support::config_with("a", &dir, Vec::new(), Ports::default(), &[], false);
    solo_cfg.initial_cluster_manager_nodes.clear();
    let solo = QuorixNode::start(solo_cfg).await.expect("start solo");
    let r = http_request(
        addr(&solo),
        "PUT",
        "/open_idx",
        r#"{"settings":{"number_of_shards":1,"number_of_replicas":0}}"#,
    )
    .await;
    assert_eq!(r.status, 200, "create solo open_idx: {}", r.body);
    let r = http_request(addr(&solo), "PUT", "/open_idx/_doc/1", r#"{"kept":true}"#).await;
    assert_eq!(r.status, 201, "put solo doc: {}", r.body);
    let open_uuid = solo
        .engine()
        .expect("solo engine")
        .metadata_store()
        .current_state()
        .index_by_name("open_idx")
        .expect("open_idx")
        .uuid;
    stop(solo).await;

    let (entered_tx, mut entered_rx) = tokio::sync::watch::channel(false);
    let release = Arc::new((std::sync::Mutex::new(false), std::sync::Condvar::new()));
    *SHARD_OPEN_HOLD.lock().unwrap_or_else(|p| p.into_inner()) = Some(ShardOpenHold {
        index_uuid: open_uuid,
        entered: entered_tx,
        release: Arc::clone(&release),
    });
    let mut hold_guard = ResetHold(Some(Arc::clone(&release)));

    let a_cfg =
        crate::cluster_support::config_with("a", &dir, Vec::new(), Ports::default(), &[], false);
    let a = QuorixNode::start(a_cfg).await.expect("start a");
    let seed = seed_of(&a);
    let b_cfg = crate::cluster_support::config_with(
        "b",
        &dir,
        vec![seed.clone()],
        Ports::default(),
        &[],
        false,
    );
    let c_cfg =
        crate::cluster_support::config_with("c", &dir, vec![seed], Ports::default(), &[], false);
    let b = QuorixNode::start(b_cfg).await.expect("start b");
    let c = QuorixNode::start(c_cfg).await.expect("start c");
    let nodes = [&a, &b, &c];

    tokio::time::timeout(Duration::from_secs(30), entered_rx.wait_for(|v| *v))
        .await
        .expect("founder must pause before opening open_idx from disk")
        .expect("entered watch open");
    wait_cluster_ready(&nodes).await;

    // Every node must report open_idx red + INITIALIZING while open_idx files are still opening.
    wait_for("all nodes report open_idx red and initializing", || async {
        let mut all_ok = true;
        for node in nodes {
            let h = http_request(addr(node), "GET", "/_cluster/health/open_idx", "").await;
            let s = http_request(addr(node), "GET", "/_cat/shards/open_idx?format=json", "").await;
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
                all_ok = false;
            }
        }
        all_ok
    })
    .await;

    let (hw_tx, mut hw_rx) = tokio::sync::watch::channel(0usize);
    *quorix_http::cluster_service::HEALTH_WAITERS
        .lock()
        .unwrap_or_else(|p| p.into_inner()) = Some(hw_tx);
    struct ResetHealthWaiters;
    impl Drop for ResetHealthWaiters {
        fn drop(&mut self) {
            *quorix_http::cluster_service::HEALTH_WAITERS
                .lock()
                .unwrap_or_else(|p| p.into_inner()) = None;
        }
    }
    let _hw_guard = ResetHealthWaiters;

    let addr_a = addr(&a);
    let addr_b = addr(&b);
    let addr_c = addr(&c);
    let wa = tokio::spawn(async move {
        http_request(
            addr_a,
            "GET",
            "/_cluster/health/open_idx?wait_for_status=green&timeout=15s",
            "",
        )
        .await
    });
    let wb = tokio::spawn(async move {
        http_request(
            addr_b,
            "GET",
            "/_cluster/health/open_idx?wait_for_status=green&timeout=15s",
            "",
        )
        .await
    });
    let wc = tokio::spawn(async move {
        http_request(
            addr_c,
            "GET",
            "/_cluster/health/open_idx?wait_for_status=green&timeout=15s",
            "",
        )
        .await
    });

    // Wait deterministically until all three health requests have entered the wait loop.
    tokio::time::timeout(Duration::from_secs(15), hw_rx.wait_for(|n| *n >= 3))
        .await
        .expect("all three health requests must enter wait_for_change")
        .expect("health waiters watch open");
    assert!(!wa.is_finished(), "health wait on a must still be waiting");
    assert!(!wb.is_finished(), "health wait on b must still be waiting");
    assert!(!wc.is_finished(), "health wait on c must still be waiting");

    if let Some(rel) = hold_guard.0.take() {
        let (lock, cv) = &*rel;
        *lock.lock().unwrap_or_else(|p| p.into_inner()) = true;
        cv.notify_all();
    }
    *SHARD_OPEN_HOLD.lock().unwrap_or_else(|p| p.into_inner()) = None;

    for (name, res) in [
        ("a", wa.await.expect("wa")),
        ("b", wb.await.expect("wb")),
        ("c", wc.await.expect("wc")),
    ] {
        assert_eq!(res.status, 200, "wait green on {name}: {}", res.body);
        assert_eq!(
            res.json().expect("json")["status"],
            "green",
            "health on {name}"
        );
    }

    // Immediately after green, reading on the opening node and on a peer succeeds with no retry.
    for node in [&a, &c] {
        let doc = http_request(addr(node), "GET", "/open_idx/_doc/1", "").await;
        assert_eq!(doc.status, 200, "immediate GET: {}", doc.body);
        assert_eq!(doc.json().expect("json")["_source"]["kept"], true);
    }

    stop(a).await;
    stop(b).await;
    stop(c).await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn bulk_with_invalid_item_on_another_node_writes_nothing() {
    let dir = TempDir::new("any-node-bulk-validate-before-split");
    let (a, b, c) = start_cluster(&dir).await;
    let nodes = [&a, &b, &c];
    wait_cluster_ready(&nodes).await;

    // Create enough 1-shard 0-replica indices that at least two have primaries on different nodes.
    let mut chosen: Option<(String, String)> = None;
    let mut created_indices = Vec::new();
    for i in 0..9 {
        let name = format!("bv_split_{i}");
        let res = http_request(
            addr(&a),
            "PUT",
            &format!("/{name}"),
            r#"{"settings":{"number_of_shards":1,"number_of_replicas":0}}"#,
        )
        .await;
        assert_eq!(res.status, 200, "create {name}: {}", res.body);
        wait_green(&a, &name).await;
        wait_index_seen_on_all(&nodes, &name).await;
        created_indices.push(name);
    }
    let cat = http_request(addr(&a), "GET", "/_cat/shards?format=json", "").await;
    assert_eq!(cat.status, 200, "cat shards: {}", cat.body);
    let rows = cat.json().expect("cat json");
    let primaries: Vec<(String, String)> = rows
        .as_array()
        .expect("cat array")
        .iter()
        .filter(|r| {
            r["prirep"] == "p"
                && r["index"]
                    .as_str()
                    .is_some_and(|n| created_indices.iter().any(|c| c == n))
        })
        .filter_map(|r| {
            Some((
                r["index"].as_str()?.to_owned(),
                r["node"].as_str()?.to_owned(),
            ))
        })
        .collect();
    for (n1, p1) in &primaries {
        if let Some((n2, _)) = primaries.iter().find(|(_, p2)| p2 != p1) {
            chosen = Some((n1.clone(), n2.clone()));
            break;
        }
    }
    let (idx_a, idx_b) = chosen.expect("two indices on different nodes");

    // 1) Valid index to node A + delete with internal version 7 to node B -> 400, 0 docs anywhere.
    let body_del = format!(
        "{{\"index\":{{\"_index\":\"{idx_a}\",\"_id\":\"ok1\"}}}}\n{{\"n\":1}}\n\
         {{\"delete\":{{\"_index\":\"{idx_b}\",\"_id\":\"bad1\",\"version\":7}}}}\n"
    );
    let r1 = http_request(addr(&c), "POST", "/_bulk?refresh=true", &body_del).await;
    assert_eq!(
        r1.status, 400,
        "expected 400 for internal version delete: {}",
        r1.body
    );

    // 2) Valid index to node A + update with version to node B -> 400, 0 docs anywhere.
    let body_upd = format!(
        "{{\"index\":{{\"_index\":\"{idx_a}\",\"_id\":\"ok2\"}}}}\n{{\"n\":2}}\n\
         {{\"update\":{{\"_index\":\"{idx_b}\",\"_id\":\"bad2\",\"version\":1}}}}\n{{\"doc\":{{\"n\":9}}}}\n"
    );
    let r2 = http_request(addr(&c), "POST", "/_bulk?refresh=true", &body_upd).await;
    assert_eq!(
        r2.status, 400,
        "expected 400 for update version: {}",
        r2.body
    );

    // 3) Valid index to node A + if_seq_no without if_primary_term to node B -> 400, 0 docs anywhere.
    let body_seq = format!(
        "{{\"index\":{{\"_index\":\"{idx_a}\",\"_id\":\"ok3\"}}}}\n{{\"n\":3}}\n\
         {{\"index\":{{\"_index\":\"{idx_b}\",\"_id\":\"bad3\",\"if_seq_no\":0}}}}\n{{\"n\":4}}\n"
    );
    let r3 = http_request(addr(&c), "POST", "/_bulk?refresh=true", &body_seq).await;
    assert_eq!(
        r3.status, 400,
        "expected 400 for partial if_seq_no: {}",
        r3.body
    );

    for name in [&idx_a, &idx_b] {
        let _ = http_request(addr(&c), "POST", &format!("/{name}/_refresh"), "").await;
        let cnt = http_request(addr(&c), "GET", &format!("/{name}/_count"), "").await;
        assert_eq!(cnt.status, 200, "count {name}: {}", cnt.body);
        assert_eq!(
            cnt.json().expect("json")["count"],
            0,
            "index {name} must stay empty"
        );
    }

    stop(a).await;
    stop(b).await;
    stop(c).await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn ack_waits_for_live_followers_to_apply_and_times_out_to_false() {
    let cluster = Cluster::start("ack-after-apply").await;
    cluster.create("a", "blk_src", 0).await;
    cluster.wait_in_sync("blk_src", 1).await;
    assert_eq!(
        cluster
            .http(
                "a",
                "PUT",
                "/map_idx",
                r#"{"settings":{"number_of_shards":1,"number_of_replicas":0},"mappings":{"dynamic":"strict","properties":{"base":{"type":"keyword"}}}}"#,
            )
            .await
            .status,
        200
    );
    cluster.wait_in_sync("map_idx", 1).await;
    cluster.create("a", "ali_idx", 0).await;
    cluster.wait_in_sync("ali_idx", 1).await;
    assert!(cluster.put("a", "ali_idx", "1", r#"{"k":"v"}"#).await);
    assert_eq!(
        cluster
            .http("a", "POST", "/ali_idx/_refresh", "")
            .await
            .status,
        200
    );

    let leader = ["a", "b", "c"]
        .into_iter()
        .find(|n| {
            let core = cluster.node(n).cluster_core().expect("core");
            core.leader_id().as_ref() == Some(&core.node_id)
        })
        .expect("leader");
    let followers: Vec<&'static str> = ["a", "b", "c"]
        .into_iter()
        .filter(|n| *n != leader)
        .collect();
    let other = followers[0];
    let lagged = followers[1];
    let leader_id = cluster
        .node(leader)
        .cluster_core()
        .expect("core")
        .node_id
        .clone();
    let lagged_id = cluster
        .node(lagged)
        .cluster_core()
        .expect("core")
        .node_id
        .clone();

    // Hold Raft replication and `cluster.applied_wait` to one follower; leader + `other` keep quorum.
    cluster
        .net
        .set(&leader_id, &lagged_id, "cluster.raft", Kind::Hold);

    // Invalid and overflowing timeouts are rejected with 400 before committing anything.
    for bad in ["not_a_duration", "999999999999999999999d"] {
        let r_bad = cluster
            .http(
                other,
                "PUT",
                &format!("/fresh_bad?timeout={bad}"),
                r#"{"settings":{"number_of_shards":1,"number_of_replicas":0}}"#,
            )
            .await;
        assert_eq!(r_bad.status, 400, "{bad}: {}", r_bad.body);
    }
    assert!(
        cluster
            .node(leader)
            .cluster_core()
            .expect("core")
            .state()
            .index_by_name("fresh_bad")
            .is_none(),
        "invalid timeout must not commit index creation"
    );

    // Every cluster change returns 200 with acknowledged: false after `timeout`, never hanging.
    let r_blk = cluster
        .http(
            other,
            "PUT",
            "/blk_src/_settings?timeout=400ms",
            r#"{"index.blocks.write":true}"#,
        )
        .await;
    assert_eq!(r_blk.status, 200, "{}", r_blk.body);
    assert_eq!(r_blk.json().expect("json")["acknowledged"], false);

    let r_map = cluster
        .http(
            other,
            "PUT",
            "/map_idx/_mapping?timeout=400ms",
            r#"{"properties":{"extra":{"type":"keyword"}}}"#,
        )
        .await;
    assert_eq!(r_map.status, 200, "{}", r_map.body);
    assert_eq!(r_map.json().expect("json")["acknowledged"], false);

    let r_ali = cluster
        .http(
            other,
            "POST",
            "/_aliases?timeout=400ms",
            r#"{"actions":[{"add":{"index":"ali_idx","alias":"my_alias_held"}}]}"#,
        )
        .await;
    assert_eq!(r_ali.status, 200, "{}", r_ali.body);
    assert_eq!(r_ali.json().expect("json")["acknowledged"], false);

    // Create index timeout matches OpenSearch: both acknowledged and shards_acknowledged are false.
    let r_cr = cluster
        .http(
            other,
            "PUT",
            "/fresh_idx?timeout=400ms",
            r#"{"settings":{"number_of_shards":1,"number_of_replicas":0}}"#,
        )
        .await;
    assert_eq!(r_cr.status, 200, "{}", r_cr.body);
    let cr_json = r_cr.json().expect("json");
    assert_eq!(cr_json["acknowledged"], false);
    assert_eq!(cr_json["shards_acknowledged"], false);

    // cluster_manager_timeout must not cut off the ack wait on the follower->leader RPC.
    let r_split_budget = cluster
        .http(
            other,
            "POST",
            "/_aliases?cluster_manager_timeout=500ms&timeout=1500ms",
            r#"{"actions":[{"add":{"index":"ali_idx","alias":"my_alias_split"}}]}"#,
        )
        .await;
    assert_eq!(r_split_budget.status, 200, "{}", r_split_budget.body);
    assert_eq!(r_split_budget.json().expect("json")["acknowledged"], false);

    // timeout=0s and timeout=-1 return acknowledged: false without waiting.
    let r_zero = cluster
        .http(
            other,
            "POST",
            "/_aliases?timeout=0s",
            r#"{"actions":[{"add":{"index":"ali_idx","alias":"my_alias_zero"}}]}"#,
        )
        .await;
    assert_eq!(r_zero.status, 200, "{}", r_zero.body);
    assert_eq!(r_zero.json().expect("json")["acknowledged"], false);

    let r_neg = cluster
        .http(
            other,
            "POST",
            "/_aliases?timeout=-1",
            r#"{"actions":[{"add":{"index":"ali_idx","alias":"my_alias_neg"}}]}"#,
        )
        .await;
    assert_eq!(r_neg.status, 200, "{}", r_neg.body);
    assert_eq!(r_neg.json().expect("json")["acknowledged"], false);

    // Prove the request stays pending while the follower is held and the SAME request answers
    // `acknowledged: true` once the hold is lifted (no real-time sleep proof).
    cluster
        .net
        .set(&leader_id, &lagged_id, "cluster.applied_wait", Kind::Hold);
    let other_addr = cluster.node(other).local_addr();
    let pending = tokio::spawn(async move {
        http_request(
            other_addr,
            "POST",
            "/_aliases?timeout=30s",
            r#"{"actions":[{"add":{"index":"ali_idx","alias":"my_alias_ok"}}]}"#,
        )
        .await
    });
    cluster
        .net
        .wait_held(&lagged_id, "cluster.applied_wait")
        .await;
    assert!(
        !pending.is_finished(),
        "request answered while follower apply wait was still held"
    );

    cluster.net.lift_all();

    let r_ali_ok = pending.await.expect("join pending alias request");
    assert_eq!(r_ali_ok.status, 200, "{}", r_ali_ok.body);
    assert_eq!(r_ali_ok.json().expect("json")["acknowledged"], true);

    // Every earlier change is now applied on `lagged` with zero sleeps or wait_for calls.
    let s_ali = cluster
        .http(lagged, "GET", "/my_alias_ok/_search", "")
        .await;
    assert_eq!(s_ali.status, 200, "{}", s_ali.body);
    let s_blk = cluster.http(lagged, "GET", "/blk_src/_settings", "").await;
    assert_eq!(s_blk.status, 200, "{}", s_blk.body);
    assert!(
        s_blk.body.contains(r#""write":"true""#),
        "lagged settings missing block: {}",
        s_blk.body
    );
    let s_map = cluster.http(lagged, "GET", "/map_idx/_mapping", "").await;
    assert_eq!(s_map.status, 200, "{}", s_map.body);
    assert!(
        s_map.body.contains(r#""extra""#),
        "lagged mapping missing extra: {}",
        s_map.body
    );
    let s_fresh = cluster.http(lagged, "GET", "/fresh_idx", "").await;
    assert_eq!(s_fresh.status, 200, "{}", s_fresh.body);

    // Auto-created index on first document write is also visible on `lagged` immediately.
    let r_auto = cluster
        .http(other, "PUT", "/auto_idx/_doc/1", r#"{"k":"v"}"#)
        .await;
    assert_eq!(r_auto.status, 201, "{}", r_auto.body);
    let s_auto = cluster.http(lagged, "GET", "/auto_idx", "").await;
    assert_eq!(s_auto.status, 200, "{}", s_auto.body);

    cluster.shutdown().await;
}
