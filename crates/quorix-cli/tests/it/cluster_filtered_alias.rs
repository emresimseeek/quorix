//! Multi-node checks for filtered aliases across `_delete_by_query`, `_update_by_query`, and
//! `_reindex`, including slices, async tasks, and mixing a direct index name with a filtered alias.

use std::collections::BTreeSet;

use serde_json::{Value, json};

use super::cluster_jobs::{ADMIN_PASSWORD, basic};
use super::cluster_support::{Cluster, addr, wait_for};

async fn send(
    cluster: &Cluster,
    via: &str,
    method: &str,
    path: &str,
    body: Option<&Value>,
) -> (u16, Value) {
    send_as(cluster, None, via, method, path, body).await
}

async fn send_as(
    cluster: &Cluster,
    auth: Option<&str>,
    via: &str,
    method: &str,
    path: &str,
    body: Option<&Value>,
) -> (u16, Value) {
    let payload = body.map_or_else(String::new, ToString::to_string);
    send_raw(cluster, auth, via, method, path, &payload, &[]).await
}

async fn send_raw(
    cluster: &Cluster,
    auth: Option<&str>,
    via: &str,
    method: &str,
    path: &str,
    body: &str,
    extra: &[(&str, &str)],
) -> (u16, Value) {
    let mut headers: Vec<(&str, &str)> = extra.to_vec();
    if let Some(auth) = auth {
        headers.push(("Authorization", auth));
    }
    let reply =
        quorix_cli::http_request_with(addr(cluster.node(via)), method, path, body, &headers)
            .await
            .expect("http request");
    (reply.status, reply.json().unwrap_or(Value::Null))
}

async fn ok_as(
    cluster: &Cluster,
    auth: Option<&str>,
    via: &str,
    method: &str,
    path: &str,
    body: Option<&Value>,
) -> Value {
    let (status, value) = send_as(cluster, auth, via, method, path, body).await;
    assert!(
        (200..300).contains(&status),
        "{method} {path} via {via}: {status} {value}"
    );
    value
}

async fn create_user(
    cluster: &Cluster,
    admin: &str,
    name: &str,
    password: &str,
    cluster_perms: &[&str],
    index_perms: Value,
) -> String {
    let role = format!("{name}_role");
    ok_as(
        cluster,
        Some(admin),
        "a",
        "PUT",
        &format!("/_plugins/_security/api/roles/{role}"),
        Some(&json!({
            "cluster_permissions": cluster_perms,
            "index_permissions": index_perms,
        })),
    )
    .await;
    ok_as(
        cluster,
        Some(admin),
        "a",
        "PUT",
        &format!("/_plugins/_security/api/internalusers/{name}"),
        Some(&json!({"password": password})),
    )
    .await;
    ok_as(
        cluster,
        Some(admin),
        "a",
        "PUT",
        &format!("/_plugins/_security/api/rolesmapping/{role}"),
        Some(&json!({"users": [name]})),
    )
    .await;
    let auth = basic(name, password);
    for node in cluster.alive() {
        wait_for("user on every node", || async {
            send_as(
                cluster,
                Some(&auth),
                node,
                "GET",
                "/_plugins/_security/whoami",
                None,
            )
            .await
            .0 == 200
        })
        .await;
    }
    auth
}

async fn ok(cluster: &Cluster, via: &str, method: &str, path: &str, body: Option<&Value>) -> Value {
    let (status, value) = send(cluster, via, method, path, body).await;
    assert!(
        (200..300).contains(&status),
        "{method} {path} via {via}: {status} {value}"
    );
    value
}

async fn wait_units_ready(cluster: &Cluster, index: &str, expected_units: usize) -> Vec<String> {
    wait_for("all shard units in sync everywhere", || async {
        cluster.alive().iter().all(|name| {
            let Some(core) = cluster.node(name).cluster_core() else {
                return false;
            };
            let state = core.state();
            let Some(meta) = state.index_by_name(index) else {
                return false;
            };
            let count = if meta.is_split() {
                meta.unit_count() as usize
            } else {
                1
            };
            count == expected_units
                && meta.unit_allocations().all(|(_, alloc)| {
                    alloc.primary.is_some()
                        && alloc.in_sync.len() == 1
                        && alloc.recovering.is_empty()
                })
        })
    })
    .await;
    let core = cluster.node("a").cluster_core().expect("core");
    let state = core.state();
    let meta = state.index_by_name(index).expect("index meta");
    meta.unit_allocations()
        .filter_map(|(_, alloc)| {
            alloc
                .primary
                .as_ref()
                .map(|p| cluster.name_of(p).to_owned())
        })
        .collect()
}

async fn seed_alias_cluster(cluster: &Cluster, prefix: &str) -> (Vec<String>, String) {
    let names: Vec<String> = (0..6).map(|i| format!("{prefix}_c{i}")).collect();
    let mut holders = BTreeSet::new();
    for (i, name) in names.iter().enumerate() {
        let shards = 1 + 2 * (i % 2);
        ok(
            cluster,
            "a",
            "PUT",
            &format!("/{name}"),
            Some(&json!({
                "settings": {"number_of_shards": shards, "number_of_replicas": 0},
                "mappings": {
                    "properties": {
                        "k": {"type": "keyword"},
                        "n": {"type": "integer"},
                        "u": {"type": "integer"},
                    }
                }
            })),
        )
        .await;
        holders.extend(wait_units_ready(cluster, name, shards).await);
    }
    assert!(
        holders.len() >= 2,
        "expected indices spread across nodes, got {holders:?}"
    );

    let mut lines = String::new();
    for i in 0..300 {
        lines.push_str(&format!(
            "{}\n{}\n",
            json!({"index": {"_index": names[i % 6], "_id": i.to_string()}}),
            json!({"k": format!("k{}", i % 7), "n": i}),
        ));
    }
    let reply = quorix_cli::http_request(
        addr(cluster.node("a")),
        "POST",
        "/_bulk?refresh=true",
        &lines,
    )
    .await
    .expect("bulk");
    assert_eq!(reply.status, 200, "{}", reply.body);
    let bulk_json = reply.json().expect("bulk json");
    assert_eq!(bulk_json["errors"], false, "{bulk_json}");

    let fa = format!("{prefix}_fa");
    let all = format!("{prefix}_a");
    ok(
        cluster,
        "a",
        "POST",
        "/_aliases",
        Some(&json!({
            "actions": [
                {"add": {"index": format!("{prefix}_c*"), "alias": fa, "filter": {"term": {"k": "k1"}}}},
                {"add": {"index": format!("{prefix}_c*"), "alias": all}},
            ]
        })),
    )
    .await;
    for node in cluster.alive() {
        wait_for("alias state on every node", || async {
            let (status, count) = send(cluster, node, "GET", &format!("/{fa}/_count"), None).await;
            status == 200 && count["count"] == 43
        })
        .await;
    }
    (names, fa)
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn filtered_alias_by_query_and_reindex_preserve_filter_across_nodes() {
    let cluster = Cluster::start("filtered-alias-bq").await;
    let (names, fa) = seed_alias_cluster(&cluster, "fa1").await;
    let all = "fa1_a";
    let dst = "fa1_r";
    let dst_async = "fa1_ra";
    let dst_mix = "fa1_rm";
    for idx in [dst, dst_async, dst_mix] {
        ok(
            &cluster,
            "a",
            "PUT",
            &format!("/{idx}"),
            Some(&json!({"settings": {"number_of_shards": 1, "number_of_replicas": 0}})),
        )
        .await;
        cluster.wait_in_sync(idx, 1).await;
    }

    // Update through filtered alias updates only the 43 matching documents.
    let updated = ok(
        &cluster,
        "b",
        "POST",
        &format!("/{fa}/_update_by_query?refresh=true"),
        Some(&json!({"script": "ctx._source.u = 1"})),
    )
    .await;
    assert_eq!(updated["updated"], 43, "{updated}");
    let u_count = ok(
        &cluster,
        "c",
        "POST",
        &format!("/{all}/_count"),
        Some(&json!({"query": {"term": {"u": 1}}})),
    )
    .await;
    assert_eq!(u_count["count"], 43, "{u_count}");

    // Update with slices and wait_for_completion=false keeps the alias filter.
    let async_upd = ok(
        &cluster,
        "c",
        "POST",
        &format!("/{fa}/_update_by_query?refresh=true&slices=2&wait_for_completion=false"),
        Some(&json!({"script": "ctx._source.u = 2"})),
    )
    .await;
    let task_id = async_upd["task"].as_str().expect("task id").to_owned();
    wait_for("async update_by_query task completion", || {
        let cluster = &cluster;
        let task_id = task_id.clone();
        async move {
            let (status, val) =
                send(cluster, "c", "GET", &format!("/_tasks/{task_id}"), None).await;
            status == 200 && val["completed"] == true
        }
    })
    .await;
    let done = ok(&cluster, "c", "GET", &format!("/_tasks/{task_id}"), None).await;
    assert!(done.get("error").is_none(), "{done}");
    assert_eq!(done["response"]["updated"], 43, "{done}");
    let u2_count = ok(
        &cluster,
        "a",
        "POST",
        &format!("/{all}/_count"),
        Some(&json!({"query": {"term": {"u": 2}}})),
    )
    .await;
    assert_eq!(u2_count["count"], 43, "u2 count: {u2_count}");

    // Reindex from filtered alias copies only the 43 matching documents.
    let reindexed = ok(
        &cluster,
        "b",
        "POST",
        "/_reindex?refresh=true",
        Some(&json!({"source": {"index": fa}, "dest": {"index": dst}})),
    )
    .await;
    assert_eq!(reindexed["created"], 43, "{reindexed}");
    assert_eq!(
        ok(&cluster, "a", "GET", &format!("/{dst}/_count"), None).await["count"],
        43
    );

    // Reindex with slices copies the exact same 43 documents.
    let reindexed_sliced = ok(
        &cluster,
        "c",
        "POST",
        "/_reindex?refresh=true&slices=3",
        Some(&json!({"source": {"index": fa}, "dest": {"index": dst_async}})),
    )
    .await;
    assert_eq!(reindexed_sliced["created"], 43, "{reindexed_sliced}");
    assert_eq!(
        ok(&cluster, "b", "GET", &format!("/{dst_async}/_count"), None).await["count"],
        43
    );

    // Mixing a direct index name with a filtered alias leaves the direct index unfiltered (50
    // docs from c1 plus 43 - 8 = 35 filtered docs from the other 5 indices = 85).
    let mixed_expr = format!("{},{fa}", names[1]);
    let mixed = ok(
        &cluster,
        "a",
        "POST",
        "/_reindex?refresh=true",
        Some(&json!({"source": {"index": mixed_expr}, "dest": {"index": dst_mix}})),
    )
    .await;
    assert_eq!(mixed["created"], 85, "{mixed}");
    assert_eq!(
        ok(&cluster, "c", "GET", &format!("/{dst_mix}/_count"), None).await["count"],
        85
    );

    // Point in time over filtered alias and mixed direct index + filtered alias across nodes.
    let pit_fa = ok(
        &cluster,
        "b",
        "POST",
        &format!("/{fa}/_search/point_in_time?keep_alive=1m"),
        None,
    )
    .await;
    let pit_fa_id = pit_fa["pit_id"].as_str().expect("pit_id");
    let pit_fa_hits = ok(
        &cluster,
        "c",
        "POST",
        "/_search",
        Some(&json!({"size": 100, "pit": {"id": pit_fa_id, "keep_alive": "1m"}})),
    )
    .await;
    assert_eq!(pit_fa_hits["hits"]["total"]["value"], 43, "{pit_fa_hits}");
    assert!(
        pit_fa_hits["hits"]["hits"]
            .as_array()
            .expect("hits")
            .iter()
            .all(|h| h["_source"]["k"] == "k1"),
        "{pit_fa_hits}"
    );
    ok(
        &cluster,
        "a",
        "DELETE",
        "/_search/point_in_time",
        Some(&json!({"pit_id": [pit_fa_id]})),
    )
    .await;

    let pit_mix = ok(
        &cluster,
        "c",
        "POST",
        &format!("/{mixed_expr}/_search/point_in_time?keep_alive=1m"),
        None,
    )
    .await;
    let pit_mix_id = pit_mix["pit_id"].as_str().expect("pit_id");
    let pit_mix_hits = ok(
        &cluster,
        "b",
        "POST",
        "/_search",
        Some(&json!({"size": 100, "pit": {"id": pit_mix_id, "keep_alive": "1m"}})),
    )
    .await;
    assert_eq!(pit_mix_hits["hits"]["total"]["value"], 85, "{pit_mix_hits}");
    ok(
        &cluster,
        "a",
        "DELETE",
        "/_search/point_in_time",
        Some(&json!({"pit_id": [pit_mix_id]})),
    )
    .await;

    // _msearch, _search/template, _msearch/template, async search, scroll, SQL, and PPL.
    let msearch_body = "{}\n{\"query\":{\"match_all\":{}},\"size\":10}\n";
    let (ms_status, ms_val) = send_raw(
        &cluster,
        None,
        "b",
        "POST",
        &format!("/{fa}/_msearch"),
        msearch_body,
        &[],
    )
    .await;
    assert_eq!(ms_status, 200, "{ms_val}");
    assert_eq!(
        ms_val["responses"][0]["hits"]["total"]["value"], 43,
        "{ms_val}"
    );
    let (ms_mix_status, ms_mix_val) = send_raw(
        &cluster,
        None,
        "c",
        "POST",
        &format!("/{mixed_expr}/_msearch"),
        msearch_body,
        &[],
    )
    .await;
    assert_eq!(ms_mix_status, 200, "{ms_mix_val}");
    assert_eq!(
        ms_mix_val["responses"][0]["hits"]["total"]["value"], 85,
        "{ms_mix_val}"
    );

    let tpl =
        json!({"source": "{\"query\":{\"match_all\":{}},\"size\":{{sz}}}", "params": {"sz": 100}});
    let tpl_val = ok(
        &cluster,
        "b",
        "POST",
        &format!("/{fa}/_search/template"),
        Some(&tpl),
    )
    .await;
    assert_eq!(tpl_val["hits"]["total"]["value"], 43, "{tpl_val}");
    let tpl_mix = ok(
        &cluster,
        "c",
        "POST",
        &format!("/{mixed_expr}/_search/template"),
        Some(&tpl),
    )
    .await;
    assert_eq!(tpl_mix["hits"]["total"]["value"], 85, "{tpl_mix}");

    let mtpl_body = format!("{{}}\n{tpl}\n");
    let (mtpl_status, mtpl_val) = send_raw(
        &cluster,
        None,
        "b",
        "POST",
        &format!("/{fa}/_msearch/template"),
        &mtpl_body,
        &[],
    )
    .await;
    assert_eq!(mtpl_status, 200, "{mtpl_val}");
    assert_eq!(
        mtpl_val["responses"][0]["hits"]["total"]["value"], 43,
        "{mtpl_val}"
    );

    let async_val = ok(
        &cluster,
        "b",
        "POST",
        &format!("/{fa}/_plugins/_asynchronous_search?wait_for_completion_timeout=10s"),
        Some(&json!({"query": {"match_all": {}}, "size": 100})),
    )
    .await;
    let async_done = if async_val["is_running"] == true {
        let id = async_val["id"].as_str().expect("async id").to_owned();
        wait_for("async search completion", || {
            let cluster = &cluster;
            let id = id.clone();
            async move {
                let (s, v) = send(
                    cluster,
                    "b",
                    "GET",
                    &format!("/_plugins/_asynchronous_search/{id}"),
                    None,
                )
                .await;
                s == 200 && v["is_running"] == false
            }
        })
        .await;
        ok(
            &cluster,
            "b",
            "GET",
            &format!("/_plugins/_asynchronous_search/{id}"),
            None,
        )
        .await
    } else {
        async_val
    };
    assert_eq!(
        async_done["response"]["hits"]["total"]["value"], 43,
        "{async_done}"
    );

    let mut page = ok(
        &cluster,
        "b",
        "POST",
        &format!("/{fa}/_search?scroll=1m&size=10"),
        Some(&json!({"query": {"match_all": {}}})),
    )
    .await;
    let mut seen = BTreeSet::new();
    let mut scroll_id = page["_scroll_id"].as_str().expect("scroll_id").to_owned();
    loop {
        let hits = page["hits"]["hits"].as_array().expect("hits");
        if hits.is_empty() {
            break;
        }
        for hit in hits {
            assert_eq!(hit["_source"]["k"], "k1", "{hit}");
            seen.insert((
                hit["_index"].as_str().unwrap_or("").to_owned(),
                hit["_id"].as_str().unwrap_or("").to_owned(),
            ));
        }
        page = ok(
            &cluster,
            "c",
            "POST",
            "/_search/scroll",
            Some(&json!({"scroll": "1m", "scroll_id": scroll_id})),
        )
        .await;
        scroll_id = page["_scroll_id"].as_str().unwrap_or(&scroll_id).to_owned();
    }
    assert_eq!(seen.len(), 43, "scroll hits count");
    ok(
        &cluster,
        "a",
        "DELETE",
        "/_search/scroll",
        Some(&json!({"scroll_id": [scroll_id]})),
    )
    .await;

    let sql_val = ok(
        &cluster,
        "b",
        "POST",
        "/_plugins/_sql",
        Some(&json!({"query": format!("SELECT COUNT(*) FROM {fa}")})),
    )
    .await;
    assert_eq!(sql_val["datarows"][0][0], 43, "{sql_val}");
    let ppl_val = ok(
        &cluster,
        "c",
        "POST",
        "/_plugins/_ppl",
        Some(&json!({"query": format!("source={fa} | stats count()")})),
    )
    .await;
    assert_eq!(ppl_val["datarows"][0][0], 43, "{ppl_val}");

    // _field_caps with index_filter respects alias filter (index holds only 2025 ts, alias filters >= 2026).
    ok(
        &cluster,
        "a",
        "PUT",
        "/fa1_fc_src",
        Some(&json!({
            "settings": {"number_of_shards": 3, "number_of_replicas": 0},
            "mappings": {"properties": {"ts": {"type": "date"}, "extra_f": {"type": "keyword"}}}
        })),
    )
    .await;
    wait_units_ready(&cluster, "fa1_fc_src", 3).await;
    ok(
        &cluster,
        "a",
        "PUT",
        "/fa1_fc_src/_doc/1?refresh=true",
        Some(&json!({"ts": "2025-01-01T00:00:00Z", "extra_f": "v"})),
    )
    .await;
    ok(
        &cluster,
        "a",
        "POST",
        "/_aliases",
        Some(&json!({"actions": [{"add": {"index": "fa1_fc_src", "alias": "fa1_fc_alias", "filter": {"range": {"ts": {"gte": "2026-01-01T00:00:00Z"}}}}}]})) ,
    )
    .await;
    for node in cluster.alive() {
        wait_for("fc alias on every node", || async {
            let (s, v) = send(&cluster, node, "GET", "/fa1_fc_alias/_count", None).await;
            s == 200 && v["count"] == 0
        })
        .await;
    }
    let fc = ok(
        &cluster,
        "b",
        "POST",
        "/fa1_fc_alias/_field_caps?fields=extra_f",
        Some(&json!({"index_filter": {"match_all": {}}})),
    )
    .await;
    assert_eq!(fc["indices"], json!([]), "{fc}");

    // Delete with range n < 100 through filtered alias deletes only 15 docs, leaving 285.
    let deleted = ok(
        &cluster,
        "b",
        "POST",
        &format!("/{fa}/_delete_by_query?refresh=true&slices=2"),
        Some(&json!({"query": {"range": {"n": {"lt": 100}}}})),
    )
    .await;
    assert_eq!(deleted["deleted"], 15, "{deleted}");
    assert_eq!(
        ok(&cluster, "a", "GET", &format!("/{all}/_count"), None).await["count"],
        285
    );
    assert_eq!(
        ok(&cluster, "c", "GET", &format!("/{fa}/_count"), None).await["count"],
        28
    );

    cluster.shutdown().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn multi_node_scoped_role_requests() {
    let cluster = Cluster::start_with("scoped-role", &["cluster_manager"], true).await;
    let admin = basic("admin", ADMIN_PASSWORD);
    let engine = std::sync::Arc::clone(cluster.node("a").engine().expect("engine"));
    tokio::task::spawn_blocking(move || engine.bootstrap_initial_admin(ADMIN_PASSWORD))
        .await
        .expect("task")
        .expect("bootstrap admin");
    for name in cluster.alive() {
        wait_for("admin on every node", || async {
            !cluster
                .node(name)
                .engine()
                .expect("engine")
                .has_no_internal_users()
        })
        .await;
    }

    let names: Vec<String> = (0..6).map(|i| format!("sr_c{i}")).collect();
    let mut holders = BTreeSet::new();
    for (i, name) in names.iter().enumerate() {
        let shards = 1 + 2 * (i % 2);
        ok_as(
            &cluster,
            Some(&admin),
            "a",
            "PUT",
            &format!("/{name}"),
            Some(&json!({
                "settings": {"number_of_shards": shards, "number_of_replicas": 0},
                "mappings": {
                    "properties": {
                        "k": {"type": "keyword"},
                        "n": {"type": "integer"},
                        "u": {"type": "integer"},
                        "secret": {"type": "keyword"},
                        "mail": {"type": "keyword"},
                    }
                }
            })),
        )
        .await;
        holders.extend(wait_units_ready(&cluster, name, shards).await);
    }
    assert!(holders.len() >= 2, "expected spread, got {holders:?}");
    assert!(
        !holders.contains("a"),
        "manager holds no shards: {holders:?}"
    );
    for dst in ["sr_dst1", "sr_dst2"] {
        ok_as(
            &cluster,
            Some(&admin),
            "a",
            "PUT",
            &format!("/{dst}"),
            Some(&json!({"settings": {"number_of_shards": 1, "number_of_replicas": 0}})),
        )
        .await;
        wait_units_ready(&cluster, dst, 1).await;
    }

    let mut lines = String::new();
    for i in 0..300 {
        lines.push_str(&format!(
            "{}\n{}\n",
            json!({"index": {"_index": names[i % 6], "_id": i.to_string()}}),
            json!({
                "k": format!("k{}", i % 7),
                "n": i,
                "secret": format!("sec-{i}"),
                "mail": format!("user{i}@example.com"),
            }),
        ));
    }
    let (bulk_status, bulk_json) = send_raw(
        &cluster,
        Some(&admin),
        "a",
        "POST",
        "/_bulk?refresh=true",
        &lines,
        &[],
    )
    .await;
    assert_eq!(bulk_status, 200, "{bulk_json}");
    assert_eq!(bulk_json["errors"], false, "{bulk_json}");

    ok_as(
        &cluster,
        Some(&admin),
        "a",
        "POST",
        "/_aliases",
        Some(&json!({
            "actions": [
                {"add": {"index": "sr_c*", "alias": "sr_a"}},
                {"add": {"index": "sr_c*", "alias": "sr_fa", "filter": {"term": {"k": "k1"}}}},
                {"add": {"index": "sr_c*", "alias": "sr_fb", "filter": {"term": {"k": "k2"}}}},
            ]
        })),
    )
    .await;
    for node in cluster.alive() {
        wait_for("aliases on every node", || async {
            let (s, v) = send_as(&cluster, Some(&admin), node, "GET", "/sr_a/_count", None).await;
            s == 200 && v["count"] == 300
        })
        .await;
    }

    let perms = [
        "cluster_composite_ops",
        "cluster:admin/opensearch/ppl",
        "cluster:admin/opensearch/sql",
        "cluster:admin/opendistro/asynchronous_search/*",
        "indices:data/write/reindex",
        "indices:data/read/msearch",
        "indices:data/read/msearch/template",
        "indices:data/read/scroll/clear",
    ];
    let reader = create_user(
        &cluster,
        &admin,
        "scoped_reader",
        "Sc0ped-Pass-1!",
        &perms,
        json!([
            {
                "index_patterns": ["sr_c*"],
                "dls": r#"{"term":{"k":"k1"}}"#,
                "allowed_actions": ["indices_all"]
            },
            {
                "index_patterns": ["sr_dst*"],
                "allowed_actions": ["indices_all"]
            }
        ]),
    )
    .await;
    let limited = create_user(
        &cluster,
        &admin,
        "scoped_limited",
        "L1mited-Pass-1!",
        &perms,
        json!([
            {
                "index_patterns": ["sr_c*"],
                "dls": r#"{"term":{"k":"k1"}}"#,
                "fls": ["~secret"],
                "masked_fields": ["mail"],
                "allowed_actions": ["indices_all"]
            },
            {
                "index_patterns": ["sr_dst*"],
                "allowed_actions": ["indices_all"]
            }
        ]),
    )
    .await;

    // Wait for role propagation across all nodes.
    for (label, auth) in [("scoped_reader", &reader), ("scoped_limited", &limited)] {
        for node in cluster.alive() {
            wait_for(label, || async {
                let (s, v) = send_as(&cluster, Some(auth), node, "GET", "/sr_a/_count", None).await;
                s == 200 && v["count"] == 43
            })
            .await;
        }
    }

    // Coordinator node "a" holds no shards.
    let s_val = ok_as(
        &cluster,
        Some(&reader),
        "a",
        "GET",
        "/sr_a/_search?size=100",
        None,
    )
    .await;
    assert_eq!(s_val["hits"]["total"]["value"], 43, "{s_val}");
    assert!(
        s_val["hits"]["hits"]
            .as_array()
            .expect("hits")
            .iter()
            .all(|h| h["_source"]["k"] == "k1"),
        "{s_val}"
    );
    assert_eq!(
        ok_as(&cluster, Some(&reader), "a", "GET", "/sr_fb/_count", None).await["count"],
        0
    );

    let ms_body = "{}\n{\"query\":{\"match_all\":{}},\"size\":10}\n";
    let (ms_s, ms_v) = send_raw(
        &cluster,
        Some(&reader),
        "a",
        "POST",
        "/sr_a/_msearch",
        ms_body,
        &[],
    )
    .await;
    assert_eq!(ms_s, 200, "{ms_v}");
    assert_eq!(ms_v["responses"][0]["hits"]["total"]["value"], 43, "{ms_v}");

    let tpl =
        json!({"source": "{\"query\":{\"match_all\":{}},\"size\":{{sz}}}", "params": {"sz": 100}});
    let tpl_v = ok_as(
        &cluster,
        Some(&reader),
        "a",
        "POST",
        "/sr_a/_search/template",
        Some(&tpl),
    )
    .await;
    assert_eq!(tpl_v["hits"]["total"]["value"], 43, "{tpl_v}");
    let mtpl_body = format!("{{}}\n{tpl}\n");
    let (mtpl_s, mtpl_v) = send_raw(
        &cluster,
        Some(&reader),
        "a",
        "POST",
        "/sr_a/_msearch/template",
        &mtpl_body,
        &[],
    )
    .await;
    assert_eq!(mtpl_s, 200, "{mtpl_v}");
    assert_eq!(
        mtpl_v["responses"][0]["hits"]["total"]["value"], 43,
        "{mtpl_v}"
    );

    let async_v = ok_as(
        &cluster,
        Some(&reader),
        "a",
        "POST",
        "/sr_a/_plugins/_asynchronous_search?wait_for_completion_timeout=10s",
        Some(&json!({"query": {"match_all": {}}, "size": 100})),
    )
    .await;
    assert_eq!(
        async_v["response"]["hits"]["total"]["value"], 43,
        "{async_v}"
    );

    let mut page = ok_as(
        &cluster,
        Some(&reader),
        "a",
        "POST",
        "/sr_a/_search?scroll=1m&size=10",
        Some(&json!({"query": {"match_all": {}}})),
    )
    .await;
    let mut scroll_seen = BTreeSet::new();
    let mut sid = page["_scroll_id"].as_str().expect("scroll_id").to_owned();
    loop {
        let hits = page["hits"]["hits"].as_array().expect("hits");
        if hits.is_empty() {
            break;
        }
        for h in hits {
            assert_eq!(h["_source"]["k"], "k1", "{h}");
            scroll_seen.insert(h["_id"].as_str().unwrap_or("").to_owned());
        }
        page = ok_as(
            &cluster,
            Some(&reader),
            "a",
            "POST",
            "/_search/scroll",
            Some(&json!({"scroll": "1m", "scroll_id": sid})),
        )
        .await;
        sid = page["_scroll_id"].as_str().unwrap_or(&sid).to_owned();
    }
    assert_eq!(scroll_seen.len(), 43);
    ok_as(
        &cluster,
        Some(&reader),
        "a",
        "DELETE",
        "/_search/scroll",
        Some(&json!({"scroll_id": [sid]})),
    )
    .await;

    let pit = ok_as(
        &cluster,
        Some(&reader),
        "a",
        "POST",
        "/sr_a/_search/point_in_time?keep_alive=1m",
        None,
    )
    .await;
    let pid = pit["pit_id"].as_str().expect("pit_id");
    let pit_h = ok_as(
        &cluster,
        Some(&reader),
        "a",
        "POST",
        "/_search",
        Some(&json!({"size": 100, "pit": {"id": pid, "keep_alive": "1m"}})),
    )
    .await;
    assert_eq!(pit_h["hits"]["total"]["value"], 43, "{pit_h}");
    ok_as(
        &cluster,
        Some(&reader),
        "a",
        "DELETE",
        "/_search/point_in_time",
        Some(&json!({"pit_id": [pid]})),
    )
    .await;

    let sql_v = ok_as(
        &cluster,
        Some(&reader),
        "a",
        "POST",
        "/_plugins/_sql",
        Some(&json!({"query": "SELECT COUNT(*) FROM sr_a"})),
    )
    .await;
    assert_eq!(sql_v["datarows"][0][0], 43, "{sql_v}");
    let ppl_v = ok_as(
        &cluster,
        Some(&reader),
        "a",
        "POST",
        "/_plugins/_ppl",
        Some(&json!({"query": "source=sr_a | stats count()"})),
    )
    .await;
    assert_eq!(ppl_v["datarows"][0][0], 43, "{ppl_v}");

    // Doc 0 in sr_c0 has k=k0 (outside role filter); doc 36 has k=k1 (inside role filter).
    let (ex_status, ex) = send_as(
        &cluster,
        Some(&reader),
        "a",
        "POST",
        "/sr_c0/_explain/0",
        Some(&json!({"query": {"match_all": {}}})),
    )
    .await;
    assert_eq!(ex_status, 404, "{ex}");
    assert_eq!(ex["matched"], false, "{ex}");
    let tv_hidden = ok_as(
        &cluster,
        Some(&reader),
        "a",
        "POST",
        "/sr_c0/_termvectors/0",
        Some(&json!({"fields": ["*"], "term_statistics": true})),
    )
    .await;
    assert_eq!(tv_hidden["found"], false, "{tv_hidden}");

    // Field-restricted user sees neither secret nor unmasked mail across nodes.
    let lim_s = ok_as(
        &cluster,
        Some(&limited),
        "a",
        "GET",
        "/sr_a/_search?size=100",
        None,
    )
    .await;
    assert_eq!(lim_s["hits"]["total"]["value"], 43, "{lim_s}");
    for h in lim_s["hits"]["hits"].as_array().expect("hits") {
        let src = &h["_source"];
        assert!(src.get("secret").is_none(), "{h}");
        let mail = src["mail"].as_str().unwrap_or("");
        assert!(!mail.contains("@example.com"), "{h}");
    }
    let lim_tv = ok_as(
        &cluster,
        Some(&limited),
        "a",
        "POST",
        "/sr_c0/_termvectors/36",
        Some(&json!({"fields": ["*"], "term_statistics": true})),
    )
    .await;
    assert_eq!(lim_tv["found"], true, "{lim_tv}");
    let lim_tv_text = lim_tv.to_string();
    assert!(!lim_tv_text.contains("sec-36"), "{lim_tv}");
    assert!(!lim_tv_text.contains("user36@example.com"), "{lim_tv}");
    let (upd_lim_status, upd_lim_val) = send_as(
        &cluster,
        Some(&limited),
        "a",
        "POST",
        "/sr_a/_update_by_query?refresh=true",
        Some(&json!({"script": "ctx._source.u = 9"})),
    )
    .await;
    assert_eq!(upd_lim_status, 403, "{upd_lim_val}");

    // Scoped write operations modify only visible documents.
    let upd = ok_as(
        &cluster,
        Some(&reader),
        "a",
        "POST",
        "/sr_a/_update_by_query?refresh=true&slices=2",
        Some(&json!({"script": "ctx._source.u = 7"})),
    )
    .await;
    assert_eq!(upd["updated"], 43, "{upd}");
    assert_eq!(
        ok_as(
            &cluster,
            Some(&admin),
            "a",
            "POST",
            "/sr_a/_count",
            Some(&json!({"query": {"term": {"u": 7}}})),
        )
        .await["count"],
        43
    );

    let reidx = ok_as(
        &cluster,
        Some(&reader),
        "a",
        "POST",
        "/_reindex?refresh=true&slices=2",
        Some(&json!({"source": {"index": "sr_a"}, "dest": {"index": "sr_dst1"}})),
    )
    .await;
    assert_eq!(reidx["created"], 43, "{reidx}");
    assert_eq!(
        ok_as(&cluster, Some(&admin), "a", "GET", "/sr_dst1/_count", None).await["count"],
        43
    );

    let del = ok_as(
        &cluster,
        Some(&reader),
        "a",
        "POST",
        "/sr_a/_delete_by_query?refresh=true&slices=2",
        Some(&json!({"query": {"range": {"n": {"lt": 100}}}})),
    )
    .await;
    assert_eq!(del["deleted"], 15, "{del}");
    assert_eq!(
        ok_as(&cluster, Some(&admin), "a", "GET", "/sr_a/_count", None).await["count"],
        285
    );

    // Also verify field-restricted user reindex copies only visible documents/fields.
    let (reidx_lim_s, reidx_lim_v) = send_as(
        &cluster,
        Some(&limited),
        "a",
        "POST",
        "/_reindex?refresh=true",
        Some(&json!({"source": {"index": "sr_fa"}, "dest": {"index": "sr_dst2"}})),
    )
    .await;
    if (200..300).contains(&reidx_lim_s) {
        let dst2 = ok_as(
            &cluster,
            Some(&admin),
            "a",
            "GET",
            "/sr_dst2/_search?size=100",
            None,
        )
        .await;
        assert_eq!(dst2["hits"]["total"]["value"], 28, "{dst2}");
        for h in dst2["hits"]["hits"].as_array().expect("hits") {
            let src = &h["_source"];
            assert!(src.get("secret").is_none(), "{h}");
            let mail = src["mail"].as_str().unwrap_or("");
            assert!(!mail.contains("@example.com"), "{h}");
        }
    } else {
        assert_eq!(reidx_lim_s, 403, "{reidx_lim_v}");
    }

    cluster.shutdown().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn doc_level_monitor_and_continuous_transform_respect_filtered_alias_across_nodes() {
    let cluster = Cluster::start_with("fa-jobs", &["cluster_manager"], false).await;
    let manager = "a";
    for (idx, node) in [("fa_j1", "b"), ("fa_j2", "c")] {
        ok_as(
            &cluster,
            None,
            manager,
            "PUT",
            &format!("/{idx}"),
            Some(&json!({
                "settings": {
                    "number_of_shards": 1,
                    "number_of_replicas": 0,
                    "index.routing.allocation.include._name": node,
                },
                "mappings": {
                    "properties": {
                        "tenant": {"type": "keyword"},
                        "k": {"type": "keyword"},
                        "level": {"type": "keyword"},
                        "v": {"type": "integer"},
                    }
                }
            })),
        )
        .await;
        cluster.wait_in_sync(idx, 1).await;
    }
    ok_as(
        &cluster,
        None,
        manager,
        "POST",
        "/_aliases",
        Some(&json!({
            "actions": [
                {"add": {"index": "fa_j1", "alias": "fa_jobs_alias", "filter": {"term": {"tenant": "t1"}}}},
                {"add": {"index": "fa_j2", "alias": "fa_jobs_alias", "filter": {"term": {"tenant": "t1"}}}},
            ]
        })),
    )
    .await;

    // Seed both indices with matching (t1) and excluded (t2) documents.
    for (idx, prefix) in [("fa_j1", "j1"), ("fa_j2", "j2")] {
        ok_as(
            &cluster,
            None,
            manager,
            "PUT",
            &format!("/{idx}/_doc/{prefix}_init_t1?refresh=true"),
            Some(&json!({"tenant": "t1", "k": "alpha", "level": "info", "v": 10})),
        )
        .await;
        ok_as(
            &cluster,
            None,
            manager,
            "PUT",
            &format!("/{idx}/_doc/{prefix}_init_t2?refresh=true"),
            Some(&json!({"tenant": "t2", "k": "hidden", "level": "info", "v": 100})),
        )
        .await;
    }

    // Create and run a doc-level monitor over the filtered alias.
    let created = ok_as(
        &cluster,
        None,
        "b",
        "POST",
        "/_plugins/_alerting/monitors",
        Some(&json!({
            "type": "monitor",
            "monitor_type": "doc_level_monitor",
            "name": "fa-dlm",
            "enabled": true,
            "schedule": {"period": {"interval": 1, "unit": "MINUTES"}},
            "inputs": [{"doc_level_input": {
                "description": "errors",
                "indices": ["fa_jobs_alias"],
                "queries": [{"id": "q_err", "name": "errors", "query": "level:error", "tags": ["err"]}],
            }}],
            "triggers": [{"document_level_trigger": {
                "name": "err-trig",
                "severity": "1",
                "condition": {"script": {"source": "query[name=errors]", "lang": "painless"}},
                "actions": [],
            }}],
        })),
    )
    .await;
    let enabled = created["monitor"]["enabled_time"]
        .as_u64()
        .expect("enabled_time");

    // Create and start a continuous transform over the filtered alias.
    ok_as(
        &cluster,
        None,
        "c",
        "PUT",
        "/_plugins/_transform/fa_tx",
        Some(&json!({
            "transform": {
                "description": "fa continuous",
                "source_index": "fa_jobs_alias",
                "target_index": "fa_tx_out",
                "schedule": {"interval": {"period": 1, "unit": "Minutes"}},
                "enabled": true,
                "continuous": true,
                "page_size": 100,
                "data_selection_query": {"match_all": {}},
                "groups": [{"terms": {"source_field": "k", "target_field": "k"}}],
                "aggregations": [{"sum": {"source_field": "v", "target_field": "total"}}],
            }
        })),
    )
    .await;

    let run_round = |at: u64| {
        let engine = std::sync::Arc::clone(cluster.node(manager).engine().expect("engine"));
        async move {
            tokio::task::spawn_blocking(move || {
                quorix_http::job_runner::run_jobs_once(&engine, at)
            })
            .await
            .expect("job round");
        }
    };

    // Initial round sets doc-level checkpoints and runs initial transform pass.
    let mut at = enabled + 60_000;
    run_round(at).await;
    wait_for("initial transform output", || async {
        let (st, val) = send(&cluster, manager, "GET", "/fa_tx_out/_search?size=20", None).await;
        st == 200 && val["hits"]["total"]["value"] == 1
    })
    .await;

    // Now append t1 and t2 error/metric documents to BOTH indices across nodes b and c.
    for (idx, prefix) in [("fa_j1", "j1"), ("fa_j2", "j2")] {
        ok_as(
            &cluster,
            None,
            manager,
            "PUT",
            &format!("/{idx}/_doc/{prefix}_new_t1?refresh=true"),
            Some(&json!({"tenant": "t1", "k": "alpha", "level": "error", "v": 5})),
        )
        .await;
        ok_as(
            &cluster,
            None,
            manager,
            "PUT",
            &format!("/{idx}/_doc/{prefix}_new_t2?refresh=true"),
            Some(&json!({"tenant": "t2", "k": "hidden_new", "level": "error", "v": 999})),
        )
        .await;
    }

    at += 60_000;
    run_round(at).await;
    at += 60_000;
    run_round(at).await;

    wait_for("findings from both indices for t1 only", || async {
        let (st, val) = send(
            &cluster,
            manager,
            "GET",
            "/_plugins/_alerting/findings/_search",
            None,
        )
        .await;
        st == 200
            && val["findings"]
                .as_array()
                .is_some_and(|items| items.len() == 2)
    })
    .await;
    let findings = ok_as(
        &cluster,
        None,
        manager,
        "GET",
        "/_plugins/_alerting/findings/_search",
        None,
    )
    .await;
    let mut doc_ids: BTreeSet<String> = BTreeSet::new();
    for f in findings["findings"].as_array().expect("findings") {
        let id = f["finding"]["related_doc_ids"][0]
            .as_str()
            .unwrap_or_default();
        doc_ids.insert(id.to_owned());
    }
    assert_eq!(
        doc_ids,
        BTreeSet::from(["j1_new_t1".to_owned(), "j2_new_t1".to_owned()]),
        "{findings}"
    );

    // Transform output must only contain `alpha` with updated sum 30 (10+10+5+5), no `hidden*`.
    wait_for("transform reflects only t1 updates", || async {
        let (st, val) = send(&cluster, manager, "GET", "/fa_tx_out/_search?size=20", None).await;
        st == 200
            && val["hits"]["total"]["value"] == 1
            && val["hits"]["hits"][0]["_source"]["total"].as_f64() == Some(30.0)
    })
    .await;
    let tx_out = ok_as(
        &cluster,
        None,
        manager,
        "GET",
        "/fa_tx_out/_search?size=20",
        None,
    )
    .await;
    assert_eq!(
        tx_out["hits"]["hits"][0]["_source"]["k"], "alpha",
        "{tx_out}"
    );

    cluster.shutdown().await;
}
