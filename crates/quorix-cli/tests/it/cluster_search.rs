//! Searches over indices that live on different nodes answer like one node with all of them.

use std::collections::BTreeSet;

use quorix_cli::{QuorixNode, http_request_with};
use serde_json::{Value, json};

use super::cluster_jobs::{ADMIN_PASSWORD, basic};
use super::cluster_support::{Cluster, Ports, TempDir, addr, config, stop, wait_for};

const INDICES: [&str; 3] = ["s-1", "s-2", "s-3"];
const ALL: &str = "s-1,s-2,s-3";

pub(crate) async fn send(
    node: &QuorixNode,
    auth: Option<&str>,
    method: &str,
    path: &str,
    body: &str,
    extra: &[(&str, &str)],
) -> (u16, Value) {
    let mut headers = extra.to_vec();
    if let Some(auth) = auth {
        headers.push(("authorization", auth));
    }
    let reply = http_request_with(addr(node), method, path, body, &headers)
        .await
        .expect("http request");
    let value = serde_json::from_str(&reply.body).unwrap_or(Value::String(reply.body));
    (reply.status, value)
}

pub(crate) async fn ok(
    node: &QuorixNode,
    auth: Option<&str>,
    method: &str,
    path: &str,
    body: &str,
) -> Value {
    let (status, value) = send(node, auth, method, path, body, &[]).await;
    assert!(status == 200 || status == 201, "{method} {path}: {value}");
    value
}

/// Three indices of one shard without replicas, with the same documents wherever they are made.
async fn fill(node: &QuorixNode, auth: Option<&str>) {
    for (which, index) in INDICES.iter().enumerate() {
        let mapping = json!({
            "settings": {"number_of_shards": 1, "number_of_replicas": 0},
            "mappings": {"properties": {
                "n": {"type": "long"}, "k": {"type": "keyword"}, "t": {"type": "text"}}},
            "aliases": {"only-a": {"filter": {"term": {"k": "a"}}}}});
        ok(
            node,
            auth,
            "PUT",
            &format!("/{index}"),
            &mapping.to_string(),
        )
        .await;
        let mut bulk = String::new();
        for doc in 0..8 {
            let words = "red ".repeat(1 + (doc + which) % 3);
            bulk.push_str(&format!("{{\"index\":{{\"_id\":\"{index}-{doc}\"}}}}\n"));
            bulk.push_str(&format!(
                "{{\"n\":{},\"k\":\"{}\",\"t\":\"{words}fox number {doc}\"}}\n",
                doc % 4,
                ["a", "b", "c"][(doc + which) % 3],
            ));
        }
        let done = ok(
            node,
            auth,
            "POST",
            &format!("/{index}/_bulk?refresh=true"),
            &bulk,
        )
        .await;
        assert_eq!(done["errors"], false, "{done}");
    }
}

/// Waits until the indices are placed and asserts that no node holds all of them.
async fn spread(cluster: &Cluster) {
    spread_of(cluster, &INDICES).await;
}

/// The same for other indices.
pub(crate) async fn spread_of(cluster: &Cluster, indices: &[&str]) {
    for index in indices {
        cluster.wait_in_sync(index, 1).await;
    }
    let nodes: BTreeSet<&str> = indices
        .iter()
        .filter_map(|index| cluster.agreed_primary(index))
        .collect();
    assert!(nodes.len() > 1, "the indices are all on one node");
}

/// What may differ: the time taken and the node that is named.
pub(crate) fn comparable(value: &mut Value) {
    match value {
        Value::Object(map) => {
            map.remove("took");
            map.remove("_node");
            map.values_mut().for_each(comparable);
        }
        Value::Array(list) => list.iter_mut().for_each(comparable),
        _ => {}
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn searches_over_three_nodes_answer_like_one_node() {
    let dir = TempDir::new("search-solo");
    let mut alone = config("s", &dir, Vec::new(), Ports::default());
    alone.initial_cluster_manager_nodes = vec!["s".to_owned()];
    let solo = QuorixNode::start(alone)
        .await
        .expect("start the single node");
    let cluster = Cluster::start("search-spread").await;
    wait_for("the single node to have a leader", || async {
        send(&solo, None, "GET", "/_cluster/health", "", &[])
            .await
            .0
            == 200
    })
    .await;
    fill(&solo, None).await;
    fill(cluster.node("a"), None).await;
    spread(&cluster).await;

    let searches = [
        json!({"query": {"match": {"t": "red"}}, "size": 30}),
        json!({"query": {"match": {"t": "red fox"}}, "from": 3, "size": 5}),
        json!({"query": {"match_all": {}}, "size": 30}),
        json!({"sort": [{"n": "desc"}], "size": 9}),
        json!({"sort": [{"k": "asc"}, {"n": "asc"}], "from": 4, "size": 7}),
        json!({"sort": [{"n": "asc"}, "_score"], "search_after": [1, 0.0], "size": 6,
            "query": {"match": {"t": "red"}}}),
        json!({"track_total_hits": false, "size": 4}),
        json!({"track_total_hits": 5, "size": 2}),
        json!({"query": {"match": {"t": "red"}}, "min_score": 0.2, "size": 30}),
        json!({"query": {"match": {"t": "red"}}, "terminate_after": 4}),
        json!({"query": {"match": {"t": "fox"}}, "post_filter": {"term": {"k": "b"}}}),
        json!({"query": {"match": {"t": "red"}}, "collapse": {"field": "k"}}),
        json!({"sort": [{"n": "desc"}], "collapse": {"field": "n", "inner_hits":
            {"name": "same", "size": 3, "sort": [{"k": "asc"}]}}}),
        json!({"query": {"match": {"t": "fox"}}, "rescore": {"window_size": 4, "query":
            {"rescore_query": {"match": {"t": "red"}}, "rescore_query_weight": 3.0}}}),
        json!({"query": {"match": {"t": "red"}}, "highlight": {"fields": {"t": {}}},
            "fields": ["n"], "docvalue_fields": ["k"], "version": true,
            "seq_no_primary_term": true, "_source": ["n"], "size": 6}),
        json!({"query": {"match": {"t": {"query": "red", "_name": "r"}}}, "explain": true,
            "size": 3}),
        json!({"size": 0}),
    ];
    let node = cluster.node("a");
    let mut requests: Vec<(&str, String, String)> = Vec::new();
    for search in &searches {
        requests.push(("POST", format!("/{ALL}/_search"), search.to_string()));
    }
    requests.push(("GET", "/only-a/_search?size=30".to_owned(), String::new()));
    requests.push((
        "POST",
        "/only-a/_search".to_owned(),
        json!({"query": {"match": {"t": "red"}}, "size": 4}).to_string(),
    ));
    requests.push(("GET", "/only-a/_count".to_owned(), String::new()));
    requests.push((
        "POST",
        "/only-a/_count".to_owned(),
        json!({"query": {"term": {"n": 1}}}).to_string(),
    ));
    requests.push((
        "GET",
        "/_cat/count/only-a?format=json&h=count".to_owned(),
        String::new(),
    ));
    let msearch = format!(
        "{{\"index\":\"{ALL}\"}}\n{}\n{{\"index\":\"only-a\"}}\n{{\"size\":2}}\n",
        searches[11]
    );
    requests.push(("POST", "/_msearch".to_owned(), msearch));

    for (method, path, body) in &requests {
        let (wanted_status, mut wanted) = send(&solo, None, method, path, body, &[]).await;
        let (status, mut answer) = send(node, None, method, path, body, &[]).await;
        comparable(&mut wanted);
        comparable(&mut answer);
        assert_eq!(status, wanted_status, "{path} {body}: {answer}");
        assert_eq!(answer, wanted, "{path} {body}");
    }

    // A profile has an entry for the shard of every node.
    let profiled = ok(
        node,
        None,
        "POST",
        &format!("/{ALL}/_search"),
        r#"{"profile":true,"query":{"match":{"t":"red"}}}"#,
    )
    .await;
    let shards = profiled["profile"]["shards"].as_array().expect("profile");
    assert_eq!(shards.len(), 3, "{profiled}");

    // The phases are told on request and counted on the node that was asked.
    let path = format!("/{ALL}/_search?phase_took=true");
    let timed = ok(node, None, "GET", &path, "").await;
    assert!(timed["phase_took"]["query"].is_u64(), "{timed}");
    let stats = ok(node, None, "GET", "/_nodes/_local/stats/indices/search", "").await;
    let request = stats["nodes"]
        .as_object()
        .and_then(|nodes| nodes.values().next())
        .map(|node| &node["indices"]["search"]["request"])
        .expect("a node");
    for phase in ["took", "query", "fetch", "expand"] {
        assert!(
            request[phase]["total"].as_u64() > Some(0),
            "{phase}: {request}"
        );
    }

    // The header of a step means nothing when a client sends it.
    let (status, answer) = send(
        node,
        None,
        "POST",
        &format!("/{ALL}/_search"),
        r#"{"size":1}"#,
        &[("x-quorix-search-step", "query")],
    )
    .await;
    assert_eq!(status, 200);
    assert_eq!(answer["hits"]["total"]["value"], 24, "{answer}");

    cluster.shutdown().await;
    stop(solo).await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_lost_node_fails_its_shards_only() {
    let mut cluster = Cluster::start("search-lost").await;
    fill(cluster.node("a"), None).await;
    spread(&cluster).await;
    let lost = INDICES
        .iter()
        .filter_map(|index| cluster.agreed_primary(index))
        .find(|name| *name != "a")
        .expect("an index away from the first node");
    let there = INDICES
        .iter()
        .filter(|index| cluster.agreed_primary(index) == Some(lost))
        .count();
    cluster.stop(lost).await;

    let node = cluster.node("a");
    let path = format!("/{ALL}/_search?size=30");
    let answer = ok(node, None, "GET", &path, "").await;
    assert_eq!(answer["_shards"]["total"], 3, "{answer}");
    assert_eq!(answer["_shards"]["failed"], there, "{answer}");
    assert_eq!(
        answer["hits"]["total"]["value"],
        8 * (3 - there),
        "{answer}"
    );

    let strict = format!("{path}&allow_partial_search_results=false");
    let (status, answer) = send(node, None, "GET", &strict, "", &[]).await;
    assert_eq!(status, 503, "{answer}");
    assert_eq!(
        answer["error"]["type"], "search_phase_execution_exception",
        "{answer}"
    );
    cluster.shutdown().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn every_node_applies_the_rules_of_the_user_itself() {
    let cluster = Cluster::start_with("search-rules", &[], true).await;
    let node = cluster.node("a");
    let engine = std::sync::Arc::clone(node.engine().expect("engine"));
    tokio::task::spawn_blocking(move || engine.bootstrap_initial_admin(ADMIN_PASSWORD))
        .await
        .expect("task")
        .expect("the administrator");
    let admin = basic("admin", ADMIN_PASSWORD);
    wait_for("the administrator on every node", || async {
        cluster.alive().iter().all(|name| {
            !cluster
                .node(name)
                .engine()
                .expect("engine")
                .has_no_internal_users()
        })
    })
    .await;
    fill(node, Some(&admin)).await;
    spread(&cluster).await;
    let role = json!({"index_permissions": [{"index_patterns": ["s-*"],
        "dls": "{\"term\":{\"k\":\"a\"}}", "fls": ["~t"],
        "allowed_actions": ["indices_all"]}]});
    ok(
        node,
        Some(&admin),
        "PUT",
        "/_plugins/_security/api/roles/only_a",
        &role.to_string(),
    )
    .await;
    ok(
        node,
        Some(&admin),
        "PUT",
        "/_plugins/_security/api/internalusers/reader",
        r#"{"password":"R3ader-pass-1!"}"#,
    )
    .await;
    ok(
        node,
        Some(&admin),
        "PUT",
        "/_plugins/_security/api/rolesmapping/only_a",
        r#"{"users":["reader"]}"#,
    )
    .await;
    let reader = basic("reader", "R3ader-pass-1!");
    let path = format!("/{ALL}/_search?size=30");
    for name in cluster.alive() {
        wait_for("the role on every node", || async {
            let (status, answer) =
                send(cluster.node(name), Some(&reader), "GET", &path, "", &[]).await;
            status == 200
                && answer["hits"]["hits"].as_array().is_some_and(|hits| {
                    !hits.is_empty() && hits.iter().all(|hit| hit["_source"]["k"] == "a")
                })
        })
        .await;
    }
    let answer = ok(node, Some(&reader), "GET", &path, "").await;
    let hits = answer["hits"]["hits"].as_array().expect("hits");
    assert_eq!(answer["hits"]["total"]["value"], hits.len(), "{answer}");
    assert!(
        hits.iter().all(|hit| hit["_source"]["t"].is_null()),
        "{answer}"
    );
    cluster.shutdown().await;
}

/// Every page of a scroll, without the id that differs, and the id of the last one.
async fn pages(node: &QuorixNode, search: &str) -> (Vec<Value>, String) {
    let path = format!("/{ALL}/_search?scroll=1m");
    let mut page = ok(node, None, "POST", &path, search).await;
    let mut all = Vec::new();
    loop {
        let id = page["_scroll_id"].as_str().expect("a scroll id").to_owned();
        let empty = page["hits"]["hits"].as_array().is_none_or(Vec::is_empty);
        page.as_object_mut().expect("answer").remove("_scroll_id");
        comparable(&mut page);
        all.push(page);
        if empty {
            return (all, id);
        }
        assert!(all.len() < 30, "the scroll does not end");
        let next = json!({"scroll": "1m", "scroll_id": id}).to_string();
        page = ok(node, None, "POST", "/_search/scroll", &next).await;
    }
}

async fn open_pit(node: &QuorixNode) -> String {
    let path = format!("/{ALL}/_search/point_in_time?keep_alive=1m");
    let made = ok(node, None, "POST", &path, "").await;
    assert_eq!(made["_shards"]["successful"], 3, "{made}");
    made["pit_id"].as_str().expect("a pit id").to_owned()
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn scrolls_and_points_in_time_over_three_nodes_page_like_one_node() {
    let dir = TempDir::new("scroll-solo");
    let mut alone = config("s", &dir, Vec::new(), Ports::default());
    alone.initial_cluster_manager_nodes = vec!["s".to_owned()];
    let solo = QuorixNode::start(alone)
        .await
        .expect("start the single node");
    let cluster = Cluster::start("scroll-spread").await;
    wait_for("the single node to have a leader", || async {
        send(&solo, None, "GET", "/_cluster/health", "", &[])
            .await
            .0
            == 200
    })
    .await;
    fill(&solo, None).await;
    fill(cluster.node("a"), None).await;
    spread(&cluster).await;
    let node = cluster.node("a");

    for search in [
        json!({"sort": [{"n": "desc"}], "size": 5}),
        json!({"query": {"match": {"t": "red"}}, "size": 7}),
        json!({"size": 10}),
        json!({"size": 5, "aggs": {"by": {"terms": {"field": "k"}}, "most":
            {"max": {"field": "n"}}}}),
    ] {
        let (wanted, solo_id) = pages(&solo, &search.to_string()).await;
        let close = json!({"scroll_id": [solo_id]}).to_string();
        let closed = ok(&solo, None, "DELETE", "/_search/scroll", &close).await;
        assert_eq!(closed["num_freed"], 1, "{closed}");
        let (answer, id) = pages(node, &search.to_string()).await;
        assert_eq!(answer, wanted, "{search}");

        let close = json!({"scroll_id": [id]}).to_string();
        let closed = ok(node, None, "DELETE", "/_search/scroll", &close).await;
        assert_eq!(closed["num_freed"], 3, "{closed}");
        let next = json!({"scroll_id": id}).to_string();
        let (status, answer) = send(node, None, "POST", "/_search/scroll", &next, &[]).await;
        assert_eq!(status, 404, "{answer}");
    }

    let wanted_pit = open_pit(&solo).await;
    let pit = open_pit(node).await;
    // A later write is not seen by the point in time.
    let late = r#"{"n":9,"k":"a","t":"late"}"#;
    ok(node, None, "PUT", "/s-1/_doc/late?refresh=true", late).await;
    let search = |id: &str, after: Option<&Value>| {
        let mut body = json!({"pit": {"id": id}, "sort": [{"n": "desc"}, {"k": "asc"}],
            "size": 5, "query": {"match_all": {}},
            "aggs": {"by": {"terms": {"field": "k"}}, "sum": {"sum": {"field": "n"}}}});
        if let Some(after) = after {
            body["search_after"] = after.clone();
        }
        body.to_string()
    };
    let mut after: Option<Value> = None;
    for _ in 0..3 {
        let body = search(&wanted_pit, after.as_ref());
        let mut wanted = ok(&solo, None, "POST", "/_search", &body).await;
        let body = search(&pit, after.as_ref());
        let raw = http_request_with(addr(node), "POST", "/_search", &body, &[])
            .await
            .expect("http request");
        // The point in time comes first, as the id over the nodes.
        let start = format!("{{\"pit_id\":\"{pit}\",\"took\":");
        assert!(raw.body.starts_with(&start), "{}", raw.body);
        let mut answer: Value = serde_json::from_str(&raw.body).expect("json");
        comparable(&mut wanted);
        comparable(&mut answer);
        wanted.as_object_mut().expect("answer").remove("pit_id");
        answer.as_object_mut().expect("answer").remove("pit_id");
        assert_eq!(answer, wanted);
        after = answer["hits"]["hits"]
            .as_array()
            .and_then(|hits| hits.last())
            .map(|hit| hit["sort"].clone());
    }
    let close = json!({"pit_id": [pit]}).to_string();
    let closed = ok(node, None, "DELETE", "/_search/point_in_time", &close).await;
    assert_eq!(
        closed,
        json!({"pits": [{"pit_id": pit, "successful": true}]})
    );
    let body = search(&pit, None);
    let (status, answer) = send(node, None, "POST", "/_search", &body, &[]).await;
    assert_eq!(status, 404, "{answer}");
    let close = json!({"pit_id": [wanted_pit]}).to_string();
    let closed = ok(&solo, None, "DELETE", "/_search/point_in_time", &close).await;
    assert_eq!(closed["pits"][0]["successful"], true, "{closed}");

    cluster.shutdown().await;
    stop(solo).await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_scroll_reports_the_shards_of_a_lost_node() {
    let mut cluster = Cluster::start("scroll-lost").await;
    fill(cluster.node("a"), None).await;
    spread(&cluster).await;
    let lost = INDICES
        .iter()
        .filter_map(|index| cluster.agreed_primary(index))
        .find(|name| *name != "a")
        .expect("an index away from the first node");
    let there = INDICES
        .iter()
        .filter(|index| cluster.agreed_primary(index) == Some(lost))
        .count();
    let path = format!("/{ALL}/_search?scroll=1m");
    let first = ok(cluster.node("a"), None, "POST", &path, r#"{"size":2}"#).await;
    let next = json!({"scroll": "1m", "scroll_id": first["_scroll_id"]}).to_string();
    cluster.stop(lost).await;

    let node = cluster.node("a");
    let page = ok(node, None, "POST", "/_search/scroll", &next).await;
    assert_eq!(page["_shards"]["total"], 3, "{page}");
    assert_eq!(page["_shards"]["failed"], there, "{page}");
    assert_eq!(
        page["_shards"]["failures"][0]["reason"]["type"], "search_context_missing_exception",
        "{page}"
    );
    // Closing does not fail over the node that is gone.
    let closed = ok(node, None, "DELETE", "/_search/scroll", &next).await;
    assert_eq!(closed["succeeded"], true, "{closed}");
    cluster.shutdown().await;
}

/// The `_id`s of every page of a scroll over all indices.
async fn collect_scroll(target: &QuorixNode) -> Vec<String> {
    let mut ids = Vec::new();
    let path = format!("/{ALL}/_search?scroll=1m");
    let mut page = ok(target, None, "POST", &path, r#"{"size":5}"#).await;
    let scroll_id = page["_scroll_id"].as_str().expect("scroll_id").to_owned();
    loop {
        let hits = page["hits"]["hits"].as_array().expect("hits");
        if hits.is_empty() {
            break;
        }
        for hit in hits {
            ids.push(hit["_id"].as_str().expect("_id").to_owned());
        }
        let next = json!({"scroll": "1m", "scroll_id": scroll_id}).to_string();
        page = ok(target, None, "POST", "/_search/scroll", &next).await;
    }
    let close = json!({"scroll_id": [scroll_id]}).to_string();
    let (status, closed) = send(target, None, "DELETE", "/_search/scroll", &close, &[]).await;
    assert_eq!(
        status,
        200,
        "{scroll_id} after {} documents: {closed}",
        ids.len()
    );
    ids
}

/// The `_id`s and `_shard_doc` values of every page over a point in time.
async fn collect_pit(target: &QuorixNode) -> (Vec<String>, Vec<i64>) {
    let pit = open_pit(target).await;
    let mut ids = Vec::new();
    let mut sort_keys = Vec::new();
    let mut after: Option<Value> = None;
    loop {
        let mut body = json!({
            "pit": {"id": pit, "keep_alive": "1m"},
            "size": 5,
            "sort": [{"n": "desc"}, {"_shard_doc": "asc"}],
            "query": {"match_all": {}}
        });
        if let Some(cursor) = &after {
            body["search_after"] = cursor.clone();
        }
        let page = ok(target, None, "POST", "/_search", &body.to_string()).await;
        let hits = page["hits"]["hits"].as_array().expect("hits");
        if hits.is_empty() {
            break;
        }
        for hit in hits {
            ids.push(hit["_id"].as_str().expect("_id").to_owned());
            sort_keys.push(hit["sort"][1].as_i64().expect("_shard_doc"));
        }
        after = hits.last().map(|hit| hit["sort"].clone());
    }
    let close = json!({"pit_id": [pit]}).to_string();
    let _ = ok(target, None, "DELETE", "/_search/point_in_time", &close).await;
    (ids, sort_keys)
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn scroll_and_pit_shard_doc_visit_every_doc_once_across_three_nodes() {
    let dir = TempDir::new("shard-doc-solo");
    let mut alone = config("s", &dir, Vec::new(), Ports::default());
    alone.initial_cluster_manager_nodes = vec!["s".to_owned()];
    let solo = QuorixNode::start(alone)
        .await
        .expect("start the single node");
    let cluster = Cluster::start("shard-doc").await;
    wait_for("solo ready", || async {
        send(&solo, None, "GET", "/", "", &[]).await.0 == 200
    })
    .await;
    fill(&solo, None).await;
    fill(cluster.node("a"), None).await;
    spread(&cluster).await;
    let node = cluster.node("a");

    let expected_scroll = collect_scroll(&solo).await;
    let actual_scroll = collect_scroll(node).await;
    let scroll_set: BTreeSet<&str> = actual_scroll.iter().map(String::as_str).collect();
    assert_eq!(actual_scroll.len(), 24);
    assert_eq!(scroll_set.len(), 24);
    assert_eq!(actual_scroll, expected_scroll);

    let (solo_ids, solo_sd) = collect_pit(&solo).await;
    let (cluster_ids, cluster_sd) = collect_pit(node).await;
    let id_set: BTreeSet<&str> = cluster_ids.iter().map(String::as_str).collect();
    let sd_set: BTreeSet<i64> = cluster_sd.iter().copied().collect();
    assert_eq!(cluster_ids.len(), 24);
    assert_eq!(id_set.len(), 24);
    assert_eq!(sd_set.len(), 24);
    assert_eq!(cluster_ids, solo_ids);
    assert_eq!(cluster_sd, solo_sd);

    cluster.shutdown().await;
    stop(solo).await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn three_shards_on_three_nodes_match_one_node_hits_scores_and_aggs() {
    let dir = TempDir::new("split-parity-solo");
    let mut alone = config("s", &dir, Vec::new(), Ports::default());
    alone.initial_cluster_manager_nodes = vec!["s".to_owned()];
    let solo = QuorixNode::start(alone).await.expect("start solo");
    let cluster = Cluster::start("split-parity").await;
    wait_for("solo ready", || async {
        send(&solo, None, "GET", "/_cluster/health", "", &[])
            .await
            .0
            == 200
    })
    .await;

    let settings = json!({
        "settings": { "number_of_shards": 3, "number_of_replicas": 0 },
        "mappings": {
            "properties": {
                "t": { "type": "text" },
                "k": { "type": "keyword" },
                "n": { "type": "long" }
            }
        }
    })
    .to_string();
    let one_shard_settings = json!({
        "settings": { "number_of_shards": 1, "number_of_replicas": 0 },
        "mappings": {
            "properties": {
                "t": { "type": "text" },
                "k": { "type": "keyword" },
                "n": { "type": "long" }
            }
        }
    })
    .to_string();
    let mut bulk = String::new();
    let texts = [
        "red fox jumps",
        "blue wolf runs",
        "red wolf sleeps",
        "green fox red",
        "amber hawk flies",
        "red hawk jumps",
    ];
    let keys = ["alpha", "beta", "gamma", "delta"];
    for i in 0..48_u64 {
        bulk.push_str(&format!("{{\"index\":{{\"_id\":\"d-{i}\"}}}}\n"));
        bulk.push_str(
            &json!({
                "t": texts[(i as usize) % texts.len()],
                "k": keys[(i as usize) % keys.len()],
                "n": (i * 7) % 29,
            })
            .to_string(),
        );
        bulk.push('\n');
    }

    ok(&solo, None, "PUT", "/items", &settings).await;
    ok(&solo, None, "PUT", "/items1", &one_shard_settings).await;
    ok(&solo, None, "POST", "/items/_bulk?refresh=true", &bulk).await;
    ok(&solo, None, "POST", "/items1/_bulk?refresh=true", &bulk).await;

    ok(cluster.node("a"), None, "PUT", "/items", &settings).await;
    wait_for("three split shards placed across three nodes", || async {
        let state = cluster.node("a").cluster_core().expect("core").state();
        let Some(meta) = state.index_by_name("items") else {
            return false;
        };
        let nodes: std::collections::BTreeSet<_> = meta
            .unit_allocations()
            .filter_map(|(_, a)| a.primary.clone())
            .collect();
        meta.is_split()
            && meta.unit_count() == 3
            && meta
                .unit_allocations()
                .all(|(_, a)| a.primary.is_some() && a.in_sync.len() == 1)
            && nodes.len() == 3
    })
    .await;
    ok(
        cluster.node("a"),
        None,
        "POST",
        "/items/_bulk?refresh=true",
        &bulk,
    )
    .await;

    let query = json!({
        "query": { "match": { "t": "red fox" } },
        "size": 50,
        "aggs": {
            "by_k": { "terms": { "field": "k", "size": 10 } },
            "n_stats": { "stats": { "field": "n" } },
            "u_k": { "cardinality": { "field": "k" } },
            "p_n": { "percentiles": { "field": "n", "percents": [50, 95] } }
        }
    })
    .to_string();

    let solo_ans = ok(&solo, None, "POST", "/items/_search", &query).await;
    let dist_ans = ok(cluster.node("a"), None, "POST", "/items/_search", &query).await;
    assert_eq!(dist_ans["_shards"]["total"], 3, "{dist_ans}");
    assert_eq!(dist_ans["_shards"]["successful"], 3, "{dist_ans}");
    assert_eq!(dist_ans["_shards"]["failed"], 0, "{dist_ans}");
    assert_eq!(dist_ans["hits"]["total"], solo_ans["hits"]["total"]);
    assert_eq!(dist_ans["hits"]["hits"], solo_ans["hits"]["hits"]);
    assert_eq!(dist_ans["aggregations"], solo_ans["aggregations"]);

    // With global statistics (`dfs_query_then_fetch`), three shards across three nodes also match
    // the hits and scores of a single-shard index.
    let dfs_solo1 = ok(
        &solo,
        None,
        "POST",
        "/items1/_search?search_type=dfs_query_then_fetch",
        &query,
    )
    .await;
    let dfs_dist = ok(
        cluster.node("a"),
        None,
        "POST",
        "/items/_search?search_type=dfs_query_then_fetch",
        &query,
    )
    .await;
    assert_eq!(dfs_dist["hits"]["total"], dfs_solo1["hits"]["total"]);
    let hit_scores = |v: &Value| -> Vec<(String, f64)> {
        v["hits"]["hits"]
            .as_array()
            .expect("hits")
            .iter()
            .map(|h| {
                (
                    h["_id"].as_str().expect("_id").to_owned(),
                    h["_score"].as_f64().expect("_score"),
                )
            })
            .collect()
    };
    let s1: std::collections::BTreeMap<String, f64> = hit_scores(&dfs_solo1).into_iter().collect();
    let sd: std::collections::BTreeMap<String, f64> = hit_scores(&dfs_dist).into_iter().collect();
    let s1_ids: BTreeSet<&String> = s1.keys().collect();
    let sd_ids: BTreeSet<&String> = sd.keys().collect();
    assert_eq!(s1_ids, sd_ids, "hit set diverged: {s1:?} vs {sd:?}");
    for (id, sc1) in &s1 {
        let scd = sd[id];
        assert!((sc1 - scd).abs() < 1e-5, "{id}: {sc1} vs {scd}");
    }
    cluster.shutdown().await;
    stop(solo).await;
}
