//! Aggregations over indices that live on different nodes give the bytes of one node with all of
//! them.

use quorix_cli::{QuorixNode, http_request_with};
use serde_json::{Value, json};

use super::cluster_search::{comparable, ok, send, spread_of};
use super::cluster_support::{Cluster, Ports, TempDir, addr, config, stop, wait_for};

const INDICES: [&str; 4] = ["g-1", "g-2", "g-3", "g-4"];
const ALL: &str = "g-1,g-2,g-3,g-4";
/// An index without a document.
const EMPTY: &str = "g-0";

fn mapping(index: &str) -> Value {
    // The last index knows nothing but the number.
    let fields = if index == "g-4" {
        json!({"n": {"type": "long"}})
    } else {
        json!({
            "n": {"type": "long"}, "price": {"type": "double"}, "tag": {"type": "keyword"},
            "other": {"type": "keyword"}, "flag": {"type": "boolean"}, "ip": {"type": "ip"},
            "on": {"type": "date", "format": "yyyy-MM-dd HH:mm||epoch_millis"},
            "place": {"type": "geo_point"}, "text": {"type": "text"},
            "parts": {"type": "nested", "properties": {
                "size": {"type": "long"}, "color": {"type": "keyword"}}},
            "rel": {"type": "join", "relations": {"box": "item"}}})
    };
    json!({"settings": {"number_of_shards": 1, "number_of_replicas": 0},
        "mappings": {"dynamic": index != "g-4", "properties": fields},
        "aliases": {"g-red": {"filter": {"term": {"tag": "t1"}}}}})
}

/// Numbers are multiples of a quarter, so that sums do not depend on their order.
async fn fill(node: &QuorixNode) {
    for (which, index) in INDICES.iter().enumerate() {
        ok(
            node,
            None,
            "PUT",
            &format!("/{index}"),
            &mapping(index).to_string(),
        )
        .await;
        let mut bulk = String::new();
        for at in 0..40_usize {
            let i = at + which * 40;
            let doc = if index == &"g-4" {
                json!({"n": i % 7})
            } else {
                json!({"n": i % 7, "price": ((i * 37 % 101) as f64) * 0.25 - 3.0,
                    "tag": format!("t{}", i * i % 9), "other": format!("o{}", i % 4),
                    "flag": i % 3 == 0, "ip": format!("10.0.{}.{}", i % 3, i * 7 % 50),
                    "on": format!("2025-0{}-1{} 0{}:30", 1 + i % 4, i % 9, i % 10),
                    "place": {"lat": (i * 29 % 90) as f64 * 0.25,
                        "lon": (i * 31 % 120) as f64 * 0.25 + 20.0},
                    "text": format!("{} fox number {}", "red ".repeat(1 + i % 3), i % 5),
                    "parts": [{"size": i % 5, "color": format!("c{}", i % 3)},
                        {"size": i % 11, "color": "c9"}],
                    "rel": if i % 4 == 0 { json!("box") }
                        else { json!({"name": "item", "parent": format!("{index}-{}", at / 4 * 4)}) }})
            };
            bulk.push_str(&format!(
                "{{\"index\":{{\"_id\":\"{index}-{at}\",\"routing\":\"r\"}}}}\n{doc}\n"
            ));
        }
        let path = format!("/{index}/_bulk?refresh=true");
        let done = ok(node, None, "POST", &path, &bulk).await;
        assert_eq!(done["errors"], false, "{done}");
    }
    ok(
        node,
        None,
        "PUT",
        &format!("/{EMPTY}"),
        &mapping(EMPTY).to_string(),
    )
    .await;
}

async fn raw(node: &QuorixNode, path: &str, body: &str) -> (u16, String) {
    let reply = http_request_with(addr(node), "POST", path, body, &[])
        .await
        .expect("http request");
    // Only the time taken may differ.
    let text = match reply.body.split_once("\"took\":") {
        Some((head, tail)) => {
            format!(
                "{head}{}",
                tail.trim_start_matches(|c: char| c.is_ascii_digit())
            )
        }
        None => reply.body,
    };
    // Nor do failures name the same nodes.
    let mut parts = text.split("\"node\":\"");
    let mut out = parts.next().unwrap_or_default().to_owned();
    for part in parts {
        out.push_str("\"node\":\"");
        out.push_str(part.find('"').map_or(part, |end| &part[end..]));
    }
    (reply.status, out)
}

/// Whether two answers are the same but for the rounding of their numbers.
fn nearly(a: &Value, b: &Value) -> bool {
    match (a, b) {
        (Value::Number(a), Value::Number(b)) => match (a.as_f64(), b.as_f64()) {
            (Some(a), Some(b)) => (a - b).abs() <= 1e-9 * a.abs().max(1.0),
            _ => false,
        },
        (Value::Array(a), Value::Array(b)) => {
            a.len() == b.len() && a.iter().zip(b).all(|(a, b)| nearly(a, b))
        }
        (Value::Object(a), Value::Object(b)) => {
            a.len() == b.len()
                && a.iter()
                    .all(|(key, a)| b.get(key).is_some_and(|b| nearly(a, b)))
        }
        _ => a == b,
    }
}

/// Every kind once, most of them with aggregations inside.
fn trees() -> Vec<(&'static str, Value)> {
    let sub = json!({"mean": {"avg": {"field": "price"}},
        "tags": {"terms": {"field": "tag", "size": 2}}});
    let kind = |body: Value| {
        let mut body = body;
        body["aggs"] = sub.clone();
        json!({ "x": body })
    };
    let metric = |body: Value| json!({"by": {"terms": {"field": "other"}, "aggs": {"x": body}}});
    let pipe = |more: Value| {
        let mut subs = json!({"s": {"sum": {"field": "price"}}, "m": {"max": {"field": "price"}}});
        if let (Some(subs), Value::Object(more)) = (subs.as_object_mut(), more) {
            subs.extend(more);
        }
        json!({"by": {"histogram": {"field": "n", "interval": 1}, "aggs": subs}})
    };
    let beside = |body: Value| {
        json!({"by": {"terms": {"field": "tag"}, "aggs": {"s": {"sum": {"field": "price"}}}},
            "x": body})
    };
    vec![
        (
            "terms",
            kind(json!({"terms": {"field": "tag", "size": 3, "shard_size": 4,
            "show_term_doc_count_error": true}, "meta": {"b": 1, "a": 2}})),
        ),
        (
            "terms by a metric",
            kind(json!({"terms": {"field": "tag", "size": 3, "shard_size": 9,
            "order": [{"mean": "desc"}, {"_key": "asc"}]}})),
        ),
        (
            "terms of numbers",
            kind(json!({"terms": {"field": "n", "min_doc_count": 2}})),
        ),
        (
            "terms of a script",
            kind(json!({"terms": {"script": {"source": "doc['n'].value * 2"}}})),
        ),
        (
            "histogram of a script",
            kind(json!({"histogram": {"script": {"source": "doc['n'].value * 3"}, "interval": 4}})),
        ),
        (
            "terms of booleans",
            kind(json!({"terms": {"field": "flag", "missing": false}})),
        ),
        (
            "terms of dates",
            kind(json!({"terms": {"field": "on", "size": 4,
            "order": {"_key": "asc"}}})),
        ),
        (
            "multi_terms",
            kind(json!({"multi_terms": {"size": 4, "shard_size": 100,
            "terms": [{"field": "tag"}, {"field": "n"}]}})),
        ),
        (
            "rare_terms that the indices with the field refuse",
            kind(json!({"rare_terms": {"field": "price", "max_doc_count": 1}})),
        ),
        (
            "rare_terms of keywords",
            kind(json!({"rare_terms": {"field": "tag", "max_doc_count": 8}})),
        ),
        (
            "significant_terms",
            json!({"some": {"filter": {"range": {"n": {"gte": 4}}}, "aggs":
            {"x": {"significant_terms": {"field": "other", "min_doc_count": 1}}}}}),
        ),
        (
            "significant_text",
            json!({"some": {"filter": {"term": {"other": "o1"}}, "aggs":
            {"x": {"significant_text": {"field": "text", "min_doc_count": 1}}}}}),
        ),
        (
            "histogram",
            kind(
                json!({"histogram": {"field": "price", "interval": 5, "offset": 1,
            "extended_bounds": {"min": -10, "max": 40}}}),
            ),
        ),
        (
            "keyed histogram",
            kind(
                json!({"histogram": {"field": "n", "interval": 2, "keyed": true,
            "order": {"_count": "asc"}}}),
            ),
        ),
        (
            "date_histogram",
            kind(json!({"date_histogram": {"field": "on",
            "calendar_interval": "month", "time_zone": "Europe/Istanbul"}})),
        ),
        (
            "formatted date_histogram",
            kind(json!({"date_histogram": {"field": "on", "keyed": true,
            "fixed_interval": "20d", "format": "dd/MM/yyyy"}})),
        ),
        (
            "auto_date_histogram",
            kind(json!({"auto_date_histogram": {"field": "on", "buckets": 5}})),
        ),
        (
            "variable_width_histogram",
            json!({"x": {"variable_width_histogram":
            {"field": "n", "buckets": 7}}}),
        ),
        (
            "range",
            kind(json!({"range": {"field": "price", "keyed": true, "ranges":
            [{"to": 5}, {"key": "z", "from": 5, "to": 9}, {"from": 9}]}})),
        ),
        (
            "date_range",
            kind(json!({"date_range": {"field": "on", "ranges":
            [{"to": "now-1d/d"}, {"from": "2025-02-01 00:00", "to": "now/d"}]}})),
        ),
        (
            "ip_range",
            kind(json!({"ip_range": {"field": "ip", "ranges":
            [{"to": "10.0.1.0"}, {"mask": "10.0.1.0/24"}]}})),
        ),
        (
            "geo_distance",
            kind(json!({"geo_distance": {"field": "place", "origin": "5,30",
            "unit": "km", "ranges": [{"to": 500}, {"from": 500}]}})),
        ),
        (
            "geohash_grid",
            kind(json!({"geohash_grid": {"field": "place", "precision": 2}})),
        ),
        (
            "geotile_grid",
            kind(json!({"geotile_grid": {"field": "place", "precision": 4}})),
        ),
        (
            "filter",
            kind(json!({"filter": {"range": {"on": {"lt": "now/d"}}}})),
        ),
        (
            "filters",
            kind(json!({"filters": {"other_bucket": true, "filters":
            {"z": {"term": {"tag": "t0"}}, "a": {"term": {"tag": "t1"}}}}})),
        ),
        (
            "adjacency_matrix",
            kind(json!({"adjacency_matrix": {"filters":
            {"z": {"term": {"tag": "t0"}}, "a": {"term": {"other": "o1"}}}}})),
        ),
        ("missing", kind(json!({"missing": {"field": "tag"}}))),
        ("global", kind(json!({"global": {}}))),
        ("sampler", kind(json!({"sampler": {"shard_size": 5}}))),
        (
            "diversified_sampler",
            kind(json!({"diversified_sampler":
            {"shard_size": 6, "field": "other", "max_docs_per_value": 1}})),
        ),
        (
            "nested",
            json!({"x": {"nested": {"path": "parts"}, "aggs": {
            "colors": {"terms": {"field": "parts.color"}, "aggs": {
                "size": {"stats": {"field": "parts.size"}},
                "back": {"reverse_nested": {}, "aggs": {"mean": {"avg": {"field": "price"}}}}}}}}}),
        ),
        (
            "children",
            json!({"x": {"children": {"type": "item"}, "aggs":
            {"mean": {"avg": {"field": "price"}}}}}),
        ),
        (
            "parent",
            json!({"x": {"parent": {"type": "item"}, "aggs":
            {"mean": {"avg": {"field": "price"}}}}}),
        ),
        (
            "composite",
            kind(json!({"composite": {"size": 5, "sources": [
            {"t": {"terms": {"field": "tag", "missing_bucket": true}}},
            {"d": {"date_histogram": {"field": "on", "calendar_interval": "month",
                "format": "yyyy-MM"}}}]}})),
        ),
        (
            "avg",
            metric(json!({"avg": {"field": "price", "missing": 1}})),
        ),
        (
            "sum",
            metric(json!({"sum": {"field": "price", "format": "0.000"}})),
        ),
        ("min", metric(json!({"min": {"field": "on"}}))),
        ("max", metric(json!({"max": {"field": "on"}}))),
        (
            "value_count",
            metric(json!({"value_count": {"field": "tag"}})),
        ),
        ("stats", metric(json!({"stats": {"field": "price"}}))),
        (
            "extended_stats",
            metric(json!({"extended_stats": {"field": "n", "sigma": 3}})),
        ),
        (
            "cardinality",
            metric(json!({"cardinality": {"field": "ip"}})),
        ),
        (
            "weighted_avg",
            metric(json!({"weighted_avg": {"value": {"field": "price"},
            "weight": {"field": "n"}}})),
        ),
        (
            "percentiles",
            metric(json!({"percentiles": {"field": "price"}})),
        ),
        (
            "hdr percentiles",
            metric(json!({"percentiles": {"field": "n", "hdr":
            {"number_of_significant_value_digits": 2}}})),
        ),
        (
            "percentile_ranks",
            metric(json!({"percentile_ranks": {"field": "price",
            "values": [2, 8]}})),
        ),
        (
            "median_absolute_deviation",
            metric(json!({"median_absolute_deviation":
            {"field": "price"}})),
        ),
        (
            "geo_bounds",
            metric(json!({"geo_bounds": {"field": "place"}})),
        ),
        (
            "geo_centroid",
            json!({"x": {"geo_centroid": {"field": "place"}}}),
        ),
        (
            "matrix_stats",
            json!({"x": {"matrix_stats": {"fields": ["n"]}}}),
        ),
        (
            "scripted_metric",
            metric(json!({"scripted_metric": {
            "init_script": "state.n = 0", "map_script": "state.n += doc['n'].value",
            "combine_script": "return state.n",
            "reduce_script": "long all = 0; for (s in states) { all += s } return all"}})),
        ),
        (
            "top_metrics",
            metric(json!({"top_metrics": {"metrics": [{"field": "price"},
            {"field": "tag"}], "sort": {"on": "desc"}, "size": 2}})),
        ),
        (
            "top_hits",
            metric(json!({"top_hits": {"size": 3, "_source": ["n", "tag"]}})),
        ),
        (
            "decorated top_hits",
            metric(json!({"top_hits": {"size": 2, "from": 1,
            "sort": [{"n": "desc"}, {"price": {"order": "asc", "missing": "_last"}}],
            "version": true, "seq_no_primary_term": true, "explain": true,
            "highlight": {"fields": {"text": {}}}, "docvalue_fields": ["on"], "fields": ["tag"],
            "script_fields": {"twice": {"script": "doc['n'].value * 2"}}, "_source": false}})),
        ),
        (
            "nested top_hits",
            json!({"x": {"nested": {"path": "parts"}, "aggs": {"big":
            {"top_hits": {"size": 4, "sort": {"parts.size": "desc"}}}}}}),
        ),
        (
            "parent pipelines",
            pipe(json!({
            "d": {"derivative": {"buckets_path": "s"}},
            "c": {"cumulative_sum": {"buckets_path": "s"}},
            "l": {"serial_diff": {"buckets_path": "s", "lag": 2}},
            "f": {"moving_fn": {"buckets_path": "s", "window": 3,
                "script": "MovingFunctions.max(values)"}},
            "b": {"bucket_script": {"buckets_path": {"a": "s", "b": "m"},
                "script": "params.a - params.b"}},
            "k": {"bucket_selector": {"buckets_path": {"a": "_count"},
                "script": "params.a > 10"}},
            "o": {"bucket_sort": {"sort": [{"s": "desc"}], "size": 5}}})),
        ),
        (
            "avg_bucket",
            beside(json!({"avg_bucket": {"buckets_path": "by>s"}})),
        ),
        (
            "max_bucket",
            beside(json!({"max_bucket": {"buckets_path": "by>s"}})),
        ),
        (
            "min_bucket",
            beside(json!({"min_bucket": {"buckets_path": "by>s"}})),
        ),
        (
            "sum_bucket",
            beside(json!({"sum_bucket": {"buckets_path": "by>s"}})),
        ),
        (
            "stats_bucket",
            beside(json!({"stats_bucket": {"buckets_path": "by>s"}})),
        ),
        (
            "extended_stats_bucket",
            beside(json!({"extended_stats_bucket":
            {"buckets_path": "by>s"}})),
        ),
        (
            "percentiles_bucket",
            beside(json!({"percentiles_bucket": {"buckets_path": "by>s"}})),
        ),
        (
            "no field",
            json!({"x": {"terms": {"field": "nothing"}},
            "y": {"avg": {"field": "nothing"}}}),
        ),
    ]
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn aggregations_over_three_nodes_are_those_of_one_node() {
    let dir = TempDir::new("aggs-solo");
    let mut alone = config("s", &dir, Vec::new(), Ports::default());
    alone.initial_cluster_manager_nodes = vec!["s".to_owned()];
    let solo = QuorixNode::start(alone)
        .await
        .expect("start the single node");
    let cluster = Cluster::start("aggs-spread").await;
    wait_for("the single node to have a leader", || async {
        send(&solo, None, "GET", "/_cluster/health", "", &[])
            .await
            .0
            == 200
    })
    .await;
    fill(&solo).await;
    fill(cluster.node("a")).await;
    cluster.wait_in_sync(EMPTY, 1).await;
    spread_of(&cluster, &INDICES).await;

    let mut requests: Vec<(String, String, String)> = Vec::new();
    let red = json!({"match": {"text": "red"}});
    for (name, tree) in trees() {
        let path = format!("/{ALL}/_search");
        requests.push((
            name.to_owned(),
            path.clone(),
            json!({"size": 0, "aggs": tree}).to_string(),
        ));
        requests.push((
            format!("{name} with a query, hits and typed keys"),
            format!("{path}?typed_keys"),
            json!({"size": 3, "query": red, "aggs": tree,
                "post_filter": {"term": {"flag": true}}})
            .to_string(),
        ));
    }
    let tree = json!({"t": {"terms": {"field": "tag"}, "aggs": {"m": {"max": {"field": "on"}}}},
        "d": {"date_histogram": {"field": "on", "calendar_interval": "month"}}});
    for (name, path, body) in [
        (
            "a filtered alias",
            "/g-red/_search".to_owned(),
            json!({"size": 0, "aggs": tree}),
        ),
        (
            "an index without documents",
            format!("/{ALL},{EMPTY}/_search"),
            json!({"size": 0, "aggs": tree}),
        ),
        (
            "no match",
            format!("/{ALL}/_search"),
            json!({"size": 0, "query": {"term": {"tag": "none"}}, "aggs": tree}),
        ),
        (
            "a small batch",
            format!("/{ALL}/_search?batched_reduce_size=2"),
            json!({"size": 0, "aggs": tree}),
        ),
        (
            "a limited total",
            format!("/{ALL}/_search"),
            json!({"size": 0, "track_total_hits": 5, "aggs": tree}),
        ),
        (
            "a derived field",
            format!("/{ALL}/_search"),
            json!({"size": 0,
            "derived": {"twice": {"type": "long", "script": "emit(doc['n'].value * 2)"}},
            "aggs": {"x": {"terms": {"field": "twice"}}}}),
        ),
        (
            "a pipeline without its aggregation",
            format!("/{ALL}/_search"),
            json!({"size": 0,
            "aggs": {"x": {"avg_bucket": {"buckets_path": "nothing>s"}}}}),
        ),
    ] {
        requests.push((name.to_owned(), path, body.to_string()));
    }

    let mut different = Vec::new();
    for (name, path, body) in &requests {
        let mut wanted = raw(&solo, path, body).await;
        let mut found = raw(cluster.node("a"), path, body).await;
        // Errors, failures and explained hits name nodes, and their members have no fixed order.
        let named = ["\"error\":", "\"failures\":", "\"_node\":"];
        if named.iter().any(|name| wanted.1.contains(name)) {
            for text in [&mut wanted.1, &mut found.1] {
                let mut value: Value =
                    serde_json::from_str(&text.replacen("{,", "{", 1)).expect("an answer");
                comparable(&mut value);
                *text = value.to_string();
            }
        }
        if name != "a pipeline without its aggregation" {
            assert_eq!(wanted.0, 200, "[{name}] on one node: {}", wanted.1);
        }
        if name == "decorated top_hits" {
            assert!(
                wanted.1.contains("\"description\":\"*:*\""),
                "[{name}] on one node: {}",
                wanted.1
            );
        }
        // Its moments are rounded in the order in which the shards are merged.
        let rounded = name.starts_with("matrix_stats") && found.0 == wanted.0 && {
            let read = |text: &str| serde_json::from_str::<Value>(&text.replacen("{,", "{", 1));
            matches!((read(&found.1), read(&wanted.1)), (Ok(a), Ok(b)) if nearly(&a, &b))
        };
        if found != wanted && !rounded {
            let at = found
                .1
                .bytes()
                .zip(wanted.1.bytes())
                .position(|(a, b)| a != b);
            let near = |text: &str| -> String {
                let from = at.unwrap_or(0).saturating_sub(80);
                String::from_utf8_lossy(text.as_bytes().get(from..).unwrap_or_default())
                    .chars()
                    .take(260)
                    .collect()
            };
            different.push(format!(
                "[{name}] {} {}\n   instead of {} {}",
                found.0,
                near(&found.1),
                wanted.0,
                near(&wanted.1)
            ));
        }
    }
    assert!(different.is_empty(), "{}", different.join("\n"));

    // The limit holds for the buckets of the answer, not for those of a node alone.
    let setting = json!({"transient": {"search.max_buckets": 12}}).to_string();
    let many = json!({"size": 0, "aggs": {"x": {"histogram": {"field": "price", "interval": 1}}}});
    for node in [&solo, cluster.node("a")] {
        ok(node, None, "PUT", "/_cluster/settings", &setting).await;
        let (status, answer) = raw(node, &format!("/{ALL}/_search"), &many.to_string()).await;
        assert!(status >= 400, "{answer}");
        assert!(answer.contains("too_many_buckets_exception"), "{answer}");
    }

    cluster.shutdown().await;
    stop(solo).await;
}
