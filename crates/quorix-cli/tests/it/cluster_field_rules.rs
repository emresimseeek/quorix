//! Multi-node checks for per-index field and masking rules.

use serde_json::{Value, json};

use super::cluster_jobs::{Setup, basic, setup_with};
use super::cluster_support::wait_for;
use super::twin_paths;

async fn create_user(
    s: &Setup,
    name: &str,
    password: &str,
    cluster_perms: &[&str],
    index_perms: Value,
) -> String {
    let role = format!("{name}_role");
    s.ok(
        s.holder,
        "PUT",
        &format!("/_plugins/_security/api/roles/{role}"),
        json!({
            "cluster_permissions": cluster_perms,
            "index_permissions": index_perms,
        }),
    )
    .await;
    s.ok(
        s.holder,
        "PUT",
        &format!("/_plugins/_security/api/internalusers/{name}"),
        json!({"password": password}),
    )
    .await;
    s.ok(
        s.holder,
        "PUT",
        &format!("/_plugins/_security/api/rolesmapping/{role}"),
        json!({"users": [name]}),
    )
    .await;
    let auth = basic(name, password);
    for node in s.cluster.alive() {
        wait_for("the user on every node", || async {
            s.call_as(
                Some(&auth),
                node,
                "GET",
                "/_plugins/_security/whoami",
                &Value::Null,
            )
            .await
            .0 == 200
        })
        .await;
    }
    auth
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn distributed_search_enforces_field_rules_per_index() {
    let s = setup_with("field-rules", true).await;
    let other = s
        .cluster
        .alive()
        .into_iter()
        .find(|&n| n != s.holder)
        .unwrap_or(s.holder);

    s.ok(
        s.holder,
        "PUT",
        "/fr_a",
        json!({
            "settings": {"number_of_shards": 2, "number_of_replicas": 0},
            "mappings": {
                "properties": {
                    "id": {"type": "keyword"},
                    "iban": {"type": "keyword"},
                    "card": {"type": "keyword"},
                    "root_card_alias": {"type": "alias", "path": "card"},
                    "meta": {"type": "flat_object"}
                }
            }
        }),
    )
    .await;
    s.ok(
        s.holder,
        "PUT",
        "/fr_b",
        json!({
            "settings": {"number_of_shards": 2, "number_of_replicas": 0},
            "mappings": {"properties": {"title": {"type": "text"}}}
        }),
    )
    .await;
    for i in 1..=6 {
        s.ok(
            s.holder,
            "PUT",
            &format!("/fr_a/_doc/{i}?refresh=true"),
            json!({
                "id": format!("d{i}"),
                "iban": format!("DE-{i}"),
                "card": format!("4111-{i}"),
                "meta": {"who": "ok", "card": format!("4000-{i}")}
            }),
        )
        .await;
        s.ok(
            s.holder,
            "PUT",
            &format!("/fr_b/_doc/{i}?refresh=true"),
            json!({"title": "hello"}),
        )
        .await;
    }

    let auth = create_user(
        &s,
        "fr_user",
        "fr-pass-123",
        &["cluster_composite_ops"],
        json!([
            {
                "index_patterns": ["fr_a"],
                "fls": ["~iban"],
                "masked_fields": ["root_card_alias::redact", "meta.card::redact"],
                "allowed_actions": ["read"]
            },
            {
                "index_patterns": ["fr_b"],
                "allowed_actions": ["read", "indices:admin/validate/query"]
            }
        ]),
    )
    .await;

    let (st, res) = s
        .call_as(
            Some(&auth),
            other,
            "POST",
            "/fr_a/_search",
            &json!({
                "fields": ["root_card_alias"],
                "aggs": {"t": {"terms": {"field": "root_card_alias"}}}
            }),
        )
        .await;
    assert_eq!(st, 200, "{res}");
    let hits = res["hits"]["hits"].as_array().expect("hits");
    assert_eq!(hits.len(), 6, "{res}");
    for hit in hits {
        assert!(hit["_source"].get("iban").is_none(), "{hit}");
        assert!(
            hit.get("fields")
                .and_then(|f| f.get("root_card_alias"))
                .is_none(),
            "{hit}"
        );
    }
    assert_eq!(res["aggregations"]["t"]["buckets"], json!([]), "{res}");

    let (st, res) = s
        .call_as(
            Some(&auth),
            other,
            "POST",
            "/fr_b/_validate/query?explain=true",
            &json!({"query": {"term": {"title": "hello"}}}),
        )
        .await;
    assert_eq!(st, 200, "{res}");
    let expl = res["explanations"][0]["explanation"].as_str().unwrap_or("");
    assert!(!expl.contains("suppressed by security policy"), "{res}");
    assert!(expl.contains("title:hello"), "{res}");
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn twin_index_equivalence_two_nodes() {
    let s = setup_with("twin-two-node", true).await;
    let sha =
        quorix_search::source_filter::doc_value_mask(&quorix_common::MaskingAlgorithm::Sha256Hash)
            .expect("sha256 mask");
    let mask_sha = |v: &str| String::from_utf8(sha(v.as_bytes())).expect("utf8");
    let regex_card = |v: &str| format!("XXXX-{}", &v[5..]);

    // Use 1 shard and 0 replicas so we can pick a coordinating node holding zero copies.
    let mapping_a = json!({
        "settings": {"number_of_shards": 1, "number_of_replicas": 0},
        "mappings": {
            "properties": {
                "title": {"type": "text", "fields": {"raw": {"type": "keyword"}}},
                "body": {"type": "text"},
                "tag": {"type": "keyword"},
                "code": {"type": "keyword"},
                "code_alias": {"type": "alias", "path": "code"},
                "secret_kw": {"type": "keyword"},
                "secret_alias": {"type": "alias", "path": "secret_kw"},
                "card": {"type": "keyword"},
                "card_strict_alias": {"type": "alias", "path": "card"},
                "ssn": {"type": "keyword"},
                "secret_num": {"type": "long"},
                "amount": {"type": "long"},
                "ts": {"type": "date"},
                "ip": {"type": "ip"},
                "loc": {"type": "geo_point"},
                "gs": {"type": "geo_shape"},
                "secret_gs": {"type": "geo_shape"},
                "xs": {"type": "xy_shape"},
                "secret_xs": {"type": "xy_shape"},
                "vec": {"type": "knn_vector", "dimension": 2},
                "secret_vec": {"type": "knn_vector", "dimension": 2},
                "const_kw": {"type": "constant_keyword", "value": "prod"},
                "secret_obj": {"properties": {"env": {"type": "constant_keyword", "value": "prod"}, "note": {"type": "text"}}},
                "labels": {"type": "flat_object"},
                "meta": {"type": "flat_object"},
                "nested_items": {"type": "nested", "properties": {"name": {"type": "keyword"}, "secret": {"type": "keyword"}}},
                "obj": {"properties": {"pub_val": {"type": "keyword"}, "priv_val": {"type": "keyword"}}},
                "comp": {"type": "completion"},
                "secret_comp": {"type": "completion"},
                "rf": {"type": "rank_feature"},
                "rfs": {"type": "rank_features"},
                "secret_rfs": {"type": "rank_features"},
                "visible": {"type": "keyword"}
            }
        }
    });
    let mapping_b = json!({
        "settings": {"number_of_shards": 1, "number_of_replicas": 0},
        "mappings": {
            "properties": {
                "title": {"type": "text", "fields": {"raw": {"type": "keyword"}}},
                "body": {"type": "text"},
                "tag": {"type": "keyword"},
                "code": {"type": "keyword"},
                "card": {"type": "keyword"},
                "ssn": {"type": "keyword"},
                "amount": {"type": "long"},
                "ts": {"type": "date"},
                "ip": {"type": "ip"},
                "loc": {"type": "geo_point"},
                "gs": {"type": "geo_shape"},
                "xs": {"type": "xy_shape"},
                "vec": {"type": "knn_vector", "dimension": 2},
                "const_kw": {"type": "constant_keyword", "value": "prod"},
                "labels": {"type": "flat_object"},
                "nested_items": {"type": "nested", "properties": {"name": {"type": "keyword"}}},
                "obj": {"properties": {"pub_val": {"type": "keyword"}}},
                "comp": {"type": "completion"},
                "rf": {"type": "rank_feature"},
                "rfs": {"type": "rank_features"},
                "visible": {"type": "keyword"}
            }
        }
    });
    s.ok(s.holder, "PUT", "/twin2_a", mapping_a).await;
    s.ok(s.holder, "PUT", "/twin2_b", mapping_b).await;

    // Pick a node that holds zero copies of `twin2_a` (and `twin2_b`).
    let holders_a: Vec<String> = s
        .ok(
            s.holder,
            "GET",
            "/_cat/shards/twin2_a?format=json",
            Value::Null,
        )
        .await
        .as_array()
        .cloned()
        .unwrap_or_default()
        .into_iter()
        .filter_map(|row| row["node"].as_str().map(str::to_owned))
        .collect();
    let other = s
        .cluster
        .alive()
        .into_iter()
        .find(|&n| !holders_a.iter().any(|h| h == n))
        .expect("a node holding no copy of twin2_a must exist");

    let raw_docs = [
        (
            "1",
            "rust search engine",
            "alpha beta gamma",
            json!(["one", "two"]),
            "G1",
            "s1",
            "4111-1111",
            "111-11-1111",
            901,
            10,
            "2024-01-01T00:00:00Z",
            "10.0.0.1",
            json!({"lat": 41.0, "lon": 29.0}),
            "prod",
            "core",
            "item1",
            "ns1",
            "p1",
            "x1",
            "rust",
            "h1",
            1.5,
            2.0,
            "yes",
        ),
        (
            "2",
            "rust distributed search",
            "alpha delta epsilon",
            json!(["two", "three"]),
            "G1",
            "s2",
            "4222-2222",
            "222-22-2222",
            902,
            20,
            "2024-01-02T00:00:00Z",
            "10.0.0.2",
            json!({"lat": 41.1, "lon": 29.1}),
            "dev",
            "core",
            "item2",
            "ns2",
            "p2",
            "x2",
            "search",
            "h2",
            2.5,
            3.0,
            "yes",
        ),
        (
            "3",
            "opensearch query dsl",
            "beta zeta eta",
            json!(["one"]),
            "G2",
            "s3",
            "4333-3333",
            "333-33-3333",
            903,
            30,
            "2024-01-03T00:00:00Z",
            "10.0.0.3",
            json!({"lat": 41.2, "lon": 29.2}),
            "prod",
            "search",
            "item3",
            "ns3",
            "p3",
            "x3",
            "query",
            "h3",
            3.5,
            4.0,
            "no",
        ),
        (
            "4",
            "engine rust index",
            "gamma theta iota",
            json!(["three"]),
            "G2",
            "s4",
            "4444-4444",
            "444-44-4444",
            904,
            40,
            "2024-01-04T00:00:00Z",
            "10.0.0.4",
            json!({"lat": 41.3, "lon": 29.3}),
            "staging",
            "idx",
            "item4",
            "ns4",
            "p4",
            "x4",
            "index",
            "h4",
            4.5,
            5.0,
            "yes",
        ),
    ];
    for d in &raw_docs {
        let vec_val = if d.1.contains("rust") {
            json!([1.0, 0.0])
        } else {
            json!([0.0, 1.0])
        };
        let gs_val = json!({"type": "point", "coordinates": [29.0, 41.0]});
        let xs_val = json!({"type": "point", "coordinates": [5.0, 5.0]});
        s.ok(
            s.holder,
            "PUT",
            &format!("/twin2_a/_doc/{}?refresh=true", d.0),
            json!({
                "title": d.1, "body": d.2, "tag": d.3, "code": d.4,
                "secret_kw": d.5, "card": d.6, "ssn": d.7, "secret_num": d.8,
                "amount": d.9, "ts": d.10, "ip": d.11, "loc": d.12,
                "gs": gs_val, "secret_gs": gs_val,
                "xs": xs_val, "secret_xs": xs_val,
                "vec": vec_val, "secret_vec": vec_val,
                "const_kw": "prod",
                "secret_obj": {"env": "prod", "note": "hidden"},
                "labels": {"env": d.13, "team": d.14},
                "meta": {"who": "ok", "card": "4000-1"},
                "nested_items": [{"name": d.15, "secret": d.16}],
                "obj": {"pub_val": d.17, "priv_val": d.18},
                "comp": {"input": [d.19]},
                "secret_comp": {"input": [d.20]},
                "rf": d.21, "rfs": {"k": d.22}, "secret_rfs": {"k": d.22}, "visible": d.23
            }),
        )
        .await;
        s.ok(
            s.holder,
            "PUT",
            &format!("/twin2_b/_doc/{}?refresh=true", d.0),
            json!({
                "title": d.1, "body": d.2, "tag": d.3, "code": "[REDACTED]",
                "card": regex_card(d.6), "ssn": mask_sha(d.7),
                "amount": d.9, "ts": d.10, "ip": d.11, "loc": d.12,
                "gs": gs_val, "xs": xs_val, "vec": vec_val,
                "const_kw": "prod",
                "labels": {"env": d.13, "team": d.14},
                "nested_items": [{"name": d.15}],
                "obj": {"pub_val": d.17},
                "comp": {"input": [d.19]},
                "rf": d.21, "rfs": {"k": d.22}, "visible": d.23
            }),
        )
        .await;
    }

    let auth = create_user(
        &s,
        "twin2_user",
        "twin2-pass-123",
        &["cluster_composite_ops", "cluster:admin/opensearch/ppl"],
        json!([{
            "index_patterns": ["twin2_a"],
            "fls": ["~secret_*", "~meta", "~nested_items.secret", "~obj.priv_val"],
            "masked_fields": ["code::redact", "card::/^\\d{4}-/::XXXX-", "card_strict_alias::redact", "ssn::sha256"],
            "allowed_actions": ["read", "indices:admin/validate/query", "indices:admin/mappings/get", "indices:data/read/field_caps", "indices:data/read/tv", "indices:data/read/pit", "indices:data/read/scroll"]
        }]),
    )
    .await;

    fn norm(v: &mut Value, idx: &str) {
        match v {
            Value::String(s) if s.contains(idx) => *s = s.replace(idx, "TWIN2"),
            Value::Array(arr) => arr.iter_mut().for_each(|x| norm(x, idx)),
            Value::Object(map) => {
                let old = std::mem::take(map);
                for (k, mut val) in old {
                    if matches!(
                        k.as_str(),
                        "took"
                            | "index_uuid"
                            | "_scroll_id"
                            | "pit_id"
                            | "time_in_nanos"
                            | "rewrite_time"
                    ) {
                        continue;
                    }
                    let nk = if k == idx { "TWIN2".to_owned() } else { k };
                    norm(&mut val, idx);
                    map.insert(nk, val);
                }
                if let Some(Value::Object(bd)) = map.get_mut("breakdown") {
                    for val in bd.values_mut() {
                        if val.is_number() {
                            *val = json!(0);
                        }
                    }
                }
                if let Some(Value::Object(shards)) = map.get_mut("_shards") {
                    shards.remove("failures");
                }
                if let Some(Value::Array(failed)) = map.get_mut("failed_shards") {
                    for entry in failed {
                        if let Some(obj) = entry.as_object_mut()
                            && obj.contains_key("node")
                        {
                            obj.insert("node".to_owned(), json!("NODE"));
                        }
                    }
                }
            }
            _ => {}
        }
    }

    let mut cases = 0usize;
    let mut diffs = Vec::new();
    let check =
        |label: &str, sa: u16, mut ra: Value, sb: u16, mut rb: Value, diffs: &mut Vec<String>| {
            norm(&mut ra, "twin2_a");
            norm(&mut rb, "twin2_b");
            if matches!(label, "wildcard_docvalue_fields" | "wildcard_fields") {
                for resp in [&mut ra, &mut rb] {
                    if let Some(hits) = resp["hits"]["hits"].as_array_mut() {
                        for hit in hits {
                            if let Some(fields) = hit["fields"].as_object_mut() {
                                fields.remove("card_strict_alias");
                            }
                        }
                    }
                }
            }
            if sa != sb || ra != rb {
                diffs.push(format!("[{label}] status {sa} vs {sb}\n  A={ra}\n  B={rb}"));
            }
        };

    // Every query name known to the query parser.
    for &name in quorix_search::quorix_query::QUERY_NAMES {
        let query = match name {
            "match_all" => json!({"match_all": {}}),
            "match_none" => json!({"match_none": {}}),
            "term" => json!({"term": {"title": "rust"}}),
            "terms" => json!({"terms": {"tag": ["one", "two"]}}),
            "ids" => json!({"ids": {"values": ["1", "2"]}}),
            "exists" => json!({"exists": {"field": "secret_*"}}),
            "prefix" => json!({"prefix": {"tag": "t"}}),
            "range" => json!({"range": {"amount": {"gte": 15, "lte": 35}}}),
            "terms_set" => {
                json!({"terms_set": {"tag": {"terms": ["one", "two"], "minimum_should_match_script": {"source": "1"}}}})
            }
            "wildcard" => json!({"wildcard": {"tag": "o*"}}),
            "regexp" => json!({"regexp": {"tag": "o.*"}}),
            "fuzzy" => json!({"fuzzy": {"tag": {"value": "onx", "fuzziness": 1}}}),
            "match" => json!({"match": {"title": "rust search"}}),
            "match_phrase" => json!({"match_phrase": {"title": "rust search"}}),
            "match_phrase_prefix" => json!({"match_phrase_prefix": {"title": "rust sea"}}),
            "match_bool_prefix" => json!({"match_bool_prefix": {"title": "rust sea"}}),
            "multi_match" => {
                json!({"multi_match": {"query": "rust", "fields": ["title", "secret_*"]}})
            }
            "combined_fields" => {
                json!({"combined_fields": {"query": "rust", "fields": ["title", "body"]}})
            }
            "common" => json!({"common": {"title": {"query": "rust search"}}}),
            "query_string" => {
                json!({"query_string": {"query": "rust OR s1", "fields": ["title", "secret_*"]}})
            }
            "simple_query_string" => {
                json!({"simple_query_string": {"query": "rust", "fields": ["title", "secret_*"]}})
            }
            "intervals" => json!({"intervals": {"title": {"match": {"query": "rust"}}}}),
            "geo_bounding_box" => {
                json!({"geo_bounding_box": {"loc": {"top_left": {"lat": 42.0, "lon": 28.0}, "bottom_right": {"lat": 40.0, "lon": 30.0}}}})
            }
            "geo_distance" => {
                json!({"geo_distance": {"distance": "50km", "loc": {"lat": 41.0, "lon": 29.0}}})
            }
            "geo_polygon" => {
                json!({"geo_polygon": {"loc": {"points": [{"lat": 40.0, "lon": 28.0}, {"lat": 42.0, "lon": 28.0}, {"lat": 42.0, "lon": 30.0}, {"lat": 40.0, "lon": 30.0}]}}})
            }
            "geo_grid" => json!({"geo_grid": {"loc": {"geohash": "sx"}}}),
            "geo_shape" => {
                json!({"geo_shape": {"gs": {"shape": {"type": "envelope", "coordinates": [[28.0, 42.0], [30.0, 40.0]]}, "relation": "intersects"}}})
            }
            "shape" => {
                json!({"shape": {"xs": {"shape": {"type": "envelope", "coordinates": [[0.0, 10.0], [10.0, 0.0]]}, "relation": "intersects"}}})
            }
            "xy_shape" => {
                json!({"xy_shape": {"xs": {"shape": {"type": "envelope", "coordinates": [[0.0, 10.0], [10.0, 0.0]]}, "relation": "intersects"}}})
            }
            "span_term" => json!({"span_term": {"title": "rust"}}),
            "span_near" => {
                json!({"span_near": {"clauses": [{"span_term": {"title": "rust"}}, {"span_term": {"title": "search"}}], "slop": 1, "in_order": true}})
            }
            "span_or" => {
                json!({"span_or": {"clauses": [{"span_term": {"title": "rust"}}, {"span_term": {"title": "query"}}]}})
            }
            "span_not" => {
                json!({"span_not": {"include": {"span_term": {"title": "rust"}}, "exclude": {"span_term": {"title": "index"}}}})
            }
            "span_first" => {
                json!({"span_first": {"match": {"span_term": {"title": "rust"}}, "end": 1}})
            }
            "span_multi" => json!({"span_multi": {"match": {"prefix": {"title": "r"}}}}),
            "span_containing" => {
                json!({"span_containing": {"little": {"span_term": {"title": "rust"}}, "big": {"span_near": {"clauses": [{"span_term": {"title": "rust"}}, {"span_term": {"title": "search"}}], "slop": 1, "in_order": true}}}})
            }
            "span_within" => {
                json!({"span_within": {"little": {"span_term": {"title": "rust"}}, "big": {"span_near": {"clauses": [{"span_term": {"title": "rust"}}, {"span_term": {"title": "search"}}], "slop": 1, "in_order": true}}}})
            }
            "span_field_masking" | "field_masking_span" => {
                json!({"span_near": {"clauses": [{"span_term": {"title": "rust"}}, {"span_field_masking": {"field": "secret_kw", "query": {"span_term": {"title": "rust"}}}}], "slop": 0, "in_order": false}})
            }
            "bool" => {
                json!({"bool": {"must": [{"match": {"title": "rust"}}], "filter": [{"range": {"amount": {"gte": 10}}}]}})
            }
            "constant_score" => {
                json!({"constant_score": {"filter": {"term": {"tag": "one"}}, "boost": 2.0}})
            }
            "boosting" => {
                json!({"boosting": {"positive": {"match": {"title": "rust"}}, "negative": {"match": {"title": "index"}}, "negative_boost": 0.5}})
            }
            "dis_max" => {
                json!({"dis_max": {"queries": [{"match": {"title": "rust"}}, {"term": {"tag": "one"}}]}})
            }
            "function_score" => {
                json!({"function_score": {"query": {"match_all": {}}, "functions": [{"random_score": {"seed": 7, "field": "tag"}}]}})
            }
            "more_like_this" => {
                json!({"more_like_this": {"fields": ["title"], "like": [{"_id": "1"}]}})
            }
            "pinned" => json!({"pinned": {"ids": ["2"], "organic": {"match": {"title": "rust"}}}}),
            "distance_feature" => {
                json!({"distance_feature": {"field": "ts", "origin": "2024-01-02T00:00:00Z", "pivot": "1d"}})
            }
            "rank_feature" => json!({"rank_feature": {"field": "rf"}}),
            "rank_features" => json!({"rank_features": {"field": "rfs"}}),
            "nested" => {
                json!({"nested": {"path": "nested_items", "query": {"term": {"nested_items.name": "item1"}}}})
            }
            "hybrid" => {
                json!({"hybrid": {"queries": [{"match": {"title": "rust"}}, {"term": {"tag": "one"}}]}})
            }
            "script" => json!({"script": {"script": {"source": "doc['amount'].value >= 20"}}}),
            "script_score" => {
                json!({"script_score": {"query": {"match_all": {}}, "script": {"source": "doc['amount'].value"}}})
            }
            "wrapper" => {
                json!({"wrapper": {"query": quorix_security::base64_encode(br#"{"term":{"tag":"one"}}"#)}})
            }
            "knn" => json!({"knn": {"vec": {"vector": [1.0, 0.0], "k": 2}}}),
            "neural_sparse" => json!({"neural_sparse": {"rfs": {"query_tokens": {"k": 2.0}}}}),
            // `neural` is covered with a stub provider on single node; cluster_support nodes do not attach a stub embedding provider.
            // `has_child`, `has_parent`, `parent_id`, `sltr` require dedicated join/LTR indices (covered on single node).
            "neural" | "has_child" | "has_parent" | "parent_id" | "sltr" => continue,
            other => panic!("missing two-node twin case for query [{other}]"),
        };
        let body = json!({"query": query, "sort": [{"amount": "asc"}]});
        let (sa, ra) = s
            .call_as(Some(&auth), other, "POST", "/twin2_a/_search", &body)
            .await;
        let (sb, rb) = s
            .call_as(s.auth.as_deref(), other, "POST", "/twin2_b/_search", &body)
            .await;
        check(&format!("query:{name}"), sa, ra, sb, rb, &mut diffs);
        cases += 1;
    }

    // Every aggregation name known to the aggregation parser.
    for &name in quorix_search::quorix_agg::AGGREGATION_TYPES {
        let aggs = match name {
            "avg" => json!({"a": {"avg": {"field": "amount"}}}),
            "sum" => json!({"a": {"sum": {"field": "amount"}}}),
            "min" => json!({"a": {"min": {"field": "amount"}}}),
            "max" => json!({"a": {"max": {"field": "amount"}}}),
            "value_count" => json!({"a": {"value_count": {"field": "amount"}}}),
            "stats" => json!({"a": {"stats": {"field": "amount"}}}),
            "extended_stats" => json!({"a": {"extended_stats": {"field": "amount"}}}),
            "weighted_avg" => {
                json!({"a": {"weighted_avg": {"value": {"field": "amount"}, "weight": {"field": "amount"}}}})
            }
            "cardinality" => json!({"a": {"cardinality": {"field": "tag"}}}),
            "percentiles" => {
                json!({"a": {"percentiles": {"field": "amount", "percents": [50, 95]}}})
            }
            "percentile_ranks" => {
                json!({"a": {"percentile_ranks": {"field": "amount", "values": [20]}}})
            }
            "top_hits" => json!({"a": {"top_hits": {"size": 2, "sort": [{"amount": "asc"}]}}}),
            "top_metrics" => {
                json!({"a": {"top_metrics": {"metrics": {"field": "amount"}, "sort": {"amount": "asc"}}}})
            }
            "geo_bounds" => json!({"a": {"geo_bounds": {"field": "loc"}}}),
            "geo_centroid" => json!({"a": {"geo_centroid": {"field": "loc"}}}),
            "matrix_stats" => json!({"a": {"matrix_stats": {"fields": ["amount"]}}}),
            "median_absolute_deviation" => {
                json!({"a": {"median_absolute_deviation": {"field": "amount"}}})
            }
            "variable_width_histogram" => {
                json!({"a": {"variable_width_histogram": {"field": "amount", "buckets": 2}}})
            }
            "terms" => json!({"a": {"terms": {"field": "tag", "min_doc_count": 0}}}),
            "multi_terms" => {
                json!({"a": {"multi_terms": {"terms": [{"field": "tag"}, {"field": "code"}]}}})
            }
            "rare_terms" => json!({"a": {"rare_terms": {"field": "tag", "max_doc_count": 2}}}),
            "significant_terms" => json!({"a": {"significant_terms": {"field": "tag"}}}),
            "significant_text" => json!({"a": {"significant_text": {"field": "title"}}}),
            "adjacency_matrix" => {
                json!({"a": {"adjacency_matrix": {"filters": {"r": {"match": {"title": "rust"}}, "s": {"match": {"title": "search"}}}}}})
            }
            "histogram" => json!({"a": {"histogram": {"field": "amount", "interval": 10}}}),
            "date_histogram" => {
                json!({"a": {"date_histogram": {"field": "ts", "calendar_interval": "day"}}})
            }
            "auto_date_histogram" => {
                json!({"a": {"auto_date_histogram": {"field": "ts", "buckets": 2}}})
            }
            "range" => {
                json!({"a": {"range": {"field": "amount", "ranges": [{"to": 25}, {"from": 25}]}}})
            }
            "date_range" => {
                json!({"a": {"date_range": {"field": "ts", "ranges": [{"to": "2024-01-03T00:00:00Z"}]}}})
            }
            "ip_range" => {
                json!({"a": {"ip_range": {"field": "ip", "ranges": [{"to": "10.0.0.3"}]}}})
            }
            "composite" => {
                json!({"a": {"composite": {"sources": [{"t": {"terms": {"field": "tag"}}}]}}})
            }
            "filter" => json!({"a": {"filter": {"term": {"tag": "one"}}}}),
            "filters" => json!({"a": {"filters": {"filters": {"one": {"term": {"tag": "one"}}}}}}),
            "missing" => json!({"a": {"missing": {"field": "secret_kw"}}}),
            "global" => json!({"a": {"global": {}}}),
            "sampler" => {
                json!({"a": {"sampler": {"shard_size": 10}, "aggs": {"t": {"terms": {"field": "tag"}}}}})
            }
            "diversified_sampler" => {
                json!({"a": {"diversified_sampler": {"field": "code"}, "aggs": {"c": {"value_count": {"field": "amount"}}}}})
            }
            "geo_distance" => {
                json!({"a": {"geo_distance": {"field": "loc", "origin": "41.0,29.0", "ranges": [{"to": 20000}]}}})
            }
            "geohash_grid" => json!({"a": {"geohash_grid": {"field": "loc", "precision": 4}}}),
            "geotile_grid" => json!({"a": {"geotile_grid": {"field": "loc", "precision": 5}}}),
            "geohex_grid" => json!({"a": {"geohex_grid": {"field": "loc", "precision": 3}}}),
            "nested" => {
                json!({"a": {"nested": {"path": "nested_items"}, "aggs": {"n": {"terms": {"field": "nested_items.name"}}}}})
            }
            "reverse_nested" => {
                json!({"a": {"nested": {"path": "nested_items"}, "aggs": {"r": {"reverse_nested": {}}}}})
            }
            "avg_bucket" => {
                json!({"h": {"histogram": {"field": "amount", "interval": 10}, "aggs": {"s": {"sum": {"field": "amount"}}}}, "p": {"avg_bucket": {"buckets_path": "h>s"}}})
            }
            "sum_bucket" => {
                json!({"h": {"histogram": {"field": "amount", "interval": 10}, "aggs": {"s": {"sum": {"field": "amount"}}}}, "p": {"sum_bucket": {"buckets_path": "h>s"}}})
            }
            "min_bucket" => {
                json!({"h": {"histogram": {"field": "amount", "interval": 10}, "aggs": {"s": {"sum": {"field": "amount"}}}}, "p": {"min_bucket": {"buckets_path": "h>s"}}})
            }
            "max_bucket" => {
                json!({"h": {"histogram": {"field": "amount", "interval": 10}, "aggs": {"s": {"sum": {"field": "amount"}}}}, "p": {"max_bucket": {"buckets_path": "h>s"}}})
            }
            "stats_bucket" => {
                json!({"h": {"histogram": {"field": "amount", "interval": 10}, "aggs": {"s": {"sum": {"field": "amount"}}}}, "p": {"stats_bucket": {"buckets_path": "h>s"}}})
            }
            "extended_stats_bucket" => {
                json!({"h": {"histogram": {"field": "amount", "interval": 10}, "aggs": {"s": {"sum": {"field": "amount"}}}}, "p": {"extended_stats_bucket": {"buckets_path": "h>s"}}})
            }
            "percentiles_bucket" => {
                json!({"h": {"histogram": {"field": "amount", "interval": 10}, "aggs": {"s": {"sum": {"field": "amount"}}}}, "p": {"percentiles_bucket": {"buckets_path": "h>s", "percents": [50]}}})
            }
            "bucket_sort" => {
                json!({"h": {"histogram": {"field": "amount", "interval": 10}, "aggs": {"bs": {"bucket_sort": {"size": 2}}}}})
            }
            "cumulative_sum" => {
                json!({"h": {"histogram": {"field": "amount", "interval": 10}, "aggs": {"s": {"sum": {"field": "amount"}}, "p": {"cumulative_sum": {"buckets_path": "s"}}}}})
            }
            "derivative" => {
                json!({"h": {"histogram": {"field": "amount", "interval": 10}, "aggs": {"s": {"sum": {"field": "amount"}}, "p": {"derivative": {"buckets_path": "s"}}}}})
            }
            "serial_diff" => {
                json!({"h": {"histogram": {"field": "amount", "interval": 10}, "aggs": {"s": {"sum": {"field": "amount"}}, "p": {"serial_diff": {"buckets_path": "s", "lag": 1}}}}})
            }
            "moving_fn" => {
                json!({"h": {"histogram": {"field": "amount", "interval": 10}, "aggs": {"s": {"sum": {"field": "amount"}}, "p": {"moving_fn": {"buckets_path": "s", "window": 2, "script": "MovingFunctions.sum(values)"}}}}})
            }
            "moving_avg" => {
                json!({"h": {"histogram": {"field": "amount", "interval": 10}, "aggs": {"s": {"sum": {"field": "amount"}}, "p": {"moving_avg": {"buckets_path": "s", "window": 2}}}}})
            }
            "bucket_script" => {
                json!({"h": {"histogram": {"field": "amount", "interval": 10}, "aggs": {"s": {"sum": {"field": "amount"}}, "p": {"bucket_script": {"buckets_path": {"v": "s"}, "script": "params.v * 2"}}}}})
            }
            "bucket_selector" => {
                json!({"h": {"histogram": {"field": "amount", "interval": 10}, "aggs": {"s": {"sum": {"field": "amount"}}, "p": {"bucket_selector": {"buckets_path": {"v": "s"}, "script": "params.v >= 20"}}}}})
            }
            "scripted_metric" => {
                json!({"a": {"scripted_metric": {"init_script": "state.c = 0", "map_script": "state.c += 1", "combine_script": "return state.c", "reduce_script": "long t = 0; for (x in states) { t += x; } return t"}}})
            }
            // `children` and `parent` run on dedicated join index (covered on single node).
            // `multivalue_doc_count` is only in field_names.rs / node_aggregations.rs; parse_agg_spec has no match arm for it.
            "children" | "parent" | "multivalue_doc_count" => continue,
            other => panic!("missing two-node twin case for aggregation [{other}]"),
        };
        let body = json!({"size": 0, "aggs": aggs});
        let (sa, ra) = s
            .call_as(Some(&auth), other, "POST", "/twin2_a/_search", &body)
            .await;
        let (sb, rb) = s
            .call_as(s.auth.as_deref(), other, "POST", "/twin2_b/_search", &body)
            .await;
        check(&format!("agg:{name}"), sa, ra, sb, rb, &mut diffs);
        cases += 1;
    }

    // Surface matrix sent from node holding zero copies, including Redact, SHA-256 and Regex collapse.inner_hits.
    for (label, method, suffix, body) in [
        (
            "wildcard_docvalue_fields",
            "POST",
            "/_search",
            json!({"docvalue_fields": ["*"], "sort": [{"amount": "asc"}]}),
        ),
        (
            "wildcard_fields",
            "POST",
            "/_search",
            json!({"fields": ["*"], "sort": [{"amount": "asc"}]}),
        ),
        (
            "wildcard_highlight",
            "POST",
            "/_search",
            json!({"query": {"match": {"title": "rust"}}, "highlight": {"fields": {"*": {}}}, "sort": [{"amount": "asc"}]}),
        ),
        (
            "search_after",
            "POST",
            "/_search",
            json!({"size": 2, "sort": [{"amount": "asc"}], "search_after": [10]}),
        ),
        (
            "rescore",
            "POST",
            "/_search",
            json!({"query": {"match": {"title": "rust"}}, "rescore": {"query": {"rescore_query": {"match": {"body": "alpha"}}}}}),
        ),
        (
            "validate_explain",
            "POST",
            "/_validate/query?explain=true",
            json!({"query": {"term": {"secret_kw": "s1"}}}),
        ),
        (
            "suggest_term_hidden",
            "POST",
            "/_search",
            json!({"suggest": {"s": {"text": "s1", "term": {"field": "secret_kw"}}}}),
        ),
        (
            "suggest_comp_hidden",
            "POST",
            "/_search",
            json!({"suggest": {"s": {"prefix": "h", "completion": {"field": "secret_comp"}}}}),
        ),
        (
            "flat_object_root",
            "POST",
            "/_search",
            json!({"query": {"term": {"labels": "prod"}}, "sort": [{"amount": "asc"}]}),
        ),
        (
            "exists_secret_obj_const",
            "POST",
            "/_search",
            json!({"query": {"exists": {"field": "secret_obj"}}}),
        ),
        (
            "collapse_redact_no_inner",
            "POST",
            "/_search",
            json!({"collapse": {"field": "code"}, "sort": [{"amount": "asc"}]}),
        ),
        (
            "collapse_hash_no_inner",
            "POST",
            "/_search",
            json!({"collapse": {"field": "ssn"}, "sort": [{"amount": "asc"}]}),
        ),
        (
            "collapse_regex_no_inner",
            "POST",
            "/_search",
            json!({"collapse": {"field": "card"}, "sort": [{"amount": "asc"}]}),
        ),
        ("field_caps", "GET", "/_field_caps?fields=*", Value::Null),
        ("mapping", "GET", "/_mapping", Value::Null),
        (
            "count",
            "POST",
            "/_count",
            json!({"query": {"match_all": {}}}),
        ),
        ("get_doc", "GET", "/_doc/1", Value::Null),
        ("source_doc", "GET", "/_source/1", Value::Null),
        ("mget", "POST", "/_mget", json!({"ids": ["1", "2"]})),
        ("termvectors", "GET", "/_termvectors/1", Value::Null),
    ] {
        let (sa, ra) = s
            .call_as(
                Some(&auth),
                other,
                method,
                &format!("/twin2_a{suffix}"),
                &body,
            )
            .await;
        let (sb, rb) = s
            .call_as(
                s.auth.as_deref(),
                other,
                method,
                &format!("/twin2_b{suffix}"),
                &body,
            )
            .await;
        check(label, sa, ra, sb, rb, &mut diffs);
        cases += 1;
    }

    // Collapse with inner_hits on a masked field must be refused with 400 before forwarding.
    for f in ["code", "ssn", "card"] {
        let (st, res) = s
            .call_as(
                Some(&auth),
                other,
                "POST",
                "/twin2_a/_search",
                &json!({"collapse": {"field": f, "inner_hits": {"name": "g", "size": 5}}, "sort": [{"amount": "asc"}]}),
            )
            .await;
        assert_eq!(st, 400, "{f}: {res}");
        assert!(
            res.to_string()
                .contains("collapse with inner_hits is not supported on a masked field"),
            "{f}: {res}"
        );
        cases += 1;
    }

    assert!(
        diffs.is_empty(),
        "twin_index_equivalence_two_nodes (sender={other}, holders_a={holders_a:?}) failed ({} diffs out of {cases} cases):\n{}",
        diffs.len(),
        diffs.join("\n")
    );
}

struct GenRng(u64);

impl GenRng {
    fn next_u64(&mut self) -> u64 {
        let mut z = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        self.0 = z;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    fn usize(&mut self, bound: usize) -> usize {
        if bound <= 1 {
            0
        } else {
            (self.next_u64() as usize) % bound
        }
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn seeded_twin_generator_two_nodes() {
    let seed_count: u64 = std::env::var("TWIN_GEN_TWO_SEEDS")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(2);
    let s = setup_with("twin-gen-two-node", true).await;
    let sha =
        quorix_search::source_filter::doc_value_mask(&quorix_common::MaskingAlgorithm::Sha256Hash)
            .expect("sha256");
    let mask_sha = |v: &str| String::from_utf8(sha(v.as_bytes())).expect("utf8");
    let base_map = json!({
        "settings": {"number_of_shards": 1, "number_of_replicas": 0},
        "mappings": {"properties": {
            "title": {"type": "text"},
            "tag": {"type": "keyword"},
            "code": {"type": "keyword"},
            "card": {"type": "keyword"},
            "card_alias": {"type": "alias", "path": "card"},
            "secret_kw": {"type": "keyword"},
            "pub_alias": {"type": "alias", "path": "secret_kw"},
            "secret_num": {"type": "long"},
            "amount": {"type": "long"},
            "labels": {"type": "flat_object"},
            "visible": {"type": "keyword"}
        }}
    });
    let twin_map = json!({
        "settings": {"number_of_shards": 1, "number_of_replicas": 0},
        "mappings": {"dynamic": false, "properties": {
            "title": {"type": "text"},
            "tag": {"type": "keyword"},
            "code": {"type": "keyword"},
            "card": {"type": "keyword"},
            "amount": {"type": "long"},
            "visible": {"type": "keyword"}
        }}
    });
    let auth_a = create_user(
        &s,
        "tg2_restricted",
        "tg2-pass-123",
        &["cluster_composite_ops", "cluster:admin/opensearch/ppl"],
        json!([{
            "index_patterns": ["tg2_a_*"],
            "dls": "{\"term\":{\"visible\":\"yes\"}}",
            "fls": ["~secret_*", "~/x?labels\\.iban/"],
            "masked_fields": ["code::sha256", "card::redact", "card_alias::/^\\d{4}-/::XXXX-"],
            "allowed_actions": ["read", "indices:admin/mappings/get", "indices:admin/analyze", "indices:data/read/field_caps"]
        }]),
    )
    .await;
    let auth_warm = create_user(
        &s,
        "tg2_warmer",
        "tg2-warm-123",
        &["cluster_composite_ops"],
        json!([{
            "index_patterns": ["tg2_a_*"],
            "fls": ["~title"],
            "allowed_actions": ["read"]
        }]),
    )
    .await;

    fn norm_two(v: &mut Value, idx: &str) {
        match v {
            Value::String(st) if st.contains(idx) => *st = st.replace(idx, "TG2"),
            Value::Array(arr) => arr.iter_mut().for_each(|x| norm_two(x, idx)),
            Value::Object(map) => {
                let old = std::mem::take(map);
                for (k, mut val) in old {
                    if matches!(
                        k.as_str(),
                        "took"
                            | "index_uuid"
                            | "time_in_nanos"
                            | "rewrite_time"
                            | "terminated_early"
                    ) {
                        continue;
                    }
                    let nk = if k == idx { "TG2".to_owned() } else { k };
                    norm_two(&mut val, idx);
                    map.insert(nk, val);
                }
                if let Some(m) = map.get_mut("mappings").and_then(Value::as_object_mut) {
                    m.remove("dynamic");
                }
                if let Some(arr) = map.get_mut("failed_shards").and_then(Value::as_array_mut) {
                    for e in arr {
                        if let Some(o) = e.as_object_mut()
                            && o.contains_key("node")
                        {
                            o.insert("node".to_owned(), json!("NODE"));
                        }
                    }
                }
            }
            _ => {}
        }
    }

    let mut diffs = Vec::new();
    for seed in 1..=seed_count {
        let mut rng = GenRng(seed);
        let ga = format!("tg2_a_{seed}");
        let gb = format!("tg2_b_{seed}");
        s.ok("a", "PUT", &format!("/{ga}"), base_map.clone()).await;
        s.ok("a", "PUT", &format!("/{gb}"), twin_map.clone()).await;
        let sv = format!("s{seed}");
        let doc1 = json!({"title": "rust search", "tag": "t1", "code": "C1", "card": "4111-1111", "secret_kw": sv, "secret_num": 100, "amount": 10, "labels": {"env": "prod", "iban": "DE-1"}, "visible": "yes"});
        let doc2 = json!({"title": "other", "tag": "t2", "code": "C2", "card": "4222-2222", "secret_kw": "x", "secret_num": 200, "amount": 20, "labels": {"env": "dev", "iban": "DE-2"}, "visible": "no"});
        let twin1 = json!({"title": "rust search", "tag": "t1", "code": mask_sha("C1"), "card": "[REDACTED]", "amount": 10, "labels": {"env": "prod"}, "visible": "yes"});
        s.ok("a", "PUT", &format!("/{ga}/_doc/1?refresh=true"), doc1)
            .await;
        s.ok("a", "PUT", &format!("/{ga}/_doc/2?refresh=true"), doc2)
            .await;
        s.ok("a", "PUT", &format!("/{gb}/_doc/1?refresh=true"), twin1)
            .await;

        let (_, shards) = s
            .call_as(
                s.auth.as_deref(),
                "a",
                "GET",
                &format!("/_cat/shards/{ga}?format=json"),
                &Value::Null,
            )
            .await;
        let holders: Vec<String> = shards
            .as_array()
            .into_iter()
            .flatten()
            .filter_map(|e| e["node"].as_str().map(str::to_owned))
            .collect();
        let sender = ["a", "b", "c"]
            .into_iter()
            .find(|n| !holders.iter().any(|h| h == n))
            .unwrap_or("a");

        let reqs = [
            (
                "filter_cache",
                "POST",
                "/_search",
                json!({"size": 0, "query": {"bool": {"filter": [{"term": {"secret_kw": sv}}, {"range": {"secret_num": {"gte": 50}}}]}}}),
            ),
            (
                "flat_root",
                "POST",
                "/_search",
                json!({"size": 0, "query": {"term": {"labels": "DE-1"}}}),
            ),
            (
                "alias_terms",
                "POST",
                "/_search",
                json!({"size": 0, "aggs": {"t": {"terms": {"field": "card_alias"}}}}),
            ),
            (
                "pub_alias_exists",
                "POST",
                "/_search",
                json!({"size": 0, "query": {"exists": {"field": "pub_alias"}}}),
            ),
            (
                "collapse_no_inner",
                "POST",
                "/_search",
                json!({"collapse": {"field": "card"}, "sort": [{"amount": "asc"}]}),
            ),
            (
                "collapse_inner_refused",
                "POST",
                "/_search",
                json!({"collapse": {"field": "card", "inner_hits": {"name": "g"}}, "sort": [{"amount": "asc"}]}),
            ),
            ("mapping", "GET", "/_mapping", Value::Null),
            (
                "analyze_hidden",
                "POST",
                "/_analyze",
                json!({"field": "secret_kw", "text": "hello world"}),
            ),
            (
                "agg_hidden",
                "POST",
                "/_search",
                json!({"size": 0, "aggs": {"a": {"geo_centroid": {"field": "secret_kw"}}}}),
            ),
            (
                "typed_keys",
                "POST",
                "/_search?typed_keys=true",
                json!({"size": 0, "aggs": {"t": {"terms": {"field": "secret_num"}}}}),
            ),
            (
                "script_fields",
                "POST",
                "/_search",
                json!({"script_fields": {"x": {"script": "doc['secret_kw'].size()"}}, "sort": [{"amount": "asc"}]}),
            ),
            ("field_caps", "GET", "/_field_caps?fields=*", Value::Null),
        ];
        let mut order: Vec<usize> = (0..reqs.len()).collect();
        for i in (1..order.len()).rev() {
            order.swap(i, rng.usize(i + 1));
        }
        // Warm cache from another restricted non-DLS user before the restricted user queries.
        let _ = s
            .call_as(
                Some(&auth_warm),
                sender,
                "POST",
                &format!("/{ga}/_search"),
                &reqs[0].3,
            )
            .await;
        for idx in order {
            let (tag, method, suffix, ref body) = reqs[idx];
            let (sa, mut ra) = s
                .call_as(
                    Some(&auth_a),
                    sender,
                    method,
                    &format!("/{ga}{suffix}"),
                    body,
                )
                .await;
            if sa == 400
                && ra
                    .to_string()
                    .contains("collapse with inner_hits is not supported on a masked field")
            {
                continue;
            }
            let (sb, mut rb) = s
                .call_as(
                    s.auth.as_deref(),
                    sender,
                    method,
                    &format!("/{gb}{suffix}"),
                    body,
                )
                .await;
            norm_two(&mut ra, &ga);
            norm_two(&mut rb, &gb);
            if sa != sb || ra != rb {
                diffs.push(format!(
                    "seed={seed} [{tag}] {sa} vs {sb} | A={ra} | B={rb}"
                ));
            }
        }
        let _ = s
            .call_as(
                s.auth.as_deref(),
                "a",
                "DELETE",
                &format!("/{ga},{gb}"),
                &Value::Null,
            )
            .await;
    }
    assert!(
        diffs.is_empty(),
        "seeded_twin_generator_two_nodes failed ({} diffs across {seed_count} seeds):\n{}",
        diffs.len(),
        diffs
            .iter()
            .take(10)
            .cloned()
            .collect::<Vec<_>>()
            .join("\n")
    );
}

async fn fill_twin(s: &Setup, index: &str, mapping: Value, docs: &[(usize, Value)]) {
    s.ok("a", "PUT", &format!("/{index}"), mapping).await;
    for chunk in docs.chunks(twin_paths::SEGMENT_DOCS) {
        for (id, doc) in chunk {
            s.ok("a", "PUT", &format!("/{index}/_doc/{id}"), doc.clone())
                .await;
        }
        s.ok("a", "POST", &format!("/{index}/_refresh"), Value::Null)
            .await;
    }
}

/// The documents of the index, or of its twin under `rules`.
fn path_docs(rules: Option<&twin_paths::Rules>) -> Vec<(usize, Value)> {
    (0..twin_paths::DOCS)
        .filter_map(|i| {
            let doc = twin_paths::doc(i);
            match rules {
                Some(rules) => twin_paths::twin_doc(doc, rules).map(|doc| (i, doc)),
                None => Some((i, doc)),
            }
        })
        .collect()
}

/// Bucket trees, pattern queries, nested queries and percolation under random rules, sent to a
/// node that holds no copy.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn seeded_twin_paths_two_nodes() {
    let env = |name: &str, default: u64| {
        std::env::var(name)
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(default)
    };
    let seed_count = env("TWIN_GEN_TWO_SEEDS", 2);
    let start_seed = env("TWIN_GEN_START", 1);
    let s = setup_with("twin-paths-two-node", true).await;
    let ga = "tp_a".to_owned();
    fill_twin(&s, &ga, twin_paths::mapping(None), &path_docs(None)).await;
    let mut diffs = std::collections::BTreeMap::new();
    for seed in start_seed..start_seed + seed_count {
        let mut rng = twin_paths::Rng(seed);
        let rules = twin_paths::Rules::random(&mut rng);
        let (gp, gb, gq) = (
            format!("tp_p_{seed}"),
            format!("tp_b_{seed}"),
            format!("tp_q_{seed}"),
        );
        let auth = create_user(
            &s,
            &format!("tp_user_{seed}"),
            "tp-pass-123",
            &["cluster_composite_ops"],
            json!([rules.index_permission(&[&ga, &gp], &json!(["read"]))]),
        )
        .await;
        fill_twin(
            &s,
            &gb,
            twin_paths::mapping(Some(&rules)),
            &path_docs(Some(&rules)),
        )
        .await;
        let stored = twin_paths::stored_queries(&rules, false);
        fill_twin(&s, &gp, twin_paths::percolator_mapping(None), &stored).await;
        let stored = twin_paths::stored_queries(&rules, true);
        let twin_mapping = twin_paths::percolator_mapping(Some(&rules));
        fill_twin(&s, &gq, twin_mapping, &stored).await;

        let (_, shards) = s
            .call_as(
                s.auth.as_deref(),
                "a",
                "GET",
                &format!("/_cat/shards/{ga}?format=json"),
                &Value::Null,
            )
            .await;
        let sender = ["a", "b", "c"]
            .into_iter()
            .find(|name| {
                shards
                    .as_array()
                    .is_some_and(|all| all.iter().all(|e| e["node"].as_str() != Some(*name)))
            })
            .unwrap_or("a");

        for request in twin_paths::requests(&mut rng, &rules) {
            let (index, twin) = if request.percolator {
                (&gp, &gq)
            } else {
                (&ga, &gb)
            };
            let search = format!("/{index}/_search");
            // The unrestricted answer goes first, so that anything kept from it is there.
            s.call_as(s.auth.as_deref(), sender, "POST", &search, &request.body)
                .await;
            let (sa, mut a) = s
                .call_as(Some(&auth), sender, "POST", &search, &request.body)
                .await;
            let (sb, mut b) = s
                .call_as(
                    s.auth.as_deref(),
                    sender,
                    "POST",
                    &format!("/{twin}/_search"),
                    &twin_paths::twin_body(&request.body, &rules),
                )
                .await;
            twin_paths::normalize(&mut a, index, &rules);
            twin_paths::normalize(&mut b, twin, &rules);
            if sa != sb || (sa == 200 && a != b) {
                let mut at = Vec::new();
                twin_paths::differences("", &a, &b, &mut at);
                diffs.entry((seed, request.tag)).or_insert_with(|| {
                    format!(
                        "seed={seed} [{}] {sa} vs {sb} | {at:?} | {rules:?} | {}",
                        request.tag, request.body
                    )
                });
            }
        }
        s.ok("a", "DELETE", &format!("/{gp},{gb},{gq}"), Value::Null)
            .await;
    }
    assert!(
        diffs.is_empty(),
        "{} differences across {seed_count} seeds:\n{}",
        diffs.len(),
        diffs.into_values().take(12).collect::<Vec<_>>().join("\n")
    );
}
