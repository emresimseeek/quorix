//! Random rules, data and requests for comparing an index under rules with its physical twin:
//! an index that lacks the hidden data and holds the masked values.
//!
//! Pure generation, shared by the single-node and the two-node test, which differ only in how they
//! send requests. The data is large enough for several segments, for pattern queries with more
//! than 64 matching terms and for bucket trees that have terms missing in some of their buckets.

use quorix_common::MaskingAlgorithm;
use quorix_search::source_filter::doc_value_mask;
use serde_json::{Map, Value, json};

pub const DOCS: usize = 90;
/// Documents between two refreshes, which gives every index the same three segments.
pub const SEGMENT_DOCS: usize = 30;

/// Fields a random rule can hide.
const HIDEABLE: &[&str] = &[
    "kw_a",
    "kw_b",
    "nk",
    "num_s",
    "obj.priv",
    "orders.sku",
    "orders.lines.note",
    "orders.lines.pin",
    "orders.lines.qty",
];
/// Fields a random rule can mask. `nk` is not one of them: the twin would normalize the masked
/// value again.
const MASKABLE: &[&str] = &[
    "kw_a",
    "kw_b",
    "num_s",
    "obj.priv",
    "orders.sku",
    "orders.lines.note",
    "orders.lines.pin",
];
const KEYWORDS: &[&str] = &["tag", "kw_a", "kw_b", "nk", "obj.priv", "empty_kw"];
const NUMBERS: &[&str] = &["amount", "num_s", "empty_num"];

pub struct Rng(pub u64);

impl Rng {
    fn next_u64(&mut self) -> u64 {
        let mut z = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        self.0 = z;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    fn below(&mut self, bound: usize) -> usize {
        (self.next_u64() % bound.max(1) as u64) as usize
    }

    fn one_in(&mut self, n: usize) -> bool {
        self.below(n) == 0
    }

    fn pick<'a>(&mut self, items: &[&'a str]) -> &'a str {
        items[self.below(items.len())]
    }
}

#[derive(Debug)]
pub struct Rules {
    pub hidden: Vec<&'static str>,
    pub masked: Vec<(&'static str, MaskingAlgorithm)>,
    pub dls: bool,
}

impl Rules {
    pub fn random(rng: &mut Rng) -> Self {
        let mut hidden = Vec::new();
        let mut masked = Vec::new();
        for &field in HIDEABLE {
            match rng.below(4) {
                0 => hidden.push(field),
                1 if MASKABLE.contains(&field) => {
                    let algorithm = if rng.one_in(2) {
                        MaskingAlgorithm::Redact
                    } else {
                        MaskingAlgorithm::Sha256Hash
                    };
                    masked.push((field, algorithm));
                }
                _ => {}
            }
        }
        Self {
            hidden,
            masked,
            dls: rng.one_in(4),
        }
    }

    fn masks(&self, field: &str) -> bool {
        self.masked.iter().any(|(name, _)| *name == field)
    }

    /// The `index_permissions` entry of a role that holds these rules.
    pub fn index_permission(&self, patterns: &[&str], actions: &Value) -> Value {
        let mut entry = json!({"index_patterns": patterns, "allowed_actions": actions});
        if !self.hidden.is_empty() {
            entry["fls"] = json!(
                self.hidden
                    .iter()
                    .map(|field| format!("~{field}"))
                    .collect::<Vec<_>>()
            );
        }
        if !self.masked.is_empty() {
            entry["masked_fields"] = json!(
                self.masked
                    .iter()
                    .map(|(field, algorithm)| {
                        let name = if *algorithm == MaskingAlgorithm::Redact {
                            "redact"
                        } else {
                            "sha256"
                        };
                        format!("{field}::{name}")
                    })
                    .collect::<Vec<_>>()
            );
        }
        if self.dls {
            entry["dls"] = json!(r#"{"term":{"visible":"yes"}}"#);
        }
        entry
    }

    fn hides(&self, field: &str) -> bool {
        self.hidden.contains(&field)
    }

    /// Whether the twin holds no values: a hidden field, or a masked number, which stays mapped
    /// but has nothing to search, sort or aggregate.
    fn has_no_values(&self, field: &str) -> bool {
        self.hides(field) || (field == "num_s" && self.masks(field))
    }
}

fn remove_path(properties: &mut Map<String, Value>, path: &str) {
    match path.split_once('.') {
        Some((head, tail)) => {
            if let Some(inner) = properties
                .get_mut(head)
                .and_then(|field| field.get_mut("properties"))
                .and_then(Value::as_object_mut)
            {
                remove_path(inner, tail);
            }
        }
        None => {
            properties.remove(path);
        }
    }
}

fn index_body(mut properties: Map<String, Value>, twin_of: Option<&Rules>) -> Value {
    let mut mappings = Map::new();
    if let Some(rules) = twin_of {
        for &field in HIDEABLE {
            if rules.hides(field) {
                remove_path(&mut properties, field);
            }
        }
        mappings.insert("dynamic".into(), json!(false));
    }
    mappings.insert("properties".into(), Value::Object(properties));
    json!({
        "settings": {
            "index": {"number_of_shards": 1, "number_of_replicas": 0, "refresh_interval": "-1"},
            "analysis": {"normalizer": {"low": {"type": "custom", "filter": ["lowercase"]}}}
        },
        "mappings": mappings
    })
}

/// The main index, or its twin under `twin_of`.
pub fn mapping(twin_of: Option<&Rules>) -> Value {
    let properties = json!({
        "title": {"type": "text"},
        "tag": {"type": "keyword"},
        "amount": {"type": "long"},
        "ts": {"type": "date"},
        "visible": {"type": "keyword"},
        "kw_a": {"type": "keyword"},
        "kw_b": {"type": "keyword"},
        "nk": {"type": "keyword", "normalizer": "low"},
        "num_s": {"type": "long"},
        "obj": {"properties": {"pub": {"type": "keyword"}, "priv": {"type": "keyword"}}},
        "empty_kw": {"type": "keyword"},
        "empty_num": {"type": "long"},
        "void": {"type": "nested"},
        "orders": {"type": "nested", "properties": {
            "sku": {"type": "keyword"},
            "lines": {"type": "nested", "properties": {
                "note": {"type": "keyword"},
                "pin": {"type": "keyword"},
                "qty": {"type": "long"}
            }}
        }}
    });
    let Value::Object(properties) = properties else {
        unreachable!("an object literal")
    };
    index_body(properties, twin_of)
}

/// The index of stored queries, or its twin under `twin_of`.
pub fn percolator_mapping(twin_of: Option<&Rules>) -> Value {
    let properties = json!({
        "title": {"type": "text"},
        "visible": {"type": "keyword"},
        "kw_a": {"type": "keyword"},
        "nk": {"type": "keyword", "normalizer": "low"},
        "query": {"type": "percolator"}
    });
    let Value::Object(properties) = properties else {
        unreachable!("an object literal")
    };
    index_body(properties, twin_of)
}

/// The stored queries of the index under `rules`, or of its twin. A query on a hidden field cannot
/// be stored in an index without the field, so neither side has it.
pub fn stored_queries(rules: &Rules, twin: bool) -> Vec<(usize, Value)> {
    let queries = [
        ("nk", "yes", json!({"term": {"nk": "abc"}})),
        ("kw_a", "yes", json!({"term": {"kw_a": "zzz"}})),
        ("title", "yes", json!({"match": {"title": "rust"}})),
        ("nk", "no", json!({"terms": {"nk": ["def", "abc"]}})),
    ];
    queries
        .into_iter()
        .enumerate()
        .filter(|(_, (field, visible, _))| {
            !rules.hides(field) && !(twin && rules.dls && *visible != "yes")
        })
        .map(|(i, (_, visible, query))| (i, json!({"visible": visible, "query": query})))
        .collect()
}

pub fn doc(i: usize) -> Value {
    let mut doc = json!({
        "title": if i.is_multiple_of(3) { "rust search engine" } else { "query index" },
        "tag": if i.is_multiple_of(11) { json!([format!("t{}", i % 5), "t9"]) } else { json!(format!("t{}", i % 5)) },
        "amount": i,
        "ts": format!("2024-01-{:02}T00:00:00Z", 1 + i % 4),
        "visible": if i.is_multiple_of(4) { "no" } else { "yes" },
        "kw_a": format!("a{:03}", i % 80),
        "kw_b": if i.is_multiple_of(9) {
            json!([format!("b{:03}", (i * 7) % 70), "b999"])
        } else {
            json!(format!("b{:03}", (i * 7) % 70))
        },
        "nk": format!("Nk{:03}", i % 75),
        "obj": {"pub": format!("u{}", i % 3), "priv": format!("p{:03}", i % 72)},
        "orders": [{
            "sku": format!("k{:03}", i % 70),
            "lines": [
                {"note": format!("n{:03}", i % 68), "pin": format!("x{}", i % 6), "qty": i % 7},
                {"note": format!("n{:03}", (i + 30) % 68), "pin": "x9", "qty": 3}
            ]
        }]
    });
    if i % 8 != 5 {
        doc["num_s"] = json!(i % 13);
    }
    if i.is_multiple_of(10) {
        doc["orders"]
            .as_array_mut()
            .expect("orders")
            .push(json!({"sku": "k999",
                "lines": [{"note": "n999", "pin": "x1", "qty": 1}]}));
    }
    doc
}

fn rewrite_path(value: &mut Value, path: &str, change: &dyn Fn(&mut Map<String, Value>, &str)) {
    match value {
        Value::Array(items) => {
            for item in items {
                rewrite_path(item, path, change);
            }
        }
        Value::Object(map) => match path.split_once('.') {
            Some((head, tail)) => {
                if let Some(inner) = map.get_mut(head) {
                    rewrite_path(inner, tail, change);
                }
            }
            None => change(map, path),
        },
        _ => {}
    }
}

fn masked_value(value: &mut Value, algorithm: &MaskingAlgorithm) {
    match value {
        Value::Array(items) => {
            for item in items {
                masked_value(item, algorithm);
            }
        }
        Value::String(text) => {
            let mask = doc_value_mask(algorithm).expect("mask");
            *text = String::from_utf8(mask(text.as_bytes())).expect("utf8");
        }
        _ => {}
    }
}

/// The document of the twin, or `None` when the document rule drops it.
pub fn twin_doc(mut doc: Value, rules: &Rules) -> Option<Value> {
    if rules.dls && doc["visible"] != "yes" {
        return None;
    }
    for (field, algorithm) in &rules.masked {
        rewrite_path(&mut doc, field, &|map, name| {
            if let Some(value) = map.get_mut(name) {
                masked_value(value, algorithm);
            }
        });
    }
    for &field in HIDEABLE {
        if rules.has_no_values(field) {
            rewrite_path(&mut doc, field, &|map, name| {
                map.remove(name);
            });
        }
    }
    Some(doc)
}

fn metric(rng: &mut Rng) -> Value {
    let number = if rng.one_in(5) {
        "ts"
    } else {
        rng.pick(NUMBERS)
    };
    let any = if rng.one_in(3) {
        rng.pick(NUMBERS)
    } else {
        rng.pick(KEYWORDS)
    };
    match rng.below(5) {
        0 => {
            let kind = rng.pick(&["avg", "sum", "min", "max", "stats"]);
            let mut body = json!({"field": number});
            if rng.one_in(4) && number != "ts" {
                body["missing"] = json!(7);
            }
            json!({ kind: body })
        }
        1 => {
            let kind = rng.pick(&["value_count", "cardinality"]);
            json!({ kind: {"field": any} })
        }
        2 => json!({"percentiles": {"field": rng.pick(NUMBERS), "percents": [50, 90]}}),
        3 => json!({"cardinality": {"field": any, "missing": "zz"}}),
        _ => {
            let sort = rng.pick(&[
                "amount",
                "num_s",
                "kw_a",
                "kw_b",
                "obj.priv",
                "nk",
                "empty_kw",
                "empty_num",
            ]);
            let order = rng.pick(&["asc", "desc"]);
            let includes = [rng.pick(KEYWORDS), rng.pick(NUMBERS), "orders.lines"];
            json!({"top_hits": {
                "size": 2,
                "sort": [{sort: {"order": order}}, {"amount": {"order": "asc"}}],
                "_source": {"includes": includes}
            }})
        }
    }
}

fn bucket(rng: &mut Rng, depth: usize) -> Value {
    if depth == 0 {
        return metric(rng);
    }
    let mut subs = Map::new();
    subs.insert("a".into(), bucket(rng, depth - 1));
    if rng.one_in(2) {
        subs.insert("b".into(), metric(rng));
    }
    let mut node = match rng.below(6) {
        0 | 1 => {
            let number = rng.one_in(4);
            let field = if number {
                rng.pick(NUMBERS)
            } else {
                rng.pick(KEYWORDS)
            };
            // At least 32 or an order by a sub-aggregation runs a top level in one pass.
            let mut terms = json!({"field": field, "size": if rng.one_in(3) { 3 } else { 100 }});
            if rng.one_in(3) {
                terms["min_doc_count"] = json!(if rng.one_in(3) { 2 } else { 0 });
            }
            if rng.one_in(4) {
                terms["missing"] = if number { json!(77) } else { json!("zz") };
            }
            match rng.below(5) {
                0 => terms["order"] = json!({"_key": "asc"}),
                1 => terms["order"] = json!({"_count": "asc"}),
                2 => {
                    subs.insert("m".into(), json!({"max": {"field": rng.pick(NUMBERS)}}));
                    terms["order"] = json!({"m": rng.pick(&["asc", "desc"])});
                }
                _ => {}
            }
            json!({"terms": terms})
        }
        2 => {
            let mut histogram = json!({"field": rng.pick(NUMBERS), "interval": 5,
                "min_doc_count": rng.below(2)});
            if rng.one_in(3) {
                histogram["missing"] = json!(3);
            }
            json!({"histogram": histogram})
        }
        3 => json!({"date_histogram": {"field": "ts", "calendar_interval": "day",
            "min_doc_count": rng.below(2)}}),
        4 => json!({"range": {"field": rng.pick(NUMBERS),
            "ranges": [{"to": 6}, {"from": 6, "to": 40}, {"from": 40}]}}),
        _ => json!({"filters": {"filters": {
            "p": {"prefix": {rng.pick(KEYWORDS): {"value": "a0"}}},
            "w": {"wildcard": {rng.pick(KEYWORDS): {"value": "*1*"}}}
        }}}),
    };
    node["aggs"] = Value::Object(subs);
    node
}

fn nested_aggregation(rng: &mut Rng) -> Value {
    let inner = rng.pick(&["orders.lines.note", "orders.lines.pin"]);
    let mut terms = json!({"field": inner, "size": 100});
    if rng.one_in(3) {
        terms["min_doc_count"] = json!(0);
    }
    let mut lines = json!({
        "q": {"sum": {"field": "orders.lines.qty"}},
        "r": {"reverse_nested": {}, "aggs": {"t": {"terms": {"field": rng.pick(KEYWORDS), "size": 100}}}}
    });
    if rng.one_in(2) {
        lines["h"] = json!({"top_hits": {"size": 2,
            "sort": [{"orders.lines.qty": {"order": "asc"}}]}});
    }
    json!({"n": {"nested": {"path": "orders"}, "aggs": {
        "s": {"terms": {"field": "orders.sku", "size": if rng.one_in(2) { 3 } else { 100 }}, "aggs": {
            "l": {"nested": {"path": "orders.lines"}, "aggs": {
                "k": {"terms": terms, "aggs": lines}
            }}
        }}
    }}})
}

fn pattern(rng: &mut Rng) -> Value {
    let field = rng.pick(&["kw_a", "kw_b", "nk", "obj.priv", "tag"]);
    let (all, some) = match field {
        "kw_a" => ("a", "a01"),
        "kw_b" => ("b", "b01"),
        "nk" => ("nk", "nk01"),
        "obj.priv" => ("p", "p01"),
        _ => ("t", "t1"),
    };
    let text = if rng.one_in(3) { some } else { all };
    let (kind, mut body) = match rng.below(4) {
        0 => ("prefix", json!({"value": text})),
        1 => ("wildcard", json!({"value": format!("{text}*")})),
        2 => ("regexp", json!({"value": format!("{text}.*")})),
        _ => (
            "fuzzy",
            json!({"value": format!("{some}2"), "fuzziness": 2}),
        ),
    };
    let rewrite = rng.pick(&[
        "",
        "constant_score",
        "constant_score_boolean",
        "scoring_boolean",
        "top_terms_5",
        "top_terms_boost_70",
        "top_terms_blended_freqs_100",
    ]);
    if !rewrite.is_empty() {
        body["rewrite"] = json!(rewrite);
    }
    json!({ kind: {field: body} })
}

fn line_query(rng: &mut Rng) -> Value {
    let field = rng.pick(&["orders.lines.note", "orders.lines.pin", "orders.lines.qty"]);
    match (field, rng.below(3)) {
        ("orders.lines.qty", _) => json!({"range": {field: {"gte": 2}}}),
        (_, 0) => json!({"exists": {"field": field}}),
        (_, 1) => json!({"prefix": {field: {"value": "n0", "rewrite": "top_terms_5"}}}),
        _ => json!({"wildcard": {field: {"value": "*1*"}}}),
    }
}

/// One request: the tag names it in a report, `percolator` sends it to the stored queries.
pub struct Request {
    pub tag: &'static str,
    pub percolator: bool,
    pub body: Value,
}

pub fn requests(rng: &mut Rng, rules: &Rules) -> Vec<Request> {
    let request = |tag, body| Request {
        tag,
        percolator: false,
        body,
    };
    let mut out = Vec::new();
    for _ in 0..5 {
        let depth = 1 + rng.below(3);
        let mut body = json!({"size": 0, "aggs": {"x": bucket(rng, depth)}});
        if rng.one_in(3) {
            body["query"] = json!({"range": {"amount": {"gte": 10, "lt": 55}}});
        }
        out.push(request("buckets", body));
    }
    out.push(request(
        "nested_buckets",
        json!({"size": 0, "aggs": nested_aggregation(rng)}),
    ));
    for _ in 0..4 {
        let clause = if rng.one_in(3) { "must" } else { "filter" };
        let mut body = json!({
            "size": 100,
            "_source": ["amount"],
            "track_total_hits": true,
            "query": {"bool": {clause: [pattern(rng)]}}
        });
        // Term statistics count documents that the document rule drops, as in OpenSearch.
        if rules.dls || rng.one_in(2) {
            body["sort"] = json!([{"amount": "asc"}]);
        }
        out.push(request("pattern", body));
    }
    let mut nested = json!({"nested": {"path": "orders", "query": {"nested": {
        "path": "orders.lines",
        "query": line_query(rng),
        "inner_hits": {"name": "l"}
    }}, "inner_hits": {"name": "o"}}});
    if rng.one_in(3) {
        nested = json!({"bool": {"must_not": [nested]}});
    }
    out.push(request(
        "nested_query",
        json!({"size": 20, "_source": ["amount"], "query": {"bool": {"filter": [nested]}},
            "sort": [{"amount": "asc"}]}),
    ));
    out.push(request(
        "nested_sort",
        json!({"size": 20, "_source": ["amount", "orders"], "sort": [
            {"orders.lines.qty": {"order": "asc", "nested": {"path": "orders",
                "nested": {"path": "orders.lines"}}}},
            {"amount": "asc"}
        ]}),
    ));
    out.push(Request {
        tag: "percolate",
        percolator: true,
        body: json!({"query": {"percolate": {"field": "query", "document": {
            "title": "rust", "kw_a": "zzz", "nk": "ABC"
        }}}}),
    });
    out.push(request(
        "empty_nested",
        json!({"size": 3, "_source": false, "sort": [{"amount": "asc"}],
            "query": {"bool": {"must_not": [{"nested": {"path": "void", "query": {"match_all": {}}}}]}},
            "aggs": {"n": {"nested": {"path": "void"}}}}),
    ));
    out
}

/// The body for the twin.
///
/// A masked field has no terms, so a query on it matches nothing, which the twin gets by asking a
/// field that does not exist. `min_doc_count: 0` of a `terms` is not honored under a document rule,
/// because the dictionary also holds terms of dropped documents.
pub fn twin_body(body: &Value, rules: &Rules) -> Value {
    fn walk(value: &mut Value, rules: &Rules) {
        match value {
            Value::Array(items) => items.iter_mut().for_each(|item| walk(item, rules)),
            Value::Object(map) => {
                for kind in ["prefix", "wildcard", "regexp", "fuzzy"] {
                    if let Some(Value::Object(clause)) = map.get_mut(kind) {
                        for &(field, _) in &rules.masked {
                            if let Some(body) = clause.remove(field) {
                                clause.insert("zz_absent".into(), body);
                            }
                        }
                    }
                }
                if rules.dls
                    && let Some(terms) = map.get_mut("terms")
                    && terms.get("min_doc_count") == Some(&json!(0))
                {
                    terms["min_doc_count"] = json!(1);
                }
                map.values_mut().for_each(|item| walk(item, rules));
            }
            _ => {}
        }
    }
    let mut body = body.clone();
    walk(&mut body, rules);
    body
}

/// Removes what differs between two indices by design.
pub fn normalize(value: &mut Value, index: &str, rules: &Rules) {
    match value {
        Value::String(text) if text.contains(index) => *text = text.replace(index, "TWIN"),
        Value::Array(items) => {
            for item in items {
                normalize(item, index, rules);
            }
        }
        Value::Object(map) => {
            map.remove("took");
            // Term statistics count documents that the document rule drops, as in OpenSearch.
            if rules.dls {
                map.remove("_score");
                map.remove("max_score");
            }
            // The source keeps a masked number as a placeholder, the twin does not have it.
            if rules.masks("num_s")
                && let Some(source) = map.get_mut("_source").and_then(Value::as_object_mut)
            {
                source.remove("num_s");
            }
            for item in map.values_mut() {
                normalize(item, index, rules);
            }
        }
        _ => {}
    }
}

/// The first few places where two answers differ.
pub fn differences(path: &str, a: &Value, b: &Value, out: &mut Vec<String>) {
    if out.len() >= 3 || a == b {
        return;
    }
    match (a, b) {
        (Value::Object(left), Value::Object(right)) => {
            let keys: std::collections::BTreeSet<&String> =
                left.keys().chain(right.keys()).collect();
            for key in keys {
                differences(
                    &format!("{path}.{key}"),
                    left.get(key).unwrap_or(&Value::Null),
                    right.get(key).unwrap_or(&Value::Null),
                    out,
                );
            }
        }
        (Value::Array(left), Value::Array(right)) if left.len() == right.len() => {
            for (i, (l, r)) in left.iter().zip(right).enumerate() {
                differences(&format!("{path}[{i}]"), l, r, out);
            }
        }
        (Value::Array(left), Value::Array(right)) => {
            out.push(format!("{path}: {} entries vs {}", left.len(), right.len()));
            for (i, (l, r)) in left.iter().zip(right).enumerate() {
                differences(&format!("{path}[{i}]"), l, r, out);
            }
        }
        _ => {
            let short = |v: &Value| v.to_string().chars().take(160).collect::<String>();
            out.push(format!("{path}: {} vs {}", short(a), short(b)));
        }
    }
}
