//! Merging final JSON search, count, field capability, and resolve-index responses from local
//! and remote clusters, including `_index` prefixing for remote hits, inner hits, and `top_hits`.

use std::cmp::Ordering;
use std::collections::{BTreeMap, BTreeSet};

use serde_json::{Map, Value, json};

/// Default number of hits of a search.
const DEFAULT_SIZE: usize = 10;
/// Default number of hits of a `top_hits` aggregation in OpenSearch.
const DEFAULT_TOP_HITS_SIZE: usize = 3;
/// What a sort value that is not there counts as.
static NULL: Value = Value::Null;
/// Aggregations whose buckets come in the order that the request asks for.
const HISTOGRAMS: [&str; 2] = ["histogram", "date_histogram"];
/// Default cap of the total of hits.
const DEFAULT_TOTAL_CAP: u64 = 10_000;

/// How many hits a request skips and returns.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Window {
    /// Starting offset.
    pub from: usize,
    /// Number of hits to return.
    pub size: usize,
}

/// What the request asked for the total of hits.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TotalHits {
    /// No total.
    Off,
    /// Exact total.
    Exact,
    /// Exact up to this many.
    UpTo(u64),
}

fn param<'a>(query: &'a str, key: &str) -> Option<&'a str> {
    query.split('&').find_map(|pair| {
        let (k, v) = pair.split_once('=').unwrap_or((pair, ""));
        (k == key).then_some(v)
    })
}

fn as_usize(value: &Value) -> Option<usize> {
    value.as_u64().and_then(|n| usize::try_from(n).ok())
}

/// `from` and `size` of a search: the URL wins over the body.
#[must_use]
pub fn window_of(query: &str, body: &Value) -> Window {
    let from = param(query, "from")
        .and_then(|v| v.parse().ok())
        .or_else(|| body.get("from").and_then(as_usize))
        .unwrap_or(0);
    let size = param(query, "size")
        .and_then(|v| v.parse().ok())
        .or_else(|| body.get("size").and_then(as_usize))
        .unwrap_or(DEFAULT_SIZE);
    Window { from, size }
}

/// `track_total_hits` of a search: the URL wins over the body.
#[must_use]
pub fn total_hits_of(query: &str, body: &Value) -> TotalHits {
    let raw: Option<Value> = param(query, "track_total_hits")
        .map(|v| match v {
            "true" | "" => Value::Bool(true),
            "false" => Value::Bool(false),
            other => other.parse::<u64>().map_or(Value::Null, Value::from),
        })
        .or_else(|| body.get("track_total_hits").cloned());
    match raw {
        Some(Value::Bool(true)) => TotalHits::Exact,
        Some(Value::Bool(false)) => TotalHits::Off,
        Some(Value::Number(n)) => n
            .as_u64()
            .map_or(TotalHits::UpTo(DEFAULT_TOTAL_CAP), TotalHits::UpTo),
        _ => TotalHits::UpTo(DEFAULT_TOTAL_CAP),
    }
}

/// One key of the sort of a search.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SortKey {
    /// Descending order when `true`.
    pub descending: bool,
    /// Missing values sort before present values when `true`.
    pub missing_first: bool,
}

/// The keys of the `sort` of a body; empty when it has none.
#[must_use]
pub fn sort_keys(body: &Value) -> Vec<SortKey> {
    let entries: Vec<&Value> = match body.get("sort") {
        Some(Value::Array(list)) => list.iter().collect(),
        Some(other) => vec![other],
        None => return Vec::new(),
    };
    entries
        .into_iter()
        .map(|entry| {
            let (name, options) = match entry {
                Value::String(name) => (name.as_str(), None),
                Value::Object(map) => match map.iter().next() {
                    Some((name, options)) => (name.as_str(), Some(options)),
                    None => ("", None),
                },
                _ => ("", None),
            };
            let order = match options {
                Some(Value::String(order)) => Some(order.as_str()),
                Some(Value::Object(inner)) => inner.get("order").and_then(Value::as_str),
                _ => None,
            };
            let descending = match order {
                Some(order) => order.eq_ignore_ascii_case("desc"),
                None => name == "_score",
            };
            let missing_first = matches!(
                options
                    .and_then(|o| o.get("missing"))
                    .and_then(Value::as_str),
                Some("_first")
            );
            SortKey {
                descending,
                missing_first,
            }
        })
        .collect()
}

fn json_type_rank(value: &Value) -> u8 {
    match value {
        Value::Null => 0,
        Value::Bool(_) => 1,
        Value::Number(_) => 2,
        Value::String(_) => 3,
        Value::Array(_) => 4,
        Value::Object(_) => 5,
    }
}

pub(crate) fn normalize_f64(x: f64) -> f64 {
    if x == 0.0 { 0.0 } else { x }
}

fn json_int(n: &serde_json::Number) -> Option<i128> {
    n.as_i64()
        .map(i128::from)
        .or_else(|| n.as_u64().map(i128::from))
}

fn cmp_int_f64(i: i128, f: f64) -> Ordering {
    const MIN_I128_F64: f64 = -170_141_183_460_469_231_731_687_303_715_884_105_728.0;
    const MAX_I128_PLUS_1_F64: f64 = 170_141_183_460_469_231_731_687_303_715_884_105_728.0;
    if f.is_nan() {
        return Ordering::Less;
    }
    if !f.is_finite() {
        return if f.is_sign_positive() {
            Ordering::Less
        } else {
            Ordering::Greater
        };
    }
    if f < MIN_I128_F64 {
        return Ordering::Greater;
    }
    if f >= MAX_I128_PLUS_1_F64 {
        return Ordering::Less;
    }
    let f = normalize_f64(f);
    let truncated = f.trunc();
    let trunc_i = truncated as i128;
    match i.cmp(&trunc_i) {
        Ordering::Less => Ordering::Less,
        Ordering::Greater => Ordering::Greater,
        Ordering::Equal => {
            let frac = f - truncated;
            if frac > 0.0 {
                Ordering::Less
            } else if frac < 0.0 {
                Ordering::Greater
            } else {
                Ordering::Equal
            }
        }
    }
}

fn cmp_json_numbers(x: &serde_json::Number, y: &serde_json::Number) -> Ordering {
    match (json_int(x), json_int(y)) {
        (Some(a), Some(b)) => a.cmp(&b),
        (Some(a), None) => cmp_int_f64(a, y.as_f64().unwrap_or(f64::NAN)),
        (None, Some(b)) => cmp_int_f64(b, x.as_f64().unwrap_or(f64::NAN)).reverse(),
        (None, None) => normalize_f64(x.as_f64().unwrap_or(f64::NAN))
            .total_cmp(&normalize_f64(y.as_f64().unwrap_or(f64::NAN))),
    }
}

fn compare_values(a: &Value, b: &Value) -> Ordering {
    json_type_rank(a)
        .cmp(&json_type_rank(b))
        .then_with(|| match (a, b) {
            (Value::Null, Value::Null) => Ordering::Equal,
            (Value::Bool(x), Value::Bool(y)) => x.cmp(y),
            (Value::Number(x), Value::Number(y)) => cmp_json_numbers(x, y),
            (Value::String(x), Value::String(y)) => x.cmp(y),
            _ => a.to_string().cmp(&b.to_string()),
        })
}

/// Compares the sort values of two hits.
#[must_use]
pub fn compare_sort(keys: &[SortKey], a: &[Value], b: &[Value]) -> Ordering {
    for (i, key) in keys.iter().enumerate() {
        let (x, y) = (a.get(i).unwrap_or(&NULL), b.get(i).unwrap_or(&NULL));
        let order = match (x.is_null(), y.is_null()) {
            (true, true) => Ordering::Equal,
            (true, false) => {
                if key.missing_first {
                    Ordering::Less
                } else {
                    Ordering::Greater
                }
            }
            (false, true) => {
                if key.missing_first {
                    Ordering::Greater
                } else {
                    Ordering::Less
                }
            }
            (false, false) => {
                let order = compare_values(x, y);
                if key.descending {
                    order.reverse()
                } else {
                    order
                }
            }
        };
        if order != Ordering::Equal {
            return order;
        }
    }
    Ordering::Equal
}

fn score_of(hit: &Value) -> Option<f64> {
    hit.get("_score").and_then(Value::as_f64)
}

fn count_of(object: &Value, key: &str) -> u64 {
    object.get(key).and_then(Value::as_u64).unwrap_or(0)
}

/// Adds the shard counts of `answers` and the extra failures.
pub(crate) fn merge_shard_counts(answers: &[Value], failed: &[Value], failed_shards: u64) -> Value {
    let mut total = 0u64;
    let mut successful = 0u64;
    let mut skipped = 0u64;
    let mut failed_count = failed_shards;
    let mut failures: Vec<Value> = failed.to_vec();
    for answer in answers {
        let Some(shards) = answer.get("_shards") else {
            continue;
        };
        total = total.saturating_add(count_of(shards, "total"));
        successful = successful.saturating_add(count_of(shards, "successful"));
        skipped = skipped.saturating_add(count_of(shards, "skipped"));
        failed_count = failed_count.saturating_add(count_of(shards, "failed"));
        if let Some(list) = shards.get("failures").and_then(Value::as_array) {
            failures.extend(list.iter().cloned());
        }
    }
    let mut out = json!({
        "total": total.saturating_add(failed_shards),
        "successful": successful,
        "skipped": skipped,
        "failed": failed_count,
    });
    if !failures.is_empty() {
        out["failures"] = Value::Array(failures);
    }
    out
}

/// The sum of the totals of the answers, capped as the request asks.
pub(crate) fn merge_total(answers: &[Value], track: TotalHits) -> Option<Value> {
    if track == TotalHits::Off {
        return None;
    }
    let mut sum = 0u64;
    let mut relation = "eq";
    let mut saw_any = false;
    let mut all_plain = true;
    for answer in answers {
        match answer.pointer("/hits/total") {
            Some(Value::Number(n)) => {
                saw_any = true;
                sum = sum.saturating_add(n.as_u64().unwrap_or(0));
            }
            Some(object) if object.is_object() => {
                saw_any = true;
                all_plain = false;
                sum = sum.saturating_add(count_of(object, "value"));
                if object.get("relation").and_then(Value::as_str) == Some("gte") {
                    relation = "gte";
                }
            }
            _ => {}
        }
    }
    if let TotalHits::UpTo(cap) = track
        && sum > cap
    {
        sum = cap;
        relation = "gte";
    }
    Some(if saw_any && all_plain {
        json!(sum)
    } else {
        json!({"value": sum, "relation": relation})
    })
}

/// Key order of keyed `buckets` objects produced by merging; [`serde_json::Value`] stores
/// objects in sorted order, so this keeps the requested order until the JSON is written.
#[derive(Debug, Default, Clone)]
pub struct BucketOrder {
    keys: Vec<String>,
    fields: BTreeMap<String, BucketOrder>,
    items: Vec<BucketOrder>,
}

impl BucketOrder {
    /// Returns `true` when no custom bucket ordering needs to be applied.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.keys.is_empty() && self.fields.is_empty() && self.items.is_empty()
    }

    /// Serializes `value` as JSON bytes with keyed bucket orders preserved.
    #[must_use]
    pub fn to_json_bytes(&self, value: &Value) -> Vec<u8> {
        if self.is_empty() {
            return serde_json::to_vec(value).unwrap_or_default();
        }
        serde_json::to_vec(&OrderedJson(value, self)).unwrap_or_default()
    }

    /// Serializes `value` as a JSON string with keyed bucket orders preserved.
    #[must_use]
    pub fn to_json_string(&self, value: &Value) -> String {
        if self.is_empty() {
            return serde_json::to_string(value).unwrap_or_default();
        }
        serde_json::to_string(&OrderedJson(value, self)).unwrap_or_default()
    }

    fn insert_field(&mut self, key: String, child: BucketOrder) {
        if !child.is_empty() {
            self.fields.insert(key, child);
        }
    }
}

struct OrderedJson<'a>(&'a Value, &'a BucketOrder);

impl serde::Serialize for OrderedJson<'_> {
    fn serialize<S: serde::Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        use serde::ser::{SerializeMap, SerializeSeq};
        match (self.0, self.1) {
            (Value::Object(object), order) if !order.is_empty() => {
                let mut map = serializer.serialize_map(Some(object.len()))?;
                if order.keys.is_empty() {
                    for (key, value) in object {
                        match order.fields.get(key) {
                            Some(child) => map.serialize_entry(key, &OrderedJson(value, child))?,
                            None => map.serialize_entry(key, value)?,
                        }
                    }
                } else {
                    let mut written = std::collections::HashSet::with_capacity(order.keys.len());
                    for key in &order.keys {
                        if let Some(value) = object.get(key)
                            && written.insert(key.as_str())
                        {
                            match order.fields.get(key) {
                                Some(child) => {
                                    map.serialize_entry(key, &OrderedJson(value, child))?
                                }
                                None => map.serialize_entry(key, value)?,
                            }
                        }
                    }
                    for (key, value) in object {
                        if !written.contains(key.as_str()) {
                            map.serialize_entry(key, value)?;
                        }
                    }
                }
                map.end()
            }
            (Value::Array(items), order) if !order.items.is_empty() => {
                let mut seq = serializer.serialize_seq(Some(items.len()))?;
                for (index, item) in items.iter().enumerate() {
                    match order.items.get(index) {
                        Some(child) if !child.is_empty() => {
                            seq.serialize_element(&OrderedJson(item, child))?
                        }
                        _ => seq.serialize_element(item)?,
                    }
                }
                seq.end()
            }
            (value, _) => value.serialize(serializer),
        }
    }
}

/// Prefixes `_index` with `alias:` in hits, nested `inner_hits`, and `top_hits` aggregations.
pub fn prefix_search_response(alias: &str, response: &mut Value) {
    if let Some(hits) = response
        .pointer_mut("/hits/hits")
        .and_then(Value::as_array_mut)
    {
        for hit in hits {
            prefix_hit(alias, hit);
        }
    }
    if let Some(aggs) = response
        .get_mut("aggregations")
        .and_then(Value::as_object_mut)
    {
        for agg in aggs.values_mut() {
            prefix_agg(alias, agg);
        }
    }
}

fn prefix_hit(alias: &str, hit: &mut Value) {
    let Some(obj) = hit.as_object_mut() else {
        return;
    };
    if let Some(Value::String(idx)) = obj.get_mut("_index") {
        *idx = format!("{alias}:{idx}");
    }
    if let Some(Value::Object(inner_map)) = obj.get_mut("inner_hits") {
        for inner in inner_map.values_mut() {
            if let Some(list) = inner
                .pointer_mut("/hits/hits")
                .and_then(Value::as_array_mut)
            {
                for nested_hit in list {
                    prefix_hit(alias, nested_hit);
                }
            }
        }
    }
}

fn prefix_agg(alias: &str, agg: &mut Value) {
    let Some(obj) = agg.as_object_mut() else {
        return;
    };
    let is_top_hits = obj
        .get("hits")
        .and_then(|h| h.get("hits"))
        .and_then(Value::as_array)
        .is_some_and(|list| list.is_empty() || list.iter().all(|h| h.get("_index").is_some()));
    if is_top_hits
        && let Some(list) = obj
            .get_mut("hits")
            .and_then(|h| h.get_mut("hits"))
            .and_then(Value::as_array_mut)
    {
        for hit in list {
            prefix_hit(alias, hit);
        }
    }
    if let Some(buckets) = obj.get_mut("buckets") {
        match buckets {
            Value::Array(list) => {
                for bucket in list {
                    prefix_bucket(alias, bucket);
                }
            }
            Value::Object(map) => {
                for bucket in map.values_mut() {
                    prefix_bucket(alias, bucket);
                }
            }
            _ => {}
        }
    }
    // Single-bucket aggregations (`filter`, `global`, `missing`, etc.) carry sub-aggs directly.
    for (key, value) in obj.iter_mut() {
        if matches!(key.as_str(), "hits" | "buckets" | "meta") {
            continue;
        }
        if value.is_object() {
            prefix_agg(alias, value);
        }
    }
}

fn prefix_bucket(alias: &str, bucket: &mut Value) {
    let Some(obj) = bucket.as_object_mut() else {
        return;
    };
    for (key, value) in obj.iter_mut() {
        if matches!(
            key.as_str(),
            "key"
                | "key_as_string"
                | "doc_count"
                | "from"
                | "to"
                | "from_as_string"
                | "to_as_string"
        ) {
            continue;
        }
        if value.is_object() {
            prefix_agg(alias, value);
        }
    }
}

/// Prefixes index names in a remote `_field_caps` response with `alias:`.
pub fn prefix_field_caps_response(alias: &str, response: &mut Value) {
    let prefix_array = |arr: &mut Vec<Value>| {
        for item in arr {
            if let Value::String(name) = item {
                *name = format!("{alias}:{name}");
            }
        }
    };
    if let Some(indices) = response.get_mut("indices").and_then(Value::as_array_mut) {
        prefix_array(indices);
    }
    if let Some(fields) = response.get_mut("fields").and_then(Value::as_object_mut) {
        for types in fields.values_mut().filter_map(Value::as_object_mut) {
            for entry in types.values_mut().filter_map(Value::as_object_mut) {
                for key in [
                    "indices",
                    "non_searchable_indices",
                    "non_aggregatable_indices",
                    "non_dimension_indices",
                ] {
                    if let Some(list) = entry.get_mut(key).and_then(Value::as_array_mut) {
                        prefix_array(list);
                    }
                }
            }
        }
    }
}

/// Prefixes index, alias, and data stream names in a remote `_resolve/index` response with `alias:`.
pub fn prefix_resolve_index_response(alias: &str, response: &mut Value) {
    if let Some(indices) = response.get_mut("indices").and_then(Value::as_array_mut) {
        for item in indices.iter_mut().filter_map(Value::as_object_mut) {
            if let Some(Value::String(name)) = item.get_mut("name") {
                *name = format!("{alias}:{name}");
            }
            if let Some(Value::String(ds)) = item.get_mut("data_stream") {
                *ds = format!("{alias}:{ds}");
            }
            if let Some(aliases) = item.get_mut("aliases").and_then(Value::as_array_mut) {
                for a in aliases {
                    if let Value::String(name) = a {
                        *name = format!("{alias}:{name}");
                    }
                }
            }
        }
    }
    if let Some(aliases) = response.get_mut("aliases").and_then(Value::as_array_mut) {
        for item in aliases.iter_mut().filter_map(Value::as_object_mut) {
            if let Some(Value::String(name)) = item.get_mut("name") {
                *name = format!("{alias}:{name}");
            }
            if let Some(idxs) = item.get_mut("indices").and_then(Value::as_array_mut) {
                for idx in idxs {
                    if let Value::String(name) = idx {
                        *name = format!("{alias}:{name}");
                    }
                }
            }
        }
    }
    if let Some(streams) = response
        .get_mut("data_streams")
        .and_then(Value::as_array_mut)
    {
        for item in streams.iter_mut().filter_map(Value::as_object_mut) {
            if let Some(Value::String(name)) = item.get_mut("name") {
                *name = format!("{alias}:{name}");
            }
            if let Some(idxs) = item
                .get_mut("backing_indices")
                .and_then(Value::as_array_mut)
            {
                for idx in idxs {
                    if let Value::String(name) = idx {
                        *name = format!("{alias}:{name}");
                    }
                }
            }
        }
    }
}

/// Merges local and remote `_resolve/index` JSON responses into sorted, deduplicated arrays.
#[must_use]
pub fn merge_resolve_index(answers: &[Value]) -> Value {
    let mut indices: BTreeMap<String, Value> = BTreeMap::new();
    let mut aliases: BTreeMap<String, Value> = BTreeMap::new();
    let mut data_streams: BTreeMap<String, Value> = BTreeMap::new();

    for answer in answers {
        if let Some(list) = answer.get("indices").and_then(Value::as_array) {
            for item in list {
                if let Some(name) = item.get("name").and_then(Value::as_str) {
                    indices
                        .entry(name.to_owned())
                        .or_insert_with(|| item.clone());
                }
            }
        }
        if let Some(list) = answer.get("aliases").and_then(Value::as_array) {
            for item in list {
                if let Some(name) = item.get("name").and_then(Value::as_str) {
                    aliases
                        .entry(name.to_owned())
                        .or_insert_with(|| item.clone());
                }
            }
        }
        if let Some(list) = answer.get("data_streams").and_then(Value::as_array) {
            for item in list {
                if let Some(name) = item.get("name").and_then(Value::as_str) {
                    data_streams
                        .entry(name.to_owned())
                        .or_insert_with(|| item.clone());
                }
            }
        }
    }

    json!({
        "indices": indices.into_values().collect::<Vec<_>>(),
        "aliases": aliases.into_values().collect::<Vec<_>>(),
        "data_streams": data_streams.into_values().collect::<Vec<_>>(),
    })
}

/// Merges search answers: hits in the order of the request cut to `window`, the total, the
/// shard counts, the largest score and the aggregations. `spec` is the `aggs` of the request.
pub fn merge_search(
    answers: &[Value],
    body: &Value,
    query: &str,
    failed: &[Value],
    failed_shards: u64,
) -> Result<(Value, BucketOrder), String> {
    merge_search_with_collapse(answers, body, query, failed, failed_shards, None)
}

/// Same as [`merge_search`], optionally deduplicating merged hits by `collapse_field` (keeping
/// the highest-ranked hit per distinct value; missing values form one `null` group).
pub fn merge_search_with_collapse(
    answers: &[Value],
    body: &Value,
    query: &str,
    failed: &[Value],
    failed_shards: u64,
    collapse_field: Option<&str>,
) -> Result<(Value, BucketOrder), String> {
    let window = window_of(query, body);
    let keys = sort_keys(body);
    let (page, max_score) = merge_hit_lists_collapsed(answers, &keys, window, collapse_field);
    let mut hits_out = Map::new();
    if let Some(total) = merge_total(answers, total_hits_of(query, body)) {
        hits_out.insert("total".to_owned(), total);
    }
    hits_out.insert(
        "max_score".to_owned(),
        max_score.map_or(Value::Null, |s| json!(s)),
    );
    hits_out.insert("hits".to_owned(), Value::Array(page));
    let mut out = Map::new();
    out.insert(
        "took".to_owned(),
        json!(
            answers
                .iter()
                .map(|a| count_of(a, "took"))
                .max()
                .unwrap_or(0)
        ),
    );
    out.insert(
        "timed_out".to_owned(),
        json!(
            answers
                .iter()
                .any(|a| a.get("timed_out").and_then(Value::as_bool) == Some(true))
        ),
    );
    if answers
        .iter()
        .any(|a| a.get("terminated_early").and_then(Value::as_bool) == Some(true))
    {
        out.insert("terminated_early".to_owned(), json!(true));
    }
    out.insert(
        "_shards".to_owned(),
        merge_shard_counts(answers, failed, failed_shards),
    );
    out.insert("hits".to_owned(), Value::Object(hits_out));
    let mut bucket_order = BucketOrder::default();
    if let Some(spec) = body.get("aggs").or_else(|| body.get("aggregations")) {
        let parts: Vec<&Value> = answers
            .iter()
            .filter_map(|a| a.get("aggregations"))
            .collect();
        let (aggs, aggs_order) = merge_aggs(spec, &parts)?;
        bucket_order.insert_field("aggregations".to_owned(), aggs_order);
        out.insert("aggregations".to_owned(), aggs);
    }
    Ok((Value::Object(out), bucket_order))
}

struct OrdGroupKey<'a>(&'a Value);

impl PartialEq for OrdGroupKey<'_> {
    fn eq(&self, other: &Self) -> bool {
        self.cmp(other) == Ordering::Equal
    }
}

impl Eq for OrdGroupKey<'_> {}

impl PartialOrd for OrdGroupKey<'_> {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl Ord for OrdGroupKey<'_> {
    fn cmp(&self, other: &Self) -> Ordering {
        compare_values(self.0, other.0)
    }
}

/// Extracts the collapse field value for `hit` (first element of `fields[field]`, or `null`).
#[must_use]
pub fn collapse_value_of<'a>(hit: &'a Value, field: &str) -> &'a Value {
    hit.get("fields")
        .and_then(Value::as_object)
        .and_then(|fields| fields.get(field))
        .and_then(Value::as_array)
        .and_then(|values| values.first())
        .unwrap_or(&NULL)
}

/// Compares two hits according to `keys` (or `_score` desc when `keys` is empty), breaking ties
/// by part slot order `sa`/`sb`.
#[must_use]
pub fn compare_hits(keys: &[SortKey], sa: usize, a: &Value, sb: usize, b: &Value) -> Ordering {
    let by_sort = if keys.is_empty() {
        Ordering::Equal
    } else {
        let sa_vals = a
            .get("sort")
            .and_then(Value::as_array)
            .map(Vec::as_slice)
            .unwrap_or(&[]);
        let sb_vals = b
            .get("sort")
            .and_then(Value::as_array)
            .map(Vec::as_slice)
            .unwrap_or(&[]);
        compare_sort(keys, sa_vals, sb_vals)
    };
    by_sort
        .then_with(|| {
            if keys.is_empty() {
                let (x, y) = (score_of(a), score_of(b));
                match (x, y) {
                    (Some(x), Some(y)) => normalize_f64(y).total_cmp(&normalize_f64(x)),
                    (Some(_), None) => Ordering::Less,
                    (None, Some(_)) => Ordering::Greater,
                    (None, None) => Ordering::Equal,
                }
            } else {
                Ordering::Equal
            }
        })
        .then(sa.cmp(&sb))
}

fn merge_hit_lists(
    answers: &[Value],
    keys: &[SortKey],
    window: Window,
) -> (Vec<Value>, Option<f64>) {
    merge_hit_lists_collapsed(answers, keys, window, None)
}

fn merge_hit_lists_collapsed(
    answers: &[Value],
    keys: &[SortKey],
    window: Window,
    collapse_field: Option<&str>,
) -> (Vec<Value>, Option<f64>) {
    let mut hits: Vec<(usize, &Value)> = Vec::new();
    for (slot, answer) in answers.iter().enumerate() {
        if let Some(list) = answer.pointer("/hits/hits").and_then(Value::as_array) {
            hits.extend(list.iter().map(|hit| (slot, hit)));
        }
    }
    hits.sort_by(|(sa, a), (sb, b)| compare_hits(keys, *sa, a, *sb, b));
    if let Some(field) = collapse_field {
        let mut seen: BTreeSet<OrdGroupKey<'_>> = BTreeSet::new();
        hits.retain(|(_, hit)| seen.insert(OrdGroupKey(collapse_value_of(hit, field))));
    }
    let page: Vec<Value> = hits
        .into_iter()
        .skip(window.from)
        .take(window.size)
        .map(|(_, hit)| hit.clone())
        .collect();
    let max_score = answers
        .iter()
        .filter_map(|a| a.pointer("/hits/max_score").and_then(Value::as_f64))
        .filter(|s| s.is_finite())
        .fold(None, |best: Option<f64>, s| {
            Some(best.map_or(s, |b| b.max(s)))
        });
    (page, max_score)
}

/// Merges count answers.
#[must_use]
pub fn merge_count(answers: &[Value], failed: &[Value], failed_shards: u64) -> Value {
    json!({
        "count": answers
            .iter()
            .map(|a| count_of(a, "count"))
            .fold(0u64, u64::saturating_add),
        "_shards": merge_shard_counts(answers, failed, failed_shards),
    })
}

/// Merges field capability answers: the fields of all answers, a type that two answers share
/// is searchable and aggregatable only if both say so.
#[must_use]
pub fn merge_field_caps(answers: &[Value]) -> Value {
    let mut indices: Vec<Value> = Vec::new();
    let mut seen_indices: BTreeSet<String> = BTreeSet::new();
    // field -> type -> (entry, indices of the answers that have it)
    let mut fields: BTreeMap<String, BTreeMap<String, (Value, Vec<Value>)>> = BTreeMap::new();
    for answer in answers {
        let own: Vec<Value> = answer
            .get("indices")
            .and_then(Value::as_array)
            .cloned()
            .unwrap_or_default();
        for name in &own {
            let key = name
                .as_str()
                .map(str::to_owned)
                .unwrap_or_else(|| name.to_string());
            if seen_indices.insert(key) {
                indices.push(name.clone());
            }
        }
        let Some(map) = answer.get("fields").and_then(Value::as_object) else {
            continue;
        };
        for (field, types) in map {
            let Some(types) = types.as_object() else {
                continue;
            };
            for (kind, entry) in types {
                let slot = fields
                    .entry(field.clone())
                    .or_default()
                    .entry(kind.clone())
                    .or_insert_with(|| (entry.clone(), Vec::new()));
                for flag in ["searchable", "aggregatable"] {
                    let both = slot.0.get(flag).and_then(Value::as_bool).unwrap_or(false)
                        && entry.get(flag).and_then(Value::as_bool).unwrap_or(false);
                    if let Some(object) = slot.0.as_object_mut() {
                        object.insert(flag.to_owned(), json!(both));
                    }
                }
                if let Some(specific) = entry.get("indices").and_then(Value::as_array) {
                    for name in specific {
                        if !slot.1.contains(name) {
                            slot.1.push(name.clone());
                        }
                    }
                } else {
                    for name in &own {
                        if !slot.1.contains(name) {
                            slot.1.push(name.clone());
                        }
                    }
                }
            }
        }
    }
    let mut out_fields = Map::new();
    for (field, types) in fields {
        let conflict = types.len() > 1;
        let mut by_type = Map::new();
        for (kind, (mut entry, own)) in types {
            if conflict && let Some(object) = entry.as_object_mut() {
                object.insert("indices".to_owned(), Value::Array(own));
            }
            by_type.insert(kind, entry);
        }
        out_fields.insert(field, Value::Object(by_type));
    }
    json!({"indices": indices, "fields": out_fields})
}

// ----- aggregations -----------------------------------------------------------------------

fn agg_type(def: &Value) -> Option<&str> {
    def.as_object()?
        .keys()
        .map(String::as_str)
        .find(|k| !matches!(*k, "aggs" | "aggregations" | "meta"))
}

fn sub_spec(def: &Value) -> Value {
    def.get("aggs")
        .or_else(|| def.get("aggregations"))
        .cloned()
        .unwrap_or_else(|| json!({}))
}

fn parse_terms_order<'a>(
    order: Option<&'a Value>,
    context: &str,
) -> Result<Vec<(&'a str, bool)>, String> {
    let Some(spec) = order else {
        return Ok(vec![("_count", true)]);
    };
    let items: Vec<&Value> = match spec {
        Value::Array(list) => list.iter().collect(),
        other => vec![other],
    };
    if items.is_empty() {
        return Err(format!(
            "a terms aggregation order cannot be empty over {context}"
        ));
    }
    let mut criteria = Vec::with_capacity(items.len());
    for item in items {
        let Some(map) = item.as_object() else {
            return Err(format!(
                "a terms aggregation that is ordered by a sub-aggregation cannot be combined over {context}"
            ));
        };
        if map.is_empty() {
            return Err(format!(
                "a terms aggregation that is ordered by a sub-aggregation cannot be combined over {context}"
            ));
        }
        for (key, dir_val) in map {
            let Some(dir) = dir_val.as_str() else {
                return Err(format!(
                    "a terms aggregation that is ordered by a sub-aggregation cannot be combined over {context}"
                ));
            };
            if !matches!(key.as_str(), "_count" | "_key") {
                return Err(format!(
                    "a terms aggregation that is ordered by a sub-aggregation cannot be combined over {context}"
                ));
            }
            let desc = if dir.eq_ignore_ascii_case("desc") {
                true
            } else if dir.eq_ignore_ascii_case("asc") {
                false
            } else {
                return Err(format!(
                    "invalid sort direction [{dir}] in terms aggregation order"
                ));
            };
            criteria.push((key.as_str(), desc));
        }
    }
    Ok(criteria)
}

/// Validates that every aggregation in `spec` can be merged from final JSON responses.
pub fn validate_aggs_mergeable(spec: &Value, context: &str) -> Result<(), String> {
    let Some(map) = spec.as_object() else {
        return Ok(());
    };
    for (name, def) in map {
        let kind = agg_type(def).ok_or_else(|| format!("aggregation [{name}] has no type"))?;
        match kind {
            "min" | "max" | "sum" | "value_count" | "avg" | "stats" | "filter" | "global"
            | "missing" | "histogram" | "date_histogram" | "range" | "date_range" | "filters"
            | "top_hits" => {}
            "terms" => {
                let order = def.get("terms").and_then(|o| o.get("order"));
                let _ = parse_terms_order(order, context)?;
            }
            other => {
                return Err(format!(
                    "the aggregation type [{other}] cannot be combined over {context}"
                ));
            }
        }
        let subs = sub_spec(def);
        if subs.as_object().is_some_and(|o| !o.is_empty()) {
            validate_aggs_mergeable(&subs, context)?;
        }
    }
    Ok(())
}

/// Rewrites an aggregation tree before sending it to multiple clusters:
/// - `avg` becomes `stats` so exact averages can be computed across answers.
/// - `top_hits` uses `from: 0, size: from + size` so top hits merge accurately.
pub fn prepare_aggs_for_merge(spec: &mut Value) {
    let Some(map) = spec.as_object_mut() else {
        return;
    };
    for def in map.values_mut() {
        let Some(object) = def.as_object_mut() else {
            continue;
        };
        let subs = object.get("aggs").or_else(|| object.get("aggregations"));
        if let Some(subs) = subs.cloned() {
            for kind in HISTOGRAMS {
                if let Some(order) = object.get_mut(kind).and_then(|o| o.get_mut("order")) {
                    order_by_stats(order, &subs);
                }
            }
        }
        if let Some(options) = object.remove("avg") {
            object.insert("stats".to_owned(), options);
        }
        if let Some(Value::Object(options)) = object.get_mut("top_hits") {
            let from = options.get("from").and_then(as_usize).unwrap_or(0);
            let size = options
                .get("size")
                .and_then(as_usize)
                .unwrap_or(DEFAULT_TOP_HITS_SIZE);
            options.insert("from".to_owned(), json!(0));
            options.insert("size".to_owned(), json!(from.saturating_add(size)));
        }
        for key in ["aggs", "aggregations"] {
            if let Some(subs) = object.get_mut(key) {
                prepare_aggs_for_merge(subs);
            }
        }
    }
}

/// Rewrites `avg` to `stats` for backwards compatibility with callers expecting that name.
pub fn avg_as_stats(spec: &mut Value) {
    let Some(map) = spec.as_object_mut() else {
        return;
    };
    for def in map.values_mut() {
        let Some(object) = def.as_object_mut() else {
            continue;
        };
        let subs = object.get("aggs").or_else(|| object.get("aggregations"));
        if let Some(subs) = subs.cloned() {
            for kind in HISTOGRAMS {
                if let Some(order) = object.get_mut(kind).and_then(|o| o.get_mut("order")) {
                    order_by_stats(order, &subs);
                }
            }
        }
        if let Some(options) = object.remove("avg") {
            object.insert("stats".to_owned(), options);
        }
        for key in ["aggs", "aggregations"] {
            if let Some(subs) = object.get_mut(key) {
                avg_as_stats(subs);
            }
        }
    }
}

fn order_by_stats(order: &mut Value, subs: &Value) {
    match order {
        Value::Array(list) => {
            for item in list {
                order_by_stats(item, subs);
            }
        }
        Value::Object(map) => {
            let renamed: Vec<(String, Value)> = map
                .iter()
                .map(|(path, dir)| (avg_order_path(path, subs), dir.clone()))
                .collect();
            map.clear();
            map.extend(renamed);
        }
        _ => {}
    }
}

fn avg_order_path(path: &str, subs: &Value) -> String {
    if let Some((parent, rest)) = path.split_once('>') {
        let parent = parent.trim();
        return match subs.get(parent) {
            Some(def) => format!("{parent}>{}", avg_order_path(rest, &sub_spec(def))),
            None => path.to_owned(),
        };
    }
    let (name, key) = last_step(path);
    if subs.get(name).and_then(agg_type) == Some("avg") && matches!(key, None | Some("value")) {
        format!("{name}.avg")
    } else {
        path.to_owned()
    }
}

fn last_step(step: &str) -> (&str, Option<&str>) {
    let step = step.trim();
    if let Some((name, key)) = step.strip_suffix(']').and_then(|s| s.rsplit_once('[')) {
        return (name, Some(key));
    }
    step.rsplit_once('.')
        .map_or((step, None), |(name, key)| (name, Some(key)))
}

fn path_value(bucket: &Value, subs: &Value, path: &str) -> f64 {
    if let Some((parent, rest)) = path.split_once('>') {
        let parent = parent.trim();
        return match (
            bucket_get_agg(bucket, parent).map(|(_, v)| v),
            subs.get(parent),
        ) {
            (Some(below), Some(def)) => path_value(below, &sub_spec(def), rest),
            _ => f64::NAN,
        };
    }
    let (name, key) = last_step(path);
    let kind = subs.get(name).and_then(agg_type);
    let field = match kind {
        Some(
            "filter"
            | "global"
            | "missing"
            | "sampler"
            | "diversified_sampler"
            | "nested"
            | "reverse_nested"
            | "children"
            | "parent",
        ) => "doc_count",
        _ => key.unwrap_or("value"),
    };
    let Some((_, result)) = bucket_get_agg(bucket, name) else {
        return f64::NAN;
    };
    let value = result.get(field);
    value.and_then(Value::as_f64).unwrap_or_else(|| {
        match if field == "value" { kind } else { Some(field) } {
            Some("min") => f64::INFINITY,
            Some("max") => f64::NEG_INFINITY,
            Some("sum_of_squares") if kind == Some("extended_stats") => 0.0,
            _ => f64::NAN,
        }
    })
}

fn sort_histogram(buckets: &mut [(String, Value)], order: Option<&Value>, subs: &Value) {
    let criteria: Vec<(&str, bool)> = match order {
        Some(Value::Array(list)) => list.iter().collect(),
        other => other.into_iter().collect::<Vec<_>>(),
    }
    .into_iter()
    .filter_map(Value::as_object)
    .flatten()
    .map(|(path, dir)| {
        let descending = dir.as_str().is_some_and(|d| d.eq_ignore_ascii_case("desc"));
        (path.as_str(), descending)
    })
    .collect();
    buckets.sort_by(|(_, a), (_, b)| {
        let by_key = compare_values(a.get("key").unwrap_or(&NULL), b.get("key").unwrap_or(&NULL));
        for (path, descending) in &criteria {
            let ord = match *path {
                "_count" => count_of(a, "doc_count").cmp(&count_of(b, "doc_count")),
                "_key" | "_term" | "_time" => by_key,
                path => {
                    let (x, y) = (path_value(a, subs, path), path_value(b, subs, path));
                    if x.is_nan() || y.is_nan() {
                        match x.is_nan().cmp(&y.is_nan()) {
                            Ordering::Equal => continue,
                            ord => return ord,
                        }
                    }
                    x.total_cmp(&y)
                }
            };
            if ord != Ordering::Equal {
                return if *descending { ord.reverse() } else { ord };
            }
        }
        by_key
    });
}

fn number_value(x: f64) -> Value {
    serde_json::Number::from_f64(x).map_or(Value::Null, Value::Number)
}

/// Looks up aggregation `name` in an answer object, tolerating `typed_keys` prefixes
/// (`<type>#<name>`). Returns the matched key and value.
fn bucket_get_agg<'a>(answer: &'a Value, name: &str) -> Option<(&'a str, &'a Value)> {
    let map = answer.as_object()?;
    if let Some((k, v)) = map.get_key_value(name) {
        return Some((k.as_str(), v));
    }
    map.iter()
        .find(|(k, _)| {
            k.split_once('#')
                .is_some_and(|(prefix, rest)| !prefix.is_empty() && rest == name)
        })
        .map(|(k, v)| (k.as_str(), v))
}

fn merge_aggs(spec: &Value, answers: &[&Value]) -> Result<(Value, BucketOrder), String> {
    let mut out = Map::new();
    let mut order = BucketOrder::default();
    let Some(spec) = spec.as_object() else {
        return Ok((Value::Object(out), order));
    };
    for (name, def) in spec {
        let matched: Vec<(&str, &Value)> = answers
            .iter()
            .filter_map(|a| bucket_get_agg(a, name))
            .collect();
        if matched.is_empty() {
            continue;
        }
        let raw_key = matched[0].0;
        let parts: Vec<&Value> = matched.into_iter().map(|(_, v)| v).collect();
        let kind = agg_type(def).ok_or_else(|| format!("aggregation [{name}] has no type"))?;
        let out_key = if kind == "avg"
            && let Some((_, rest)) = raw_key.split_once('#')
        {
            format!("avg#{rest}")
        } else {
            raw_key.to_owned()
        };
        let (value, child_order) = merge_one(kind, def, &parts)?;
        order.insert_field(out_key.clone(), child_order);
        out.insert(out_key, value);
    }
    Ok((Value::Object(out), order))
}

fn values<'a>(parts: &[&'a Value]) -> Vec<&'a Value> {
    parts
        .iter()
        .filter_map(|p| p.get("value"))
        .filter(|v| !v.is_null())
        .collect()
}

fn merge_one(kind: &str, def: &Value, parts: &[&Value]) -> Result<(Value, BucketOrder), String> {
    let cmp = |a: &&Value, b: &&Value| compare_values(a, b);
    Ok(match kind {
        "min" => (
            json!({"value": values(parts).into_iter().min_by(cmp).cloned()}),
            BucketOrder::default(),
        ),
        "max" => (
            json!({"value": values(parts).into_iter().max_by(cmp).cloned()}),
            BucketOrder::default(),
        ),
        "sum" => (
            json!({"value": number_value(values(parts).iter().filter_map(|v| v.as_f64()).sum())}),
            BucketOrder::default(),
        ),
        "value_count" => (
            json!({
                "value": values(parts)
                    .iter()
                    .filter_map(|v| v.as_u64())
                    .fold(0u64, u64::saturating_add)
            }),
            BucketOrder::default(),
        ),
        "avg" | "stats" => {
            let count: u64 = parts
                .iter()
                .map(|p| count_of(p, "count"))
                .fold(0u64, u64::saturating_add);
            let sum: f64 = parts
                .iter()
                .filter_map(|p| p.get("sum").and_then(Value::as_f64))
                .sum();
            let avg = (count > 0).then(|| sum / count as f64);
            let value = if kind == "avg" {
                json!({"value": avg.map(number_value)})
            } else {
                let min = parts
                    .iter()
                    .filter_map(|p| p.get("min").filter(|v| !v.is_null()))
                    .min_by(cmp)
                    .cloned();
                let max = parts
                    .iter()
                    .filter_map(|p| p.get("max").filter(|v| !v.is_null()))
                    .max_by(cmp)
                    .cloned();
                json!({"count": count, "min": min, "max": max,
                    "avg": avg.map(number_value), "sum": number_value(sum)})
            };
            (value, BucketOrder::default())
        }
        "top_hits" => {
            let options = def.get("top_hits").cloned().unwrap_or_default();
            let window = Window {
                from: options.get("from").and_then(as_usize).unwrap_or(0),
                size: options
                    .get("size")
                    .and_then(as_usize)
                    .unwrap_or(DEFAULT_TOP_HITS_SIZE),
            };
            let keys = sort_keys(&options);
            let owned_parts: Vec<Value> = parts.iter().map(|p| (*p).clone()).collect();
            let (page, max_score) = merge_hit_lists(&owned_parts, &keys, window);
            let total = merge_total(&owned_parts, TotalHits::Exact)
                .unwrap_or_else(|| json!({"value": 0, "relation": "eq"}));
            (
                json!({
                    "hits": {
                        "total": total,
                        "max_score": max_score.map_or(Value::Null, |s| json!(s)),
                        "hits": page,
                    }
                }),
                BucketOrder::default(),
            )
        }
        "filter" | "global" | "missing" => {
            let mut out = parts[0].clone();
            let child_order = merge_bucket_into(&mut out, &sub_spec(def), parts)?;
            (out, child_order)
        }
        "terms" => merge_terms(def, parts)?,
        "histogram" | "date_histogram" | "range" | "date_range" | "filters" => {
            merge_keyed(kind, def, parts)?
        }
        other => {
            return Err(format!(
                "the aggregation type [{other}] cannot be combined over remote clusters"
            ));
        }
    })
}

fn merge_bucket_into(
    target: &mut Value,
    subs: &Value,
    parts: &[&Value],
) -> Result<BucketOrder, String> {
    let (merged, order) = merge_aggs(subs, parts)?;
    let Some(object) = target.as_object_mut() else {
        return Ok(order);
    };
    object.insert(
        "doc_count".to_owned(),
        json!(
            parts
                .iter()
                .map(|p| count_of(p, "doc_count"))
                .fold(0u64, u64::saturating_add)
        ),
    );
    if let Value::Object(map) = merged {
        object.extend(map);
    }
    Ok(order)
}

fn entries(part: &Value) -> Vec<(String, &Value)> {
    match part.get("buckets") {
        Some(Value::Array(list)) => list
            .iter()
            .enumerate()
            .map(|(i, b)| {
                (
                    b.get("key").map_or_else(|| i.to_string(), Value::to_string),
                    b,
                )
            })
            .collect(),
        Some(Value::Object(map)) => map.iter().map(|(k, v)| (k.clone(), v)).collect(),
        _ => Vec::new(),
    }
}

type MergedBuckets = (Vec<(String, Value)>, BTreeMap<String, BucketOrder>);

fn merge_buckets(def: &Value, parts: &[&Value]) -> Result<MergedBuckets, String> {
    let mut order: Vec<String> = Vec::new();
    let mut groups: BTreeMap<String, Vec<&Value>> = BTreeMap::new();
    for part in parts {
        for (key, bucket) in entries(part) {
            if !groups.contains_key(&key) {
                order.push(key.clone());
            }
            groups.entry(key).or_default().push(bucket);
        }
    }
    let subs = sub_spec(def);
    let mut out = Vec::with_capacity(order.len());
    let mut sub_orders = BTreeMap::new();
    for key in order {
        let group = &groups[&key];
        let mut bucket = group[0].clone();
        let child_order = merge_bucket_into(&mut bucket, &subs, group)?;
        if !child_order.is_empty() {
            sub_orders.insert(key.clone(), child_order);
        }
        out.push((key, bucket));
    }
    Ok((out, sub_orders))
}

fn buckets_shape(
    first: &Value,
    merged: Vec<(String, Value)>,
    mut sub_orders: BTreeMap<String, BucketOrder>,
) -> (Value, BucketOrder) {
    if first.get("buckets").is_some_and(Value::is_object) {
        let keys: Vec<String> = merged.iter().map(|(k, _)| k.clone()).collect();
        let bucket_order = BucketOrder {
            keys,
            fields: sub_orders,
            items: Vec::new(),
        };
        let mut agg_order = BucketOrder::default();
        agg_order.insert_field("buckets".to_owned(), bucket_order);
        (Value::Object(merged.into_iter().collect()), agg_order)
    } else {
        let has_sub = !sub_orders.is_empty();
        let items: Vec<BucketOrder> = if has_sub {
            merged
                .iter()
                .map(|(k, _)| sub_orders.remove(k).unwrap_or_default())
                .collect()
        } else {
            Vec::new()
        };
        let mut agg_order = BucketOrder::default();
        if has_sub {
            agg_order.insert_field(
                "buckets".to_owned(),
                BucketOrder {
                    keys: Vec::new(),
                    fields: BTreeMap::new(),
                    items,
                },
            );
        }
        (
            Value::Array(merged.into_iter().map(|(_, b)| b).collect()),
            agg_order,
        )
    }
}

fn merge_keyed(kind: &str, def: &Value, parts: &[&Value]) -> Result<(Value, BucketOrder), String> {
    let (mut merged, sub_orders) = merge_buckets(def, parts)?;
    if HISTOGRAMS.contains(&kind) {
        let order = def.get(kind).and_then(|options| options.get("order"));
        sort_histogram(&mut merged, order, &sub_spec(def));
    }
    let (buckets, agg_order) = buckets_shape(parts[0], merged, sub_orders);
    let mut out = parts[0].clone();
    if let Some(object) = out.as_object_mut() {
        object.insert("buckets".to_owned(), buckets);
    }
    Ok((out, agg_order))
}

fn merge_terms(def: &Value, parts: &[&Value]) -> Result<(Value, BucketOrder), String> {
    let options = def.get("terms").cloned().unwrap_or_default();
    let size = options
        .get("size")
        .and_then(as_usize)
        .unwrap_or(DEFAULT_SIZE);
    let show_error = options
        .get("show_term_doc_count_error")
        .and_then(Value::as_bool)
        .unwrap_or(false);
    let criteria = parse_terms_order(options.get("order"), "remote clusters")?;
    let part_stats: Vec<(BTreeSet<String>, u64, u64)> = parts
        .iter()
        .map(|part| {
            let part_entries = entries(part);
            let min_doc_count = part_entries
                .iter()
                .map(|(_, b)| count_of(b, "doc_count"))
                .min()
                .unwrap_or(0);
            let keys: BTreeSet<String> = part_entries.into_iter().map(|(k, _)| k).collect();
            let err = count_of(part, "doc_count_error_upper_bound");
            let truncated = count_of(part, "sum_other_doc_count") > 0 || err > 0;
            (keys, err, if truncated { min_doc_count } else { 0 })
        })
        .collect();
    let (mut merged, sub_orders) = merge_buckets(def, parts)?;
    if show_error {
        for (key, bucket) in &mut merged {
            let mut bound = 0u64;
            for (part, (keys, err, missing_cap)) in parts.iter().zip(&part_stats) {
                if keys.contains(key) {
                    if let Some(found) = entries(part).into_iter().find(|(k, _)| k == key) {
                        bound =
                            bound.saturating_add(count_of(found.1, "doc_count_error_upper_bound"));
                    }
                } else {
                    bound = bound.saturating_add(err.saturating_add(*missing_cap));
                }
            }
            if let Some(obj) = bucket.as_object_mut() {
                obj.insert("doc_count_error_upper_bound".to_owned(), json!(bound));
            }
        }
    }
    merged.sort_by(|(_, a), (_, b)| {
        let by_key = compare_values(a.get("key").unwrap_or(&NULL), b.get("key").unwrap_or(&NULL));
        let by_count = count_of(a, "doc_count").cmp(&count_of(b, "doc_count"));
        for (field, desc) in &criteria {
            let ord = if *field == "_key" { by_key } else { by_count };
            if ord != Ordering::Equal {
                return if *desc { ord.reverse() } else { ord };
            }
        }
        by_key
    });
    let dropped: u64 = merged
        .iter()
        .skip(size)
        .map(|(_, b)| count_of(b, "doc_count"))
        .fold(0u64, u64::saturating_add);
    merged.truncate(size);
    let error_upper_bound: u64 = part_stats
        .iter()
        .map(|(_, err, missing_cap)| err.saturating_add(*missing_cap))
        .fold(0u64, u64::saturating_add);
    let (buckets, agg_order) = buckets_shape(parts[0], merged, sub_orders);
    let mut out = parts[0].clone();
    if let Some(object) = out.as_object_mut() {
        object.insert("buckets".to_owned(), buckets);
        object.insert(
            "sum_other_doc_count".to_owned(),
            json!(
                parts
                    .iter()
                    .map(|p| count_of(p, "sum_other_doc_count"))
                    .fold(0u64, u64::saturating_add)
                    .saturating_add(dropped)
            ),
        );
        object.insert(
            "doc_count_error_upper_bound".to_owned(),
            json!(error_upper_bound),
        );
    }
    Ok((out, agg_order))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn merge_saturates_untrusted_counts_and_preserves_total_relation() {
        let answers = vec![
            json!({
                "_shards": {"total": u64::MAX, "successful": u64::MAX, "skipped": 0, "failed": 0},
                "hits": {
                    "total": {"value": u64::MAX, "relation": "gte"},
                    "max_score": 1.5,
                    "hits": []
                },
                "count": u64::MAX
            }),
            json!({
                "_shards": {"total": 2, "successful": 2, "skipped": 0, "failed": 0},
                "hits": {
                    "total": 3,
                    "max_score": null,
                    "hits": []
                },
                "count": 5
            }),
        ];
        let (capped, _) = merge_search(&answers, &json!({}), "", &[], 1).expect("merge");
        assert_eq!(
            capped["hits"]["total"],
            json!({"value": DEFAULT_TOTAL_CAP, "relation": "gte"})
        );

        let exact = json!({"track_total_hits": true});
        let (merged, _) = merge_search(&answers, &exact, "", &[], 1).expect("merge");
        assert_eq!(merged["_shards"]["total"], json!(u64::MAX));
        assert_eq!(merged["hits"]["total"]["value"], json!(u64::MAX));
        assert_eq!(merged["hits"]["total"]["relation"], "gte");
        assert_eq!(merged["hits"]["max_score"], json!(1.5));

        let counted = merge_count(&answers, &[], 0);
        assert_eq!(counted["count"], json!(u64::MAX));
    }

    #[test]
    fn compare_values_is_total_order_across_large_ints_and_mixed_types() {
        let samples = vec![
            json!(null),
            json!(false),
            json!(true),
            json!(-1.5),
            json!(-1),
            json!(-0.0),
            json!(0),
            json!(1.5),
            json!(9_007_199_254_740_992_i64),
            json!(9_007_199_254_740_993_i64),
            json!(i64::MAX - 1),
            json!(i64::MAX),
            json!((i64::MAX as u64) + 1),
            json!(u64::MAX),
            json!("10"),
            json!("2"),
            json!([1]),
            json!({"a": 1}),
        ];
        // Check antisymmetry and transitivity on every triple.
        for a in &samples {
            assert_eq!(compare_values(a, a), Ordering::Equal);
            for b in &samples {
                assert_eq!(compare_values(a, b), compare_values(b, a).reverse());
                for c in &samples {
                    if compare_values(a, b) != Ordering::Greater
                        && compare_values(b, c) != Ordering::Greater
                    {
                        assert_ne!(
                            compare_values(a, c),
                            Ordering::Greater,
                            "transitivity failed for {a}, {b}, {c}"
                        );
                    }
                }
            }
        }
        let mut hits: Vec<Value> = samples
            .iter()
            .rev()
            .map(|s| json!({"sort": [s.clone()]}))
            .collect();
        let answers = vec![json!({"hits": {"hits": std::mem::take(&mut hits)}})];
        let (merged, _) = merge_search(
            &answers,
            &json!({"sort": [{"f": "asc"}], "size": 50}),
            "",
            &[],
            0,
        )
        .expect("sort mixed");
        assert_eq!(
            merged["hits"]["hits"].as_array().unwrap().len(),
            samples.len()
        );
    }

    #[test]
    fn merge_terms_validates_all_orders_and_accounts_for_truncation_error() {
        // Secondary sub-agg order must be rejected.
        assert!(
            validate_aggs_mergeable(
                &json!({
                    "t": {
                        "terms": {"field": "k", "order": [{"_count": "desc"}, {"s": "asc"}]},
                        "aggs": {"s": {"sum": {"field": "n"}}}
                    }
                }),
                "remote clusters",
            )
            .is_err()
        );

        let def = json!({
            "terms": {
                "field": "k",
                "size": 2,
                "show_term_doc_count_error": true,
                "order": [{"_count": "desc"}, {"_key": "desc"}]
            }
        });
        let p1 = json!({
            "doc_count_error_upper_bound": 0,
            "sum_other_doc_count": 3,
            "buckets": [
                {"key": "a", "doc_count": 10},
                {"key": "b", "doc_count": 5}
            ]
        });
        let p2 = json!({
            "doc_count_error_upper_bound": 1,
            "sum_other_doc_count": 2,
            "buckets": [
                {"key": "c", "doc_count": 10},
                {"key": "d", "doc_count": 4}
            ]
        });
        let (merged, _) = merge_terms(&def, &[&p1, &p2]).expect("merge terms");
        // Agg-level bound includes both parts' min kept counts because both truncated.
        assert_eq!(merged["doc_count_error_upper_bound"], json!(10));
        assert_eq!(merged["sum_other_doc_count"], json!(14));
        // Secondary _key: desc places "c" before "a" when tied at doc_count 10.
        assert_eq!(merged["buckets"][0]["key"], "c");
        assert_eq!(merged["buckets"][1]["key"], "a");
        // "c" was missing from p1 (min 5), "a" was missing from p2 (err 1 + min 4).
        assert_eq!(
            merged["buckets"][0]["doc_count_error_upper_bound"],
            json!(5)
        );
        assert_eq!(
            merged["buckets"][1]["doc_count_error_upper_bound"],
            json!(5)
        );
    }

    #[test]
    fn bucket_lookup_top_hits_prefix_and_field_caps_fail_closed() {
        let answer = json!({
            "evil#foo#a": {"value": 99},
            "stats#a": {"count": 1, "sum": 2.0}
        });
        assert_eq!(
            bucket_get_agg(&answer, "a").map(|(k, _)| k),
            Some("stats#a")
        );

        let mut search = json!({
            "aggregations": {
                "t": {
                    "hits": {
                        "hits": [{"_index": "logs-1"}]
                    }
                }
            }
        });
        prefix_search_response("east", &mut search);
        assert_eq!(
            search["aggregations"]["t"]["hits"]["hits"][0]["_index"],
            "east:logs-1"
        );

        let caps = merge_field_caps(&[
            json!({
                "indices": ["a"],
                "fields": {"f": {"keyword": {"searchable": true, "aggregatable": true}}}
            }),
            json!({
                "indices": ["east:b"],
                "fields": {"f": {"keyword": {"searchable": "false"}}}
            }),
        ]);
        assert_eq!(caps["fields"]["f"]["keyword"]["searchable"], json!(false));
        assert_eq!(caps["fields"]["f"]["keyword"]["aggregatable"], json!(false));
    }
}
