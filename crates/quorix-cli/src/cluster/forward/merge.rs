//! Putting the answers of several nodes together when each node searched only some of the
//! indices of a request: hits, totals, sort order, aggregations, counts and field capabilities.

use std::cmp::Ordering;
use std::collections::BTreeMap;

use serde_json::{Map, Value, json};

/// Default number of hits of a search.
const DEFAULT_SIZE: usize = 10;
/// What a sort value that is not there counts as.
static NULL: Value = Value::Null;
/// Aggregations whose buckets come in the order that the request asks for.
const HISTOGRAMS: [&str; 2] = ["histogram", "date_histogram"];
/// Default cap of the total of hits.
const DEFAULT_TOTAL_CAP: u64 = 10_000;

/// How many hits a request skips and returns.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) struct Window {
    pub from: usize,
    pub size: usize,
}

/// What the request asked for the total of hits.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum TotalHits {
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
pub(super) fn window_of(query: &str, body: &Value) -> Window {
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
pub(super) fn total_hits_of(query: &str, body: &Value) -> TotalHits {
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
pub(super) struct SortKey {
    pub descending: bool,
    pub missing_first: bool,
}

/// The keys of the `sort` of a body; empty when it has none.
pub(super) fn sort_keys(body: &Value) -> Vec<SortKey> {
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

fn compare_values(a: &Value, b: &Value) -> Ordering {
    match (a, b) {
        (Value::Number(x), Value::Number(y)) => match (x.as_i64(), y.as_i64()) {
            (Some(x), Some(y)) => x.cmp(&y),
            _ => x
                .as_f64()
                .partial_cmp(&y.as_f64())
                .unwrap_or(Ordering::Equal),
        },
        (Value::String(x), Value::String(y)) => x.cmp(y),
        (Value::Bool(x), Value::Bool(y)) => x.cmp(y),
        _ => a.to_string().cmp(&b.to_string()),
    }
}

/// Compares the sort values of two hits.
fn compare_sort(keys: &[SortKey], a: &[Value], b: &[Value]) -> Ordering {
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
fn merge_shard_counts(answers: &[Value], failed: &[Value], failed_shards: u64) -> Value {
    let mut total = 0;
    let mut successful = 0;
    let mut skipped = 0;
    let mut failed_count = failed_shards;
    let mut failures: Vec<Value> = failed.to_vec();
    for answer in answers {
        let Some(shards) = answer.get("_shards") else {
            continue;
        };
        total += count_of(shards, "total");
        successful += count_of(shards, "successful");
        skipped += count_of(shards, "skipped");
        failed_count += count_of(shards, "failed");
        if let Some(list) = shards.get("failures").and_then(Value::as_array) {
            failures.extend(list.iter().cloned());
        }
    }
    let mut out = json!({
        "total": total + failed_shards,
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
fn merge_total(answers: &[Value], track: TotalHits) -> Option<Value> {
    if track == TotalHits::Off {
        return None;
    }
    let mut sum = 0u64;
    let mut relation = "eq";
    let mut plain = false;
    for answer in answers {
        match answer.pointer("/hits/total") {
            Some(Value::Number(n)) => {
                plain = true;
                sum += n.as_u64().unwrap_or(0);
            }
            Some(object) => {
                sum += count_of(object, "value");
                if object.get("relation").and_then(Value::as_str) == Some("gte") {
                    relation = "gte";
                }
            }
            None => {}
        }
    }
    if let TotalHits::UpTo(cap) = track
        && sum > cap
    {
        sum = cap;
        relation = "gte";
    }
    Some(if plain {
        json!(sum)
    } else {
        json!({"value": sum, "relation": relation})
    })
}

/// Key order of keyed `buckets` objects produced by merging; [`serde_json::Value`] stores
/// objects in sorted order, so this keeps the requested order until the JSON is written.
#[derive(Debug, Default, Clone)]
pub(super) struct BucketOrder {
    keys: Vec<String>,
    fields: BTreeMap<String, BucketOrder>,
    items: Vec<BucketOrder>,
}

impl BucketOrder {
    pub(super) fn is_empty(&self) -> bool {
        self.keys.is_empty() && self.fields.is_empty() && self.items.is_empty()
    }

    /// Serializes `value` as JSON bytes with keyed bucket orders preserved.
    pub(super) fn to_json_bytes(&self, value: &Value) -> Vec<u8> {
        if self.is_empty() {
            return serde_json::to_vec(value).unwrap_or_default();
        }
        serde_json::to_vec(&OrderedJson(value, self)).unwrap_or_default()
    }

    /// Serializes `value` as a JSON string with keyed bucket orders preserved.
    #[cfg(test)]
    pub(super) fn to_json_string(&self, value: &Value) -> String {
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

fn parse_shard_tag(raw: &str) -> Option<u32> {
    let inner = raw.strip_suffix(']')?;
    let (_, shard) = inner.rsplit_once('[')?;
    shard.parse().ok()
}

fn shard_of_hit(hit: &Value, index: &str, units: Option<&BTreeMap<String, Vec<u32>>>) -> u32 {
    if let Some(shard) = hit
        .get("_shard")
        .and_then(Value::as_str)
        .and_then(parse_shard_tag)
    {
        return shard;
    }
    if let Some(list) = units.and_then(|m| m.get(index))
        && list.len() == 1
    {
        return list[0];
    }
    0
}

fn compare_scores_desc(a: Option<f64>, b: Option<f64>) -> Ordering {
    match (a, b) {
        (Some(x), Some(y)) => match (x.is_nan(), y.is_nan()) {
            (true, true) => Ordering::Equal,
            (true, false) => Ordering::Greater,
            (false, true) => Ordering::Less,
            (false, false) => y.total_cmp(&x),
        },
        (Some(_), None) => Ordering::Less,
        (None, Some(_)) => Ordering::Greater,
        (None, None) => Ordering::Equal,
    }
}

/// Merges search answers: hits in the order of the request cut to `window`, the total, the
/// shard counts, the largest score and the aggregations. Ties follow the same order as
/// `remote_search::merge`: request index order, shard number, then document order inside the
/// answer.
pub(super) fn merge_search(
    answers: &[Value],
    answer_units: &[BTreeMap<String, Vec<u32>>],
    order: &[String],
    body: &Value,
    query: &str,
    failed: &[Value],
    failed_shards: u64,
) -> Result<(Value, BucketOrder), String> {
    let window = window_of(query, body);
    let keys = sort_keys(body);
    let position: BTreeMap<&str, usize> = order
        .iter()
        .enumerate()
        .map(|(at, name)| (name.as_str(), at))
        .collect();
    let mut hits: Vec<(usize, usize, u32, &Value)> = Vec::new();
    for (slot, answer) in answers.iter().enumerate() {
        let units = answer_units.get(slot);
        if let Some(list) = answer.pointer("/hits/hits").and_then(Value::as_array) {
            hits.extend(list.iter().map(|hit| {
                let index = hit.get("_index").and_then(Value::as_str).unwrap_or("");
                let idx_pos = if position.is_empty() {
                    0
                } else {
                    position.get(index).copied().unwrap_or(usize::MAX)
                };
                let shard = shard_of_hit(hit, index, units);
                (slot, idx_pos, shard, hit)
            }));
        }
    }
    let sort_of = |hit: &Value| -> Vec<Value> {
        hit.get("sort")
            .and_then(Value::as_array)
            .cloned()
            .unwrap_or_default()
    };
    hits.sort_by(|(sa, ia, sha, a), (sb, ib, shb, b)| {
        let by_sort = if keys.is_empty() {
            compare_scores_desc(score_of(a), score_of(b))
        } else {
            compare_sort(&keys, &sort_of(a), &sort_of(b))
        };
        by_sort
            .then_with(|| ia.cmp(ib))
            .then_with(|| sha.cmp(shb))
            .then_with(|| sa.cmp(sb))
    });
    let page: Vec<Value> = hits
        .into_iter()
        .skip(window.from)
        .take(window.size)
        .map(|(_, _, _, hit)| hit.clone())
        .collect();
    let max_score = answers
        .iter()
        .filter_map(|a| a.pointer("/hits/max_score").and_then(Value::as_f64))
        .fold(None, |best: Option<f64>, s| {
            Some(best.map_or(s, |b| b.max(s)))
        });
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
    } else if answers
        .iter()
        .any(|a| a.get("terminated_early").and_then(Value::as_bool) == Some(false))
    {
        out.insert("terminated_early".to_owned(), json!(false));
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

/// Merges count answers.
pub(super) fn merge_count(answers: &[Value], failed: &[Value], failed_shards: u64) -> Value {
    json!({
        "count": answers.iter().map(|a| count_of(a, "count")).sum::<u64>(),
        "_shards": merge_shard_counts(answers, failed, failed_shards),
    })
}

/// Merges field capability answers: the fields of all answers, a type that two answers share
/// is searchable and aggregatable only if both say so.
pub(super) fn merge_field_caps(answers: &[Value]) -> Value {
    let mut indices: Vec<Value> = Vec::new();
    // field -> type -> (entry, indices of the answers that have it)
    let mut fields: BTreeMap<String, BTreeMap<String, (Value, Vec<Value>)>> = BTreeMap::new();
    for answer in answers {
        let own: Vec<Value> = answer
            .get("indices")
            .and_then(Value::as_array)
            .cloned()
            .unwrap_or_default();
        for name in &own {
            if !indices.contains(name) {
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
                    let both = slot.0.get(flag).and_then(Value::as_bool).unwrap_or(true)
                        && entry.get(flag).and_then(Value::as_bool).unwrap_or(true);
                    if let Some(object) = slot.0.as_object_mut() {
                        object.insert(flag.to_owned(), json!(both));
                    }
                }
                let sources = entry
                    .get("indices")
                    .and_then(Value::as_array)
                    .map_or(own.as_slice(), Vec::as_slice);
                for name in sources {
                    if !slot.1.contains(name) {
                        slot.1.push(name.clone());
                    }
                }
            }
        }
    }
    indices.sort_by(|a, b| a.as_str().cmp(&b.as_str()));
    let mut out_fields = Map::new();
    for (field, types) in fields {
        let conflict = types.len() > 1;
        let mapped: std::collections::BTreeSet<String> = types
            .iter()
            .filter(|(k, _)| k.as_str() != "unmapped")
            .flat_map(|(_, (_, own))| own.iter().filter_map(Value::as_str).map(str::to_owned))
            .collect();
        let mut by_type = Map::new();
        for (kind, (mut entry, mut own)) in types {
            if conflict && let Some(object) = entry.as_object_mut() {
                if kind == "unmapped" {
                    for name in &indices {
                        if let Some(s) = name.as_str()
                            && !mapped.contains(s)
                            && !own.iter().any(|v| v.as_str() == Some(s))
                        {
                            own.push(name.clone());
                        }
                    }
                }
                own.sort_by(|a, b| a.as_str().cmp(&b.as_str()));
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

/// The request with every `avg` asked as `stats`, which can be added up; `merge_aggs` turns
/// the answer back into an average. The order of a histogram names the `avg` of the `stats`.
pub(super) fn avg_as_stats(spec: &mut Value) {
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
            if let Some(sub) = object.get_mut(key) {
                avg_as_stats(sub);
            }
        }
    }
}

/// Rewrites the paths of `order` that end at an `avg` of `subs`.
fn order_by_stats(order: &mut Value, subs: &Value) {
    if let Value::Array(list) = order {
        for entry in list {
            order_by_stats(entry, subs);
        }
        return;
    }
    let Some(criteria) = order.as_object_mut() else {
        return;
    };
    *criteria = std::mem::take(criteria)
        .into_iter()
        .map(|(path, dir)| {
            let (parents, last) = path.rsplit_once('>').unwrap_or(("", &path));
            let (name, key) = last_step(last);
            let mut subs = subs.clone();
            for parent in parents.split('>').filter(|p| !p.is_empty()) {
                subs = subs.get(parent.trim()).map_or(Value::Null, sub_spec);
            }
            let is_avg = subs.get(name).and_then(agg_type) == Some("avg");
            let path = match (is_avg, key, parents) {
                (true, None | Some("value"), "") => format!("{name}.avg"),
                (true, None | Some("value"), _) => format!("{parents}>{name}.avg"),
                _ => path,
            };
            (path, dir)
        })
        .collect();
}

/// Name and value of the last step of an order path: `s`, `s.max` or `s[max]`.
fn last_step(step: &str) -> (&str, Option<&str>) {
    let step = step.trim();
    if let Some((name, key)) = step.strip_suffix(']').and_then(|s| s.rsplit_once('[')) {
        return (name, Some(key));
    }
    step.rsplit_once('.')
        .map_or((step, None), |(name, key)| (name, Some(key)))
}

/// The number that an order path names in a merged bucket; not a number when there is none.
fn path_value(bucket: &Value, subs: &Value, path: &str) -> f64 {
    if let Some((parent, rest)) = path.split_once('>') {
        let parent = parent.trim();
        return match (bucket.get(parent), subs.get(parent)) {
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
    let Some(result) = bucket.get(name) else {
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

/// Sorts merged histogram buckets by the `order` of the request, equal ones by their key.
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
                    // What is not a number comes last in both directions.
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

/// Merges finished aggregations, which only works for some kinds. Nodes of one version send
/// partial results with the query step instead; this can go once no supported upgrade starts
/// from 1.0.2 and every search that has aggregations runs in steps.
fn merge_aggs(spec: &Value, answers: &[&Value]) -> Result<(Value, BucketOrder), String> {
    let mut out = Map::new();
    let mut order = BucketOrder::default();
    let Some(spec) = spec.as_object() else {
        return Ok((Value::Object(out), order));
    };
    for (name, def) in spec {
        let parts: Vec<&Value> = answers.iter().filter_map(|a| a.get(name)).collect();
        if parts.is_empty() {
            continue;
        }
        let kind = agg_type(def).ok_or_else(|| format!("aggregation [{name}] has no type"))?;
        let (value, child_order) = merge_one(kind, def, &parts)?;
        order.insert_field(name.clone(), child_order);
        out.insert(name.clone(), value);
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
    let cmp = |a: &&Value, b: &&Value| {
        a.as_f64()
            .partial_cmp(&b.as_f64())
            .unwrap_or(Ordering::Equal)
    };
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
            json!({"value": values(parts).iter().filter_map(|v| v.as_u64()).sum::<u64>()}),
            BucketOrder::default(),
        ),
        "avg" | "stats" => {
            let count: u64 = parts.iter().map(|p| count_of(p, "count")).sum();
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
                "the aggregation type [{other}] cannot be combined over indices that live on different nodes"
            ));
        }
    })
}

/// Sets `doc_count` of `target` to the sum over `parts` and merges the sub-aggregations.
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
        json!(parts.iter().map(|p| count_of(p, "doc_count")).sum::<u64>()),
    );
    if let Value::Object(map) = merged {
        object.extend(map);
    }
    Ok(order)
}

/// Buckets of an answer with their keys; a keyed object and an array both work.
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

/// Merged buckets in the order in which their keys first appear, and their sub-agg orders.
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
    let order = match options.get("order") {
        None => ("_count", true),
        Some(spec) => {
            let first = match spec {
                Value::Array(list) => list.first(),
                other => Some(other),
            };
            let pair = first
                .and_then(Value::as_object)
                .and_then(|m| m.iter().next())
                .and_then(|(k, v)| v.as_str().map(|d| (k.as_str(), d)));
            match pair {
                Some((key @ ("_count" | "_key"), dir)) => (key, dir.eq_ignore_ascii_case("desc")),
                _ => {
                    return Err(
                        "a terms aggregation that is ordered by a sub-aggregation cannot be combined over indices that live on different nodes"
                            .to_owned(),
                    );
                }
            }
        }
    };
    let (mut merged, sub_orders) = merge_buckets(def, parts)?;
    merged.sort_by(|(_, a), (_, b)| {
        let by_key = compare_values(a.get("key").unwrap_or(&NULL), b.get("key").unwrap_or(&NULL));
        let by_count = count_of(a, "doc_count").cmp(&count_of(b, "doc_count"));
        match order {
            ("_key", desc) => {
                if desc {
                    by_key.reverse()
                } else {
                    by_key
                }
            }
            (_, desc) => {
                let primary = if desc { by_count.reverse() } else { by_count };
                primary.then(by_key)
            }
        }
    });
    let dropped: u64 = merged
        .iter()
        .skip(size)
        .map(|(_, b)| count_of(b, "doc_count"))
        .sum();
    merged.truncate(size);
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
                    .sum::<u64>()
                    + dropped
            ),
        );
        object.insert(
            "doc_count_error_upper_bound".to_owned(),
            json!(
                parts
                    .iter()
                    .map(|p| count_of(p, "doc_count_error_upper_bound"))
                    .sum::<u64>()
            ),
        );
    }
    Ok((out, agg_order))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn answer(total: u64, hits: &[(f64, i64)]) -> Value {
        let list: Vec<Value> = hits
            .iter()
            .map(|(score, key)| json!({"_id": key.to_string(), "_score": score, "sort": [key]}))
            .collect();
        json!({"took": 3, "timed_out": false,
            "_shards": {"total": 1, "successful": 1, "skipped": 0, "failed": 0},
            "hits": {"total": {"value": total, "relation": "eq"}, "max_score": null, "hits": list}})
    }

    fn ids(merged: &Value) -> Vec<String> {
        merged["hits"]["hits"]
            .as_array()
            .map(|l| {
                l.iter()
                    .map(|h| h["_id"].as_str().unwrap_or("").to_owned())
                    .collect()
            })
            .unwrap_or_default()
    }

    #[test]
    fn hits_follow_the_sort_and_the_window_and_totals_add_up() {
        let a = answer(3, &[(1.0, 1), (1.0, 4), (1.0, 7)]);
        let b = answer(2, &[(1.0, 2), (1.0, 3)]);
        let body = json!({"sort": [{"n": "asc"}], "from": 1, "size": 3});
        let (merged, _) =
            merge_search(&[a.clone(), b.clone()], &[], &[], &body, "", &[], 0).expect("merged");
        assert_eq!(ids(&merged), ["2", "3", "4"]);
        assert_eq!(merged["hits"]["total"]["value"], 5);
        assert_eq!(merged["_shards"]["total"], 2);
        let desc = json!({"sort": [{"n": {"order": "desc"}}], "size": 2});
        let (merged, _) = merge_search(&[a, b], &[], &[], &desc, "", &[], 0).expect("merged");
        assert_eq!(ids(&merged), ["7", "4"]);
    }

    #[test]
    fn without_a_sort_the_score_decides_and_the_url_overrides_the_body() {
        let a = answer(2, &[(3.0, 1), (1.0, 2)]);
        let b = answer(1, &[(2.0, 3)]);
        let (merged, _) = merge_search(&[a, b], &[], &[], &json!({"size": 10}), "size=2", &[], 0)
            .expect("merged");
        assert_eq!(ids(&merged), ["1", "3"]);
    }

    #[test]
    fn the_total_is_capped_unless_it_is_tracked_exactly() {
        let a = answer(9_000, &[]);
        let b = answer(9_000, &[]);
        let (capped, _) = merge_search(&[a.clone(), b.clone()], &[], &[], &json!({}), "", &[], 0)
            .expect("merged");
        assert_eq!(
            capped["hits"]["total"],
            json!({"value": 10000, "relation": "gte"})
        );
        let (exact, _) = merge_search(
            &[a, b],
            &[],
            &[],
            &json!({"track_total_hits": true}),
            "",
            &[],
            0,
        )
        .expect("merged");
        assert_eq!(exact["hits"]["total"]["value"], 18_000);
    }

    #[test]
    fn missing_sort_values_come_last_in_both_directions() {
        let keys = sort_keys(&json!({"sort": [{"n": "desc"}]}));
        assert_eq!(
            compare_sort(&keys, &[Value::Null], &[json!(5)]),
            Ordering::Greater
        );
    }

    #[test]
    fn aggregations_are_added_up() {
        let spec = json!({
            "by": {"terms": {"field": "k", "size": 2}, "aggs": {"s": {"sum": {"field": "n"}}}},
            "avg_n": {"avg": {"field": "n"}},
            "lo": {"min": {"field": "n"}},
            "hits": {"value_count": {"field": "n"}}
        });
        let mut node_spec = spec.clone();
        avg_as_stats(&mut node_spec);
        assert!(node_spec["avg_n"].get("stats").is_some());
        let a = json!({
            "by": {"doc_count_error_upper_bound": 0, "sum_other_doc_count": 0, "buckets": [
                {"key": "x", "doc_count": 2, "s": {"value": 3.0}},
                {"key": "y", "doc_count": 1, "s": {"value": 1.0}}]},
            "avg_n": {"count": 3, "min": 1.0, "max": 2.0, "avg": 1.0, "sum": 3.0},
            "lo": {"value": 4.0}, "hits": {"value": 3}
        });
        let b = json!({
            "by": {"doc_count_error_upper_bound": 0, "sum_other_doc_count": 0, "buckets": [
                {"key": "y", "doc_count": 5, "s": {"value": 10.0}},
                {"key": "z", "doc_count": 1, "s": {"value": 2.0}}]},
            "avg_n": {"count": 1, "min": 9.0, "max": 9.0, "avg": 9.0, "sum": 9.0},
            "lo": {"value": 2.0}, "hits": {"value": 1}
        });
        let (merged, _) = merge_aggs(&spec, &[&a, &b]).expect("merged");
        assert_eq!(merged["by"]["buckets"][0]["key"], "y");
        assert_eq!(merged["by"]["buckets"][0]["doc_count"], 6);
        assert_eq!(merged["by"]["buckets"][0]["s"]["value"], 11.0);
        assert_eq!(merged["by"]["buckets"][1]["key"], "x");
        assert_eq!(merged["by"]["sum_other_doc_count"], 1);
        assert_eq!(merged["avg_n"]["value"], 3.0);
        assert_eq!(merged["lo"]["value"], 2.0);
        assert_eq!(merged["hits"]["value"], 4);
    }

    #[test]
    fn histograms_of_several_nodes_keep_the_order_of_the_request() {
        let spec = |order: Value| {
            json!({"h": {"histogram": {"field": "x", "interval": 1, "order": order}, "aggs": {
                "a": {"avg": {"field": "n"}}, "hi": {"max": {"field": "n"}},
                "f": {"filter": {"match_all": {}}, "aggs": {"s": {"sum": {"field": "n"}}}}}}})
        };
        let bucket = |key: f64, count: u64, sum: f64, max: Option<f64>| {
            json!({"key": key, "doc_count": count, "hi": {"value": max},
                "a": {"count": count, "min": null, "max": max, "avg": null, "sum": sum},
                "f": {"doc_count": count, "s": {"value": sum}}})
        };
        // Together: key 1 has 3 documents with the sum 12, key 2 has 2 with 20, key 3 has none
        // and key 4 has 1 with 3. Node one holds an empty bucket for key 4 that merges with node
        // two's filled bucket.
        let one = json!({"h": {"buckets": [bucket(1.0, 1, 2.0, Some(2.0)),
            bucket(2.0, 2, 20.0, Some(15.0)), bucket(3.0, 0, 0.0, None),
            bucket(4.0, 0, 0.0, None)]}});
        let two = json!({"h": {"buckets": [bucket(1.0, 2, 10.0, Some(9.0)),
            bucket(4.0, 1, 3.0, Some(3.0))]}});
        for (order, keys) in [
            (json!({"_key": "desc"}), [4.0, 3.0, 2.0, 1.0]),
            (json!({"_count": "desc"}), [1.0, 2.0, 4.0, 3.0]),
            (json!({"a": "desc"}), [2.0, 1.0, 4.0, 3.0]),
            (json!({"a.value": "asc"}), [4.0, 1.0, 2.0, 3.0]),
            (json!({"hi": "asc"}), [3.0, 4.0, 1.0, 2.0]),
            (json!({"f>s": "desc"}), [2.0, 1.0, 4.0, 3.0]),
            (json!({"f>s": "asc"}), [3.0, 4.0, 1.0, 2.0]),
            (json!({"f": "asc"}), [3.0, 4.0, 2.0, 1.0]),
            (
                json!([{"f.doc_count": "desc"}, {"_key": "desc"}]),
                [1.0, 2.0, 4.0, 3.0],
            ),
        ] {
            let (merged, _) = merge_aggs(&spec(order.clone()), &[&one, &two]).expect("merged");
            let found: Vec<f64> = merged["h"]["buckets"]
                .as_array()
                .expect("buckets")
                .iter()
                .filter_map(|b| b["key"].as_f64())
                .collect();
            assert_eq!(found, keys, "{order}");
        }
        let (merged, _) = merge_aggs(&spec(json!({"_key": "asc"})), &[&one, &two]).expect("merged");
        let k4 = &merged["h"]["buckets"][3];
        assert_eq!(k4["doc_count"], 1);
        assert_eq!(k4["hi"]["value"], 3.0);
        assert_eq!(k4["f"]["doc_count"], 1);
        assert_eq!(k4["f"]["s"]["value"], 3.0);

        for (order, sent) in [
            (json!({"a": "desc"}), json!({"a.avg": "desc"})),
            (json!([{"a[value]": "asc"}]), json!([{"a.avg": "asc"}])),
            (json!({"hi": "asc"}), json!({"hi": "asc"})),
            (json!({"nope": "asc"}), json!({"nope": "asc"})),
        ] {
            let mut node_spec = spec(order);
            avg_as_stats(&mut node_spec);
            assert_eq!(node_spec["h"]["histogram"]["order"], sent);
        }
    }

    #[test]
    fn keyed_and_unkeyed_histogram_order_across_three_nodes_is_preserved_in_json() {
        let partial = |buckets: Value| {
            json!({
                "took": 1,
                "timed_out": false,
                "_shards": {"total": 1, "successful": 1, "skipped": 0, "failed": 0},
                "hits": {"total": {"value": 0, "relation": "eq"}, "max_score": null, "hits": []},
                "aggregations": {"h": {"buckets": buckets}}
            })
        };
        let keyed_bucket = |key: f64, count: u64, sum: f64| json!({"key": key, "doc_count": count, "s": {"value": sum}});
        let key_positions = |text: &str, keys: &[&str]| -> Vec<usize> {
            let start = text
                .find("\"buckets\":")
                .expect("buckets field in serialized json");
            let slice = &text[start..];
            keys.iter()
                .map(|k| slice.find(&format!("\"{k}\"")).expect("key present"))
                .collect()
        };
        // Combined across three nodes:
        // "0.0": count 2, sum 50.0
        // "2.0": count 5, sum 10.0
        // "4.0": count 3, sum 30.0
        let n1 = partial(json!({
            "0.0": keyed_bucket(0.0, 1, 20.0),
            "2.0": keyed_bucket(2.0, 2, 4.0),
        }));
        let n2 = partial(json!({
            "2.0": keyed_bucket(2.0, 2, 3.0),
            "4.0": keyed_bucket(4.0, 1, 10.0),
        }));
        let n3 = partial(json!({
            "0.0": keyed_bucket(0.0, 1, 30.0),
            "2.0": keyed_bucket(2.0, 1, 3.0),
            "4.0": keyed_bucket(4.0, 2, 20.0),
        }));

        for (order, expected) in [
            (json!({"_key": "desc"}), ["4.0", "2.0", "0.0"]),
            (json!({"_count": "asc"}), ["0.0", "4.0", "2.0"]),
            (json!({"s": "desc"}), ["0.0", "4.0", "2.0"]),
        ] {
            let body = json!({
                "size": 0,
                "aggs": {
                    "h": {
                        "histogram": {"field": "x", "interval": 2, "keyed": true, "order": order},
                        "aggs": {"s": {"sum": {"field": "v"}}}
                    }
                }
            });
            let (merged, bucket_order) = merge_search(
                &[n1.clone(), n2.clone(), n3.clone()],
                &[],
                &[],
                &body,
                "",
                &[],
                0,
            )
            .expect("merged");
            let text = bucket_order.to_json_string(&merged);
            let pos = key_positions(&text, &expected);
            assert!(
                pos.windows(2).all(|w| w[0] < w[1]),
                "keyed order {expected:?} broken in {text}"
            );
        }

        // Unkeyed (array) form with the same three partial answers.
        let u1 = partial(json!([
            keyed_bucket(0.0, 1, 20.0),
            keyed_bucket(2.0, 2, 4.0)
        ]));
        let u2 = partial(json!([
            keyed_bucket(2.0, 2, 3.0),
            keyed_bucket(4.0, 1, 10.0)
        ]));
        let u3 = partial(json!([
            keyed_bucket(0.0, 1, 30.0),
            keyed_bucket(2.0, 1, 3.0),
            keyed_bucket(4.0, 2, 20.0),
        ]));
        for (order, expected) in [
            (json!({"_key": "desc"}), [4.0, 2.0, 0.0]),
            (json!({"_count": "asc"}), [0.0, 4.0, 2.0]),
            (json!({"s": "desc"}), [0.0, 4.0, 2.0]),
        ] {
            let body = json!({
                "size": 0,
                "aggs": {
                    "h": {
                        "histogram": {"field": "x", "interval": 2, "keyed": false, "order": order},
                        "aggs": {"s": {"sum": {"field": "v"}}}
                    }
                }
            });
            let (merged, bucket_order) = merge_search(
                &[u1.clone(), u2.clone(), u3.clone()],
                &[],
                &[],
                &body,
                "",
                &[],
                0,
            )
            .expect("merged");
            let text = bucket_order.to_json_string(&merged);
            let expected_tokens: Vec<String> =
                expected.iter().map(|k| format!("\"key\":{k}")).collect();
            let start = text.find("\"buckets\":").expect("buckets field");
            let slice = &text[start..];
            let pos: Vec<usize> = expected_tokens
                .iter()
                .map(|t| slice.find(t).expect("key present"))
                .collect();
            assert!(
                pos.windows(2).all(|w| w[0] < w[1]),
                "unkeyed order {expected:?} broken in {text}"
            );
        }
    }

    #[test]
    fn an_aggregation_that_cannot_be_added_up_is_refused() {
        let spec = json!({"c": {"cardinality": {"field": "k"}}});
        let a = json!({"c": {"value": 3}});
        assert!(merge_aggs(&spec, &[&a, &a]).is_err());
    }

    #[test]
    fn counts_and_field_caps_are_put_together() {
        let a = json!({"count": 2, "_shards": {"total": 1, "successful": 1, "failed": 0}});
        let b = json!({"count": 5, "_shards": {"total": 1, "successful": 1, "failed": 0}});
        let merged = merge_count(&[a, b], &[], 1);
        assert_eq!(merged["count"], 7);
        assert_eq!(merged["_shards"]["total"], 3);
        assert_eq!(merged["_shards"]["failed"], 1);
        let x = json!({"indices": ["i1"], "fields": {"f": {"keyword": {"type": "keyword", "searchable": true, "aggregatable": true}}}});
        let y = json!({"indices": ["i2"], "fields": {"f": {"keyword": {"type": "keyword", "searchable": true, "aggregatable": false}},
            "g": {"long": {"type": "long", "searchable": true, "aggregatable": true}}}});
        let merged = merge_field_caps(&[x, y]);
        assert_eq!(merged["indices"], json!(["i1", "i2"]));
        assert_eq!(merged["fields"]["f"]["keyword"]["aggregatable"], false);
        assert!(merged["fields"]["g"]["long"].is_object());
    }

    #[test]
    fn field_caps_sorts_and_merges_conflicting_and_unmapped_indices() {
        let a = json!({
            "indices": ["u3", "u0", "n0"],
            "fields": {
                "m": {
                    "integer": {"type": "integer", "searchable": true, "aggregatable": true, "indices": ["u3"]},
                    "keyword": {"type": "keyword", "searchable": true, "aggregatable": true, "indices": ["u0"]}
                },
                "j": {
                    "nested": {"type": "nested", "searchable": false, "aggregatable": false, "indices": ["n0"]},
                    "unmapped": {"type": "unmapped", "searchable": false, "aggregatable": false, "indices": ["u0"]}
                }
            }
        });
        let b = json!({
            "indices": ["u5", "u2"],
            "fields": {
                "m": {
                    "integer": {"type": "integer", "searchable": true, "aggregatable": true, "indices": ["u5"]},
                    "keyword": {"type": "keyword", "searchable": true, "aggregatable": true, "indices": ["u2"]}
                }
            }
        });
        let merged = merge_field_caps(&[a, b]);
        assert_eq!(merged["indices"], json!(["n0", "u0", "u2", "u3", "u5"]));
        assert_eq!(
            merged["fields"]["m"]["integer"]["indices"],
            json!(["u3", "u5"])
        );
        assert_eq!(
            merged["fields"]["m"]["keyword"]["indices"],
            json!(["u0", "u2"])
        );
        assert_eq!(merged["fields"]["j"]["nested"]["indices"], json!(["n0"]));
        assert_eq!(
            merged["fields"]["j"]["unmapped"]["indices"],
            json!(["u0", "u2", "u3", "u5"])
        );
    }

    #[test]
    fn merge_search_propagates_false_terminated_early() {
        let answer = |idx: &str, te: bool| {
            json!({
                "timed_out": false,
                "terminated_early": te,
                "_shards": {"total": 1, "successful": 1, "skipped": 0, "failed": 0},
                "hits": {
                    "total": {"value": 1, "relation": "eq"},
                    "max_score": 1.0,
                    "hits": [{"_index": idx, "_id": "1", "_score": 1.0, "_source": {}}]
                }
            })
        };
        let (merged, _) = merge_search(
            &[answer("a", false), answer("b", false)],
            &[],
            &[],
            &json!({"terminate_after": 100}),
            "",
            &[],
            0,
        )
        .expect("merge");
        assert_eq!(merged["terminated_early"], json!(false));

        let (early, _) = merge_search(
            &[answer("a", false), answer("b", true)],
            &[],
            &[],
            &json!({"terminate_after": 1}),
            "",
            &[],
            0,
        )
        .expect("merge");
        assert_eq!(early["terminated_early"], json!(true));
    }

    #[test]
    fn merge_search_orders_ties_by_shard_not_answer_order() {
        let hit = |idx: &str, id: &str, sort: Option<Value>, shard_tag: Option<&str>| {
            let mut h = json!({
                "_index": idx,
                "_id": id,
                "_score": 1.0,
                "_source": {}
            });
            if let Some(s) = sort {
                h["sort"] = s;
            }
            if let Some(tag) = shard_tag {
                h["_shard"] = json!(tag);
            }
            h
        };
        let wrap = |hits: Vec<Value>| {
            json!({
                "timed_out": false,
                "_shards": {"total": 1, "successful": 1, "skipped": 0, "failed": 0},
                "hits": {
                    "total": {"value": hits.len(), "relation": "eq"},
                    "max_score": 1.0,
                    "hits": hits
                }
            })
        };
        let ids_of = |merged: &Value| -> Vec<String> {
            merged["hits"]["hits"]
                .as_array()
                .expect("hits")
                .iter()
                .map(|h| h["_id"].as_str().expect("id").to_owned())
                .collect()
        };

        // Shard order beats answer order even when no explicit index order is supplied.
        let (merged, _) = merge_search(
            &[
                wrap(vec![hit("idx", "s2", None, Some("[idx][2]"))]),
                wrap(vec![hit("idx", "s0", None, Some("[idx][0]"))]),
            ],
            &[],
            &[],
            &json!({}),
            "",
            &[],
            0,
        )
        .expect("merge");
        assert_eq!(ids_of(&merged), vec!["s0", "s2"]);

        // Request index order beats answer order across equal scores, from/size, sort ties,
        // search_after, and single-unit part metadata (without _shard tag).
        let order = vec!["idx_a".to_owned(), "idx_b".to_owned()];
        let unit_a: BTreeMap<String, Vec<u32>> =
            [("idx_a".to_owned(), vec![0])].into_iter().collect();
        let unit_b1: BTreeMap<String, Vec<u32>> =
            [("idx_b".to_owned(), vec![1])].into_iter().collect();
        let unit_b0: BTreeMap<String, Vec<u32>> =
            [("idx_b".to_owned(), vec![0])].into_iter().collect();

        let answers = [
            wrap(vec![hit("idx_b", "b1", Some(json!(["k"])), None)]),
            wrap(vec![hit("idx_b", "b0", Some(json!(["k"])), None)]),
            wrap(vec![hit("idx_a", "a0", Some(json!(["k"])), None)]),
        ];
        let units = [unit_b1, unit_b0, unit_a];
        let (tie_sort, _) = merge_search(
            &answers,
            &units,
            &order,
            &json!({"sort": [{"tag": "asc"}], "search_after": ["j"], "from": 1, "size": 2}),
            "",
            &[],
            0,
        )
        .expect("tie sort");
        assert_eq!(ids_of(&tie_sort), vec!["b0", "b1"]);

        let (all_score, _) =
            merge_search(&answers, &units, &order, &json!({}), "", &[], 0).expect("score tie");
        assert_eq!(ids_of(&all_score), vec!["a0", "b0", "b1"]);
    }
}
