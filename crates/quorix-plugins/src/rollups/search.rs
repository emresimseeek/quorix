//! Searches on rollup target indices: checks which fields a rollup can answer, rewrites the
//! search to the field layout of the rollup documents, and repairs the aggregations of the
//! answer that the rewrite computes in two parts.

#![deny(unsafe_code)]

use std::collections::{BTreeMap, BTreeSet};

use serde_json::{Map, Value, json};

use super::rollup::{RollupDimension, RollupJob, RollupMetricKind};

const UNKNOWN: &str = "unknown";
/// Suffix of the hidden aggregation that carries the count of an average.
const COUNT_SUFFIX: &str = "__rollup_count";
/// Suffix of the hidden aggregation that sums the `_doc_count` of the rollup documents of a bucket.
const DOCS_SUFFIX: &str = "__rollup_docs";
/// Name of the hidden aggregation that sums the original documents of a level with terms in it.
const LEVEL_TOTAL: &str = "__rollup_level_total";

#[derive(Debug, Clone, PartialEq, Eq)]
struct FieldUse {
    metric: bool,
    field: String,
    kind: String,
}

impl FieldUse {
    fn issue(&self, missing_field: bool) -> String {
        if missing_field || self.kind == UNKNOWN {
            format!("missing field {}", self.field)
        } else if self.metric {
            format!("missing {} aggregation on {}", self.kind, self.field)
        } else {
            format!("missing {} grouping on {}", self.kind, self.field)
        }
    }
}

/// A search rewritten for a rollup, with what the answer needs afterwards.
#[derive(Debug, Clone, PartialEq)]
pub struct SearchPlan {
    /// The search to run on the rollup index.
    pub body: Value,
    /// Names of aggregations whose value is a count and shows as an integer.
    pub integer_aggs: BTreeSet<String>,
    /// Histograms that the search wants ordered by document count; `true` is ascending. The
    /// engine cannot order them by a sub-aggregation, so the answer is sorted afterwards.
    pub count_order: BTreeMap<String, bool>,
    /// Bucket aggregations with a `min_doc_count` above one. The rollup documents are fewer than
    /// the original ones, so the minimum applies to the repaired counts after the search.
    pub min_doc_count: BTreeMap<String, u64>,
}

/// The source fields of the terms dimensions of `job`.
fn job_terms(job: &RollupJob) -> Vec<String> {
    job.dimensions
        .iter()
        .filter(|dimension| matches!(dimension, RollupDimension::Terms { .. }))
        .map(|dimension| dimension.source_field().to_owned())
        .collect()
}

fn job_uses(job: &RollupJob) -> Vec<FieldUse> {
    let mut uses = Vec::new();
    for dimension in &job.dimensions {
        let kind = match dimension {
            RollupDimension::DateHistogram { .. } => "date_histogram",
            RollupDimension::Terms { .. } => "terms",
            RollupDimension::Histogram { .. } => "histogram",
        };
        uses.push(FieldUse {
            metric: false,
            field: dimension.source_field().to_owned(),
            kind: kind.to_owned(),
        });
    }
    for metric in &job.metrics {
        uses.push(FieldUse {
            metric: true,
            field: metric.source_field.clone(),
            kind: metric.kind.as_str().to_owned(),
        });
    }
    uses
}

fn push_use(out: &mut Vec<FieldUse>, item: FieldUse) {
    if !out.contains(&item) {
        out.push(item);
    }
}

fn single_entry(value: &Value) -> Option<(&String, &Value)> {
    value.as_object().and_then(|map| map.iter().next())
}

fn query_field(inner: &Value) -> Option<&str> {
    inner
        .as_object()?
        .keys()
        .map(String::as_str)
        .find(|key| !matches!(*key, "boost" | "_name"))
}

fn each_clause<'a>(
    value: &'a Value,
    mut visit: impl FnMut(&'a Value) -> Result<(), String>,
) -> Result<(), String> {
    match value {
        Value::Array(items) => items.iter().try_for_each(visit),
        other => visit(other),
    }
}

fn query_uses(query: &Value, terms: &[String], out: &mut Vec<FieldUse>) -> Result<(), String> {
    let Some((name, inner)) = single_entry(query) else {
        return Ok(());
    };
    match name.as_str() {
        "term" | "terms" => {
            if let Some(field) = query_field(inner) {
                push_use(
                    out,
                    FieldUse {
                        metric: false,
                        field: field.to_owned(),
                        kind: "terms".to_owned(),
                    },
                );
            }
        }
        "range" => {
            if let Some(field) = query_field(inner) {
                push_use(
                    out,
                    FieldUse {
                        metric: false,
                        field: field.to_owned(),
                        kind: UNKNOWN.to_owned(),
                    },
                );
            }
        }
        "match_all" => {}
        "query_string" => {
            let fields = super::query_string::used_fields(inner, terms);
            if fields.is_empty() {
                return Err(
                    "Can't parse query_string query without sourceIndex mappings!".to_owned(),
                );
            }
            for field in fields {
                push_use(
                    out,
                    FieldUse {
                        metric: false,
                        field,
                        kind: "terms".to_owned(),
                    },
                );
            }
        }
        "bool" => {
            for part in ["must", "must_not", "should", "filter"] {
                if let Some(clauses) = inner.get(part) {
                    each_clause(clauses, |clause| query_uses(clause, terms, out))?;
                }
            }
        }
        "boosting" => {
            for part in ["positive", "negative"] {
                if let Some(clause) = inner.get(part) {
                    query_uses(clause, terms, out)?;
                }
            }
        }
        "constant_score" => {
            if let Some(clause) = inner.get("filter") {
                query_uses(clause, terms, out)?;
            }
        }
        "dis_max" => {
            if let Some(clauses) = inner.get("queries") {
                each_clause(clauses, |clause| query_uses(clause, terms, out))?;
            }
        }
        "match_phrase" => {
            if let Some(field) = query_field(inner) {
                let params = inner.get(field);
                let analyzer = params
                    .and_then(|p| p.get("analyzer"))
                    .and_then(Value::as_str)
                    .is_some_and(|text| !text.is_empty());
                let slop = params
                    .and_then(|p| p.get("slop"))
                    .and_then(Value::as_i64)
                    .is_some_and(|slop| slop != 0);
                let zero = params
                    .and_then(|p| p.get("zero_terms_query"))
                    .and_then(Value::as_str)
                    .is_some_and(|text| !text.eq_ignore_ascii_case("none"));
                if analyzer || slop || zero {
                    return Err("The match_phrase query is currently not supported with analyzer/slop/zero_terms_query in rollups".to_owned());
                }
                push_use(
                    out,
                    FieldUse {
                        metric: false,
                        field: field.to_owned(),
                        kind: "terms".to_owned(),
                    },
                );
            }
        }
        other => {
            return Err(format!(
                "The {other} query is currently not supported in rollups"
            ));
        }
    }
    Ok(())
}

fn agg_type(spec: &Value) -> Option<&str> {
    spec.as_object()?
        .keys()
        .map(String::as_str)
        .find(|key| !matches!(*key, "aggs" | "aggregations" | "meta"))
}

fn sub_aggs(spec: &Value) -> Option<&Map<String, Value>> {
    spec.get("aggs")
        .or_else(|| spec.get("aggregations"))
        .and_then(Value::as_object)
}

fn agg_uses(aggs: &Map<String, Value>, out: &mut Vec<FieldUse>) -> Result<(), String> {
    for spec in aggs.values() {
        let Some(kind) = agg_type(spec) else {
            continue;
        };
        let metric = match kind {
            "terms" | "date_histogram" | "histogram" => false,
            "sum" | "avg" | "max" | "min" | "value_count" | "cardinality" => true,
            other => {
                return Err(format!(
                    "The {other} aggregation is not currently supported in rollups"
                ));
            }
        };
        let field = spec
            .get(kind)
            .and_then(|params| params.get("field"))
            .and_then(Value::as_str)
            .unwrap_or_default();
        push_use(
            out,
            FieldUse {
                metric,
                field: field.to_owned(),
                kind: kind.to_owned(),
            },
        );
        if let Some(inner) = sub_aggs(spec) {
            agg_uses(inner, out)?;
        }
    }
    Ok(())
}

fn estimate_interval_ms(job: &RollupJob) -> u64 {
    job.dimensions
        .iter()
        .find_map(|dimension| match dimension {
            RollupDimension::DateHistogram {
                fixed_interval_ms, ..
            } => Some(*fixed_interval_ms),
            _ => None,
        })
        .unwrap_or(0)
}

fn matching_jobs<'a>(
    jobs: &'a [RollupJob],
    uses: &[FieldUse],
) -> Result<Vec<&'a RollupJob>, String> {
    let known: Vec<&FieldUse> = uses.iter().filter(|item| item.kind != UNKNOWN).collect();
    let unknown: Vec<&FieldUse> = uses.iter().filter(|item| item.kind == UNKNOWN).collect();
    let matching: Vec<&RollupJob> = jobs
        .iter()
        .filter(|job| {
            let offered = job_uses(job);
            known.iter().all(|wanted| offered.contains(wanted))
                && unknown
                    .iter()
                    .all(|wanted| offered.iter().any(|item| item.field == wanted.field))
        })
        .collect();
    if !matching.is_empty() {
        return Ok(matching);
    }
    let offered: Vec<FieldUse> = jobs.iter().flat_map(job_uses).collect();
    let mut issues: Vec<String> = Vec::new();
    for wanted in uses {
        let issue = if !offered.iter().any(|item| item.field == wanted.field) {
            Some(wanted.issue(true))
        } else if wanted.kind != UNKNOWN && !offered.contains(wanted) {
            Some(wanted.issue(false))
        } else {
            None
        };
        if let Some(issue) = issue
            && !issues.contains(&issue)
        {
            issues.push(issue);
        }
    }
    Err(format!(
        "Could not find a rollup job that can answer this query because [{}]",
        issues.join(", ")
    ))
}

fn dimension_for<'a>(job: &'a RollupJob, field: &str, kind: &str) -> Option<&'a RollupDimension> {
    job.dimensions.iter().find(|dimension| {
        dimension.source_field() == field
            && matches!(
                (kind, dimension),
                ("terms", RollupDimension::Terms { .. })
                    | ("histogram", RollupDimension::Histogram { .. })
                    | ("date_histogram", RollupDimension::DateHistogram { .. })
                    | (UNKNOWN, _)
            )
    })
}

fn dimension_target(job: &RollupJob, field: &str, kind: &str) -> String {
    match dimension_for(job, field, kind) {
        Some(dimension) => super::layout::dimension_field(dimension),
        None => format!("{field}.{kind}"),
    }
}

fn metric_target(job: &RollupJob, field: &str, kind: RollupMetricKind) -> Option<String> {
    job.metrics
        .iter()
        .find(|metric| metric.source_field == field && metric.kind == kind)
        .map(|metric| metric.target_field.clone())
}

fn rename_field(inner: &Value, to: &str) -> Value {
    let Some(map) = inner.as_object() else {
        return inner.clone();
    };
    let mut out = Map::new();
    for (key, value) in map {
        if matches!(key.as_str(), "boost" | "_name") {
            out.insert(key.clone(), value.clone());
        } else {
            out.insert(to.to_owned(), value.clone());
        }
    }
    Value::Object(out)
}

fn rewrite_clauses(value: &Value, job: &RollupJob) -> Value {
    match value {
        Value::Array(items) => {
            Value::Array(items.iter().map(|item| rewrite_query(item, job)).collect())
        }
        other => rewrite_query(other, job),
    }
}

fn rewrite_query(query: &Value, job: &RollupJob) -> Value {
    let Some((name, inner)) = single_entry(query) else {
        return query.clone();
    };
    let renamed = |kind: &str| {
        query_field(inner).map_or_else(
            || inner.clone(),
            |field| rename_field(inner, &dimension_target(job, field, kind)),
        )
    };
    let rewritten = match name.as_str() {
        "term" | "terms" | "match_phrase" => renamed("terms"),
        "range" => renamed(UNKNOWN),
        "query_string" => super::query_string::rewrite(inner, job, &job_terms(job)),
        "bool" => {
            let mut out = inner.as_object().cloned().unwrap_or_default();
            for part in ["must", "must_not", "should", "filter"] {
                if let Some(clauses) = inner.get(part) {
                    out.insert(part.to_owned(), rewrite_clauses(clauses, job));
                }
            }
            Value::Object(out)
        }
        "boosting" => {
            let mut out = inner.as_object().cloned().unwrap_or_default();
            for part in ["positive", "negative"] {
                if let Some(clause) = inner.get(part) {
                    out.insert(part.to_owned(), rewrite_query(clause, job));
                }
            }
            Value::Object(out)
        }
        "constant_score" => {
            let mut out = inner.as_object().cloned().unwrap_or_default();
            if let Some(clause) = inner.get("filter") {
                out.insert("filter".to_owned(), rewrite_query(clause, job));
            }
            Value::Object(out)
        }
        "dis_max" => {
            let mut out = inner.as_object().cloned().unwrap_or_default();
            if let Some(clauses) = inner.get("queries") {
                out.insert("queries".to_owned(), rewrite_clauses(clauses, job));
            }
            Value::Object(out)
        }
        _ => inner.clone(),
    };
    json!({ name.clone(): rewritten })
}

/// Orders by the document count of the original documents: a rollup document stands for many.
fn rewrite_order(
    params: &mut Map<String, Value>,
    kind: &str,
    name: &str,
    hidden: &str,
    plan: &mut SearchPlan,
) {
    if kind != "terms" {
        let first = match params.get("order") {
            Some(Value::Array(items)) => items.first().cloned(),
            Some(entry @ Value::Object(_)) => Some(entry.clone()),
            _ => None,
        };
        if let Some(ascending) = first
            .as_ref()
            .and_then(|entry| entry.get("_count"))
            .and_then(Value::as_str)
            .map(|dir| dir.eq_ignore_ascii_case("asc"))
        {
            params.remove("order");
            plan.count_order.insert(name.to_owned(), ascending);
        }
        return;
    }
    let swap = |entry: &Value| -> Value {
        let Some(map) = entry.as_object() else {
            return entry.clone();
        };
        let mut out = Map::new();
        for (key, dir) in map {
            let name = if key == "_count" {
                hidden
            } else {
                key.as_str()
            };
            out.insert(name.to_owned(), dir.clone());
        }
        Value::Object(out)
    };
    match params.get("order") {
        Some(Value::Array(items)) => {
            let mapped: Vec<Value> = items.iter().map(swap).collect();
            params.insert("order".to_owned(), Value::Array(mapped));
        }
        Some(entry @ Value::Object(_)) => {
            let mapped = swap(entry);
            params.insert("order".to_owned(), mapped);
        }
        Some(_) => {}
        None if kind == "terms" => {
            params.insert(
                "order".to_owned(),
                json!([{ hidden: "desc" }, { "_key": "asc" }]),
            );
        }
        None => {}
    }
}

/// Takes a `min_doc_count` above one out of the parameters: it is applied to the counts of the
/// original documents after the search.
fn defer_min_doc_count(params: &mut Map<String, Value>, name: &str, plan: &mut SearchPlan) {
    let Some(minimum) = params.get("min_doc_count").and_then(Value::as_u64) else {
        return;
    };
    if minimum > 1 {
        params.insert("min_doc_count".to_owned(), json!(1));
        plan.min_doc_count.insert(name.to_owned(), minimum);
    }
}

fn rewrite_aggs(
    aggs: &Map<String, Value>,
    job: &RollupJob,
    plan: &mut SearchPlan,
) -> Map<String, Value> {
    let mut out = Map::new();
    for (name, spec) in aggs {
        let Some(kind) = agg_type(spec) else {
            out.insert(name.clone(), spec.clone());
            continue;
        };
        let params = spec.get(kind).cloned().unwrap_or(Value::Null);
        let field = params
            .get("field")
            .and_then(Value::as_str)
            .unwrap_or_default()
            .to_owned();
        let mut rewritten = Map::new();
        for (key, value) in spec.as_object().into_iter().flatten() {
            if key != kind && key != "aggs" && key != "aggregations" {
                rewritten.insert(key.clone(), value.clone());
            }
        }
        let metric_field = |kind: RollupMetricKind, suffix: &str| {
            let target = metric_target(job, &field, kind).unwrap_or_else(|| field.clone());
            json!({"sum": {"field": format!("{target}.{suffix}")}})
        };
        let hidden_docs = format!("{name}{DOCS_SUFFIX}");
        match kind {
            "terms" | "histogram" => {
                let mut params = params.as_object().cloned().unwrap_or_default();
                params.insert(
                    "field".to_owned(),
                    json!(dimension_target(job, &field, kind)),
                );
                rewrite_order(&mut params, kind, name, &hidden_docs, plan);
                defer_min_doc_count(&mut params, name, plan);
                rewritten.insert(kind.to_owned(), Value::Object(params));
            }
            "date_histogram" => {
                let mut params = params.as_object().cloned().unwrap_or_default();
                params.insert(
                    "field".to_owned(),
                    json!(dimension_target(job, &field, kind)),
                );
                let zone = job
                    .dimensions
                    .iter()
                    .find_map(|dimension| match dimension {
                        RollupDimension::DateHistogram { timezone, .. } => timezone.clone(),
                        _ => None,
                    })
                    .unwrap_or_else(|| "UTC".to_owned());
                params.remove("timezone");
                params.insert("time_zone".to_owned(), json!(zone));
                rewrite_order(&mut params, kind, name, &hidden_docs, plan);
                defer_min_doc_count(&mut params, name, plan);
                rewritten.insert(kind.to_owned(), Value::Object(params));
            }
            "sum" => {
                let target =
                    metric_target(job, &field, RollupMetricKind::Sum).unwrap_or(field.clone());
                rewritten.insert("sum".to_owned(), json!({"field": format!("{target}.sum")}));
            }
            "min" => {
                let target =
                    metric_target(job, &field, RollupMetricKind::Min).unwrap_or(field.clone());
                rewritten.insert("min".to_owned(), json!({"field": format!("{target}.min")}));
            }
            "max" => {
                let target =
                    metric_target(job, &field, RollupMetricKind::Max).unwrap_or(field.clone());
                rewritten.insert("max".to_owned(), json!({"field": format!("{target}.max")}));
            }
            "value_count" => {
                plan.integer_aggs.insert(name.clone());
                let spec = metric_field(RollupMetricKind::ValueCount, "value_count");
                rewritten.insert("sum".to_owned(), spec["sum"].clone());
            }
            "avg" => {
                let sum = metric_field(RollupMetricKind::Avg, "avg.sum");
                let count = metric_field(RollupMetricKind::Avg, "avg.value_count");
                rewritten.insert("sum".to_owned(), sum["sum"].clone());
                out.insert(format!("{name}{COUNT_SUFFIX}"), count);
            }
            _ => {
                rewritten.insert(kind.to_owned(), params);
            }
        }
        let bucket = matches!(kind, "terms" | "histogram" | "date_histogram");
        if bucket || sub_aggs(spec).is_some() {
            let mut mapped =
                sub_aggs(spec).map_or_else(Map::new, |inner| rewrite_aggs(inner, job, plan));
            if bucket {
                mapped.insert(
                    format!("{name}{DOCS_SUFFIX}"),
                    json!({"sum": {"field": "_doc_count"}}),
                );
            }
            rewritten.insert("aggs".to_owned(), Value::Object(mapped));
        }
        out.insert(name.clone(), Value::Object(rewritten));
    }
    let has_terms = aggs
        .values()
        .any(|spec| agg_type(spec).is_some_and(|kind| kind == "terms"));
    if has_terms {
        out.insert(
            LEVEL_TOTAL.to_owned(),
            json!({"sum": {"field": "_doc_count"}}),
        );
    }
    out
}

/// Checks that `jobs` (the rollups of the target index) can answer `body`, and rewrites it for
/// the rollup documents.
///
/// # Errors
///
/// Returns the text of the plugin when the search cannot be answered from the rollup.
pub fn plan_search(jobs: &[RollupJob], body: &Value) -> Result<SearchPlan, String> {
    let size = body.get("size").and_then(Value::as_i64).unwrap_or(-1);
    if size != 0 {
        return Err(format!(
            "Rollup search must have size explicitly set to 0, but found {size}"
        ));
    }
    let mut uses = Vec::new();
    let terms: Vec<String> = jobs.iter().flat_map(job_terms).collect();
    if let Some(query) = body.get("query") {
        query_uses(query, &terms, &mut uses)?;
    }
    let aggs = body
        .get("aggs")
        .or_else(|| body.get("aggregations"))
        .and_then(Value::as_object);
    if let Some(aggs) = aggs {
        agg_uses(aggs, &mut uses)?;
    }
    let mut plan = SearchPlan {
        body: body.clone(),
        integer_aggs: BTreeSet::new(),
        count_order: BTreeMap::new(),
        min_doc_count: BTreeMap::new(),
    };
    if uses.is_empty() {
        return Ok(plan);
    }
    let matching = matching_jobs(jobs, &uses)?;
    let mut sorted = matching;
    sorted.sort_by(|a, b| a.id.cmp(&b.id));
    let mut picked = sorted[0];
    for job in &sorted[1..] {
        if estimate_interval_ms(picked) <= estimate_interval_ms(job) {
            picked = job;
        }
    }
    let mut out = body.as_object().cloned().unwrap_or_default();
    let filter = json!({"terms": {"rollup._id": [picked.id.clone()]}});
    let query = match body.get("query") {
        Some(query) => json!({"bool": {
            "must": [rewrite_query(query, picked)],
            "should": [filter],
            "minimum_should_match": 1,
        }}),
        None => filter,
    };
    out.insert("query".to_owned(), query);
    if let Some(aggs) = aggs {
        let mapped = rewrite_aggs(aggs, picked, &mut plan);
        out.remove("aggregations");
        out.insert("aggs".to_owned(), Value::Object(mapped));
    }
    plan.body = Value::Object(out);
    Ok(plan)
}

fn integral(value: &Value) -> Option<Value> {
    let number = value.as_f64()?;
    (number.is_finite() && number.fract() == 0.0 && number.abs() < 9.0e15)
        .then(|| json!(number as i64))
}

/// Sets `sum_other_doc_count` of a terms result to the original documents that its buckets
/// leave out.
fn fix_sum_other(name: &str, entry: &mut Value, total: f64) {
    let hidden = format!("{name}{DOCS_SUFFIX}");
    let Some(object) = entry.as_object_mut() else {
        return;
    };
    if !object.contains_key("sum_other_doc_count") {
        return;
    }
    let shown: f64 = object
        .get("buckets")
        .and_then(Value::as_array)
        .into_iter()
        .flatten()
        .filter_map(|bucket| bucket.get(&hidden)?.get("value")?.as_f64())
        .sum();
    object.insert(
        "sum_other_doc_count".to_owned(),
        json!((total - shown).max(0.0) as i64),
    );
}

fn repair(node: &mut Value, plan: &SearchPlan) {
    match node {
        Value::Object(map) => {
            let hidden: Vec<String> = map
                .keys()
                .filter(|key| key.ends_with(COUNT_SUFFIX))
                .cloned()
                .collect();
            for key in hidden {
                let base = key.trim_end_matches(COUNT_SUFFIX).to_owned();
                let count = map
                    .remove(&key)
                    .and_then(|entry| entry.get("value").and_then(Value::as_f64));
                let sum = map
                    .get(&base)
                    .and_then(|entry| entry.get("value"))
                    .and_then(Value::as_f64);
                let average = match (sum, count) {
                    (Some(sum), Some(count)) if count > 0.0 => json!(sum / count),
                    _ => Value::Null,
                };
                map.insert(base, json!({ "value": average }));
            }
            if let Some(total) = map
                .remove(LEVEL_TOTAL)
                .and_then(|entry| entry.get("value").and_then(Value::as_f64))
            {
                for (name, entry) in map.iter_mut() {
                    fix_sum_other(name, entry, total);
                }
            }
            let docs: Vec<String> = map
                .keys()
                .filter(|key| key.ends_with(DOCS_SUFFIX))
                .cloned()
                .collect();
            for key in docs {
                let total = map
                    .remove(&key)
                    .and_then(|entry| entry.get("value").and_then(Value::as_f64))
                    .unwrap_or(0.0);
                if map.contains_key("doc_count") {
                    map.insert("doc_count".to_owned(), json!(total.max(0.0) as i64));
                }
            }
            for name in &plan.integer_aggs {
                if let Some(entry) = map.get_mut(name)
                    && let Some(value) = entry.get("value").and_then(integral)
                {
                    entry["value"] = value;
                }
            }
            for value in map.values_mut() {
                repair(value, plan);
            }
            for (name, minimum) in &plan.min_doc_count {
                let Some(Value::Array(buckets)) =
                    map.get_mut(name).and_then(|entry| entry.get_mut("buckets"))
                else {
                    continue;
                };
                buckets.retain(|bucket| {
                    bucket
                        .get("doc_count")
                        .and_then(Value::as_u64)
                        .is_some_and(|count| count >= *minimum)
                });
            }
            for (name, ascending) in &plan.count_order {
                let Some(Value::Array(buckets)) =
                    map.get_mut(name).and_then(|entry| entry.get_mut("buckets"))
                else {
                    continue;
                };
                let count = |bucket: &Value| bucket.get("doc_count").and_then(Value::as_i64);
                buckets.sort_by(|a, b| {
                    let order = count(a).cmp(&count(b));
                    if *ascending { order } else { order.reverse() }
                });
            }
        }
        Value::Array(items) => {
            for item in items {
                repair(item, plan);
            }
        }
        _ => {}
    }
}

/// Puts the aggregations of the answer of a rewritten search into the form the search asked for.
pub fn repair_aggregations(aggregations: &mut Value, plan: &SearchPlan) {
    repair(aggregations, plan);
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::rollups::json::parse_json;
    use quorix_common::SecurityContext;

    fn job() -> RollupJob {
        let body = parse_json(
            r#"{"rollup":{"source_index":"src","target_index":"tgt","description":"d",
            "schedule":{"interval":{"period":1,"unit":"Minutes","start_time":1}},
            "dimensions":[{"date_histogram":{"source_field":"ts","fixed_interval":"1h","timezone":"UTC"}},
                          {"terms":{"source_field":"k"}}],
            "metrics":[{"source_field":"v","metrics":[{"sum":{}},{"avg":{}},{"value_count":{}}]}]}}"#,
        )
        .unwrap();
        RollupJob::from_json_with_id(&body, Some("j"), &SecurityContext::unrestricted(), 0).unwrap()
    }

    #[test]
    fn rewrites_metrics_and_dimensions() {
        let body = json!({"size": 0,
            "query": {"term": {"k": "a"}},
            "aggs": {"h": {"date_histogram": {"field": "ts", "fixed_interval": "1h"},
                           "aggs": {"a": {"avg": {"field": "v"}}, "c": {"value_count": {"field": "v"}}}}}});
        let plan = plan_search(&[job()], &body).unwrap();
        let rewritten = &plan.body;
        assert_eq!(
            rewritten["query"]["bool"]["must"][0]["term"]["k.terms"],
            "a"
        );
        let h = &rewritten["aggs"]["h"];
        assert_eq!(h["date_histogram"]["field"], "ts.date_histogram");
        assert_eq!(h["aggs"]["a"]["sum"]["field"], "v.avg.sum");
        assert_eq!(
            h["aggs"]["a__rollup_count"]["sum"]["field"],
            "v.avg.value_count"
        );
        assert_eq!(h["aggs"]["c"]["sum"]["field"], "v.value_count");
        let mut answer = json!({"h": {"buckets": [{"key": 1, "a": {"value": 6.0},
            "a__rollup_count": {"value": 4.0}, "c": {"value": 4.0}}]}});
        repair_aggregations(&mut answer, &plan);
        let bucket = &answer["h"]["buckets"][0];
        assert_eq!(bucket["a"]["value"], 1.5);
        assert_eq!(bucket["c"]["value"], 4);
        assert!(bucket.get("a__rollup_count").is_none());
    }

    #[test]
    fn buckets_count_the_original_documents() {
        let body = json!({"size": 0, "aggs": {
            "k": {"terms": {"field": "k"}},
            "h": {"date_histogram": {"field": "ts", "fixed_interval": "1h",
                                      "order": {"_count": "asc"}}}}});
        let plan = plan_search(&[job()], &body).unwrap();
        let k = &plan.body["aggs"]["k"];
        assert_eq!(k["aggs"]["k__rollup_docs"]["sum"]["field"], "_doc_count");
        assert_eq!(k["terms"]["order"][0]["k__rollup_docs"], "desc");
        assert_eq!(
            plan.body["aggs"]["__rollup_level_total"]["sum"]["field"],
            "_doc_count"
        );
        let h = &plan.body["aggs"]["h"];
        assert!(h["date_histogram"].get("order").is_none());
        assert_eq!(plan.count_order.get("h"), Some(&true));
        let mut answer = json!({"k": {"buckets": [
            {"key": "a", "doc_count": 1, "k__rollup_docs": {"value": 7.0}}]}});
        answer["k"]["sum_other_doc_count"] = json!(0);
        answer["__rollup_level_total"] = json!({"value": 10.0});
        repair_aggregations(&mut answer, &plan);
        assert_eq!(answer["k"]["sum_other_doc_count"], 3);
        assert!(answer.get("__rollup_level_total").is_none());
        assert_eq!(answer["k"]["buckets"][0]["doc_count"], 7);
        assert!(answer["k"]["buckets"][0].get("k__rollup_docs").is_none());
    }

    #[test]
    fn refuses_what_a_rollup_cannot_answer() {
        let size = plan_search(&[job()], &json!({"size": 3})).unwrap_err();
        assert_eq!(
            size,
            "Rollup search must have size explicitly set to 0, but found 3"
        );
        let missing = json!({"size": 0, "aggs": {"x": {"avg": {"field": "nope"}}}});
        assert_eq!(
            plan_search(&[job()], &missing).unwrap_err(),
            "Could not find a rollup job that can answer this query because [missing field nope]"
        );
        let wrong = json!({"size": 0, "aggs": {"x": {"cardinality": {"field": "k"}}}});
        assert_eq!(
            plan_search(&[job()], &wrong).unwrap_err(),
            "Could not find a rollup job that can answer this query because [missing cardinality aggregation on k]"
        );
        let query = json!({"size": 0, "query": {"match": {"k": "a"}}});
        assert_eq!(
            plan_search(&[job()], &query).unwrap_err(),
            "The match query is currently not supported in rollups"
        );
    }

    #[test]
    fn min_doc_count_applies_to_the_original_documents() {
        let body = json!({"size": 0, "aggs": {"k": {"terms": {"field": "k", "min_doc_count": 3}}}});
        let plan = plan_search(&[job()], &body).unwrap();
        assert_eq!(plan.body["aggs"]["k"]["terms"]["min_doc_count"], 1);
        assert_eq!(plan.min_doc_count.get("k"), Some(&3));
        let mut answer = json!({"k": {"sum_other_doc_count": 0, "buckets": [
            {"key": "a", "doc_count": 1, "k__rollup_docs": {"value": 4.0}},
            {"key": "b", "doc_count": 1, "k__rollup_docs": {"value": 2.0}}]},
            "__rollup_level_total": {"value": 6.0}});
        repair_aggregations(&mut answer, &plan);
        let buckets = answer["k"]["buckets"].as_array().unwrap();
        assert_eq!(buckets.len(), 1);
        assert_eq!(buckets[0]["doc_count"], 4);
        assert_eq!(answer["k"]["sum_other_doc_count"], 0);
    }

    #[test]
    fn query_string_reads_and_renames_the_fields_of_the_rollup() {
        let body = json!({"size": 0, "query": {"query_string": {"query": "k:a1 OR k:a2"}}});
        let plan = plan_search(&[job()], &body).unwrap();
        assert_eq!(
            plan.body["query"]["bool"]["must"][0]["query_string"]["query"],
            "k.terms:a1 OR k.terms:a2"
        );
        let listed = json!({"size": 0, "query": {"query_string": {
            "query": "a1", "fields": ["k^2"], "default_field": "k"}}});
        let plan = plan_search(&[job()], &listed).unwrap();
        let inner = &plan.body["query"]["bool"]["must"][0]["query_string"];
        assert_eq!(inner["fields"][0], "k.terms^2");
        assert_eq!(inner["default_field"], "k.terms");
        let unknown = json!({"size": 0, "query": {"query_string": {"query": "other:a1"}}});
        assert_eq!(
            plan_search(&[job()], &unknown).unwrap_err(),
            "Could not find a rollup job that can answer this query because [missing field other]"
        );
        let bare = json!({"size": 0, "query": {"query_string": {"query": "a1"}}});
        assert!(plan_search(&[job()], &bare).is_err());
    }
}
