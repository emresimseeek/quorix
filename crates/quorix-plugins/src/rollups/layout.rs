//! Layout of the documents a rollup writes: field names, document identifiers, the composite
//! search that reads a source and the mapping of the target index.

#![deny(unsafe_code)]

use serde_json::{Map, Number, Value, json};

use super::json::JsonValue;
use super::rollup::{RollupDimension, RollupJob, RollupMetricKind};
use super::transform::{TransformAggregation, TransformGroup, TransformJob};

/// Schema version the rollup plugin writes into jobs and documents.
pub const SCHEMA_VERSION: u64 = 31;
/// Stands for a missing bucket key inside a document identifier.
pub const MAGIC_NULL: &str = "#ODFE-MAGIC-NULL-MAGIC-ODFE#";
const DOC_ID_SEED: u64 = 72390;

fn rotl(value: u64, bits: u32) -> u64 {
    value.rotate_left(bits)
}

fn fmix(mut k: u64) -> u64 {
    k ^= k >> 33;
    k = k.wrapping_mul(0xff51_afd7_ed55_8ccd);
    k ^= k >> 33;
    k = k.wrapping_mul(0xc4ce_b9fe_1a85_ec53);
    k ^ (k >> 33)
}

/// MurmurHash3 x64 128 bit of `data` with `seed`, as `(h1, h2)`.
fn murmur3_x64_128(data: &[u8], seed: u64) -> (u64, u64) {
    const C1: u64 = 0x87c3_7b91_1142_53d5;
    const C2: u64 = 0x4cf5_ad43_2745_937f;
    let (mut h1, mut h2) = (seed, seed);
    let (blocks, tail) = data.as_chunks::<16>();
    for block in blocks {
        let mut k1 = u64::from_le_bytes(block[..8].try_into().unwrap_or([0; 8]));
        let mut k2 = u64::from_le_bytes(block[8..].try_into().unwrap_or([0; 8]));
        k1 = rotl(k1.wrapping_mul(C1), 31).wrapping_mul(C2);
        h1 ^= k1;
        h1 = rotl(h1, 27)
            .wrapping_add(h2)
            .wrapping_mul(5)
            .wrapping_add(0x52dc_e729);
        k2 = rotl(k2.wrapping_mul(C2), 33).wrapping_mul(C1);
        h2 ^= k2;
        h2 = rotl(h2, 31)
            .wrapping_add(h1)
            .wrapping_mul(5)
            .wrapping_add(0x3849_5ab5);
    }
    let (mut k1, mut k2) = (0u64, 0u64);
    for (i, byte) in tail.iter().enumerate() {
        if i < 8 {
            k1 |= u64::from(*byte) << (8 * i);
        } else {
            k2 |= u64::from(*byte) << (8 * (i - 8));
        }
    }
    if tail.len() > 8 {
        h2 ^= rotl(k2.wrapping_mul(C2), 33).wrapping_mul(C1);
    }
    if !tail.is_empty() {
        h1 ^= rotl(k1.wrapping_mul(C1), 31).wrapping_mul(C2);
    }
    h1 ^= data.len() as u64;
    h2 ^= data.len() as u64;
    h1 = h1.wrapping_add(h2);
    h2 = h2.wrapping_add(h1);
    h1 = fmix(h1);
    h2 = fmix(h2);
    h1 = h1.wrapping_add(h2);
    h2 = h2.wrapping_add(h1);
    (h1, h2)
}

/// The document identifier of a bucket: the hash of its identifying text, URL-safe base64
/// without padding.
#[must_use]
pub fn hash_to_fixed_size(id: &str) -> String {
    const ALPHABET: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789-_";
    let (h1, h2) = murmur3_x64_128(id.as_bytes(), DOC_ID_SEED);
    let mut bytes = [0u8; 16];
    bytes[..8].copy_from_slice(&h1.to_be_bytes());
    bytes[8..].copy_from_slice(&h2.to_be_bytes());
    let mut out = String::with_capacity(22);
    for chunk in bytes.chunks(3) {
        let n = chunk
            .iter()
            .enumerate()
            .fold(0u32, |acc, (i, b)| acc | (u32::from(*b) << (16 - 8 * i)));
        let symbols = chunk.len() + 1;
        for i in 0..symbols {
            out.push(char::from(ALPHABET[((n >> (18 - 6 * i)) & 63) as usize]));
        }
    }
    out
}

/// A double the way Java prints it: `2.0`, `0.1`, `1.0E7`.
#[must_use]
pub fn java_double(value: f64) -> String {
    if value.is_nan() {
        return "NaN".to_owned();
    }
    if value.is_infinite() {
        return if value > 0.0 { "Infinity" } else { "-Infinity" }.to_owned();
    }
    let magnitude = value.abs();
    if magnitude != 0.0 && !(1e-3..1e7).contains(&magnitude) {
        let text = format!("{value:e}");
        let (mantissa, exponent) = text.split_once('e').unwrap_or((&text, "0"));
        let mantissa = if mantissa.contains('.') {
            mantissa.to_owned()
        } else {
            format!("{mantissa}.0")
        };
        return format!("{mantissa}E{exponent}");
    }
    let text = format!("{value:?}");
    if text.contains('.') {
        text
    } else {
        format!("{text}.0")
    }
}

/// Name of the field a dimension fills in the target documents.
#[must_use]
pub fn dimension_field(dimension: &RollupDimension) -> String {
    let suffix = match dimension {
        RollupDimension::DateHistogram { .. } => "date_histogram",
        RollupDimension::Terms { .. } => "terms",
        RollupDimension::Histogram { .. } => "histogram",
    };
    format!("{}.{suffix}", dimension.target_field())
}

/// Milliseconds one calendar interval is taken to last, for sizing windows.
#[must_use]
pub fn calendar_estimate_ms(interval: &str) -> Option<u64> {
    const DAY: u64 = 86_400_000;
    match interval {
        "1m" | "minute" => Some(60_000),
        "1h" | "hour" => Some(3_600_000),
        "1d" | "day" => Some(DAY),
        "1w" | "week" => Some(7 * DAY),
        "1M" | "month" => Some(30 * DAY),
        "1q" | "quarter" => Some(90 * DAY),
        "1y" | "year" => Some(365 * DAY),
        _ => None,
    }
}

/// The fields one metric fills, with the aggregation that computes each.
#[must_use]
pub fn metric_fields(target: &str, kind: RollupMetricKind) -> Vec<(String, &'static str)> {
    match kind {
        RollupMetricKind::Sum => vec![(format!("{target}.sum"), "sum")],
        RollupMetricKind::Min => vec![(format!("{target}.min"), "min")],
        RollupMetricKind::Max => vec![(format!("{target}.max"), "max")],
        RollupMetricKind::ValueCount => vec![(format!("{target}.value_count"), "value_count")],
        RollupMetricKind::Avg => vec![
            (format!("{target}.avg.sum"), "sum"),
            (format!("{target}.avg.value_count"), "value_count"),
        ],
    }
}

/// The composite search that computes one page of buckets of the source. `window` limits the
/// date dimension to `[start, end)` in epoch milliseconds.
#[must_use]
pub fn composite_search_body(
    job: &RollupJob,
    after_key: Option<&Value>,
    window: Option<(u64, u64)>,
) -> Value {
    let sources: Vec<Value> = job
        .dimensions
        .iter()
        .map(|dimension| {
            let name = dimension_field(dimension);
            let source = match dimension {
                RollupDimension::DateHistogram {
                    source_field,
                    fixed_interval_ms,
                    fixed_interval,
                    calendar_interval,
                    timezone,
                    ..
                } => {
                    let mut params = Map::new();
                    params.insert("field".to_owned(), json!(source_field));
                    match (calendar_interval, fixed_interval) {
                        (Some(calendar), _) => {
                            params.insert("calendar_interval".to_owned(), json!(calendar));
                        }
                        (None, Some(fixed)) => {
                            params.insert("fixed_interval".to_owned(), json!(fixed));
                        }
                        (None, None) => {
                            params.insert(
                                "fixed_interval".to_owned(),
                                json!(format!("{fixed_interval_ms}ms")),
                            );
                        }
                    }
                    params.insert(
                        "time_zone".to_owned(),
                        json!(timezone.as_deref().unwrap_or("UTC")),
                    );
                    params.insert("missing_bucket".to_owned(), json!(true));
                    json!({"date_histogram": params})
                }
                RollupDimension::Terms { source_field, .. } => {
                    json!({"terms": {"field": source_field, "missing_bucket": true}})
                }
                RollupDimension::Histogram {
                    source_field,
                    interval,
                    ..
                } => json!({"histogram": {
                    "field": source_field, "interval": interval, "missing_bucket": true,
                }}),
            };
            json!({ name: source })
        })
        .collect();
    let mut composite = json!({"sources": sources, "size": job.page_size.clamp(1, 10_000)});
    if let Some(after) = after_key {
        composite["after"] = after.clone();
    }
    let mut sub = Map::new();
    for metric in &job.metrics {
        for (field, agg) in metric_fields(&metric.target_field, metric.kind) {
            sub.insert(field, json!({ agg: {"field": metric.source_field} }));
        }
    }
    let query = match (window, date_source_field(job)) {
        (Some((start, end)), Some(field)) => json!({"range": {field: {
            "gte": start, "lt": end, "format": "epoch_millis",
        }}}),
        _ => json!({"match_all": {}}),
    };
    json!({
        "size": 0,
        "track_total_hits": false,
        "query": query,
        "aggs": { job.id.clone(): {"composite": composite, "aggs": sub} },
    })
}

/// The source field of the date histogram of `job`.
#[must_use]
pub fn date_source_field(job: &RollupJob) -> Option<&str> {
    job.dimensions.iter().find_map(|dimension| match dimension {
        RollupDimension::DateHistogram { source_field, .. } => Some(source_field.as_str()),
        _ => None,
    })
}

fn float_value(value: &Value) -> Value {
    value
        .as_f64()
        .filter(|number| number.is_finite())
        .and_then(Number::from_f64)
        .map_or(Value::Null, Value::Number)
}

fn key_text(value: &Value, histogram: bool) -> String {
    match value {
        Value::Null => MAGIC_NULL.to_owned(),
        Value::String(text) => text.clone(),
        Value::Number(number) if histogram => number
            .as_f64()
            .map_or_else(|| number.to_string(), java_double),
        Value::Number(number) => match number.as_i64() {
            Some(whole) => whole.to_string(),
            None => number
                .as_f64()
                .map_or_else(|| number.to_string(), java_double),
        },
        other => other.to_string(),
    }
}

/// Turns one composite bucket into the identifier and the source of its target document.
#[must_use]
pub fn bucket_to_doc(job: &RollupJob, bucket: &Value) -> (String, Value) {
    let key = bucket.get("key").cloned().unwrap_or(Value::Null);
    let doc_count = bucket.get("doc_count").and_then(Value::as_u64).unwrap_or(0);
    let mut doc = Map::new();
    doc.insert("rollup._id".to_owned(), json!(job.id));
    doc.insert("_doc_count".to_owned(), json!(doc_count));
    doc.insert("rollup._schema_version".to_owned(), json!(SCHEMA_VERSION));
    let mut parts = Vec::with_capacity(job.dimensions.len());
    for dimension in &job.dimensions {
        let name = dimension_field(dimension);
        let raw = key.get(&name).cloned().unwrap_or(Value::Null);
        let histogram = matches!(dimension, RollupDimension::Histogram { .. });
        parts.push(key_text(&raw, histogram));
        let stored = match (&raw, dimension) {
            (Value::Number(_), RollupDimension::Histogram { .. }) => float_value(&raw),
            _ => raw,
        };
        doc.insert(name, stored);
    }
    for metric in &job.metrics {
        for (field, agg) in metric_fields(&metric.target_field, metric.kind) {
            let value = bucket
                .get(&field)
                .and_then(|result| result.get("value"))
                .cloned()
                .unwrap_or(Value::Null);
            let stored = if agg == "value_count" {
                value
                    .as_f64()
                    .map_or(Value::Null, |count| json!(count as u64))
            } else {
                float_value(&value)
            };
            doc.insert(field, stored);
        }
    }
    let id = hash_to_fixed_size(&format!("{}#{}", job.id, parts.join("#")));
    (id, Value::Object(doc))
}

/// Body of the create-index request for the target index of `job`.
#[must_use]
pub fn target_index_body(job: &RollupJob) -> Value {
    let _ = job;
    json!({
        "settings": {"index": {"plugins": {"rollup_index": true}}},
        "mappings": {"dynamic_templates": [
            {"strings": {"match_mapping_type": "string", "mapping": {"type": "keyword"}}},
            {"date_histograms": {"path_match": "*.date_histogram", "mapping": {"type": "date"}}},
        ]},
    })
}

/// The composite sources of the groups of a transform: the bucket keys carry the target field.
#[must_use]
pub fn transform_sources(job: &TransformJob) -> Vec<Value> {
    job.groups
        .iter()
        .map(|group| {
            let name = group.target_field().to_owned();
            let source = match group {
                TransformGroup::Terms { source_field, .. } => {
                    json!({"terms": {"field": source_field, "missing_bucket": true}})
                }
                TransformGroup::DateHistogram {
                    source_field,
                    fixed_interval_ms,
                    fixed_interval,
                    calendar_interval,
                    timezone,
                    ..
                } => {
                    let mut params = Map::new();
                    params.insert("field".to_owned(), json!(source_field));
                    match (calendar_interval, fixed_interval) {
                        (Some(calendar), _) => {
                            params.insert("calendar_interval".to_owned(), json!(calendar));
                        }
                        (None, Some(fixed)) => {
                            params.insert("fixed_interval".to_owned(), json!(fixed));
                        }
                        (None, None) => {
                            params.insert(
                                "fixed_interval".to_owned(),
                                json!(format!("{fixed_interval_ms}ms")),
                            );
                        }
                    }
                    params.insert(
                        "time_zone".to_owned(),
                        json!(timezone.as_deref().unwrap_or("UTC")),
                    );
                    params.insert("missing_bucket".to_owned(), json!(true));
                    json!({"date_histogram": params})
                }
                TransformGroup::Histogram {
                    source_field,
                    interval,
                    ..
                } => json!({"histogram": {
                    "field": source_field, "interval": interval, "missing_bucket": true,
                }}),
            };
            json!({ name: source })
        })
        .collect()
}

/// The aggregations a transform computes per bucket: the ones of the request, as written.
#[must_use]
pub fn transform_aggs(job: &TransformJob) -> Map<String, Value> {
    if job.aggregations_raw.as_object().is_some()
        && let Ok(Value::Object(map)) =
            serde_json::from_str::<Value>(&JsonValue::to_json_string(&job.aggregations_raw))
    {
        return map;
    }
    let mut out = Map::new();
    for aggregation in &job.aggregations {
        let (kind, field) = match aggregation {
            TransformAggregation::Sum { source_field, .. } => ("sum", source_field),
            TransformAggregation::Avg { source_field, .. } => ("avg", source_field),
            TransformAggregation::Min { source_field, .. } => ("min", source_field),
            TransformAggregation::Max { source_field, .. } => ("max", source_field),
            TransformAggregation::ValueCount { source_field, .. } => ("value_count", source_field),
            TransformAggregation::Cardinality { source_field, .. } => ("cardinality", source_field),
            TransformAggregation::ScriptedMetric { .. } => continue,
        };
        out.insert(
            aggregation.target_field().to_owned(),
            json!({ kind: {"field": field} }),
        );
    }
    out
}

/// The composite search of a transform: one page of buckets of `query`, with the aggregations
/// of the transform when `with_aggs` is set.
#[must_use]
pub fn transform_search_body(
    job: &TransformJob,
    after_key: Option<&Value>,
    size: usize,
    query: &Value,
    with_aggs: bool,
) -> Value {
    let mut composite = json!({"sources": transform_sources(job), "size": size.clamp(1, 10_000)});
    if let Some(after) = after_key {
        composite["after"] = after.clone();
    }
    let mut agg = json!({ "composite": composite });
    if with_aggs {
        agg["aggs"] = Value::Object(transform_aggs(job));
    }
    json!({
        "size": 0,
        "track_total_hits": false,
        "query": query,
        "aggs": { job.id.clone(): agg },
    })
}

/// Turns one composite bucket of a transform into the identifier and source of its document.
///
/// # Errors
///
/// Returns the text of the plugin for an aggregation whose result a transform cannot store.
pub fn transform_bucket_to_doc(
    job: &TransformJob,
    bucket: &Value,
) -> Result<(String, Value), String> {
    let key = bucket.get("key").cloned().unwrap_or(Value::Null);
    let doc_count = bucket.get("doc_count").and_then(Value::as_u64).unwrap_or(0);
    let mut doc = Map::new();
    doc.insert("transform._id".to_owned(), json!(job.id));
    doc.insert("_doc_count".to_owned(), json!(doc_count));
    doc.insert("transform._doc_count".to_owned(), json!(doc_count));
    let mut parts = Vec::new();
    for group in &job.groups {
        let raw = key
            .get(group.target_field())
            .cloned()
            .unwrap_or(Value::Null);
        let histogram = matches!(group, TransformGroup::Histogram { .. });
        parts.push(key_text(&raw, histogram));
        doc.insert(group.target_field().to_owned(), raw);
    }
    for (name, spec) in transform_aggs(job) {
        let kind = spec
            .as_object()
            .and_then(|map| {
                map.keys()
                    .find(|key| !matches!(key.as_str(), "aggs" | "aggregations" | "meta"))
            })
            .cloned()
            .unwrap_or_default();
        let result = bucket.get(&name).cloned().unwrap_or(Value::Null);
        let stored = match kind.as_str() {
            "value_count" => result
                .get("value")
                .and_then(Value::as_f64)
                .map_or(Value::Null, |count| json!(count as u64)),
            "sum" | "min" | "max" | "avg" => {
                float_value(result.get("value").unwrap_or(&Value::Null))
            }
            "percentiles" => result.get("values").cloned().unwrap_or(Value::Null),
            "scripted_metric" => result.get("value").cloned().unwrap_or(Value::Null),
            other => {
                return Err(format!(
                    "Found aggregation [{name}] of type [{other}] in composite result that is not currently supported"
                ));
            }
        };
        doc.insert(name, stored);
    }
    let id = hash_to_fixed_size(&format!("{}#{}", job.id, parts.join(":")));
    Ok((id, Value::Object(doc)))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn document_id_matches_the_plugin() {
        assert_eq!(
            hash_to_fixed_size("tmp_fix_rollup_job#1704067200000#a#2.0"),
            "BK3Fyz_FmIEOp_nXKnTYuw"
        );
        assert_eq!(
            hash_to_fixed_size("tmp_fix_rollup_job#1704070800000#b#4.0"),
            "XhN9PC0oq_DTiod2rrX0Kg"
        );
    }

    #[test]
    fn doubles_print_like_java() {
        assert_eq!(java_double(2.0), "2.0");
        assert_eq!(java_double(0.1), "0.1");
        assert_eq!(java_double(-3.5), "-3.5");
        assert_eq!(java_double(1.0e7), "1.0E7");
        assert_eq!(java_double(1.5e-5), "1.5E-5");
    }
}
