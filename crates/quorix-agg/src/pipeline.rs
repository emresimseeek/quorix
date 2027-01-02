//! Non-script sibling & parent pipeline aggregations with `buckets_path` parsing and topological
//! post-reduce execution.
//!
//! Supports all 12 pipeline aggregations:
//! - **Sibling (7):** `avg_bucket`, `sum_bucket`, `min_bucket`, `max_bucket`, `stats_bucket`,
//!   `extended_stats_bucket`, `percentiles_bucket`.
//! - **Parent (5):** `bucket_sort`, `cumulative_sum`, `derivative`, `serial_diff`, `moving_fn`
//!   (built-in window functions only; custom Painless scripts are rejected with
//!   [`QuorixError::AggregationExecution`]).

use std::cmp::Ordering;
use std::collections::BTreeMap;

use quorix_common::{QuorixError, QuorixResult};

use crate::ast::{
    AggKind, AggResult, AggSpec, AggTree, AsString, AutoDateHistogramResult, BucketKey,
    BucketSortSpec, CumulativeSumSpec, DateHistogramResult, DateRangeResult, DerivativeSpec,
    DerivativeUnit, ExtendedStatsResult, GapPolicy, HistogramResult, IpRangeResult, MetricResult,
    MovingFnBuiltin, MovingFnSpec, PercentileBucket, PercentilesResult, PipelineAggSpec,
    PipelineResult, RangeResult, SerialDiffSpec, StdDeviationBounds, TermsOrderCriterion,
    TermsOrderDir, TermsOrderKey, TermsResult, format_optional_value, format_percentile_key,
};
use crate::metrics::WelfordState;

fn agg_exec_err(reason: impl Into<String>) -> QuorixError {
    QuorixError::AggregationExecution {
        reason: reason.into(),
    }
}

/// Returns `true` if `tree` contains at least one non-pipeline aggregation.
#[must_use]
pub fn has_non_pipeline_aggs(tree: &AggTree) -> bool {
    tree.iter()
        .any(|(_, spec)| !matches!(spec.kind, AggKind::Pipeline(_)))
}

/// Returns a copy of `tree` with all [`AggKind::Pipeline`] entries removed recursively.
///
/// Bucket aggregations call this before running per-bucket segment scans so pipeline aggregations
/// are never executed against a single bucket's document slice.
#[must_use]
pub fn strip_pipeline_sub_aggs(tree: &AggTree) -> AggTree {
    let mut out = AggTree::new();
    for (name, spec) in tree.iter() {
        if !matches!(spec.kind, AggKind::Pipeline(_)) {
            let sub_aggs = if spec.sub_aggs.is_empty() {
                AggTree::new()
            } else {
                strip_pipeline_sub_aggs(&spec.sub_aggs)
            };
            out.insert(
                name.clone(),
                AggSpec {
                    kind: spec.kind.clone(),
                    sub_aggs,
                    value_sources: spec.value_sources.clone(),
                    meta: None,
                },
            );
        }
    }
    out
}

// ================================================================================================
// `buckets_path` Parser
// ================================================================================================

/// Parsed segment of an OpenSearch `buckets_path` expression.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum BucketsPathSegment {
    /// Bucket document count (`_count`).
    Count,
    /// Bucket numeric key (`_key`).
    Key,
    /// Named aggregation with optional dotted/bracketed sub-metric path
    /// (e.g. `("stats", ["avg"])`, `("pcts", ["50.0"])`, `("ext", ["std_deviation_bounds", "upper"])`).
    Agg {
        /// Aggregation name at this nesting level.
        name: String,
        /// Optional sub-metric selectors following `.` or `[...]`.
        sub_path: Vec<String>,
    },
}

/// Parsed OpenSearch `buckets_path` (e.g. `agg>sub_agg.metric`, `stats.avg`, `pcts[50.0]`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BucketsPath {
    /// Raw original string for diagnostics.
    pub raw: String,
    /// Non-empty sequence of `>`-separated path segments.
    pub segments: Vec<BucketsPathSegment>,
}

impl BucketsPath {
    /// Returns the name of the root aggregation referenced by this path, if it is not `_count`
    /// or `_key`.
    #[must_use]
    pub fn root_agg_name(&self) -> Option<&str> {
        match self.segments.first()? {
            BucketsPathSegment::Agg { name, .. } => Some(name.as_str()),
            BucketsPathSegment::Count | BucketsPathSegment::Key => None,
        }
    }
}

/// Parses an OpenSearch `buckets_path` string into a [`BucketsPath`].
pub fn parse_buckets_path(raw: &str) -> QuorixResult<BucketsPath> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return Err(agg_exec_err("buckets_path must not be empty"));
    }

    let mut segments = Vec::new();
    for part in trimmed.split('>') {
        let seg = part.trim();
        if seg.is_empty() {
            return Err(agg_exec_err(format!(
                "Invalid buckets_path [{raw}]: empty segment"
            )));
        }
        segments.push(parse_single_segment(seg, raw)?);
    }

    // `_count` and `_key` are only valid as the terminal segment.
    for seg in &segments[..segments.len() - 1] {
        if matches!(seg, BucketsPathSegment::Count | BucketsPathSegment::Key) {
            return Err(agg_exec_err(format!(
                "Invalid buckets_path [{raw}]: `_count`/`_key` can only appear at the end"
            )));
        }
    }

    Ok(BucketsPath {
        raw: trimmed.to_owned(),
        segments,
    })
}

fn parse_single_segment(seg: &str, full_raw: &str) -> QuorixResult<BucketsPathSegment> {
    if seg == "_count" {
        return Ok(BucketsPathSegment::Count);
    }
    if seg == "_key" {
        return Ok(BucketsPathSegment::Key);
    }

    let mut chars = seg.char_indices().peekable();
    let name_end = loop {
        match chars.peek() {
            Some(&(idx, '.' | '[')) => break idx,
            Some(&(_, ']')) => {
                return Err(agg_exec_err(format!(
                    "Invalid buckets_path [{full_raw}]: unexpected `]`"
                )));
            }
            Some(_) => {
                chars.next();
            }
            None => break seg.len(),
        }
    };

    let name = seg[..name_end].trim();
    if name.is_empty() {
        return Err(agg_exec_err(format!(
            "Invalid buckets_path [{full_raw}]: missing aggregation name in [{seg}]"
        )));
    }

    let mut sub_path = Vec::new();
    let mut rest = &seg[name_end..];
    while !rest.is_empty() {
        if let Some(after_dot) = rest.strip_prefix('.') {
            if after_dot.is_empty() {
                return Err(agg_exec_err(format!(
                    "Invalid buckets_path [{full_raw}]: trailing `.`"
                )));
            }
            // Handle numeric percentile keys like `pcts.50.0` or `pcts.99.5` as a single selector
            // when the remainder after `.` starts with a digit and has no `[` or further non-numeric segments.
            if after_dot.as_bytes()[0].is_ascii_digit()
                && !after_dot.contains('[')
                && after_dot.bytes().all(|b| b.is_ascii_digit() || b == b'.')
            {
                sub_path.push(after_dot.to_owned());
                break;
            }
            let next_delim = after_dot.find(['.', '[']).unwrap_or(after_dot.len());
            let token = after_dot[..next_delim].trim();
            if token.is_empty() {
                return Err(agg_exec_err(format!(
                    "Invalid buckets_path [{full_raw}]: empty sub-metric name"
                )));
            }
            sub_path.push(token.to_owned());
            rest = &after_dot[next_delim..];
        } else if let Some(after_open) = rest.strip_prefix('[') {
            let Some(close_idx) = after_open.find(']') else {
                return Err(agg_exec_err(format!(
                    "Invalid buckets_path [{full_raw}]: unclosed `[`"
                )));
            };
            let token = after_open[..close_idx].trim();
            if token.is_empty() {
                return Err(agg_exec_err(format!(
                    "Invalid buckets_path [{full_raw}]: empty bracket selector `[]`"
                )));
            }
            sub_path.push(token.to_owned());
            rest = &after_open[close_idx + 1..];
        } else {
            return Err(agg_exec_err(format!(
                "Invalid buckets_path [{full_raw}]: unexpected syntax near [{rest}]"
            )));
        }
    }

    Ok(BucketsPathSegment::Agg {
        name: name.to_owned(),
        sub_path,
    })
}

// ================================================================================================
// Uniform Bucket View & Interval Metadata
// ================================================================================================

struct BucketView<'a> {
    sub_aggs: &'a mut BTreeMap<String, AggResult>,
}

fn bucket_views(result: &mut AggResult) -> Option<Vec<BucketView<'_>>> {
    match result {
        AggResult::Terms(TermsResult { buckets, .. }) => Some(
            buckets
                .iter_mut()
                .map(|b| BucketView {
                    sub_aggs: &mut b.sub_aggs,
                })
                .collect(),
        ),
        AggResult::Histogram(HistogramResult::Unkeyed { buckets }) => Some(
            buckets
                .iter_mut()
                .map(|b| BucketView {
                    sub_aggs: &mut b.sub_aggs,
                })
                .collect(),
        ),
        AggResult::Histogram(HistogramResult::Keyed { buckets }) => Some(
            buckets
                .values_mut()
                .map(|b| BucketView {
                    sub_aggs: &mut b.sub_aggs,
                })
                .collect(),
        ),
        AggResult::DateHistogram(DateHistogramResult::Unkeyed { buckets }) => Some(
            buckets
                .iter_mut()
                .map(|b| BucketView {
                    sub_aggs: &mut b.sub_aggs,
                })
                .collect(),
        ),
        AggResult::DateHistogram(DateHistogramResult::Keyed { buckets }) => Some(
            buckets
                .values_mut()
                .map(|b| BucketView {
                    sub_aggs: &mut b.sub_aggs,
                })
                .collect(),
        ),
        AggResult::AutoDateHistogram(AutoDateHistogramResult { buckets, .. }) => Some(
            buckets
                .iter_mut()
                .map(|b| BucketView {
                    sub_aggs: &mut b.sub_aggs,
                })
                .collect(),
        ),
        AggResult::Range(RangeResult::Unkeyed { buckets }) => Some(
            buckets
                .iter_mut()
                .map(|b| BucketView {
                    sub_aggs: &mut b.sub_aggs,
                })
                .collect(),
        ),
        AggResult::Range(RangeResult::Keyed { buckets }) => Some(
            buckets
                .values_mut()
                .map(|b| BucketView {
                    sub_aggs: &mut b.sub_aggs,
                })
                .collect(),
        ),
        AggResult::DateRange(DateRangeResult::Unkeyed { buckets }) => Some(
            buckets
                .iter_mut()
                .map(|b| BucketView {
                    sub_aggs: &mut b.sub_aggs,
                })
                .collect(),
        ),
        AggResult::DateRange(DateRangeResult::Keyed { buckets }) => Some(
            buckets
                .values_mut()
                .map(|b| BucketView {
                    sub_aggs: &mut b.sub_aggs,
                })
                .collect(),
        ),
        AggResult::IpRange(IpRangeResult::Unkeyed { buckets }) => Some(
            buckets
                .iter_mut()
                .map(|b| BucketView {
                    sub_aggs: &mut b.sub_aggs,
                })
                .collect(),
        ),
        AggResult::IpRange(IpRangeResult::Keyed { buckets }) => Some(
            buckets
                .values_mut()
                .map(|b| BucketView {
                    sub_aggs: &mut b.sub_aggs,
                })
                .collect(),
        ),
        AggResult::MultiTerms(res) => Some(
            res.buckets
                .iter_mut()
                .map(|b| BucketView {
                    sub_aggs: &mut b.sub_aggs,
                })
                .collect(),
        ),
        AggResult::RareTerms(res) => Some(
            res.buckets
                .iter_mut()
                .map(|b| BucketView {
                    sub_aggs: &mut b.sub_aggs,
                })
                .collect(),
        ),
        AggResult::SignificantTerms(res) | AggResult::SignificantText(res) => Some(
            res.buckets
                .iter_mut()
                .map(|b| BucketView {
                    sub_aggs: &mut b.sub_aggs,
                })
                .collect(),
        ),
        AggResult::AdjacencyMatrix(res) => Some(
            res.buckets
                .iter_mut()
                .map(|b| BucketView {
                    sub_aggs: &mut b.sub_aggs,
                })
                .collect(),
        ),
        AggResult::Composite(res) => Some(
            res.buckets
                .iter_mut()
                .map(|b| BucketView {
                    sub_aggs: &mut b.sub_aggs,
                })
                .collect(),
        ),
        AggResult::Filter(res)
        | AggResult::Missing(res)
        | AggResult::Global(res)
        | AggResult::Sampler(res)
        | AggResult::DiversifiedSampler(res)
        | AggResult::Nested(res)
        | AggResult::ReverseNested(res)
        | AggResult::Children(res)
        | AggResult::Parent(res) => Some(vec![BucketView {
            sub_aggs: &mut res.sub_aggs,
        }]),
        AggResult::Filters(crate::ast::FiltersResult::Keyed { buckets }) => Some(
            buckets
                .values_mut()
                .map(|b| BucketView {
                    sub_aggs: &mut b.sub_aggs,
                })
                .collect(),
        ),
        AggResult::Filters(crate::ast::FiltersResult::Anonymous { buckets }) => Some(
            buckets
                .iter_mut()
                .map(|b| BucketView {
                    sub_aggs: &mut b.sub_aggs,
                })
                .collect(),
        ),
        AggResult::GeoDistance(crate::ast::GeoDistanceResult::Unkeyed { buckets }) => Some(
            buckets
                .iter_mut()
                .map(|b| BucketView {
                    sub_aggs: &mut b.sub_aggs,
                })
                .collect(),
        ),
        AggResult::GeoDistance(crate::ast::GeoDistanceResult::Keyed { buckets }) => Some(
            buckets
                .values_mut()
                .map(|b| BucketView {
                    sub_aggs: &mut b.sub_aggs,
                })
                .collect(),
        ),
        AggResult::GeohashGrid(res) | AggResult::GeotileGrid(res) | AggResult::GeohexGrid(res) => {
            Some(
                res.buckets
                    .iter_mut()
                    .map(|b| BucketView {
                        sub_aggs: &mut b.sub_aggs,
                    })
                    .collect(),
            )
        }
        AggResult::Metric(_) | AggResult::Pipeline(_) | AggResult::ScriptedMetric(_) => None,
    }
}

struct ConstBucketView<'a> {
    key: BucketKey,
    doc_count: u64,
    sub_aggs: &'a BTreeMap<String, AggResult>,
}

/// Sub-aggregations of every bucket of a bucket aggregation, `None` for other results.
pub(crate) fn const_bucket_views_of(
    result: &AggResult,
) -> Option<Vec<&BTreeMap<String, AggResult>>> {
    const_bucket_views(result).map(|views| views.into_iter().map(|b| b.sub_aggs).collect())
}

/// Count and sub-aggregations of a single-bucket result, `None` for other results.
pub(crate) fn single_bucket_of(result: &AggResult) -> Option<(u64, &BTreeMap<String, AggResult>)> {
    match result {
        AggResult::Filter(res)
        | AggResult::Missing(res)
        | AggResult::Global(res)
        | AggResult::Sampler(res)
        | AggResult::DiversifiedSampler(res)
        | AggResult::Nested(res)
        | AggResult::ReverseNested(res)
        | AggResult::Children(res)
        | AggResult::Parent(res) => Some((res.doc_count, &res.sub_aggs)),
        _ => None,
    }
}

fn const_bucket_views(result: &AggResult) -> Option<Vec<ConstBucketView<'_>>> {
    match result {
        AggResult::Terms(TermsResult { buckets, .. }) => Some(
            buckets
                .iter()
                .map(|b| ConstBucketView {
                    key: b.key.clone(),
                    doc_count: b.doc_count,
                    sub_aggs: &b.sub_aggs,
                })
                .collect(),
        ),
        AggResult::Histogram(HistogramResult::Unkeyed { buckets }) => Some(
            buckets
                .iter()
                .map(|b| ConstBucketView {
                    key: BucketKey::Float(b.key),
                    doc_count: b.doc_count,
                    sub_aggs: &b.sub_aggs,
                })
                .collect(),
        ),
        AggResult::Histogram(HistogramResult::Keyed { buckets }) => Some(
            buckets
                .values()
                .map(|b| ConstBucketView {
                    key: BucketKey::Float(b.key),
                    doc_count: b.doc_count,
                    sub_aggs: &b.sub_aggs,
                })
                .collect(),
        ),
        AggResult::DateHistogram(DateHistogramResult::Unkeyed { buckets }) => Some(
            buckets
                .iter()
                .map(|b| ConstBucketView {
                    key: BucketKey::Integer(b.key),
                    doc_count: b.doc_count,
                    sub_aggs: &b.sub_aggs,
                })
                .collect(),
        ),
        AggResult::DateHistogram(DateHistogramResult::Keyed { buckets }) => Some(
            buckets
                .values()
                .map(|b| ConstBucketView {
                    key: BucketKey::Integer(b.key),
                    doc_count: b.doc_count,
                    sub_aggs: &b.sub_aggs,
                })
                .collect(),
        ),
        AggResult::AutoDateHistogram(AutoDateHistogramResult { buckets, .. }) => Some(
            buckets
                .iter()
                .map(|b| ConstBucketView {
                    key: BucketKey::Integer(b.key),
                    doc_count: b.doc_count,
                    sub_aggs: &b.sub_aggs,
                })
                .collect(),
        ),
        AggResult::Range(RangeResult::Unkeyed { buckets }) => Some(
            buckets
                .iter()
                .map(|b| ConstBucketView {
                    key: BucketKey::String(b.key.clone().unwrap_or_default()),
                    doc_count: b.doc_count,
                    sub_aggs: &b.sub_aggs,
                })
                .collect(),
        ),
        AggResult::Range(RangeResult::Keyed { buckets }) => Some(
            buckets
                .iter()
                .map(|(k, b)| ConstBucketView {
                    key: BucketKey::String(k.clone()),
                    doc_count: b.doc_count,
                    sub_aggs: &b.sub_aggs,
                })
                .collect(),
        ),
        AggResult::DateRange(DateRangeResult::Unkeyed { buckets }) => Some(
            buckets
                .iter()
                .map(|b| ConstBucketView {
                    key: BucketKey::String(b.key.clone().unwrap_or_default()),
                    doc_count: b.doc_count,
                    sub_aggs: &b.sub_aggs,
                })
                .collect(),
        ),
        AggResult::DateRange(DateRangeResult::Keyed { buckets }) => Some(
            buckets
                .iter()
                .map(|(k, b)| ConstBucketView {
                    key: BucketKey::String(k.clone()),
                    doc_count: b.doc_count,
                    sub_aggs: &b.sub_aggs,
                })
                .collect(),
        ),
        AggResult::IpRange(IpRangeResult::Unkeyed { buckets }) => Some(
            buckets
                .iter()
                .map(|b| ConstBucketView {
                    key: BucketKey::String(b.key.clone().unwrap_or_default()),
                    doc_count: b.doc_count,
                    sub_aggs: &b.sub_aggs,
                })
                .collect(),
        ),
        AggResult::IpRange(IpRangeResult::Keyed { buckets }) => Some(
            buckets
                .iter()
                .map(|(k, b)| ConstBucketView {
                    key: BucketKey::String(k.clone()),
                    doc_count: b.doc_count,
                    sub_aggs: &b.sub_aggs,
                })
                .collect(),
        ),
        AggResult::MultiTerms(res) => Some(
            res.buckets
                .iter()
                .map(|b| ConstBucketView {
                    key: BucketKey::String(b.key_as_string.clone()),
                    doc_count: b.doc_count,
                    sub_aggs: &b.sub_aggs,
                })
                .collect(),
        ),
        AggResult::RareTerms(res) => Some(
            res.buckets
                .iter()
                .map(|b| ConstBucketView {
                    key: b.key.clone(),
                    doc_count: b.doc_count,
                    sub_aggs: &b.sub_aggs,
                })
                .collect(),
        ),
        AggResult::SignificantTerms(res) | AggResult::SignificantText(res) => Some(
            res.buckets
                .iter()
                .map(|b| ConstBucketView {
                    key: b.key.clone(),
                    doc_count: b.doc_count,
                    sub_aggs: &b.sub_aggs,
                })
                .collect(),
        ),
        AggResult::AdjacencyMatrix(res) => Some(
            res.buckets
                .iter()
                .map(|b| ConstBucketView {
                    key: b.key.clone(),
                    doc_count: b.doc_count,
                    sub_aggs: &b.sub_aggs,
                })
                .collect(),
        ),
        AggResult::Composite(res) => Some(
            res.buckets
                .iter()
                .map(|b| ConstBucketView {
                    key: BucketKey::String(
                        b.key
                            .iter()
                            .map(|(k, v)| format!("{k}={v:?}"))
                            .collect::<Vec<_>>()
                            .join(","),
                    ),
                    doc_count: b.doc_count,
                    sub_aggs: &b.sub_aggs,
                })
                .collect(),
        ),
        AggResult::Filter(res)
        | AggResult::Missing(res)
        | AggResult::Global(res)
        | AggResult::Sampler(res)
        | AggResult::DiversifiedSampler(res)
        | AggResult::Nested(res)
        | AggResult::ReverseNested(res)
        | AggResult::Children(res)
        | AggResult::Parent(res) => Some(vec![ConstBucketView {
            key: BucketKey::String(String::new()),
            doc_count: res.doc_count,
            sub_aggs: &res.sub_aggs,
        }]),
        AggResult::Filters(crate::ast::FiltersResult::Keyed { buckets }) => Some(
            buckets
                .iter()
                .map(|(k, b)| ConstBucketView {
                    key: BucketKey::String(k.clone()),
                    doc_count: b.doc_count,
                    sub_aggs: &b.sub_aggs,
                })
                .collect(),
        ),
        AggResult::Filters(crate::ast::FiltersResult::Anonymous { buckets }) => Some(
            buckets
                .iter()
                .enumerate()
                .map(|(i, b)| ConstBucketView {
                    key: BucketKey::Integer(i as i64),
                    doc_count: b.doc_count,
                    sub_aggs: &b.sub_aggs,
                })
                .collect(),
        ),
        AggResult::GeoDistance(crate::ast::GeoDistanceResult::Unkeyed { buckets }) => Some(
            buckets
                .iter()
                .map(|b| ConstBucketView {
                    key: BucketKey::String(b.key.clone()),
                    doc_count: b.doc_count,
                    sub_aggs: &b.sub_aggs,
                })
                .collect(),
        ),
        AggResult::GeoDistance(crate::ast::GeoDistanceResult::Keyed { buckets }) => Some(
            buckets
                .iter()
                .map(|(k, b)| ConstBucketView {
                    key: BucketKey::String(k.clone()),
                    doc_count: b.doc_count,
                    sub_aggs: &b.sub_aggs,
                })
                .collect(),
        ),
        AggResult::GeohashGrid(res) | AggResult::GeotileGrid(res) | AggResult::GeohexGrid(res) => {
            Some(
                res.buckets
                    .iter()
                    .map(|b| ConstBucketView {
                        key: BucketKey::String(b.key.clone()),
                        doc_count: b.doc_count,
                        sub_aggs: &b.sub_aggs,
                    })
                    .collect(),
            )
        }
        AggResult::Metric(_) | AggResult::Pipeline(_) | AggResult::ScriptedMetric(_) => None,
    }
}

#[derive(Debug, Clone, Copy)]
enum ParentInterval {
    Numeric(f64),
    Millis(f64),
}

fn parent_interval_for(spec: &AggSpec, result: &AggResult) -> Option<ParentInterval> {
    match (&spec.kind, result) {
        (AggKind::Histogram(h), _) => Some(ParentInterval::Numeric(h.interval)),
        (AggKind::DateHistogram(dh), _) => {
            if let Some(fixed) = dh.fixed_interval {
                Some(ParentInterval::Millis(fixed.millis as f64))
            } else {
                dh.calendar_interval
                    .map(|c| ParentInterval::Millis(c.approx_millis() as f64))
            }
        }
        (AggKind::AutoDateHistogram(_), AggResult::AutoDateHistogram(res)) => {
            if let Some(fixed) = crate::ast::FixedInterval::parse(&res.interval) {
                Some(ParentInterval::Millis(fixed.millis as f64))
            } else {
                crate::ast::CalendarInterval::parse(&res.interval)
                    .map(|c| ParentInterval::Millis(c.approx_millis() as f64))
            }
        }
        _ => None,
    }
}

// ================================================================================================
// Numeric Extraction Helpers
// ================================================================================================

fn bucket_key_as_f64(key: &BucketKey) -> QuorixResult<f64> {
    match key {
        BucketKey::Integer(v) => Ok(*v as f64),
        BucketKey::Unsigned(v) => Ok(*v as f64),
        BucketKey::Float(v) => Ok(*v),
        BucketKey::Bool(v) => Ok(f64::from(u8::from(*v))),
        BucketKey::String(_) => Err(crate::path_errors::class_error("String", "_key")),
    }
}

fn extract_percentiles_value(pct: &PercentilesResult, selector: &str) -> QuorixResult<Option<f64>> {
    let normalized = selector.parse::<f64>().ok().map(format_percentile_key);
    match pct {
        PercentilesResult::Keyed { values, .. } => {
            if let Some(v) = values.get(selector) {
                return Ok(*v);
            }
            if let Some(ref norm) = normalized
                && let Some(v) = values.get(norm)
            {
                return Ok(*v);
            }
            Err(agg_exec_err(format!(
                "percentile key [{selector}] not found in percentiles result"
            )))
        }
        PercentilesResult::Unkeyed { values } => {
            let target = selector.parse::<f64>().map_err(|_| {
                agg_exec_err(format!("invalid numeric percentile key [{selector}]"))
            })?;
            for entry in values {
                if (entry.key - target).abs() < 1e-12 {
                    return Ok(entry.value);
                }
            }
            Err(agg_exec_err(format!(
                "percentile key [{selector}] not found in percentiles result"
            )))
        }
    }
}

fn extract_metric_value(
    result: &AggResult,
    sub_path: &[String],
    path_raw: &str,
) -> QuorixResult<Option<f64>> {
    match result {
        AggResult::Metric(metric) => match metric {
            MetricResult::Single { value, .. } => {
                if sub_path.is_empty() || (sub_path.len() == 1 && sub_path[0] == "value") {
                    Ok(*value)
                } else {
                    Err(agg_exec_err(format!(
                        "invalid sub-path {:?} for single-value metric in [{path_raw}]",
                        sub_path
                    )))
                }
            }
            MetricResult::ValueCount { value } | MetricResult::Cardinality { value } => {
                if sub_path.is_empty() || (sub_path.len() == 1 && sub_path[0] == "value") {
                    Ok(Some(*value as f64))
                } else {
                    Err(agg_exec_err(format!(
                        "invalid sub-path {:?} for count metric in [{path_raw}]",
                        sub_path
                    )))
                }
            }
            MetricResult::Stats {
                count,
                min,
                max,
                avg,
                sum,
                ..
            } => match sub_path {
                [k] if k == "count" => Ok(Some(*count as f64)),
                [k] if k == "min" => Ok(*min),
                [k] if k == "max" => Ok(*max),
                [k] if k == "avg" => Ok(*avg),
                [k] if k == "sum" => Ok(Some(*sum)),
                _ => Err(agg_exec_err(format!(
                    "buckets_path [{path_raw}] must select a numeric property of [stats] (count, min, max, avg, sum)"
                ))),
            },
            MetricResult::ExtendedStats(ext) => {
                extract_extended_stats_prop(ext, sub_path, path_raw)
            }
            MetricResult::Percentiles(pct) => {
                if sub_path.len() != 1 {
                    return Err(agg_exec_err(format!(
                        "buckets_path [{path_raw}] must select a percentile key (e.g. `.50.0` or `[50.0]`)"
                    )));
                }
                extract_percentiles_value(pct, &sub_path[0])
            }
            MetricResult::GeoCentroid(gc) => match sub_path {
                [prop] if prop == "count" => Ok(Some(gc.count as f64)),
                [prop] if prop == "location.lat" => Ok(gc.location.map(|l| l.lat)),
                [prop] if prop == "location.lon" => Ok(gc.location.map(|l| l.lon)),
                _ => Err(agg_exec_err(format!(
                    "unsupported sub-path {:?} for geo_centroid in [{path_raw}]",
                    sub_path
                ))),
            },
            MetricResult::TopHits(_)
            | MetricResult::TopMetrics(_)
            | MetricResult::GeoBounds(_)
            | MetricResult::MatrixStats(_)
            | MetricResult::VariableWidthHistogram(_) => Err(agg_exec_err(format!(
                "buckets_path [{path_raw}] cannot extract a scalar metric from this aggregation type"
            ))),
        },
        AggResult::Pipeline(pipe) => match pipe {
            PipelineResult::Value { value, .. } | PipelineResult::ValueWithKeys { value, .. } => {
                if sub_path.is_empty() || (sub_path.len() == 1 && sub_path[0] == "value") {
                    Ok(*value)
                } else {
                    Err(agg_exec_err(format!(
                        "invalid sub-path {:?} for pipeline metric in [{path_raw}]",
                        sub_path
                    )))
                }
            }
            PipelineResult::Derivative {
                value,
                normalized_value,
                ..
            }
            | PipelineResult::DerivativeNormalized {
                value,
                normalized_value,
                ..
            } => match sub_path {
                [] => Ok(*value),
                [k] if k == "value" => Ok(*value),
                [k] if k == "normalized_value" => Ok(*normalized_value),
                _ => Err(agg_exec_err(format!(
                    "invalid sub-path {:?} for derivative in [{path_raw}]",
                    sub_path
                ))),
            },
            PipelineResult::Stats {
                count,
                min,
                max,
                avg,
                sum,
                ..
            } => match sub_path {
                [k] if k == "count" => Ok(Some(*count as f64)),
                [k] if k == "min" => Ok(*min),
                [k] if k == "max" => Ok(*max),
                [k] if k == "avg" => Ok(*avg),
                [k] if k == "sum" => Ok(Some(*sum)),
                _ => Err(agg_exec_err(format!(
                    "buckets_path [{path_raw}] must select a numeric property of [stats_bucket]"
                ))),
            },
            PipelineResult::ExtendedStats(ext) => {
                extract_extended_stats_prop(ext, sub_path, path_raw)
            }
            PipelineResult::Percentiles(pct) => {
                if sub_path.len() != 1 {
                    return Err(agg_exec_err(format!(
                        "buckets_path [{path_raw}] must select a percentile key"
                    )));
                }
                extract_percentiles_value(pct, &sub_path[0])
            }
        },
        _ => Err(agg_exec_err(format!(
            "buckets_path [{path_raw}] points to a bucket aggregation instead of a metric"
        ))),
    }
}

fn extract_extended_stats_prop(
    ext: &ExtendedStatsResult,
    sub_path: &[String],
    path_raw: &str,
) -> QuorixResult<Option<f64>> {
    match sub_path {
        [k] if k == "count" => Ok(Some(ext.count as f64)),
        [k] if k == "min" => Ok(ext.min),
        [k] if k == "max" => Ok(ext.max),
        [k] if k == "avg" => Ok(ext.avg),
        [k] if k == "sum" => Ok(Some(ext.sum)),
        [k] if k == "sum_of_squares" => Ok(ext.sum_of_squares),
        [k] if k == "variance" => Ok(ext.variance),
        [k] if k == "variance_population" => Ok(ext.variance_population),
        [k] if k == "variance_sampling" => Ok(ext.variance_sampling),
        [k] if k == "std_deviation" => Ok(ext.std_deviation),
        [k] if k == "std_deviation_population" => Ok(ext.std_deviation_population),
        [k] if k == "std_deviation_sampling" => Ok(ext.std_deviation_sampling),
        [a, b] if a == "std_deviation_bounds" => match b.as_str() {
            "upper" => Ok(ext.std_deviation_bounds.upper),
            "lower" => Ok(ext.std_deviation_bounds.lower),
            "upper_population" => Ok(ext.std_deviation_bounds.upper_population),
            "lower_population" => Ok(ext.std_deviation_bounds.lower_population),
            "upper_sampling" => Ok(ext.std_deviation_bounds.upper_sampling),
            "lower_sampling" => Ok(ext.std_deviation_bounds.lower_sampling),
            _ => Err(agg_exec_err(format!(
                "unknown std_deviation_bounds property [{b}] in [{path_raw}]"
            ))),
        },
        _ => Err(agg_exec_err(format!(
            "buckets_path [{path_raw}] must select a numeric property of [extended_stats]"
        ))),
    }
}

fn resolve_bucket_metric_value(
    bucket: &ConstBucketView<'_>,
    segments: &[BucketsPathSegment],
    path_raw: &str,
) -> QuorixResult<Option<f64>> {
    match segments {
        [BucketsPathSegment::Count] => Ok(Some(bucket.doc_count as f64)),
        [BucketsPathSegment::Key] => bucket_key_as_f64(&bucket.key).map(Some),
        [BucketsPathSegment::Agg { name, sub_path }] => {
            let Some(res) = bucket.sub_aggs.get(name) else {
                // Missing sub-agg inside a bucket (e.g. derivative/serial_diff on bucket 0) is a gap.
                return Ok(None);
            };
            extract_metric_value(res, sub_path, path_raw)
        }
        // `agg['key']>metric`: the bucket of `agg` with that key, then the metric inside it.
        [BucketsPathSegment::Agg { name, sub_path }, rest @ ..]
            if sub_path.len() == 1 && !rest.is_empty() =>
        {
            let Some(res) = bucket.sub_aggs.get(name) else {
                return Ok(None);
            };
            let Some(views) = const_bucket_views(res) else {
                return Err(agg_exec_err(format!(
                    "buckets_path [{path_raw}] requires [{name}] to be a bucket aggregation"
                )));
            };
            let Some(wanted) = quoted_bucket_key(&sub_path[0]) else {
                return Ok(None);
            };
            match views.iter().find(|b| bucket_key_matches(&b.key, wanted)) {
                Some(selected) => resolve_bucket_metric_value(selected, rest, path_raw),
                None => Ok(None),
            }
        }
        _ => Err(agg_exec_err(format!(
            "buckets_path [{path_raw}] exceeds parent bucket depth"
        ))),
    }
}

/// The key of a `agg['key']` selector; only single quotes select a bucket by key.
fn quoted_bucket_key(key: &str) -> Option<&str> {
    key.trim()
        .strip_prefix('\'')
        .and_then(|rest| rest.strip_suffix('\''))
}

/// Whether the bucket key written as text is `wanted`, comparing the key as its string form.
fn bucket_key_matches(key: &BucketKey, wanted: &str) -> bool {
    match key {
        // Java prints a whole double with one decimal.
        BucketKey::Float(v) if v.is_finite() && v.fract() == 0.0 && v.abs() < 1e7 => {
            format!("{v:.1}") == wanted
        }
        other => other.as_filter_string() == wanted,
    }
}

/// Validates that a `buckets_path` resolves to an existing aggregation/metric in the `AggTree`
/// schema (so missing targets fail closed with `AggregationExecution` even when there are 0 docs).
fn validate_path_against_tree(
    tree: &AggTree,
    segments: &[BucketsPathSegment],
    path_raw: &str,
    allow_self_bucket_props: bool,
) -> QuorixResult<()> {
    let Some(first) = segments.first() else {
        return Err(agg_exec_err(format!("empty buckets_path [{path_raw}]")));
    };
    match first {
        BucketsPathSegment::Count | BucketsPathSegment::Key => {
            if !allow_self_bucket_props || segments.len() != 1 {
                return Err(agg_exec_err(format!(
                    "Invalid buckets_path [{path_raw}]: `{first:?}` requires a parent bucket aggregation"
                )));
            }
            Ok(())
        }
        BucketsPathSegment::Agg { name, sub_path } => {
            let Some(spec) = tree.get(name) else {
                return Err(QuorixError::ActionRequestValidation {
                    reason: format!(
                        "Validation Failed: 1: No aggregation found for path [{path_raw}];"
                    ),
                });
            };
            if segments.len() == 1 {
                if !matches!(spec.kind, AggKind::Metric(_) | AggKind::Pipeline(_)) {
                    return Err(agg_exec_err(format!(
                        "buckets_path [{path_raw}] targets bucket aggregation [{name}] instead of a metric"
                    )));
                }
                if let AggKind::Pipeline(p) = &spec.kind
                    && matches!(p, PipelineAggSpec::BucketSort(_))
                {
                    return Err(agg_exec_err(format!(
                        "buckets_path [{path_raw}] cannot reference [bucket_sort] aggregation [{name}]"
                    )));
                }
                Ok(())
            } else {
                if sub_path.len() > 1 {
                    return Err(agg_exec_err(format!(
                        "Invalid buckets_path [{path_raw}]: sub-metric selector before `>` on [{name}]"
                    )));
                }
                if matches!(spec.kind, AggKind::Metric(_) | AggKind::Pipeline(_)) {
                    return Err(agg_exec_err(format!(
                        "No bucket aggregation found for path [{path_raw}]: [{name}] is not a bucket aggregation"
                    )));
                }
                validate_path_against_tree(&spec.sub_aggs, &segments[1..], path_raw, true)
            }
        }
    }
}

/// Collects `(bucket_key, optional_metric_value)` pairs for a sibling pipeline across a
/// multi-level `buckets_path`.
fn collect_sibling_series(
    results: &BTreeMap<String, AggResult>,
    segments: &[BucketsPathSegment],
    path_raw: &str,
) -> QuorixResult<Vec<(BucketKey, Option<f64>)>> {
    let mut out = Vec::new();
    let Some(BucketsPathSegment::Agg { name, sub_path }) = segments.first() else {
        return Err(agg_exec_err(format!(
            "Sibling pipeline buckets_path [{path_raw}] must start with a bucket aggregation name"
        )));
    };
    if !sub_path.is_empty() {
        return Err(agg_exec_err(format!(
            "Invalid sibling buckets_path [{path_raw}]: sub-metric selector on bucket [{name}]"
        )));
    }
    let Some(bucket_res) = results.get(name) else {
        return Err(QuorixError::ActionRequestValidation {
            reason: format!("Validation Failed: 1: No aggregation found for path [{path_raw}];"),
        });
    };
    let Some(buckets) = const_bucket_views(bucket_res) else {
        return Err(agg_exec_err(format!(
            "buckets_path [{path_raw}] requires [{name}] to be a bucket aggregation"
        )));
    };

    let rest = &segments[1..];
    if rest.is_empty() {
        return Err(agg_exec_err(format!(
            "Sibling pipeline buckets_path [{path_raw}] must specify a metric after [{name}>]"
        )));
    }

    // Date buckets report their formatted `key_as_string` as the bucket key.
    let key_texts = date_bucket_key_texts(bucket_res);
    for (idx, bucket) in buckets.into_iter().enumerate() {
        if rest.len() == 1 {
            let mut val = resolve_bucket_metric_value(&bucket, rest, path_raw)?;
            // An empty bucket is a gap unless the series is the document count itself.
            let is_count = matches!(&rest[0], BucketsPathSegment::Count);
            if bucket.doc_count == 0 && !is_count {
                val = None;
            }
            let key = match key_texts.as_ref().and_then(|texts| texts.get(idx)) {
                Some(text) => BucketKey::String((*text).to_owned()),
                None => bucket.key,
            };
            out.push((key, val));
        } else {
            let nested = collect_sibling_series(bucket.sub_aggs, rest, path_raw)?;
            out.extend(nested);
        }
    }
    Ok(out)
}

/// Formatted `key_as_string` of every bucket of a date-based bucket aggregation, in bucket order.
fn date_bucket_key_texts(result: &AggResult) -> Option<Vec<&str>> {
    match result {
        AggResult::DateHistogram(DateHistogramResult::Unkeyed { buckets }) => {
            Some(buckets.iter().map(|b| b.key_as_string.as_str()).collect())
        }
        AggResult::DateHistogram(DateHistogramResult::Keyed { buckets }) => {
            Some(buckets.values().map(|b| b.key_as_string.as_str()).collect())
        }
        AggResult::AutoDateHistogram(AutoDateHistogramResult { buckets, .. }) => {
            Some(buckets.iter().map(|b| b.key_as_string.as_str()).collect())
        }
        _ => None,
    }
}

// ================================================================================================
// Topological Sort with Cycle Detection
// ================================================================================================

fn pipeline_deps(name: &str, spec: &PipelineAggSpec, tree: &AggTree) -> QuorixResult<Vec<String>> {
    let mut deps = Vec::new();
    let mut push_path = |raw: &str| -> QuorixResult<()> {
        let parsed = parse_buckets_path(raw)?;
        if let Some(root) = parsed.root_agg_name() {
            if root == name {
                return Err(agg_exec_err(format!(
                    "Cyclic pipeline aggregation dependency: [{name}] references itself"
                )));
            }
            if let Some(target_spec) = tree.get(root)
                && matches!(target_spec.kind, AggKind::Pipeline(_))
            {
                deps.push(root.to_owned());
            }
        }
        Ok(())
    };

    match spec {
        PipelineAggSpec::AvgBucket(s)
        | PipelineAggSpec::SumBucket(s)
        | PipelineAggSpec::MinBucket(s)
        | PipelineAggSpec::MaxBucket(s)
        | PipelineAggSpec::StatsBucket(s) => push_path(&s.buckets_path)?,
        PipelineAggSpec::ExtendedStatsBucket(s) => push_path(&s.buckets_path)?,
        PipelineAggSpec::PercentilesBucket(s) => push_path(&s.buckets_path)?,
        PipelineAggSpec::CumulativeSum(s) => push_path(&s.buckets_path)?,
        PipelineAggSpec::Derivative(s) => push_path(&s.buckets_path)?,
        PipelineAggSpec::SerialDiff(s) => push_path(&s.buckets_path)?,
        PipelineAggSpec::MovingFn(s) => push_path(&s.buckets_path)?,
        PipelineAggSpec::BucketScript(s) => {
            for p in s.buckets_path.values() {
                push_path(p)?;
            }
        }
        PipelineAggSpec::BucketSelector(s) => {
            for p in s.buckets_path.values() {
                push_path(p)?;
            }
        }
        PipelineAggSpec::BucketSort(s) => {
            for crit in &s.sort {
                if let TermsOrderKey::SubAgg(ref p) = crit.key {
                    push_path(p)?;
                }
            }
        }
    }
    Ok(deps)
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum VisitState {
    Unvisited,
    Visiting,
    Visited,
}

fn topo_sort_pipelines<'a>(
    tree: &'a AggTree,
    include_parent: bool,
    include_sibling: bool,
) -> QuorixResult<Vec<(&'a String, &'a PipelineAggSpec)>> {
    let mut nodes: Vec<(&'a String, &'a PipelineAggSpec)> = Vec::new();
    for (name, spec) in tree.iter() {
        if let AggKind::Pipeline(ref pipe) = spec.kind
            && ((include_parent && pipe.is_parent()) || (include_sibling && pipe.is_sibling()))
        {
            nodes.push((name, pipe));
        }
    }
    if nodes.is_empty() {
        return Ok(Vec::new());
    }

    let mut name_to_idx: BTreeMap<&str, usize> = BTreeMap::new();
    for (i, (name, _)) in nodes.iter().enumerate() {
        name_to_idx.insert(name.as_str(), i);
    }

    let mut adj: Vec<Vec<usize>> = Vec::with_capacity(nodes.len());
    for (name, pipe) in &nodes {
        let deps = pipeline_deps(name, pipe, tree)?;
        let mut idx_deps = Vec::new();
        for d in deps {
            if let Some(&idx) = name_to_idx.get(d.as_str()) {
                idx_deps.push(idx);
            }
        }
        adj.push(idx_deps);
    }

    let mut state = vec![VisitState::Unvisited; nodes.len()];
    let mut order = Vec::with_capacity(nodes.len());

    fn dfs(
        u: usize,
        adj: &[Vec<usize>],
        nodes: &[(&String, &PipelineAggSpec)],
        state: &mut [VisitState],
        order: &mut Vec<usize>,
    ) -> QuorixResult<()> {
        state[u] = VisitState::Visiting;
        for &v in &adj[u] {
            match state[v] {
                VisitState::Visiting => {
                    return Err(agg_exec_err(format!(
                        "Cyclic pipeline aggregation dependency detected between [{}] and [{}]",
                        nodes[u].0, nodes[v].0
                    )));
                }
                VisitState::Unvisited => dfs(v, adj, nodes, state, order)?,
                VisitState::Visited => {}
            }
        }
        state[u] = VisitState::Visited;
        order.push(u);
        Ok(())
    }

    for i in 0..nodes.len() {
        if state[i] == VisitState::Unvisited {
            dfs(i, &adj, &nodes, &mut state, &mut order)?;
        }
    }

    // Ensure `bucket_sort` always executes last among parent pipelines when there are no
    // explicit downstream dependencies on it (OpenSearch semantics).
    let mut non_sort = Vec::with_capacity(order.len());
    let mut sorts = Vec::new();
    for idx in order {
        if matches!(nodes[idx].1, PipelineAggSpec::BucketSort(_)) {
            sorts.push(nodes[idx]);
        } else {
            non_sort.push(nodes[idx]);
        }
    }
    non_sort.extend(sorts);
    Ok(non_sort)
}

// ================================================================================================
// Entry Point: Bottom-Up Recursive Execution
// ================================================================================================

/// Executes all pipeline aggregations in `tree` against the finalized `results` map in
/// bottom-up topological order.
pub fn execute_pipelines(
    tree: &AggTree,
    results: &mut BTreeMap<String, AggResult>,
) -> QuorixResult<()> {
    // Step 1: Recursively run pipelines inside every bucket aggregation (bottom-up).
    for (name, spec) in tree.iter() {
        if matches!(spec.kind, AggKind::Metric(_) | AggKind::Pipeline(_)) {
            continue;
        }
        if let Some(bucket_res) = results.get_mut(name) {
            // Recurse into nested bucket aggs inside each bucket first.
            if let Some(buckets) = bucket_views(bucket_res) {
                for b in buckets {
                    execute_pipelines(&spec.sub_aggs, b.sub_aggs)?;
                }
            }
            // Now execute parent pipelines attached to this bucket aggregation.
            let interval = parent_interval_for(spec, bucket_res);
            run_parent_pipelines(&spec.sub_aggs, bucket_res, interval, &spec.kind)?;
        }
    }

    // Step 2: Check for invalid parent pipelines at this level (sibling pipelines only here).
    for (name, spec) in tree.iter() {
        if let AggKind::Pipeline(ref pipe) = spec.kind
            && pipe.is_parent()
        {
            // Parent pipelines inside a bucket's `sub_aggs` were already executed by step 1 on
            // the enclosing bucket; if we reach this check at the root level, it is an error.
            return Err(agg_exec_err(format!(
                "Parent pipeline aggregation [{name}] ({}) must be nested inside a multi-bucket aggregation",
                pipe.type_name()
            )));
        }
    }

    // Step 3: Execute sibling pipelines at this level in topological order.
    let sibling_order = topo_sort_pipelines(tree, false, true)?;
    for (name, pipe) in sibling_order {
        let res = execute_sibling_pipeline(name, pipe, tree, results)?;
        results.insert(name.clone(), AggResult::Pipeline(res));
    }

    Ok(())
}

/// Runs pipeline aggregations scoped directly inside a bucket aggregation's `sub_aggs`.
pub fn execute_bucket_level_pipelines(
    tree: &AggTree,
    results: &mut BTreeMap<String, AggResult>,
) -> QuorixResult<()> {
    for (name, spec) in tree.iter() {
        if matches!(spec.kind, AggKind::Metric(_) | AggKind::Pipeline(_)) {
            continue;
        }
        if let Some(bucket_res) = results.get_mut(name) {
            if let Some(buckets) = bucket_views(bucket_res) {
                for b in buckets {
                    execute_bucket_level_pipelines(&spec.sub_aggs, b.sub_aggs)?;
                }
            }
            let interval = parent_interval_for(spec, bucket_res);
            run_parent_pipelines(&spec.sub_aggs, bucket_res, interval, &spec.kind)?;
        }
    }

    let sibling_order = topo_sort_pipelines(tree, false, true)?;
    for (name, pipe) in sibling_order {
        let res = execute_sibling_pipeline(name, pipe, tree, results)?;
        results.insert(name.clone(), AggResult::Pipeline(res));
    }
    Ok(())
}

/// Public root entry point called from `executor.rs`.
pub fn resolve_and_execute_pipelines(
    tree: &AggTree,
    results: &mut BTreeMap<String, AggResult>,
) -> QuorixResult<()> {
    // Bottom-up recursion over nested bucket aggs, validating root-level parent pipelines.
    for (name, spec) in tree.iter() {
        if matches!(spec.kind, AggKind::Metric(_) | AggKind::Pipeline(_)) {
            continue;
        }
        if let Some(bucket_res) = results.get_mut(name) {
            if let Some(buckets) = bucket_views(bucket_res) {
                for b in buckets {
                    execute_bucket_level_pipelines(&spec.sub_aggs, b.sub_aggs)?;
                }
            }
            let interval = parent_interval_for(spec, bucket_res);
            run_parent_pipelines(&spec.sub_aggs, bucket_res, interval, &spec.kind)?;
        }
    }

    for (name, spec) in tree.iter() {
        if let AggKind::Pipeline(ref pipe) = spec.kind
            && pipe.is_parent()
        {
            return Err(agg_exec_err(format!(
                "Parent pipeline aggregation [{name}] ({}) must be nested inside a multi-bucket aggregation",
                pipe.type_name()
            )));
        }
    }

    let sibling_order = topo_sort_pipelines(tree, false, true)?;
    for (name, pipe) in sibling_order {
        let res = execute_sibling_pipeline(name, pipe, tree, results)?;
        results.insert(name.clone(), AggResult::Pipeline(res));
    }

    Ok(())
}

// ================================================================================================
// Sibling Pipeline Execution (7 Aggs)
// ================================================================================================

fn apply_gap_policy_sibling(
    series: &[(BucketKey, Option<f64>)],
    gap_policy: GapPolicy,
) -> Vec<(BucketKey, f64)> {
    let mut out = Vec::with_capacity(series.len());
    let mut last_valid: Option<f64> = None;
    for (key, opt) in series {
        match opt {
            Some(v) if v.is_finite() => {
                last_valid = Some(*v);
                out.push((key.clone(), *v));
            }
            _ => match gap_policy {
                GapPolicy::Skip => {}
                GapPolicy::InsertZeros => {
                    last_valid = Some(0.0);
                    out.push((key.clone(), 0.0));
                }
                GapPolicy::KeepValues => {
                    if let Some(prev) = last_valid {
                        out.push((key.clone(), prev));
                    }
                }
            },
        }
    }
    out
}

fn exact_percentile(sorted: &[f64], p: f64) -> Option<f64> {
    if sorted.is_empty() {
        return None;
    }
    // OpenSearch `percentiles_bucket` picks `data[(int) Math.round(p / 100 * (n - 1))]`, where
    // Java's `Math.round` rounds halves up.
    let idx = ((p / 100.0) * (sorted.len() - 1) as f64 + 0.5).floor();
    let idx = if idx.is_nan() || idx < 0.0 {
        0
    } else {
        idx as usize
    };
    Some(sorted[idx.min(sorted.len() - 1)])
}

fn execute_sibling_pipeline(
    name: &str,
    pipe: &PipelineAggSpec,
    tree: &AggTree,
    results: &BTreeMap<String, AggResult>,
) -> QuorixResult<PipelineResult> {
    let (raw_path, gap_policy, format) = match pipe {
        PipelineAggSpec::AvgBucket(s)
        | PipelineAggSpec::SumBucket(s)
        | PipelineAggSpec::MinBucket(s)
        | PipelineAggSpec::MaxBucket(s)
        | PipelineAggSpec::StatsBucket(s) => (&s.buckets_path, s.gap_policy, s.format.as_deref()),
        PipelineAggSpec::ExtendedStatsBucket(s) => {
            (&s.buckets_path, s.gap_policy, s.format.as_deref())
        }
        PipelineAggSpec::PercentilesBucket(s) => {
            (&s.buckets_path, s.gap_policy, s.format.as_deref())
        }
        _ => {
            return Err(agg_exec_err(format!(
                "internal error: non-sibling pipeline [{name}] dispatched as sibling"
            )));
        }
    };

    let parsed = parse_buckets_path(raw_path)?;
    // `agg.metric` names the bucket aggregation and the metric below it, like `agg>metric`.
    let mut segments = parsed.segments.clone();
    if let [BucketsPathSegment::Agg { name, sub_path }] = segments.as_slice()
        && let Some((metric, rest)) = sub_path.split_first()
    {
        segments = vec![
            BucketsPathSegment::Agg {
                name: name.clone(),
                sub_path: Vec::new(),
            },
            BucketsPathSegment::Agg {
                name: metric.clone(),
                sub_path: rest.to_vec(),
            },
        ];
    }
    if segments.len() < 2 {
        return Err(agg_exec_err(format!(
            "Sibling pipeline [{name}] requires a bucket path containing `>` (got [{raw_path}])"
        )));
    }
    if let Some(err) = crate::path_errors::explain_sibling_path(results, &segments) {
        return Err(err);
    }
    validate_path_against_tree(tree, &segments, &parsed.raw, false)?;

    let raw_series = collect_sibling_series(results, &segments, &parsed.raw)?;
    let values = apply_gap_policy_sibling(&raw_series, gap_policy);

    match pipe {
        PipelineAggSpec::AvgBucket(_) => {
            let value = if values.is_empty() {
                None
            } else {
                let sum: f64 = values.iter().map(|(_, v)| *v).sum();
                Some(sum / values.len() as f64)
            };
            Ok(PipelineResult::Value {
                value,
                value_as_string: format_optional_value(value, format),
            })
        }
        PipelineAggSpec::SumBucket(_) => {
            let sum: f64 = values.iter().map(|(_, v)| *v).sum();
            Ok(PipelineResult::Value {
                value: Some(sum),
                value_as_string: format_optional_value(Some(sum), format),
            })
        }
        PipelineAggSpec::MinBucket(_) => {
            if values.is_empty() {
                return Ok(PipelineResult::ValueWithKeys {
                    value: None,
                    value_as_string: None,
                    keys: Vec::new(),
                });
            }
            let mut best = f64::INFINITY;
            let mut keys = Vec::new();
            for (k, v) in values {
                if v < best {
                    best = v;
                    keys.clear();
                    keys.push(k);
                } else if (v - best).abs() == 0.0 {
                    keys.push(k);
                }
            }
            Ok(PipelineResult::ValueWithKeys {
                value: Some(best),
                value_as_string: format_optional_value(Some(best), format),
                keys: keys.into_iter().map(bucket_key_as_text).collect(),
            })
        }
        PipelineAggSpec::MaxBucket(_) => {
            if values.is_empty() {
                return Ok(PipelineResult::ValueWithKeys {
                    value: None,
                    value_as_string: None,
                    keys: Vec::new(),
                });
            }
            let mut best = f64::NEG_INFINITY;
            let mut keys = Vec::new();
            for (k, v) in values {
                if v > best {
                    best = v;
                    keys.clear();
                    keys.push(k);
                } else if (v - best).abs() == 0.0 {
                    keys.push(k);
                }
            }
            Ok(PipelineResult::ValueWithKeys {
                value: Some(best),
                value_as_string: format_optional_value(Some(best), format),
                keys: keys.into_iter().map(bucket_key_as_text).collect(),
            })
        }
        PipelineAggSpec::StatsBucket(_) => {
            if values.is_empty() {
                return Ok(PipelineResult::Stats {
                    count: 0,
                    min: None,
                    max: None,
                    avg: None,
                    sum: 0.0,
                    min_as_string: None,
                    max_as_string: None,
                    avg_as_string: None,
                    sum_as_string: format_optional_value(Some(0.0), format).map(AsString::from),
                });
            }
            let count = values.len() as u64;
            let mut sum = 0.0_f64;
            let mut min_v = f64::INFINITY;
            let mut max_v = f64::NEG_INFINITY;
            for (_, v) in values {
                sum += v;
                if v < min_v {
                    min_v = v;
                }
                if v > max_v {
                    max_v = v;
                }
            }
            let avg = Some(sum / count as f64);
            let min = Some(min_v);
            let max = Some(max_v);
            Ok(PipelineResult::Stats {
                count,
                min,
                max,
                avg,
                sum,
                min_as_string: format_optional_value(min, format).map(AsString::from),
                max_as_string: format_optional_value(max, format).map(AsString::from),
                avg_as_string: format_optional_value(avg, format).map(AsString::from),
                sum_as_string: format_optional_value(Some(sum), format).map(AsString::from),
            })
        }
        PipelineAggSpec::ExtendedStatsBucket(spec) => {
            let mut state = WelfordState::new();
            for (_, v) in values {
                state.push(v);
            }
            let fmt = spec.format.as_deref();
            if state.count == 0 {
                return Ok(PipelineResult::ExtendedStats(Box::new(
                    ExtendedStatsResult {
                        count: 0,
                        min: None,
                        max: None,
                        avg: None,
                        sum: 0.0,
                        sum_of_squares: None,
                        variance: None,
                        variance_population: None,
                        variance_sampling: None,
                        std_deviation: None,
                        std_deviation_population: None,
                        std_deviation_sampling: None,
                        std_deviation_bounds: StdDeviationBounds::empty(),
                        min_as_string: None,
                        max_as_string: None,
                        avg_as_string: None,
                        sum_as_string: format_optional_value(Some(0.0), fmt).map(AsString::from),
                        sum_of_squares_as_string: None,
                        variance_as_string: None,
                        variance_population_as_string: None,
                        variance_sampling_as_string: None,
                        std_deviation_as_string: None,
                        std_deviation_population_as_string: None,
                        std_deviation_sampling_as_string: None,
                        std_deviation_bounds_as_string: None,
                    },
                )));
            }
            let min = Some(state.min);
            let max = Some(state.max);
            let avg = Some(state.mean());
            let sum = state.sum;
            let sum_of_squares = Some(state.sum_of_squares);
            let var_pop = state.variance_population();
            let var_samp = state.variance_sampling();
            let std_pop = var_pop.map(f64::sqrt);
            let std_samp = var_samp.map(f64::sqrt);
            let upper_pop = std_pop.map(|sd| state.mean() + spec.sigma * sd);
            let lower_pop = std_pop.map(|sd| state.mean() - spec.sigma * sd);
            let upper_samp = std_samp.map(|sd| state.mean() + spec.sigma * sd);
            let lower_samp = std_samp.map(|sd| state.mean() - spec.sigma * sd);
            Ok(PipelineResult::ExtendedStats(Box::new(
                ExtendedStatsResult {
                    count: state.count,
                    min,
                    max,
                    avg,
                    sum,
                    sum_of_squares,
                    variance: var_pop,
                    variance_population: var_pop,
                    variance_sampling: var_samp,
                    std_deviation: std_pop,
                    std_deviation_population: std_pop,
                    std_deviation_sampling: std_samp,
                    std_deviation_bounds: StdDeviationBounds {
                        upper: upper_pop,
                        lower: lower_pop,
                        upper_population: upper_pop,
                        lower_population: lower_pop,
                        upper_sampling: upper_samp,
                        lower_sampling: lower_samp,
                    },
                    min_as_string: format_optional_value(min, fmt).map(AsString::from),
                    max_as_string: format_optional_value(max, fmt).map(AsString::from),
                    avg_as_string: format_optional_value(avg, fmt).map(AsString::from),
                    sum_as_string: format_optional_value(Some(sum), fmt).map(AsString::from),
                    sum_of_squares_as_string: format_optional_value(sum_of_squares, fmt)
                        .map(AsString::from),
                    variance_as_string: format_optional_value(var_pop, fmt).map(AsString::from),
                    variance_population_as_string: format_optional_value(var_pop, fmt)
                        .map(AsString::from),
                    variance_sampling_as_string: format_optional_value(var_samp, fmt)
                        .map(AsString::from),
                    std_deviation_as_string: format_optional_value(std_pop, fmt),
                    std_deviation_population_as_string: format_optional_value(std_pop, fmt),
                    std_deviation_sampling_as_string: format_optional_value(std_samp, fmt),
                    std_deviation_bounds_as_string: fmt.and_then(|f| {
                        StdDeviationBounds {
                            upper: upper_pop,
                            lower: lower_pop,
                            upper_population: upper_pop,
                            lower_population: lower_pop,
                            upper_sampling: upper_samp,
                            lower_sampling: lower_samp,
                        }
                        .as_text(|v| format_optional_value(v, Some(f)))
                    }),
                },
            )))
        }
        PipelineAggSpec::PercentilesBucket(spec) => {
            let mut sorted: Vec<f64> = values.into_iter().map(|(_, v)| v).collect();
            sorted.sort_by(f64::total_cmp);
            let res = if spec.keyed {
                let mut map = BTreeMap::new();
                for &p in &spec.percents {
                    map.insert(format_percentile_key(p), exact_percentile(&sorted, p));
                }
                PercentilesResult::keyed(map)
            } else {
                let list = spec
                    .percents
                    .iter()
                    .map(|&p| PercentileBucket {
                        key: p,
                        value: exact_percentile(&sorted, p),
                        value_as_string: None,
                    })
                    .collect();
                PercentilesResult::Unkeyed { values: list }
            };
            Ok(PipelineResult::Percentiles(res))
        }
        _ => unreachable!(),
    }
}

// ================================================================================================
// Parent Pipeline Execution (5 Aggs)
// ================================================================================================

fn run_parent_pipelines(
    sub_aggs: &AggTree,
    bucket_res: &mut AggResult,
    parent_interval: Option<ParentInterval>,
    parent_kind: &AggKind,
) -> QuorixResult<()> {
    let parent_order = topo_sort_pipelines(sub_aggs, true, false)?;
    if parent_order.is_empty() {
        return Ok(());
    }

    for (name, pipe) in parent_order {
        match pipe {
            PipelineAggSpec::CumulativeSum(spec) => {
                execute_cumulative_sum(name, spec, sub_aggs, bucket_res)?;
            }
            PipelineAggSpec::Derivative(spec) => {
                execute_derivative(name, spec, sub_aggs, bucket_res, parent_interval)?;
            }
            PipelineAggSpec::SerialDiff(spec) => {
                execute_serial_diff(name, spec, sub_aggs, bucket_res)?;
            }
            PipelineAggSpec::MovingFn(spec) => {
                execute_moving_fn(name, spec, sub_aggs, bucket_res, parent_kind)?;
            }
            PipelineAggSpec::BucketScript(spec) => {
                execute_bucket_script_pipeline(name, spec, sub_aggs, bucket_res)?;
            }
            PipelineAggSpec::BucketSelector(spec) => {
                execute_bucket_selector_pipeline(spec, sub_aggs, bucket_res)?;
            }
            PipelineAggSpec::BucketSort(spec) => {
                execute_bucket_sort(spec, sub_aggs, bucket_res)?;
            }
            _ => unreachable!(),
        }
    }
    Ok(())
}

fn read_parent_series(
    sub_aggs: &AggTree,
    bucket_res: &AggResult,
    raw_path: &str,
) -> QuorixResult<Vec<Option<f64>>> {
    let parsed = parse_buckets_path(raw_path)?;
    validate_path_against_tree(sub_aggs, &parsed.segments, &parsed.raw, true)?;
    let buckets = const_bucket_views(bucket_res)
        .ok_or_else(|| agg_exec_err("parent pipeline requires a bucket aggregation"))?;
    let mut series = Vec::with_capacity(buckets.len());
    for b in &buckets {
        let val = resolve_bucket_metric_value(b, &parsed.segments, &parsed.raw)?;
        // An empty bucket has no value for anything but its document count.
        let empty = b.doc_count == 0 && !matches!(parsed.segments[0], BucketsPathSegment::Count);
        series.push(val.filter(|v| v.is_finite() && !empty));
    }
    Ok(series)
}

/// Like [`read_parent_series`], but tells a gap (`NaN`) from a bucket that has no such
/// aggregation at all (`None`).
fn read_parent_series_with_nan(
    sub_aggs: &AggTree,
    bucket_res: &AggResult,
    raw_path: &str,
) -> QuorixResult<Vec<Option<f64>>> {
    let parsed = parse_buckets_path(raw_path)?;
    validate_path_against_tree(sub_aggs, &parsed.segments, &parsed.raw, true)?;
    let buckets = const_bucket_views(bucket_res)
        .ok_or_else(|| agg_exec_err("parent pipeline requires a bucket aggregation"))?;
    let mut series = Vec::with_capacity(buckets.len());
    for b in &buckets {
        if let [BucketsPathSegment::Agg { name, .. }] = parsed.segments.as_slice()
            && !b.sub_aggs.contains_key(name)
        {
            series.push(None);
            continue;
        }
        let val = resolve_bucket_metric_value(b, &parsed.segments, &parsed.raw)?;
        let empty = b.doc_count == 0 && !matches!(parsed.segments[0], BucketsPathSegment::Count);
        series.push(Some(match val {
            Some(v) if v.is_finite() && !empty => v,
            _ => f64::NAN,
        }));
    }
    Ok(series)
}

fn execute_cumulative_sum(
    name: &str,
    spec: &CumulativeSumSpec,
    sub_aggs: &AggTree,
    bucket_res: &mut AggResult,
) -> QuorixResult<()> {
    let series = read_parent_series(sub_aggs, bucket_res, &spec.buckets_path)?;
    let mut running = 0.0_f64;
    let mut seen_any = false;
    let buckets = bucket_views(bucket_res)
        .ok_or_else(|| agg_exec_err("cumulative_sum requires a bucket aggregation"))?;

    for (b, opt) in buckets.into_iter().zip(series) {
        if let Some(v) = opt {
            running += v;
            seen_any = true;
        }
        let val = if seen_any { Some(running) } else { None };
        b.sub_aggs.insert(
            name.to_owned(),
            AggResult::Pipeline(PipelineResult::Value {
                value: val,
                value_as_string: format_optional_value(val, spec.format.as_deref()),
            }),
        );
    }
    Ok(())
}

fn derivative_scale_factor(
    unit: Option<DerivativeUnit>,
    parent_interval: Option<ParentInterval>,
) -> QuorixResult<Option<f64>> {
    let Some(u) = unit else {
        return Ok(None);
    };
    let Some(pi) = parent_interval else {
        return Err(agg_exec_err(
            "derivative [unit] normalization requires a histogram or date_histogram parent",
        ));
    };
    match (u, pi) {
        (DerivativeUnit::Numeric(num), ParentInterval::Numeric(p)) if p > 0.0 => Ok(Some(num / p)),
        (unit_time, ParentInterval::Millis(p)) if p > 0.0 => {
            let Some(u_ms) = unit_time.as_millis() else {
                return Err(agg_exec_err(
                    "derivative [unit] must be a time interval for date_histogram",
                ));
            };
            Ok(Some(u_ms / p))
        }
        _ => Err(agg_exec_err(
            "derivative [unit] is incompatible with the parent bucket interval",
        )),
    }
}

fn execute_derivative(
    name: &str,
    spec: &DerivativeSpec,
    sub_aggs: &AggTree,
    bucket_res: &mut AggResult,
    parent_interval: Option<ParentInterval>,
) -> QuorixResult<()> {
    let scale = derivative_scale_factor(spec.unit, parent_interval)?;
    // Over dates the gap between two buckets is the real distance of their keys (a month is
    // not always the same length).
    let date_unit_ms = match (spec.unit, parent_interval) {
        (Some(u), Some(ParentInterval::Millis(_))) => u.as_millis(),
        _ => None,
    };
    let keys: Vec<f64> = match bucket_res {
        AggResult::DateHistogram(DateHistogramResult::Unkeyed { buckets }) => {
            buckets.iter().map(|b| b.key as f64).collect()
        }
        AggResult::DateHistogram(DateHistogramResult::Keyed { buckets }) => {
            buckets.values().map(|b| b.key as f64).collect()
        }
        _ => Vec::new(),
    };
    let mut prev_key: Option<f64> = None;
    let series = read_parent_series_with_nan(sub_aggs, bucket_res, &spec.buckets_path)?;
    let buckets = bucket_views(bucket_res)
        .ok_or_else(|| agg_exec_err("derivative requires a bucket aggregation"))?;

    // A gap is `NaN` and still gives a (null) derivative; a missing aggregation gives none.
    let mut prev: Option<f64> = None;
    for (idx, (b, opt)) in buckets.into_iter().zip(series).enumerate() {
        let this_key = keys.get(idx).copied();
        let effective = opt.map(|v| {
            if v.is_nan() && spec.gap_policy == GapPolicy::InsertZeros {
                0.0
            } else {
                v
            }
        });
        if let (Some(curr), Some(p)) = (effective, prev) {
            let diff = curr - p;
            let finite = |x: f64| x.is_finite().then_some(x);
            let value = finite(diff);
            let normalized_value = match (date_unit_ms, this_key, prev_key) {
                (Some(unit_ms), Some(k), Some(pk)) if k > pk => finite(diff / ((k - pk) / unit_ms)),
                _ => scale.and_then(|s| finite(diff * s)),
            };
            let result = if spec.unit.is_some() {
                PipelineResult::DerivativeNormalized {
                    value,
                    value_as_string: format_optional_value(value, spec.format.as_deref()),
                    normalized_value,
                    normalized_value_as_string: format_optional_value(
                        normalized_value,
                        spec.format.as_deref(),
                    ),
                }
            } else {
                PipelineResult::Derivative {
                    value,
                    value_as_string: format_optional_value(value, spec.format.as_deref()),
                    normalized_value,
                    normalized_value_as_string: format_optional_value(
                        normalized_value,
                        spec.format.as_deref(),
                    ),
                }
            };
            b.sub_aggs
                .insert(name.to_owned(), AggResult::Pipeline(result));
        }
        prev = effective;
        prev_key = this_key;
    }
    Ok(())
}

fn execute_serial_diff(
    name: &str,
    spec: &SerialDiffSpec,
    sub_aggs: &AggTree,
    bucket_res: &mut AggResult,
) -> QuorixResult<()> {
    if spec.lag == 0 {
        return Err(agg_exec_err("serial_diff [lag] must be >= 1"));
    }
    let series = read_parent_series(sub_aggs, bucket_res, &spec.buckets_path)?;
    let buckets = bucket_views(bucket_res)
        .ok_or_else(|| agg_exec_err("serial_diff requires a bucket aggregation"))?;

    let mut history: Vec<Option<f64>> = Vec::with_capacity(series.len());
    let mut last_valid: Option<f64> = None;

    for (i, (b, opt)) in buckets.into_iter().zip(series).enumerate() {
        let effective = match opt {
            Some(v) => {
                last_valid = Some(v);
                Some(v)
            }
            None => match spec.gap_policy {
                GapPolicy::Skip => None,
                GapPolicy::InsertZeros => {
                    last_valid = Some(0.0);
                    Some(0.0)
                }
                GapPolicy::KeepValues => last_valid,
            },
        };
        history.push(effective);

        if i >= spec.lag
            && let (Some(curr), Some(lagged)) = (effective, history[i - spec.lag])
        {
            let diff = curr - lagged;
            b.sub_aggs.insert(
                name.to_owned(),
                AggResult::Pipeline(PipelineResult::Value {
                    value: Some(diff),
                    value_as_string: format_optional_value(Some(diff), spec.format.as_deref()),
                }),
            );
        }
    }
    Ok(())
}

fn eval_moving_fn_builtin(window: &[f64], builtin: MovingFnBuiltin) -> Option<f64> {
    use quorix_painless::moving_functions as mf;
    let value = match builtin {
        MovingFnBuiltin::UnweightedAvg => mf::unweighted_avg(window),
        MovingFnBuiltin::Sum => mf::sum(window),
        MovingFnBuiltin::Min => mf::min(window),
        MovingFnBuiltin::Max => mf::max(window),
        MovingFnBuiltin::StdDev => mf::std_dev(window, mf::unweighted_avg(window)),
        MovingFnBuiltin::Ewma { alpha } => mf::ewma(window, alpha),
        MovingFnBuiltin::Holt { alpha, beta } => mf::holt(window, alpha, beta),
        MovingFnBuiltin::LinearWeightedAvg => mf::linear_weighted_avg(window),
        MovingFnBuiltin::HoltWinters {
            alpha,
            beta,
            gamma,
            period,
            multiplicative,
            pad,
        } => {
            // A window with less than two seasons gets no value.
            if window.len() < period.saturating_mul(2) {
                return None;
            }
            let padding = if multiplicative && pad { 1e-10 } else { 0.0 };
            mf::holt_winters_forecast(
                window,
                alpha,
                beta,
                gamma,
                period,
                padding,
                multiplicative,
                1,
            )
            .ok()
            .and_then(|v| v.first().copied())
            .unwrap_or(f64::NAN)
        }
    };
    (!value.is_nan()).then_some(value)
}

fn execute_moving_fn(
    name: &str,
    spec: &MovingFnSpec,
    sub_aggs: &AggTree,
    bucket_res: &mut AggResult,
    parent_kind: &AggKind,
) -> QuorixResult<()> {
    if spec.window == 0 {
        return Err(agg_exec_err("moving_fn [window] must be >= 1"));
    }
    let series = read_parent_series(sub_aggs, bucket_res, &spec.buckets_path)?;
    // A gap has no value and gets no result; the window is made of the values that exist.
    let normalized: Vec<Option<f64>> = series
        .into_iter()
        .map(|opt| match (opt, spec.gap_policy) {
            (Some(v), _) => Some(v),
            (None, GapPolicy::InsertZeros) => Some(0.0),
            (None, _) => None,
        })
        .collect();
    let values: Vec<f64> = normalized.iter().flatten().copied().collect();

    let buckets = bucket_views(bucket_res)
        .ok_or_else(|| agg_exec_err("moving_fn requires a bucket aggregation"))?;

    let mut win_buf = Vec::with_capacity(spec.window);
    let mut index = 0_usize;
    let mut last_valid_position = 0_usize;
    for (position, (b, eff)) in buckets.into_iter().zip(&normalized).enumerate() {
        if eff.is_none() {
            continue;
        }
        last_valid_position = position;
        let upper = i64::try_from(values.len()).unwrap_or(i64::MAX);
        let at = i64::try_from(index)
            .unwrap_or(i64::MAX)
            .saturating_add(spec.shift);
        let end = at.clamp(0, upper) as usize;
        let start = at
            .saturating_sub(i64::try_from(spec.window).unwrap_or(i64::MAX))
            .clamp(0, upper) as usize;
        index += 1;
        win_buf.clear();
        if start < end {
            win_buf.extend_from_slice(&values[start..end]);
        }
        if spec.legacy_moving_avg && win_buf.is_empty() {
            continue;
        }
        if let MovingFnBuiltin::HoltWinters { period, .. } = spec.builtin
            && win_buf.len() < period.saturating_mul(2)
        {
            continue;
        }
        let val = if let Some(ref script) = spec.custom_script {
            crate::scripted::eval_moving_fn_custom_script(script, &win_buf)?
        } else {
            eval_moving_fn_builtin(&win_buf, spec.builtin)
        };
        b.sub_aggs.insert(
            name.to_owned(),
            AggResult::Pipeline(PipelineResult::Value {
                value: val,
                value_as_string: format_optional_value(val, spec.format.as_deref()),
            }),
        );
    }
    if spec.legacy_moving_avg
        && let Some(count) = spec.predict.filter(|&n| n > 0)
        && !normalized.is_empty()
    {
        let tail = &values[values.len().saturating_sub(spec.window)..];
        let predictions = moving_avg_predictions(tail, spec.builtin, count)?;
        append_moving_avg_predictions(
            name,
            spec,
            bucket_res,
            parent_kind,
            last_valid_position,
            &predictions,
        )?;
    }
    Ok(())
}

/// The values a moving average forecasts after the last bucket.
fn moving_avg_predictions(
    tail: &[f64],
    builtin: MovingFnBuiltin,
    count: usize,
) -> QuorixResult<Vec<Option<f64>>> {
    if tail.is_empty() {
        return Ok(vec![None; count]);
    }
    Ok(match builtin {
        MovingFnBuiltin::Holt { alpha, beta } => {
            let (mut level, mut trend) = (tail[0], 0.0_f64);
            for &v in &tail[1..] {
                let (prev_level, prev_trend) = (level, trend);
                level = alpha * v + (1.0 - alpha) * (prev_level + prev_trend);
                trend = beta * (level - prev_level) + (1.0 - beta) * prev_trend;
            }
            (0..count).map(|i| Some(level + i as f64 * trend)).collect()
        }
        MovingFnBuiltin::HoltWinters {
            alpha,
            beta,
            gamma,
            period,
            multiplicative,
            pad,
        } => {
            let padding = if multiplicative && pad { 1e-10 } else { 0.0 };
            quorix_painless::moving_functions::holt_winters_forecast(
                tail,
                alpha,
                beta,
                gamma,
                period,
                padding,
                multiplicative,
                count,
            )
            .map_err(|e| QuorixError::IllegalArgument { reason: e.0 })?
            .into_iter()
            .map(Some)
            .collect()
        }
        other => vec![eval_moving_fn_builtin(tail, other); count],
    })
}

/// Puts forecasts on the buckets that follow the last bucket with a value, and adds buckets for
/// those that run past the end.
fn append_moving_avg_predictions(
    name: &str,
    spec: &MovingFnSpec,
    bucket_res: &mut AggResult,
    parent_kind: &AggKind,
    last_valid_position: usize,
    predictions: &[Option<f64>],
) -> QuorixResult<()> {
    let value = |v: Option<f64>| {
        AggResult::Pipeline(PipelineResult::Value {
            value: v,
            value_as_string: format_optional_value(v, spec.format.as_deref()),
        })
    };
    match (bucket_res, parent_kind) {
        (
            AggResult::DateHistogram(DateHistogramResult::Unkeyed { buckets }),
            AggKind::DateHistogram(dh),
        ) => {
            let Some(mut key) = buckets.get(last_valid_position).map(|b| b.key) else {
                return Ok(());
            };
            for (i, &prediction) in predictions.iter().enumerate() {
                key = crate::histogram::next_date_histogram_key(dh, key)?;
                let at = last_valid_position + i + 1;
                if let Some(existing) = buckets.get_mut(at) {
                    existing.key = key;
                    existing.key_as_string = crate::histogram::date_histogram_key_string(dh, key)?;
                    existing.sub_aggs.insert(name.to_owned(), value(prediction));
                } else {
                    let mut sub_aggs = BTreeMap::new();
                    sub_aggs.insert(name.to_owned(), value(prediction));
                    buckets.push(crate::ast::DateHistogramBucket {
                        key_as_string: crate::histogram::date_histogram_key_string(dh, key)?,
                        key,
                        doc_count: 0,
                        sub_aggs,
                    });
                }
            }
        }
        (AggResult::Histogram(HistogramResult::Unkeyed { buckets }), AggKind::Histogram(h)) => {
            let Some(mut key) = buckets.get(last_valid_position).map(|b| b.key) else {
                return Ok(());
            };
            for (i, &prediction) in predictions.iter().enumerate() {
                key += h.interval;
                let at = last_valid_position + i + 1;
                if let Some(existing) = buckets.get_mut(at) {
                    existing.key = key;
                    existing.sub_aggs.insert(name.to_owned(), value(prediction));
                } else {
                    let mut sub_aggs = BTreeMap::new();
                    sub_aggs.insert(name.to_owned(), value(prediction));
                    buckets.push(crate::ast::HistogramBucket {
                        key,
                        key_as_string: None,
                        doc_count: 0,
                        sub_aggs,
                    });
                }
            }
        }
        _ => {}
    }
    Ok(())
}

fn execute_bucket_script_pipeline(
    name: &str,
    spec: &crate::scripted::BucketScriptSpec,
    sub_aggs: &AggTree,
    bucket_res: &mut AggResult,
) -> QuorixResult<()> {
    let mut parsed_paths = Vec::with_capacity(spec.buckets_path.len());
    for (var, raw) in &spec.buckets_path {
        let parsed = parse_buckets_path(raw)?;
        validate_path_against_tree(sub_aggs, &parsed.segments, &parsed.raw, true)?;
        parsed_paths.push((var.clone(), parsed));
    }

    let mut computed: Vec<Option<f64>> = Vec::new();
    {
        let views = const_bucket_views(bucket_res)
            .ok_or_else(|| agg_exec_err("bucket_script requires a bucket aggregation"))?;
        for b in &views {
            let mut vars = BTreeMap::new();
            for (var, parsed) in &parsed_paths {
                let v = resolve_bucket_metric_value(b, &parsed.segments, &parsed.raw)?
                    .filter(|x| x.is_finite());
                vars.insert(var.clone(), v);
            }
            computed.push(crate::scripted::eval_bucket_script_value(spec, &vars)?);
        }
    }

    let Some(mut views) = bucket_views(bucket_res) else {
        return Err(agg_exec_err("bucket_script requires a bucket aggregation"));
    };
    for (b, val) in views.iter_mut().zip(computed) {
        if let Some(v) = val {
            b.sub_aggs.insert(
                name.to_owned(),
                AggResult::Pipeline(PipelineResult::Value {
                    value: Some(v),
                    value_as_string: format_optional_value(Some(v), spec.format.as_deref()),
                }),
            );
        }
    }
    Ok(())
}

fn execute_bucket_selector_pipeline(
    spec: &crate::scripted::BucketSelectorSpec,
    sub_aggs: &AggTree,
    bucket_res: &mut AggResult,
) -> QuorixResult<()> {
    let mut parsed_paths = Vec::with_capacity(spec.buckets_path.len());
    for (var, raw) in &spec.buckets_path {
        let parsed = parse_buckets_path(raw)?;
        validate_path_against_tree(sub_aggs, &parsed.segments, &parsed.raw, true)?;
        parsed_paths.push((var.clone(), parsed));
    }

    let mut keep_flags: Vec<bool> = Vec::new();
    {
        let views = const_bucket_views(bucket_res)
            .ok_or_else(|| agg_exec_err("bucket_selector requires a bucket aggregation"))?;
        for b in &views {
            let mut vars = BTreeMap::new();
            for (var, parsed) in &parsed_paths {
                let v = resolve_bucket_metric_value(b, &parsed.segments, &parsed.raw)?
                    .filter(|x| x.is_finite());
                vars.insert(var.clone(), v);
            }
            keep_flags.push(crate::scripted::eval_bucket_selector_keep(spec, &vars)?);
        }
    }

    filter_buckets_by_mask(bucket_res, &keep_flags);
    Ok(())
}

fn filter_buckets_by_mask(bucket_res: &mut AggResult, keep: &[bool]) {
    let mut idx = 0usize;
    let mut next_keep = || {
        let k = keep.get(idx).copied().unwrap_or(false);
        idx += 1;
        k
    };
    match bucket_res {
        AggResult::Terms(TermsResult { buckets, .. }) => buckets.retain(|_| next_keep()),
        AggResult::Histogram(HistogramResult::Unkeyed { buckets }) => {
            buckets.retain(|_| next_keep());
        }
        AggResult::Histogram(HistogramResult::Keyed { buckets }) => {
            buckets.retain(|_, _| next_keep());
        }
        AggResult::DateHistogram(DateHistogramResult::Unkeyed { buckets }) => {
            buckets.retain(|_| next_keep());
        }
        AggResult::DateHistogram(DateHistogramResult::Keyed { buckets }) => {
            buckets.retain(|_, _| next_keep());
        }
        AggResult::AutoDateHistogram(AutoDateHistogramResult { buckets, .. }) => {
            buckets.retain(|_| next_keep());
        }
        _ => {}
    }
}

// ================================================================================================
// `bucket_sort` Execution
// ================================================================================================

/// `min_bucket` / `max_bucket` report the tied bucket keys as strings (`"150.0"`).
fn bucket_key_as_text(key: BucketKey) -> BucketKey {
    match key {
        BucketKey::Float(v) => BucketKey::String(format!("{v:?}")),
        BucketKey::Integer(v) => BucketKey::String(v.to_string()),
        BucketKey::Unsigned(v) => BucketKey::String(v.to_string()),
        BucketKey::Bool(v) => BucketKey::String(v.to_string()),
        s @ BucketKey::String(_) => s,
    }
}

fn compare_bucket_keys(a: &BucketKey, b: &BucketKey) -> Ordering {
    match (a, b) {
        (BucketKey::Integer(x), BucketKey::Integer(y)) => x.cmp(y),
        (BucketKey::Unsigned(x), BucketKey::Unsigned(y)) => x.cmp(y),
        (BucketKey::Float(x), BucketKey::Float(y)) => x.total_cmp(y),
        (BucketKey::Bool(x), BucketKey::Bool(y)) => x.cmp(y),
        _ => a.as_filter_string().cmp(&b.as_filter_string()),
    }
}

fn compare_opt_f64(a: Option<f64>, b: Option<f64>, dir: TermsOrderDir) -> Ordering {
    match (a, b) {
        (Some(x), Some(y)) => {
            let ord = x.total_cmp(&y);
            match dir {
                TermsOrderDir::Asc => ord,
                TermsOrderDir::Desc => ord.reverse(),
            }
        }
        // Missing values always sort last regardless of direction (OpenSearch semantics).
        (Some(_), None) => Ordering::Less,
        (None, Some(_)) => Ordering::Greater,
        (None, None) => Ordering::Equal,
    }
}

fn compute_sort_indices(
    buckets: &[ConstBucketView<'_>],
    spec: &BucketSortSpec,
    parsed_sort_paths: &[(Option<BucketsPath>, TermsOrderCriterion)],
) -> QuorixResult<Vec<usize>> {
    let mut keys_per_bucket: Vec<Vec<Option<f64>>> = Vec::with_capacity(buckets.len());
    for b in buckets {
        let mut vals = Vec::with_capacity(parsed_sort_paths.len());
        for (opt_path, _) in parsed_sort_paths {
            if let Some(path) = opt_path {
                let raw = resolve_bucket_metric_value(b, &path.segments, &path.raw)?;
                let eff = match (raw, spec.gap_policy) {
                    (Some(v), _) if v.is_finite() => Some(v),
                    (_, GapPolicy::InsertZeros) => Some(0.0),
                    _ => None,
                };
                vals.push(eff);
            } else {
                vals.push(None);
            }
        }
        keys_per_bucket.push(vals);
    }

    let mut indices: Vec<usize> = (0..buckets.len()).collect();
    if !parsed_sort_paths.is_empty() {
        indices.sort_by(|&i, &j| {
            for (ci, (_, crit)) in parsed_sort_paths.iter().enumerate() {
                let ord = match crit.key {
                    TermsOrderKey::Count => match crit.dir {
                        TermsOrderDir::Asc => buckets[i].doc_count.cmp(&buckets[j].doc_count),
                        TermsOrderDir::Desc => buckets[j].doc_count.cmp(&buckets[i].doc_count),
                    },
                    TermsOrderKey::Key => {
                        let base = compare_bucket_keys(&buckets[i].key, &buckets[j].key);
                        match crit.dir {
                            TermsOrderDir::Asc => base,
                            TermsOrderDir::Desc => base.reverse(),
                        }
                    }
                    TermsOrderKey::SubAgg(_) => {
                        compare_opt_f64(keys_per_bucket[i][ci], keys_per_bucket[j][ci], crit.dir)
                    }
                };
                if ord != Ordering::Equal {
                    return ord;
                }
            }
            Ordering::Equal
        });
    }

    let start = spec.from.min(indices.len());
    let sliced = match spec.size {
        Some(limit) => {
            let end = start.saturating_add(limit).min(indices.len());
            indices[start..end].to_vec()
        }
        None => indices[start..].to_vec(),
    };
    Ok(sliced)
}

fn reorder_vec<T>(items: &mut Vec<T>, indices: &[usize]) {
    let mut slots: Vec<Option<T>> = items.drain(..).map(Some).collect();
    let mut out = Vec::with_capacity(indices.len());
    for &idx in indices {
        if let Some(item) = slots[idx].take() {
            out.push(item);
        }
    }
    *items = out;
}

fn execute_bucket_sort(
    spec: &BucketSortSpec,
    sub_aggs: &AggTree,
    bucket_res: &mut AggResult,
) -> QuorixResult<()> {
    let mut parsed_sort_paths = Vec::with_capacity(spec.sort.len());
    for crit in &spec.sort {
        let opt_path = match &crit.key {
            TermsOrderKey::SubAgg(p) => {
                let parsed = parse_buckets_path(p)?;
                validate_path_against_tree(sub_aggs, &parsed.segments, &parsed.raw, true)?;
                Some(parsed)
            }
            TermsOrderKey::Count | TermsOrderKey::Key => None,
        };
        parsed_sort_paths.push((opt_path, crit.clone()));
    }

    let indices = {
        let views = const_bucket_views(bucket_res)
            .ok_or_else(|| agg_exec_err("bucket_sort requires a bucket aggregation"))?;
        compute_sort_indices(&views, spec, &parsed_sort_paths)?
    };

    match bucket_res {
        AggResult::Terms(TermsResult { buckets, .. }) => reorder_vec(buckets, &indices),
        AggResult::Histogram(HistogramResult::Unkeyed { buckets }) => {
            reorder_vec(buckets, &indices);
        }
        AggResult::Histogram(HistogramResult::Keyed { buckets }) => {
            let mut items: Vec<(String, _)> = std::mem::take(buckets).into_iter().collect();
            reorder_vec(&mut items, &indices);
            *buckets = items.into_iter().collect();
        }
        AggResult::DateHistogram(DateHistogramResult::Unkeyed { buckets }) => {
            reorder_vec(buckets, &indices);
        }
        AggResult::DateHistogram(DateHistogramResult::Keyed { buckets }) => {
            let mut items: Vec<(String, _)> = std::mem::take(buckets).into_iter().collect();
            reorder_vec(&mut items, &indices);
            *buckets = items.into_iter().collect();
        }
        AggResult::AutoDateHistogram(AutoDateHistogramResult { buckets, .. }) => {
            reorder_vec(buckets, &indices);
        }
        AggResult::Range(RangeResult::Unkeyed { buckets }) => reorder_vec(buckets, &indices),
        AggResult::Range(RangeResult::Keyed { buckets }) => {
            let mut items: Vec<(String, _)> = std::mem::take(buckets).into_iter().collect();
            reorder_vec(&mut items, &indices);
            *buckets = items.into_iter().collect();
        }
        AggResult::DateRange(DateRangeResult::Unkeyed { buckets }) => {
            reorder_vec(buckets, &indices);
        }
        AggResult::DateRange(DateRangeResult::Keyed { buckets }) => {
            let mut items: Vec<(String, _)> = std::mem::take(buckets).into_iter().collect();
            reorder_vec(&mut items, &indices);
            *buckets = items.into_iter().collect();
        }
        AggResult::IpRange(IpRangeResult::Unkeyed { buckets }) => reorder_vec(buckets, &indices),
        AggResult::IpRange(IpRangeResult::Keyed { buckets }) => {
            let mut items: Vec<(String, _)> = std::mem::take(buckets).into_iter().collect();
            reorder_vec(&mut items, &indices);
            *buckets = items.into_iter().collect();
        }
        AggResult::MultiTerms(res) => reorder_vec(&mut res.buckets, &indices),
        AggResult::RareTerms(res) => reorder_vec(&mut res.buckets, &indices),
        AggResult::SignificantTerms(res) | AggResult::SignificantText(res) => {
            reorder_vec(&mut res.buckets, &indices);
        }
        AggResult::AdjacencyMatrix(res) => reorder_vec(&mut res.buckets, &indices),
        AggResult::Composite(res) => reorder_vec(&mut res.buckets, &indices),
        AggResult::GeoDistance(crate::ast::GeoDistanceResult::Unkeyed { buckets }) => {
            reorder_vec(buckets, &indices);
        }
        AggResult::GeoDistance(crate::ast::GeoDistanceResult::Keyed { buckets }) => {
            let mut items: Vec<(String, _)> = std::mem::take(buckets).into_iter().collect();
            reorder_vec(&mut items, &indices);
            *buckets = items.into_iter().collect();
        }
        AggResult::GeohashGrid(res) | AggResult::GeotileGrid(res) | AggResult::GeohexGrid(res) => {
            reorder_vec(&mut res.buckets, &indices)
        }
        AggResult::Filters(crate::ast::FiltersResult::Anonymous { buckets }) => {
            reorder_vec(buckets, &indices);
        }
        AggResult::Filters(crate::ast::FiltersResult::Keyed { buckets }) => {
            let mut items: Vec<(String, _)> = std::mem::take(buckets).into_iter().collect();
            reorder_vec(&mut items, &indices);
            *buckets = items.into_iter().collect();
        }
        AggResult::Filter(_)
        | AggResult::Missing(_)
        | AggResult::Global(_)
        | AggResult::Sampler(_)
        | AggResult::DiversifiedSampler(_)
        | AggResult::Nested(_)
        | AggResult::ReverseNested(_)
        | AggResult::Children(_)
        | AggResult::Parent(_)
        | AggResult::Metric(_)
        | AggResult::ScriptedMetric(_)
        | AggResult::Pipeline(_) => {
            return Err(agg_exec_err("bucket_sort requires a bucket aggregation"));
        }
    }
    Ok(())
}

#[cfg(test)]
mod percentile_pick_tests {
    use super::exact_percentile;

    #[test]
    fn percentiles_bucket_rounds_like_java_math_round() {
        let data = [24.5, 34.5, 44.5, 54.5];
        let pick = |p| exact_percentile(&data, p).unwrap();
        assert_eq!(pick(1.0), 24.5);
        assert_eq!(pick(25.0), 34.5);
        assert_eq!(pick(50.0), 44.5);
        assert_eq!(pick(75.0), 44.5);
        assert_eq!(pick(95.0), 54.5);
        assert_eq!(pick(100.0), 54.5);
    }
}

#[cfg(test)]
mod bucket_key_path_tests {
    use super::{bucket_key_matches, quoted_bucket_key};
    use crate::ast::BucketKey;

    #[test]
    fn only_single_quoted_keys_select_a_bucket_by_its_string_form() {
        assert_eq!(quoted_bucket_key("'bcd'"), Some("bcd"));
        assert_eq!(quoted_bucket_key("\"bcd\""), None);
        assert_eq!(quoted_bucket_key("bcd"), None);
        assert!(bucket_key_matches(&BucketKey::String("bcd".into()), "bcd"));
        assert!(bucket_key_matches(&BucketKey::Integer(5), "5"));
        assert!(!bucket_key_matches(&BucketKey::Integer(5), "5.0"));
        assert!(bucket_key_matches(&BucketKey::Float(5.0), "5.0"));
        assert!(!bucket_key_matches(&BucketKey::String("abc".into()), "bcd"));
    }
}

#[cfg(test)]
mod moving_avg_prediction_tests {
    use super::moving_avg_predictions;
    use crate::ast::MovingFnBuiltin;

    #[test]
    fn simple_model_repeats_the_average() {
        let got = moving_avg_predictions(&[1.0, 2.0, 3.0], MovingFnBuiltin::UnweightedAvg, 2)
            .expect("forecast");
        assert_eq!(got, vec![Some(2.0), Some(2.0)]);
    }

    #[test]
    fn holt_model_extends_the_trend_from_the_level() {
        let builtin = MovingFnBuiltin::Holt {
            alpha: 0.5,
            beta: 0.5,
        };
        // level 1 -> 2.0 (trend 0.5) -> 3.75 (trend 1.125)
        let got = moving_avg_predictions(&[1.0, 3.0, 5.0], builtin, 2).expect("forecast");
        assert_eq!(got, vec![Some(3.75), Some(4.875)]);
    }

    #[test]
    fn no_values_give_no_forecast() {
        let got = moving_avg_predictions(&[], MovingFnBuiltin::UnweightedAvg, 2).expect("forecast");
        assert_eq!(got, vec![None, None]);
    }
}
