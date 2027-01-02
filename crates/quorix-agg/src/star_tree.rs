//! Section 11 (`STAR_TREE`) aggregation routing and mandatory `.del`/DLS/FLS/masking fallback
//!.
//!
//! Strictly 100% safe Rust (`#![deny(unsafe_code)]`, zero `unsafe` blocks).

use std::cmp::Ordering;
use std::collections::BTreeMap;
use std::sync::Arc;

use hashbrown::HashMap;
use quorix_common::{CircuitBreakerRegistry, QuorixResult, SecurityContext};
use quorix_index::{
    DateCalendarGranularity, ScopedStarTree, SegmentReader, StarTreeDimensionKind,
    StarTreeMetricAgg, StarTreeMetricKind,
};

use crate::ast::{
    AggKind, AggResult, AggSpec, AggTree, BucketKey, CalendarInterval, DateHistogramBucket,
    DateHistogramResult, DateHistogramSpec, FieldMetricSpec, MetricAggSpec, MetricResult,
    TermsAggSpec, TermsBucket, TermsResult,
};
use crate::executor::execute_aggs_with_masks;
use crate::histogram::{format_epoch_millis, next_calendar_ms};
use crate::traits::{AggContext, too_many_buckets_error};
use quorix_query::SelectionMask;

/// Diagnostics emitted by [`execute_aggs_with_star_tree_stats`] proving whether `STAR_TREE`
/// or the standard 1024-doc fallback scan executed each segment.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct StarTreeExecutionStats {
    /// Number of segments served directly by Section 11 (`STAR_TREE`).
    pub star_tree_segments_used: usize,
    /// Number of segments routed through the standard 1024-doc fallback scan.
    pub fallback_segments_used: usize,
    /// Total 32-byte `StarTreeNode`s visited across all fast-path evaluations.
    pub star_tree_nodes_visited: u64,
    /// Total pre-aggregated star-docs merged across all fast-path evaluations.
    pub star_tree_agg_docs_merged: u64,
}

/// Maps an OpenSearch [`CalendarInterval`] to a star-tree [`DateCalendarGranularity`].
#[must_use]
pub const fn calendar_to_star_tree_granularity(
    interval: CalendarInterval,
) -> Option<DateCalendarGranularity> {
    match interval {
        CalendarInterval::Minute => Some(DateCalendarGranularity::Minute),
        CalendarInterval::Hour => Some(DateCalendarGranularity::Hour),
        CalendarInterval::Day => Some(DateCalendarGranularity::Day),
        CalendarInterval::Month => Some(DateCalendarGranularity::Month),
        CalendarInterval::Quarter => Some(DateCalendarGranularity::Quarter),
        CalendarInterval::Year => Some(DateCalendarGranularity::Year),
        CalendarInterval::Week | CalendarInterval::Second => None,
    }
}

/// Executes `tree` across `segments` using Section 11 (`STAR_TREE`) when ALL segments provide
/// a compatible [`ScopedStarTree`] and no deletions/DLS/FLS/masking restrictions apply,
/// falling back seamlessly to the standard 1024-doc scan otherwise.
pub fn execute_aggs_with_star_tree_stats(
    tree: &AggTree,
    segments: &[Arc<dyn SegmentReader>],
    sec: &SecurityContext,
    breaker: Option<&CircuitBreakerRegistry>,
) -> QuorixResult<(BTreeMap<String, AggResult>, StarTreeExecutionStats)> {
    execute_aggs_with_star_tree_stats_cancel(tree, segments, sec, breaker, None)
}

/// [`execute_aggs_with_star_tree_stats`] with a request cancellation token.
pub fn execute_aggs_with_star_tree_stats_cancel(
    tree: &AggTree,
    segments: &[Arc<dyn SegmentReader>],
    sec: &SecurityContext,
    breaker: Option<&CircuitBreakerRegistry>,
    cancel: Option<&quorix_common::CancellationToken>,
) -> QuorixResult<(BTreeMap<String, AggResult>, StarTreeExecutionStats)> {
    execute_aggs_with_star_tree_stats_cancel_and_analyzers(
        tree, segments, sec, breaker, cancel, None,
    )
}

/// [`execute_aggs_with_star_tree_stats_cancel`] using an index analyzer registry on fallback.
pub fn execute_aggs_with_star_tree_stats_cancel_and_analyzers(
    tree: &AggTree,
    segments: &[Arc<dyn SegmentReader>],
    sec: &SecurityContext,
    breaker: Option<&CircuitBreakerRegistry>,
    cancel: Option<&quorix_common::CancellationToken>,
    analyzers: Option<&quorix_query::AnalyzerRegistry>,
) -> QuorixResult<(BTreeMap<String, AggResult>, StarTreeExecutionStats)> {
    if !segments.is_empty()
        && !tree.is_empty()
        && !sec.has_dls()
        && tree_is_star_tree_eligible(tree)
        && let Some((results, stats)) = try_execute_via_star_tree(tree, segments, sec, breaker)?
    {
        return Ok((results, stats));
    }

    let results = crate::executor::execute_aggs_all_docs_fallback_with_analyzers(
        tree, segments, sec, breaker, cancel, analyzers,
    )?;
    let stats = StarTreeExecutionStats {
        star_tree_segments_used: 0,
        fallback_segments_used: segments.len(),
        star_tree_nodes_visited: 0,
        star_tree_agg_docs_merged: 0,
    };
    Ok((results, stats))
}

/// Checks whether the entire [`AggTree`] shape is eligible for star-tree fast-path execution.
fn tree_is_star_tree_eligible(tree: &AggTree) -> bool {
    for (_, spec) in tree.iter() {
        let AggSpec {
            kind,
            sub_aggs,
            value_sources,
            meta,
        } = spec;
        if !sub_aggs.is_empty() || !value_sources.is_empty() || meta.is_some() {
            return false;
        }
        match kind {
            AggKind::Metric(m) => {
                let ok = match m {
                    MetricAggSpec::Sum(f)
                    | MetricAggSpec::Min(f)
                    | MetricAggSpec::Max(f)
                    | MetricAggSpec::Avg(f)
                    | MetricAggSpec::ValueCount(f)
                    | MetricAggSpec::Stats(f) => is_field_metric_eligible(f),
                    MetricAggSpec::ExtendedStats(_)
                    | MetricAggSpec::WeightedAvg(_)
                    | MetricAggSpec::Cardinality(_)
                    | MetricAggSpec::Percentiles(_)
                    | MetricAggSpec::PercentileRanks(_)
                    | MetricAggSpec::TopHits(_)
                    | MetricAggSpec::TopMetrics(_)
                    | MetricAggSpec::GeoBounds(_)
                    | MetricAggSpec::GeoCentroid(_)
                    | MetricAggSpec::MatrixStats(_)
                    | MetricAggSpec::MedianAbsoluteDeviation(_)
                    | MetricAggSpec::VariableWidthHistogram(_) => false,
                };
                if !ok {
                    return false;
                }
            }
            AggKind::ScriptedMetric(_) => return false,
            AggKind::DateHistogram(dh) => {
                if !is_date_histogram_eligible(dh) {
                    return false;
                }
            }
            AggKind::Terms(t) => {
                if !is_terms_eligible(t) {
                    return false;
                }
            }
            AggKind::MultiTerms(_)
            | AggKind::RareTerms(_)
            | AggKind::SignificantTerms(_)
            | AggKind::SignificantText(_)
            | AggKind::AdjacencyMatrix(_)
            | AggKind::Histogram(_)
            | AggKind::AutoDateHistogram(_)
            | AggKind::Range(_)
            | AggKind::DateRange(_)
            | AggKind::IpRange(_)
            | AggKind::Composite(_)
            | AggKind::Filter(_)
            | AggKind::Filters(_)
            | AggKind::Missing(_)
            | AggKind::Global(_)
            | AggKind::Sampler(_)
            | AggKind::DiversifiedSampler(_)
            | AggKind::GeoDistance(_)
            | AggKind::GeohashGrid(_)
            | AggKind::GeotileGrid(_)
            | AggKind::GeohexGrid(_)
            | AggKind::Nested(_)
            | AggKind::ReverseNested(_)
            | AggKind::Children(_)
            | AggKind::Parent(_)
            | AggKind::Pipeline(_) => return false,
        }
    }
    true
}

/// Exhaustive allow list over every [`FieldMetricSpec`] field: any new field fails to compile
/// until classified here.
fn is_field_metric_eligible(f: &FieldMetricSpec) -> bool {
    let FieldMetricSpec {
        field: _,
        missing,
        format,
        value_type,
        script,
    } = f;
    missing.is_none() && format.is_none() && value_type.is_none() && script.is_none()
}

/// Exhaustive allow list over every [`DateHistogramSpec`] field: any new field fails to compile
/// until classified here.
fn is_date_histogram_eligible(dh: &DateHistogramSpec) -> bool {
    let DateHistogramSpec {
        field: _,
        fixed_interval,
        calendar_interval,
        time_zone,
        offset,
        min_doc_count: _,
        extended_bounds,
        hard_bounds,
        format,
        keyed: _,
        missing,
        order,
    } = dh;
    fixed_interval.is_none()
        && time_zone.is_none()
        && offset.is_none()
        && extended_bounds.is_none()
        && hard_bounds.is_none()
        && format.is_none()
        && missing.is_none()
        && order.is_empty()
        && calendar_interval
            .and_then(calendar_to_star_tree_granularity)
            .is_some()
}

/// Exhaustive allow list over every [`TermsAggSpec`] field: any new field fails to compile until
/// classified here.
fn is_terms_eligible(t: &TermsAggSpec) -> bool {
    let TermsAggSpec {
        field: _,
        size: _,
        shard_size,
        min_doc_count: _,
        shard_min_doc_count,
        show_term_doc_count_error: _,
        order,
        include,
        exclude,
        missing,
        collect_mode: _,
        script,
        global_ordinals: _,
    } = t;
    shard_size.is_none()
        && shard_min_doc_count.is_none()
        && order.is_empty()
        && include.is_none()
        && exclude.is_none()
        && missing.is_none()
        && script.is_none()
}

fn star_tree_supports_tree(st: &ScopedStarTree<'_>, tree: &AggTree) -> bool {
    let header = st.header();
    for (_, spec) in tree.iter() {
        match &spec.kind {
            AggKind::Metric(m) => {
                let (field, needed) = match m {
                    MetricAggSpec::Sum(f) => (f.field.as_str(), StarTreeMetricKind::Sum),
                    MetricAggSpec::Min(f) => (f.field.as_str(), StarTreeMetricKind::Min),
                    MetricAggSpec::Max(f) => (f.field.as_str(), StarTreeMetricKind::Max),
                    MetricAggSpec::Avg(f) => (f.field.as_str(), StarTreeMetricKind::Avg),
                    MetricAggSpec::ValueCount(f) => {
                        (f.field.as_str(), StarTreeMetricKind::ValueCount)
                    }
                    MetricAggSpec::Stats(f) => (f.field.as_str(), StarTreeMetricKind::Sum),
                    _ => return false,
                };
                let Some(m_idx) = header.metric_index(field) else {
                    return false;
                };
                if !header.metrics[m_idx].supports(needed) {
                    return false;
                }
                if matches!(m, MetricAggSpec::Stats(_)) {
                    let ms = &header.metrics[m_idx];
                    if !ms.supports(StarTreeMetricKind::Min)
                        || !ms.supports(StarTreeMetricKind::Max)
                        || !ms.supports(StarTreeMetricKind::Avg)
                        || !ms.supports(StarTreeMetricKind::Count)
                    {
                        return false;
                    }
                }
            }
            AggKind::DateHistogram(dh) => {
                let Some(gran) = dh
                    .calendar_interval
                    .and_then(calendar_to_star_tree_granularity)
                else {
                    return false;
                };
                let Some(d_idx) = header.dimension_index(&dh.field) else {
                    return false;
                };
                let dim = &header.ordered_dimensions[d_idx];
                if dim.dimension_kind() != Some(StarTreeDimensionKind::Date)
                    || dim.calendar_granularity() != Some(gran)
                {
                    return false;
                }
            }
            AggKind::Terms(t) => {
                let Some(d_idx) = header.dimension_index(&t.field) else {
                    return false;
                };
                if header.ordered_dimensions[d_idx].dimension_kind()
                    != Some(StarTreeDimensionKind::Keyword)
                {
                    return false;
                }
            }
            _ => return false,
        }
    }
    true
}

fn try_execute_via_star_tree(
    tree: &AggTree,
    segments: &[Arc<dyn SegmentReader>],
    sec: &SecurityContext,
    breaker: Option<&CircuitBreakerRegistry>,
) -> QuorixResult<Option<(BTreeMap<String, AggResult>, StarTreeExecutionStats)>> {
    // Gate 1: every segment must yield a valid fail-closed ScopedStarTree supporting every agg.
    let mut scoped_trees: Vec<ScopedStarTree<'_>> = Vec::with_capacity(segments.len());
    for seg in segments {
        let Some(st) = seg.star_tree_default(sec) else {
            return Ok(None);
        };
        if !star_tree_supports_tree(&st, tree) {
            return Ok(None);
        }
        scoped_trees.push(st);
    }

    let mut stats = StarTreeExecutionStats {
        star_tree_segments_used: scoped_trees.len(),
        fallback_segments_used: 0,
        star_tree_nodes_visited: 0,
        star_tree_agg_docs_merged: 0,
    };
    let mut out = BTreeMap::new();

    for (name, spec) in tree.iter() {
        match &spec.kind {
            AggKind::Metric(m) => {
                let field = match m {
                    MetricAggSpec::Sum(f)
                    | MetricAggSpec::Min(f)
                    | MetricAggSpec::Max(f)
                    | MetricAggSpec::Avg(f)
                    | MetricAggSpec::ValueCount(f)
                    | MetricAggSpec::Stats(f) => f.field.as_str(),
                    _ => unreachable!("filtered by eligibility"),
                };
                let mut merged = StarTreeMetricAgg::EMPTY;
                for st in &scoped_trees {
                    let (_docs, agg, eval_stats) = st.eval_metric(Some(field), &[])?;
                    stats.star_tree_nodes_visited += eval_stats.nodes_visited;
                    stats.star_tree_agg_docs_merged += eval_stats.agg_docs_merged;
                    merged.merge(&agg);
                }
                let result = match m {
                    MetricAggSpec::Sum(_) => MetricResult::Single {
                        value: Some(if merged.count == 0 { 0.0 } else { merged.sum }),
                        value_as_string: None,
                    },
                    MetricAggSpec::Min(_) => MetricResult::Single {
                        value: (merged.count > 0).then_some(merged.min),
                        value_as_string: None,
                    },
                    MetricAggSpec::Max(_) => MetricResult::Single {
                        value: (merged.count > 0).then_some(merged.max),
                        value_as_string: None,
                    },
                    MetricAggSpec::Avg(_) => MetricResult::Single {
                        value: merged.avg(),
                        value_as_string: None,
                    },
                    MetricAggSpec::ValueCount(_) => MetricResult::ValueCount {
                        value: merged.count,
                    },
                    MetricAggSpec::Stats(_) => MetricResult::Stats {
                        count: merged.count,
                        min: (merged.count > 0).then_some(merged.min),
                        max: (merged.count > 0).then_some(merged.max),
                        avg: merged.avg(),
                        sum: if merged.count == 0 { 0.0 } else { merged.sum },
                        min_as_string: None,
                        max_as_string: None,
                        avg_as_string: None,
                        sum_as_string: None,
                    },
                    _ => unreachable!(),
                };
                out.insert(name.clone(), AggResult::Metric(result));
            }
            AggKind::DateHistogram(dh) => {
                let cal = dh
                    .calendar_interval
                    .expect("calendar interval validated by eligibility");
                let mut counts: BTreeMap<i64, u64> = BTreeMap::new();
                for st in &scoped_trees {
                    let (buckets, eval_stats) = st.eval_date_histogram(&dh.field, None, &[])?;
                    stats.star_tree_nodes_visited += eval_stats.nodes_visited;
                    stats.star_tree_agg_docs_merged += eval_stats.agg_docs_merged;
                    for b in buckets {
                        *counts.entry(b.key_ms).or_insert(0) += b.doc_count;
                    }
                }
                let utc = &jiff::tz::TimeZone::UTC;
                let mut buckets = Vec::with_capacity(counts.len());
                if dh.min_doc_count == 0
                    && let (Some(&first), Some(&last)) =
                        (counts.keys().next(), counts.keys().next_back())
                {
                    let limit = AggContext::new(breaker).max_buckets();
                    let mut key = first;
                    while key <= last {
                        if buckets.len() as u64 >= limit {
                            return Err(too_many_buckets_error(limit, limit.saturating_add(1)));
                        }
                        let doc_count = counts.get(&key).copied().unwrap_or(0);
                        buckets.push(DateHistogramBucket {
                            key,
                            key_as_string: format_epoch_millis(key, utc),
                            doc_count,
                            sub_aggs: BTreeMap::new(),
                        });
                        let next = next_calendar_ms(key, cal, utc)?;
                        if next <= key {
                            break;
                        }
                        key = next;
                    }
                } else {
                    for (key_ms, doc_count) in counts {
                        if doc_count < dh.min_doc_count {
                            continue;
                        }
                        buckets.push(DateHistogramBucket {
                            key: key_ms,
                            key_as_string: format_epoch_millis(key_ms, utc),
                            doc_count,
                            sub_aggs: BTreeMap::new(),
                        });
                    }
                }
                let result = if dh.keyed {
                    let mut keyed_map = indexmap::IndexMap::new();
                    for b in buckets {
                        keyed_map.insert(b.key_as_string.clone(), b);
                    }
                    DateHistogramResult::Keyed { buckets: keyed_map }
                } else {
                    DateHistogramResult::Unkeyed { buckets }
                };
                out.insert(name.clone(), AggResult::DateHistogram(result));
            }
            AggKind::Terms(t) => {
                let mut counts: HashMap<String, u64> = HashMap::new();
                for st in &scoped_trees {
                    let (buckets, eval_stats) = st.eval_terms(&t.field, None, &[])?;
                    stats.star_tree_nodes_visited += eval_stats.nodes_visited;
                    stats.star_tree_agg_docs_merged += eval_stats.agg_docs_merged;
                    for b in buckets {
                        *counts.entry(b.key).or_insert(0) += b.doc_count;
                    }
                }
                let mut entries: Vec<(String, u64)> = counts
                    .into_iter()
                    .filter(|(_, c)| *c >= t.min_doc_count)
                    .collect();
                entries.sort_by(|a, b| match b.1.cmp(&a.1) {
                    Ordering::Equal => a.0.cmp(&b.0),
                    other => other,
                });
                let sum_other_doc_count: u64 = entries.iter().skip(t.size).map(|(_, c)| *c).sum();
                entries.truncate(t.size);
                let buckets = entries
                    .into_iter()
                    .map(|(k, doc_count)| TermsBucket {
                        key: BucketKey::String(k),
                        key_as_string: None,
                        doc_count,
                        doc_count_error_upper_bound: t.show_term_doc_count_error.then_some(0),
                        sub_aggs: BTreeMap::new(),
                    })
                    .collect();
                out.insert(
                    name.clone(),
                    AggResult::Terms(TermsResult {
                        doc_count_error_upper_bound: 0,
                        sum_other_doc_count,
                        buckets,
                    }),
                );
            }
            _ => unreachable!(),
        }
    }

    Ok(Some((out, stats)))
}

// Keep execute_aggs_with_masks referenced so no dead-code warnings occur when re-exported.
#[allow(dead_code)]
fn _keep_masks_link<F: FnMut(usize, u32, &mut SelectionMask)>(
    tree: &AggTree,
    segments: &[Arc<dyn SegmentReader>],
    sec: &SecurityContext,
    breaker: Option<&CircuitBreakerRegistry>,
    fill_mask: F,
) -> QuorixResult<BTreeMap<String, AggResult>> {
    execute_aggs_with_masks(tree, segments, sec, breaker, fill_mask)
}
