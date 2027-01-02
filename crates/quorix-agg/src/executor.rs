//! Multi-segment metric aggregation coordinator.
//!
//! Orchestrates per-segment 1024-doc [`SelectionMask`] scans through [`SegmentReader`]'s
//! fail-closed scoped Doc Values API, accounts accumulator memory against
//! [`CircuitBreakerRegistry`] (`BreakerKind::Request`) with RAII release guards, and merges
//! segment accumulators via [`AnyMetricAccumulator::merge_same`].

use std::collections::BTreeMap;
use std::sync::Arc;

use quorix_common::{CircuitBreakerRegistry, QuorixError, QuorixResult, SecurityContext};
use quorix_index::{ColumnKind, SegmentReader};
use quorix_query::{MICRO_BATCH_DOCS, MICRO_BATCH_WORDS, SelectionMask, parallel_map_indices};

use crate::match_source::{MatchSource, matches_or_none};
use crate::parallel::{
    intra_segment_worker_count, parallel_window_chunks, should_parallelize,
    should_parallelize_intra_segment,
};

use crate::advanced_buckets::{
    execute_adjacency_matrix_agg, execute_multi_terms_agg, execute_significant_terms_agg,
    execute_significant_text_agg, execute_significant_text_agg_async, rare_terms_and_frequent,
};
use crate::ast::{
    AggKind, AggResult, AggTree, MedianAbsoluteDeviationSpec, MetricAggSpec, MetricResult,
    format_optional_value,
};
use crate::cardinality::CardinalityAccumulator;
use crate::composite::execute_composite_agg;
use crate::geo_buckets::{
    execute_geo_distance_agg, execute_geohash_grid_agg, execute_geohex_grid_agg,
    execute_geotile_grid_agg,
};
use crate::geo_matrix::{GeoBoundsAccumulator, GeoCentroidAccumulator, MatrixStatsAccumulator};
use crate::histogram::{
    auto_date_histogram_with_times, execute_date_histogram_agg_matched, execute_histogram_agg,
};
use crate::metrics::{AnyMetricAccumulator, effective_mask_1024, load_single_valued_f64_batch};
use crate::partial::MetricState;
use crate::percentiles::{
    NumericSketchRunner, PercentileRanksAccumulator, PercentileSketch, PercentilesAccumulator,
    TDigest, account_sketch_growth, digest_absolute_deviation,
};
use crate::pipeline::{resolve_and_execute_pipelines, strip_pipeline_sub_aggs};
use crate::range_agg::{execute_date_range_agg, execute_ip_range_agg, execute_range_agg};
use crate::terms::execute_terms_agg_matched;
use crate::top_hits::{TopHitsCollector, TopMetricsCollector};
use crate::traits::{
    AggContext, AggMemoryTracker, DeclaredFields, MetricAccumulator, SegmentAggregator,
};
use crate::wrapper_buckets::{
    execute_diversified_sampler_agg, execute_filter_agg, execute_filters_agg, execute_global_agg,
    execute_missing_agg, execute_sampler_agg,
};

/// Below this many documents, sum-like metrics run in document order so their last digits
/// match the reference.
pub(crate) const ORDERED_SUM_PARALLEL_MIN_DOCS: u64 = 2_000_000;

enum FusedSketchAcc {
    Percentiles(PercentilesAccumulator),
    Ranks(PercentileRanksAccumulator),
}

impl FusedSketchAcc {
    fn new(spec: &MetricAggSpec) -> Self {
        match spec {
            MetricAggSpec::Percentiles(s) => {
                Self::Percentiles(PercentilesAccumulator::new(s.clone()))
            }
            MetricAggSpec::PercentileRanks(s) => {
                Self::Ranks(PercentileRanksAccumulator::new(s.clone()))
            }
            _ => unreachable!("fused sketch accumulator only for percentiles/percentile_ranks"),
        }
    }

    fn sketch(&self) -> &PercentileSketch {
        match self {
            Self::Percentiles(a) => a.sketch(),
            Self::Ranks(a) => a.sketch(),
        }
    }

    fn sketch_mut(&mut self) -> &mut PercentileSketch {
        match self {
            Self::Percentiles(a) => a.sketch_mut(),
            Self::Ranks(a) => a.sketch_mut(),
        }
    }

    fn merge(&mut self, other: &Self) {
        match (self, other) {
            (Self::Percentiles(a), Self::Percentiles(b)) => {
                MetricAccumulator::merge(a, b);
            }
            (Self::Ranks(a), Self::Ranks(b)) => {
                MetricAccumulator::merge(a, b);
            }
            _ => {}
        }
    }

    fn next_shard(&mut self) {
        match self {
            Self::Percentiles(a) => a.next_shard(),
            Self::Ranks(a) => a.next_shard(),
        }
    }

    fn account_growth(&mut self, tracker: &mut AggMemoryTracker<'_>) -> QuorixResult<()> {
        match self {
            Self::Percentiles(a) => a.account_growth(tracker),
            Self::Ranks(a) => a.account_growth(tracker),
        }
    }

    fn estimated_bytes(&self) -> u64 {
        match self {
            Self::Percentiles(a) => MetricAccumulator::estimated_bytes(a),
            Self::Ranks(a) => MetricAccumulator::estimated_bytes(a),
        }
    }

    fn state(&self) -> MetricState {
        match self {
            Self::Percentiles(a) => MetricState::of_sketches(a.shard_sketches()),
            Self::Ranks(a) => MetricState::of_sketches(a.shard_sketches()),
        }
    }

    fn finalize(&self) -> MetricResult {
        match self {
            Self::Percentiles(a) => MetricAccumulator::finalize(a),
            Self::Ranks(a) => MetricAccumulator::finalize(a),
        }
    }
}

fn sketch_field_and_missing(spec: &MetricAggSpec) -> (&str, Option<f64>) {
    match spec {
        MetricAggSpec::Percentiles(s) => (&s.field, s.missing),
        MetricAggSpec::PercentileRanks(s) => (&s.field, s.missing),
        _ => unreachable!("fused sketch spec must be percentiles/percentile_ranks"),
    }
}

/// Group of unary metric accumulators and percentile sketches sharing a single-valued numeric
/// Doc Values column so each 1024-doc window is decoded once and fanned out to all consumers.
struct SharedNumericColumnGroup {
    sketch_with_dv: usize,
    render: crate::metrics::Render,
    acc_indices: Vec<usize>,
    sketch_indices: Vec<usize>,
}

/// Partitions segment unary accumulators and fused sketch runners into shared single-valued
/// numeric column groups (when at least 2 consumers share a field) plus unshared leftovers.
fn build_shared_numeric_groups(
    seg_accs: &[AnyMetricAccumulator],
    fused_specs: &[(&String, &MetricAggSpec)],
    runners: &[NumericSketchRunner<'_>],
) -> (Vec<SharedNumericColumnGroup>, Vec<usize>, Vec<usize>) {
    let mut grouped_acc = vec![false; seg_accs.len()];
    let mut grouped_sketch = vec![false; runners.len()];
    let mut groups: Vec<SharedNumericColumnGroup> = Vec::new();

    if !seg_accs.is_empty() && !runners.is_empty() {
        for (sk_idx, runner) in runners.iter().enumerate() {
            if grouped_sketch[sk_idx] || !runner.is_single_valued_numeric() {
                continue;
            }
            let Some(dv) = runner.dv() else {
                continue;
            };
            let (field, _) = sketch_field_and_missing(fused_specs[sk_idx].1);
            let mut acc_indices = Vec::new();
            for (acc_idx, acc) in seg_accs.iter().enumerate() {
                if !grouped_acc[acc_idx]
                    && let Some(spec) = acc.field_spec()
                    && spec.field == field
                {
                    acc_indices.push(acc_idx);
                }
            }
            if acc_indices.is_empty() {
                continue;
            }
            let mut sketch_indices = vec![sk_idx];
            for (other_idx, other_runner) in runners.iter().enumerate().skip(sk_idx + 1) {
                if !grouped_sketch[other_idx]
                    && other_runner.is_single_valued_numeric()
                    && sketch_field_and_missing(fused_specs[other_idx].1).0 == field
                {
                    sketch_indices.push(other_idx);
                }
            }
            for &ai in &acc_indices {
                grouped_acc[ai] = true;
            }
            for &si in &sketch_indices {
                grouped_sketch[si] = true;
            }
            groups.push(SharedNumericColumnGroup {
                sketch_with_dv: sk_idx,
                render: crate::metrics::Render::for_column(dv.column_kind(), None),
                acc_indices,
                sketch_indices,
            });
        }
    }

    let unshared_accs = (0..seg_accs.len()).filter(|&i| !grouped_acc[i]).collect();
    let unshared_sketches = (0..runners.len()).filter(|&i| !grouped_sketch[i]).collect();
    (groups, unshared_accs, unshared_sketches)
}

#[inline]
fn compact_f64_window(
    raw: &[f64; MICRO_BATCH_DOCS],
    presence: &[u64; MICRO_BATCH_WORDS],
    packed: &mut [f64; MICRO_BATCH_DOCS],
) -> (usize, u32) {
    let mut count = 0_usize;
    for (word_idx, &w_bits) in presence.iter().enumerate() {
        if w_bits == 0 {
            continue;
        }
        let base = word_idx << 6;
        if w_bits == u64::MAX {
            packed[count..count + 64].copy_from_slice(&raw[base..base + 64]);
            count += 64;
        } else {
            let mut w = w_bits;
            while w != 0 {
                let bit = w.trailing_zeros() as usize;
                packed[count] = raw[base + bit];
                count += 1;
                w &= w - 1;
            }
        }
    }
    (count, count as u32)
}

/// Executes all aggregations in `tree` over all live/permitted documents across `segments`.
///
/// Automatically routes eligible `match_all` metric, `date_histogram`, and `terms` aggregations
/// through Section 11 (`STAR_TREE`) when all segments provide a compatible fail-closed
/// [`quorix_index::ScopedStarTree`], seamlessly falling back to the standard 1024-doc scan when
/// deletions, DLS, FLS/masking, or unsupported aggregation shapes are present.
///
/// Memory used by segment and shard accumulators is reserved against `BreakerKind::Request` on
/// `breaker` (when provided) and automatically released via RAII when this function returns.
pub fn execute_aggs(
    tree: &AggTree,
    segments: &[Arc<dyn SegmentReader>],
    sec: &SecurityContext,
    breaker: Option<&CircuitBreakerRegistry>,
) -> QuorixResult<BTreeMap<String, AggResult>> {
    let (results, _stats) =
        crate::star_tree::execute_aggs_with_star_tree_stats(tree, segments, sec, breaker)?;
    Ok(results)
}

/// Test-only helper executing `tree` through the reference multi-pass path with caller masks.
#[doc(hidden)]
pub fn execute_aggs_reference_with_masks<F>(
    tree: &AggTree,
    segments: &[Arc<dyn SegmentReader>],
    sec: &SecurityContext,
    breaker: Option<&CircuitBreakerRegistry>,
    fill_mask: F,
) -> QuorixResult<BTreeMap<String, AggResult>>
where
    F: FnMut(usize, u32, &mut SelectionMask),
{
    let ctx = AggContext::new(breaker).without_one_pass();
    execute_aggs_inner(tree, segments, sec, ctx, None, fill_mask)
}

/// Test-only helper executing `tree` through the reference multi-pass path (bypassing one-pass
/// batching) so parity tests can compare results bit-for-bit.
#[doc(hidden)]
pub fn execute_aggs_reference(
    tree: &AggTree,
    segments: &[Arc<dyn SegmentReader>],
    sec: &SecurityContext,
    breaker: Option<&CircuitBreakerRegistry>,
) -> QuorixResult<BTreeMap<String, AggResult>> {
    let all = MatchSource::all(segments.len());
    let ctx = AggContext::new(breaker).without_one_pass();
    execute_aggs_inner(tree, segments, sec, ctx, Some(&all), all.fill_fn())
}

/// Internal fallback entry point executing the standard 1024-doc scan without `STAR_TREE`
/// recursion.
pub(crate) fn execute_aggs_all_docs_fallback_with_analyzers(
    tree: &AggTree,
    segments: &[Arc<dyn SegmentReader>],
    sec: &SecurityContext,
    breaker: Option<&CircuitBreakerRegistry>,
    cancel: Option<&quorix_common::CancellationToken>,
    analyzers: Option<&quorix_query::AnalyzerRegistry>,
) -> QuorixResult<BTreeMap<String, AggResult>> {
    let all = MatchSource::all(segments.len());
    execute_aggs_with_matches_and_scores_and_analyzers(
        tree,
        segments,
        sec,
        breaker,
        cancel,
        analyzers,
        &all,
        |_, _| 1.0_f32,
    )
}

/// Executes all aggregations in `tree` over `segments` using caller-supplied per-batch
/// [`SelectionMask`] filters.
///
/// `fill_mask(segment_index, base_doc, &mut mask)` populates the candidate mask for each
/// `[base_doc, base_doc + 1024)` window; the mask is cleared before each call.
///
/// Under active DLS or tombstones, `SegmentReader::effective_live_docs(sec)` is always intersected
/// inside the scoped Doc Values view, so forbidden or deleted documents are never exposed.
pub fn execute_aggs_with_masks<F>(
    tree: &AggTree,
    segments: &[Arc<dyn SegmentReader>],
    sec: &SecurityContext,
    breaker: Option<&CircuitBreakerRegistry>,
    fill_mask: F,
) -> QuorixResult<BTreeMap<String, AggResult>>
where
    F: FnMut(usize, u32, &mut SelectionMask),
{
    execute_aggs_with_masks_and_scores(
        tree,
        segments,
        sec,
        breaker,
        fill_mask,
        |_seg_idx, _doc_id| 1.0_f32,
    )
}

/// Executes all aggregations in `tree` over `segments` using caller-supplied per-batch
/// [`SelectionMask`] filters and per-document relevance scores (used by `sampler` and
/// `diversified_sampler` to retain top-scored documents per shard).
pub fn execute_aggs_with_masks_and_scores<F, S>(
    tree: &AggTree,
    segments: &[Arc<dyn SegmentReader>],
    sec: &SecurityContext,
    breaker: Option<&CircuitBreakerRegistry>,
    fill_mask: F,
    score_for_doc: S,
) -> QuorixResult<BTreeMap<String, AggResult>>
where
    F: FnMut(usize, u32, &mut SelectionMask),
    S: Fn(usize, u32) -> f32 + Sync,
{
    let ctx = AggContext::new(breaker).with_scores(&score_for_doc);
    execute_aggs_inner(tree, segments, sec, ctx, None, fill_mask)
}

/// Executes all aggregations in `tree` over `segments`, reading matches from a shareable
/// [`MatchSource`]. Parallel workers read the source directly, so no per-window masks are
/// materialised up front and windows without matches cost nothing.
pub fn execute_aggs_with_matches(
    tree: &AggTree,
    segments: &[Arc<dyn SegmentReader>],
    sec: &SecurityContext,
    breaker: Option<&CircuitBreakerRegistry>,
    matches: &MatchSource,
) -> QuorixResult<BTreeMap<String, AggResult>> {
    execute_aggs_with_matches_and_scores(tree, segments, sec, breaker, None, matches, |_, _| {
        1.0_f32
    })
}

/// [`execute_aggs_with_matches`] with per-document relevance scores for the sampler aggregations.
pub fn execute_aggs_with_matches_and_scores<S>(
    tree: &AggTree,
    segments: &[Arc<dyn SegmentReader>],
    sec: &SecurityContext,
    breaker: Option<&CircuitBreakerRegistry>,
    cancel: Option<&quorix_common::CancellationToken>,
    matches: &MatchSource,
    score_for_doc: S,
) -> QuorixResult<BTreeMap<String, AggResult>>
where
    S: Fn(usize, u32) -> f32 + Sync,
{
    execute_aggs_with_matches_and_scores_and_analyzers(
        tree,
        segments,
        sec,
        breaker,
        cancel,
        None,
        matches,
        score_for_doc,
    )
}

/// [`execute_aggs_with_matches_and_scores`] using an index analyzer registry for query-bearing
/// aggregations (`filter`, `filters`, `adjacency_matrix`, `significant_text`, `significant_terms`).
#[allow(clippy::too_many_arguments)]
pub fn execute_aggs_with_matches_and_scores_and_analyzers<S>(
    tree: &AggTree,
    segments: &[Arc<dyn SegmentReader>],
    sec: &SecurityContext,
    breaker: Option<&CircuitBreakerRegistry>,
    cancel: Option<&quorix_common::CancellationToken>,
    analyzers: Option<&quorix_query::AnalyzerRegistry>,
    matches: &MatchSource,
    score_for_doc: S,
) -> QuorixResult<BTreeMap<String, AggResult>>
where
    S: Fn(usize, u32) -> f32 + Sync,
{
    let mut ctx = AggContext::new(breaker).with_scores(&score_for_doc);
    if let Some(cancel) = cancel {
        ctx = ctx.with_cancel(cancel);
    }
    if let Some(analyzers) = analyzers {
        ctx = ctx.with_analyzers(analyzers);
    }
    execute_aggs_inner(tree, segments, sec, ctx, Some(matches), matches.fill_fn())
}

/// Whether some aggregation of `tree` needs the names of the indices: `terms` on `_index`, and
/// `top_hits`, whose hits name their index.
#[must_use]
pub fn needs_index_names(tree: &AggTree) -> bool {
    tree.iter().any(|(_, spec)| {
        matches!(&spec.kind, AggKind::Terms(terms) if terms.field == "_index")
            || matches!(&spec.kind, AggKind::Metric(MetricAggSpec::TopHits(_)))
            || needs_index_names(&spec.sub_aggs)
    })
}

/// Executes all aggregations in `tree` over `segments` that belong to several indices:
/// `owners[segment]` is the position of the index of a segment, and the aggregations that keep
/// a number of buckets or documents per shard keep them per index; `index_names[position]` is
/// the name of an index. All documents match when
/// `matches` is `None`.
#[allow(clippy::too_many_arguments)]
pub fn execute_aggs_per_index<S>(
    tree: &AggTree,
    segments: &[Arc<dyn SegmentReader>],
    sec: &SecurityContext,
    breaker: Option<&CircuitBreakerRegistry>,
    cancel: Option<&quorix_common::CancellationToken>,
    owners: &[usize],
    index_names: &[String],
    matches: Option<&MatchSource>,
    score_for_doc: S,
) -> QuorixResult<BTreeMap<String, AggResult>>
where
    S: Fn(usize, u32) -> f32 + Sync,
{
    execute_aggs_per_index_with_analyzers(
        tree,
        segments,
        sec,
        breaker,
        cancel,
        None,
        owners,
        index_names,
        matches,
        score_for_doc,
    )
}

/// [`execute_aggs_per_index`] using an index analyzer registry for query-bearing aggregations.
#[allow(clippy::too_many_arguments)]
pub fn execute_aggs_per_index_with_analyzers<S>(
    tree: &AggTree,
    segments: &[Arc<dyn SegmentReader>],
    sec: &SecurityContext,
    breaker: Option<&CircuitBreakerRegistry>,
    cancel: Option<&quorix_common::CancellationToken>,
    analyzers: Option<&quorix_query::AnalyzerRegistry>,
    owners: &[usize],
    index_names: &[String],
    matches: Option<&MatchSource>,
    score_for_doc: S,
) -> QuorixResult<BTreeMap<String, AggResult>>
where
    S: Fn(usize, u32) -> f32 + Sync,
{
    let mut ctx = AggContext::new(breaker)
        .with_scores(&score_for_doc)
        .with_owners(owners)
        .with_index_names(index_names);
    if let Some(cancel) = cancel {
        ctx = ctx.with_cancel(cancel);
    }
    if let Some(analyzers) = analyzers {
        ctx = ctx.with_analyzers(analyzers);
    }
    match matches {
        Some(matches) => {
            execute_aggs_inner(tree, segments, sec, ctx, Some(matches), matches.fill_fn())
        }
        None => {
            let all = MatchSource::all(segments.len());
            execute_aggs_inner(tree, segments, sec, ctx, Some(&all), all.fill_fn())
        }
    }
}

/// Executes `tree` for indices that hold no document. `declared` tells what the mappings say,
/// so that dates and booleans are still shown as such.
pub fn execute_aggs_without_documents(
    tree: &AggTree,
    sec: &SecurityContext,
    breaker: Option<&CircuitBreakerRegistry>,
    index_names: &[String],
    declared: &DeclaredFields,
) -> QuorixResult<BTreeMap<String, AggResult>> {
    let mut tree = tree.clone();
    use_declared_formats(&mut tree, declared);
    let ctx = AggContext::new(breaker)
        .with_index_names(index_names)
        .with_declared(declared);
    let all = MatchSource::all(0);
    execute_aggs_inner(&tree, &[], sec, ctx, Some(&all), all.fill_fn())
}

/// Gives date buckets without a `format` the one of their field.
pub(crate) fn use_declared_formats(tree: &mut AggTree, declared: &DeclaredFields) {
    let of = |field: &str| declared.get(field).and_then(|(_, format)| format.clone());
    for spec in tree.aggs.values_mut() {
        match &mut spec.kind {
            AggKind::DateHistogram(s) if s.format.is_none() => s.format = of(&s.field),
            AggKind::AutoDateHistogram(s) if s.format.is_none() => s.format = of(&s.field),
            AggKind::DateRange(s) if s.format.is_none() => s.format = of(&s.field),
            _ => {}
        }
        use_declared_formats(&mut spec.sub_aggs, declared);
    }
}

/// Executes the sub-aggregations of a bucket over the documents that `fill_mask` selects.
pub(crate) fn execute_sub_aggs<F>(
    tree: &AggTree,
    segments: &[Arc<dyn SegmentReader>],
    sec: &SecurityContext,
    ctx: AggContext<'_>,
    fill_mask: F,
) -> QuorixResult<BTreeMap<String, AggResult>>
where
    F: FnMut(usize, u32, &mut SelectionMask),
{
    execute_aggs_inner(tree, segments, sec, ctx, None, fill_mask)
}

#[allow(clippy::too_many_arguments)]
fn execute_fused_siblings(
    terms_plans: &[crate::terms::FusedI64TermsPlan<'_>],
    histo_plans: &[crate::histogram::FusedFixedUtcHistoPlan<'_>],
    segments: &[Arc<dyn SegmentReader>],
    sec: &SecurityContext,
    ctx: AggContext<'_>,
    tracker: &mut AggMemoryTracker<'_>,
    matches: Option<&MatchSource>,
    fill_mask: &mut dyn FnMut(usize, u32, &mut SelectionMask),
    out: &mut BTreeMap<String, AggResult>,
) -> QuorixResult<()> {
    struct FusedWorkerOutcome {
        terms: Vec<(Vec<(u64, u64)>, u64)>,
        histos: Vec<crate::histogram::FixedBucketScan>,
    }

    let owned_source;
    let source: &MatchSource = match matches {
        Some(m) => m,
        None => {
            owned_source = MatchSource::from_fill_mask(segments, sec, fill_mask);
            &owned_source
        }
    };

    // Group histogram consumers that share the same field so multi-bucket crossing windows decode
    // that column once per 1024-doc batch. Allocate cache slots only for fields with >= 2 users.
    let mut histo_field_group: Vec<Option<usize>> = Vec::with_capacity(histo_plans.len());
    let mut histo_group_fields: Vec<&str> = Vec::new();
    let mut histo_group_counts: Vec<usize> = Vec::new();
    for plan in histo_plans {
        let field = plan.spec.field.as_str();
        if let Some(pos) = histo_group_fields.iter().position(|&f| f == field) {
            histo_group_counts[pos] += 1;
            histo_field_group.push(Some(pos));
        } else {
            histo_group_fields.push(field);
            histo_group_counts.push(1);
            histo_field_group.push(Some(histo_group_fields.len() - 1));
        }
    }
    let mut shared_slot_for_group: Vec<Option<usize>> = vec![None; histo_group_fields.len()];
    let mut histo_shared_slots = 0_usize;
    for (g, &cnt) in histo_group_counts.iter().enumerate() {
        if cnt >= 2 {
            shared_slot_for_group[g] = Some(histo_shared_slots);
            histo_shared_slots += 1;
        }
    }
    for slot in &mut histo_field_group {
        *slot = slot.and_then(|g| shared_slot_for_group[g]);
    }

    let scan_range = |seg_idx: usize,
                      segment: &Arc<dyn SegmentReader>,
                      win_range: std::ops::Range<usize>,
                      local_tracker: &mut AggMemoryTracker<'_>|
     -> QuorixResult<FusedWorkerOutcome> {
        let mut terms_accs: Vec<crate::terms::FusedI64TermsAcc> = (0..terms_plans.len())
            .map(|_| crate::terms::FusedI64TermsAcc::new())
            .collect();
        let mut histo_accs: Vec<crate::histogram::FusedFixedUtcHistoAcc> = (0..histo_plans.len())
            .map(|_| crate::histogram::FusedFixedUtcHistoAcc::new())
            .collect();
        let max_doc = segment.effective_live_docs(sec).max_doc();
        let seg_matches = matches_or_none(source, seg_idx);
        if max_doc == 0 || seg_matches.is_empty() || win_range.is_empty() {
            let mut terms_out = Vec::with_capacity(terms_accs.len());
            for acc in terms_accs {
                terms_out.push(acc.finish());
            }
            let mut histos_out = Vec::with_capacity(histo_accs.len());
            for acc in histo_accs {
                histos_out.push(acc.finish(local_tracker)?);
            }
            return Ok(FusedWorkerOutcome {
                terms: terms_out,
                histos: histos_out,
            });
        }

        let terms_dvs: Vec<Option<quorix_index::ScopedDocValues<'_>>> = terms_plans
            .iter()
            .map(|p| {
                segment
                    .field_id_by_name(&p.spec.field, sec)
                    .and_then(|fid| segment.agg_doc_values(fid, sec))
            })
            .collect();
        let histo_dvs: Vec<Option<quorix_index::ScopedDocValues<'_>>> = histo_plans
            .iter()
            .map(|p| {
                segment
                    .field_id_by_name(&p.spec.field, sec)
                    .and_then(|fid| segment.agg_doc_values(fid, sec))
            })
            .collect();

        let total_windows = (max_doc as usize).div_ceil(MICRO_BATCH_DOCS);
        let full_seg =
            seg_matches.is_all() && win_range.start == 0 && win_range.end >= total_windows;
        let mut term_done = vec![false; terms_plans.len()];
        let mut histo_done = vec![false; histo_plans.len()];

        for (i, plan) in terms_plans.iter().enumerate() {
            let Some(ref dv) = terms_dvs[i] else {
                if !plan.track_missing {
                    term_done[i] = true;
                }
                continue;
            };
            if full_seg
                && dv.is_all_live()
                && terms_accs[i].try_segment_all(dv, max_doc, plan.track_missing, local_tracker)?
            {
                term_done[i] = true;
            }
        }
        for (i, plan) in histo_plans.iter().enumerate() {
            let Some(ref dv) = histo_dvs[i] else {
                histo_done[i] = true;
                continue;
            };
            if full_seg
                && dv.is_all_live()
                && histo_accs[i].try_segment_all_sorted(dv, plan, local_tracker)?
            {
                histo_done[i] = true;
            }
        }

        let need_terms = term_done.iter().any(|&d| !d);
        let need_histos = histo_done.iter().any(|&d| !d);
        if need_terms || need_histos {
            let mut cursor = seg_matches.cursor();
            let mut window_mask = SelectionMask::new_empty();
            let all_ones = [u64::MAX; MICRO_BATCH_WORDS];
            let mut presence = [0_u64; MICRO_BATCH_WORDS];
            let mut vals = [0_i64; MICRO_BATCH_DOCS];
            let mut shared_decoded: Vec<([u64; MICRO_BATCH_WORDS], [i64; MICRO_BATCH_DOCS], bool)> =
                if histo_shared_slots > 0 {
                    vec![
                        ([0_u64; MICRO_BATCH_WORDS], [0_i64; MICRO_BATCH_DOCS], false);
                        histo_shared_slots
                    ]
                } else {
                    Vec::new()
                };
            let mut block_term_done = vec![false; terms_plans.len()];

            let start_win = win_range.start;
            let end_win = win_range.end.min(total_windows);
            let mut win_idx = start_win;
            while win_idx < end_win {
                // Handle full aligned 4096-doc blocks together so `terms` hits cached block counts.
                if win_idx.is_multiple_of(4) && win_idx + 4 <= end_win {
                    let block_idx = win_idx / 4;
                    let block_base = (block_idx as u32) * 4096;
                    let block_valid = (max_doc - block_base).min(4096);
                    block_term_done.copy_from_slice(&term_done);
                    if need_terms && cursor.block_is_all(block_base, max_doc) {
                        for (i, plan) in terms_plans.iter().enumerate() {
                            if block_term_done[i] {
                                continue;
                            }
                            if let Some(ref dv) = terms_dvs[i]
                                && dv.is_all_live()
                                && terms_accs[i].try_block_all(
                                    dv,
                                    block_idx,
                                    block_valid,
                                    plan.track_missing,
                                    local_tracker,
                                )?
                            {
                                block_term_done[i] = true;
                            }
                        }
                    }
                    let any_sub_term = block_term_done.iter().any(|&d| !d);
                    if any_sub_term || need_histos {
                        for sub in 0..4 {
                            let cur_win = win_idx + sub;
                            let base_doc = (cur_win as u32) * MICRO_BATCH_DOCS as u32;
                            if base_doc >= max_doc {
                                break;
                            }
                            let win_state = cursor.fill_or_all(base_doc, max_doc, &mut window_mask);
                            let caller_words = match win_state {
                                crate::match_source::WindowMatch::Empty => continue,
                                crate::match_source::WindowMatch::All => &all_ones,
                                crate::match_source::WindowMatch::Mask => window_mask.as_words(),
                            };
                            let mut eff_cache: Option<([u64; MICRO_BATCH_WORDS], u32)> = None;
                            if any_sub_term {
                                for (i, plan) in terms_plans.iter().enumerate() {
                                    if block_term_done[i] {
                                        continue;
                                    }
                                    let (eff_words, active) = if plan.track_missing {
                                        *eff_cache.get_or_insert_with(|| {
                                            let m = SelectionMask::from_words(*caller_words);
                                            effective_mask_1024(segment.as_ref(), sec, base_doc, &m)
                                        })
                                    } else {
                                        (*caller_words, 1)
                                    };
                                    if active == 0 {
                                        continue;
                                    }
                                    match terms_dvs[i] {
                                        Some(ref dv) => terms_accs[i].accumulate_window(
                                            dv,
                                            base_doc,
                                            &eff_words,
                                            active,
                                            plan.track_missing,
                                            &mut presence,
                                            &mut vals,
                                            local_tracker,
                                        )?,
                                        None => {
                                            terms_accs[i].missing = terms_accs[i]
                                                .missing
                                                .saturating_add(u64::from(active));
                                        }
                                    }
                                }
                            }
                            if need_histos {
                                for slot in &mut shared_decoded {
                                    slot.2 = false;
                                }
                                for (i, plan) in histo_plans.iter().enumerate() {
                                    if histo_done[i] {
                                        continue;
                                    }
                                    if let Some(ref dv) = histo_dvs[i] {
                                        let shared =
                                            histo_field_group[i].map(|s| &mut shared_decoded[s]);
                                        histo_accs[i].accumulate_window_shared(
                                            dv,
                                            base_doc,
                                            caller_words,
                                            plan,
                                            shared,
                                            &mut presence,
                                            &mut vals,
                                            local_tracker,
                                        )?;
                                    }
                                }
                            }
                        }
                    }
                    win_idx += 4;
                } else {
                    let base_doc = (win_idx as u32) * MICRO_BATCH_DOCS as u32;
                    if base_doc >= max_doc {
                        break;
                    }
                    let win_state = cursor.fill_or_all(base_doc, max_doc, &mut window_mask);
                    win_idx += 1;
                    let caller_words = match win_state {
                        crate::match_source::WindowMatch::Empty => continue,
                        crate::match_source::WindowMatch::All => &all_ones,
                        crate::match_source::WindowMatch::Mask => window_mask.as_words(),
                    };
                    let mut eff_cache: Option<([u64; MICRO_BATCH_WORDS], u32)> = None;
                    if need_terms {
                        for (i, plan) in terms_plans.iter().enumerate() {
                            if term_done[i] {
                                continue;
                            }
                            let (eff_words, active) = if plan.track_missing {
                                *eff_cache.get_or_insert_with(|| {
                                    let m = SelectionMask::from_words(*caller_words);
                                    effective_mask_1024(segment.as_ref(), sec, base_doc, &m)
                                })
                            } else {
                                (*caller_words, 1)
                            };
                            if active == 0 {
                                continue;
                            }
                            match terms_dvs[i] {
                                Some(ref dv) => terms_accs[i].accumulate_window(
                                    dv,
                                    base_doc,
                                    &eff_words,
                                    active,
                                    plan.track_missing,
                                    &mut presence,
                                    &mut vals,
                                    local_tracker,
                                )?,
                                None => {
                                    terms_accs[i].missing =
                                        terms_accs[i].missing.saturating_add(u64::from(active));
                                }
                            }
                        }
                    }
                    if need_histos {
                        for slot in &mut shared_decoded {
                            slot.2 = false;
                        }
                        for (i, plan) in histo_plans.iter().enumerate() {
                            if histo_done[i] {
                                continue;
                            }
                            if let Some(ref dv) = histo_dvs[i] {
                                let shared = histo_field_group[i].map(|s| &mut shared_decoded[s]);
                                histo_accs[i].accumulate_window_shared(
                                    dv,
                                    base_doc,
                                    caller_words,
                                    plan,
                                    shared,
                                    &mut presence,
                                    &mut vals,
                                    local_tracker,
                                )?;
                            }
                        }
                    }
                }
            }
        }

        let mut terms_out = Vec::with_capacity(terms_accs.len());
        for acc in terms_accs {
            terms_out.push(acc.finish());
        }
        let mut histos_out = Vec::with_capacity(histo_accs.len());
        for acc in histo_accs {
            histos_out.push(acc.finish(local_tracker)?);
        }
        Ok(FusedWorkerOutcome {
            terms: terms_out,
            histos: histos_out,
        })
    };

    let outcomes: Vec<QuorixResult<FusedWorkerOutcome>> = if should_parallelize(segments, sec) {
        parallel_map_indices(segments.len(), |seg_idx| {
            let segment = &segments[seg_idx];
            let max_doc = segment.effective_live_docs(sec).max_doc();
            let windows = (max_doc as usize).div_ceil(MICRO_BATCH_DOCS);
            let mut local_tracker = AggMemoryTracker::new(ctx.breaker());
            scan_range(seg_idx, segment, 0..windows, &mut local_tracker)
        })
    } else if should_parallelize_intra_segment(segments, sec) {
        let segment = &segments[0];
        let max_doc = segment.effective_live_docs(sec).max_doc();
        let windows = (max_doc as usize).div_ceil(MICRO_BATCH_DOCS);
        let workers = intra_segment_worker_count(max_doc);
        parallel_window_chunks(windows, workers, |_chunk_idx, range| {
            let mut local_tracker = AggMemoryTracker::new(ctx.breaker());
            scan_range(0, segment, range, &mut local_tracker)
        })
    } else {
        segments
            .iter()
            .enumerate()
            .map(|(seg_idx, segment)| {
                let max_doc = segment.effective_live_docs(sec).max_doc();
                let windows = (max_doc as usize).div_ceil(MICRO_BATCH_DOCS);
                scan_range(seg_idx, segment, 0..windows, tracker)
            })
            .collect()
    };

    let mut terms_merged: Vec<hashbrown::HashMap<u64, u64>> = (0..terms_plans.len())
        .map(|_| hashbrown::HashMap::new())
        .collect();
    let mut terms_missing = vec![0_u64; terms_plans.len()];
    let mut histos_merged: Vec<hashbrown::HashMap<i64, u64>> = (0..histo_plans.len())
        .map(|_| hashbrown::HashMap::new())
        .collect();
    let mut histos_min: Vec<Option<i64>> = vec![None; histo_plans.len()];
    let mut histos_max: Vec<Option<i64>> = vec![None; histo_plans.len()];

    for res in outcomes {
        let outcome = res?;
        for (i, (entries, miss)) in outcome.terms.into_iter().enumerate() {
            terms_missing[i] = terms_missing[i].saturating_add(miss);
            let dst = &mut terms_merged[i];
            for (k, c) in entries {
                *dst.entry(k).or_insert(0) += c;
            }
        }
        for (i, scan) in outcome.histos.into_iter().enumerate() {
            if let Some(m) = scan.min_bucket {
                histos_min[i] = Some(histos_min[i].map_or(m, |cur| cur.min(m)));
            }
            if let Some(m) = scan.max_bucket {
                histos_max[i] = Some(histos_max[i].map_or(m, |cur| cur.max(m)));
            }
            let dst = &mut histos_merged[i];
            for (b, c) in scan.map {
                let slot = dst.entry(b).or_insert(0);
                *slot = slot.saturating_add(c);
            }
        }
    }

    for (i, plan) in terms_plans.iter().enumerate() {
        let entries: Vec<(u64, u64)> = core::mem::take(&mut terms_merged[i]).into_iter().collect();
        let result = plan.finalize(entries, terms_missing[i], segments, sec, ctx, tracker)?;
        out.insert(plan.name.clone(), AggResult::Terms(result));
    }
    for (i, plan) in histo_plans.iter().enumerate() {
        let map = core::mem::take(&mut histos_merged[i]);
        let result = plan.finalize(map, histos_min[i], histos_max[i], ctx, tracker)?;
        out.insert(plan.name.clone(), AggResult::DateHistogram(result));
    }
    Ok(())
}

/// Validates field types and `top_hits` sort mappings for every node in `tree`, including
/// sub-aggregations that would otherwise be skipped when a parent bucket matches zero documents.
fn validate_agg_tree(
    tree: &AggTree,
    segments: &[Arc<dyn SegmentReader>],
    sec: &SecurityContext,
    ctx: AggContext<'_>,
) -> QuorixResult<()> {
    for (_, spec) in tree.iter() {
        crate::term_filters::require_number_or_date_field(&spec.kind, segments, sec)?;
        crate::term_filters::reject_range_field_for(&spec.kind, segments, sec)?;
        // Another node may map the field, so a part leaves the check to the last step.
        if ctx.partial().is_none() {
            crate::term_filters::require_sort_fields_mapped(&spec.kind, segments)?;
        }
        if !spec.sub_aggs.is_empty() {
            validate_agg_tree(&spec.sub_aggs, segments, sec, ctx)?;
        }
    }
    Ok(())
}

pub(crate) fn execute_aggs_inner<F>(
    tree: &AggTree,
    segments: &[Arc<dyn SegmentReader>],
    sec: &SecurityContext,
    ctx: AggContext<'_>,
    matches: Option<&MatchSource>,
    mut fill_mask: F,
) -> QuorixResult<BTreeMap<String, AggResult>>
where
    F: FnMut(usize, u32, &mut SelectionMask),
{
    crate::vwh::check_nesting(tree)?;
    let _load_scope = crate::parallel::LoadScope::enter();
    let mut tracker = AggMemoryTracker::new(ctx.breaker());
    let prepared =
        crate::value_source::prepare(tree, segments, sec, &mut tracker, ctx, &mut fill_mask)?;
    let (tree, segments) = match &prepared {
        Some(prepared) => (&prepared.tree, prepared.segments.as_slice()),
        None => (tree, segments),
    };
    if let Some(run) = ctx.partial() {
        run.note_columns(tree, segments, sec)?;
    }
    let mut global_accs: Vec<(String, AnyMetricAccumulator)> = Vec::new();
    let mut metric_specs: Vec<&MetricAggSpec> = Vec::new();
    let mut sketch_aggs: Vec<(&String, &MetricAggSpec)> = Vec::new();
    let mut advanced_aggs: Vec<(&String, &MetricAggSpec, &AggTree)> = Vec::new();
    let mut out = BTreeMap::new();

    let now_ms = quorix_query::moment::now_millis();

    validate_agg_tree(tree, segments, sec, ctx)?;
    for (name, spec) in tree.iter() {
        if let AggKind::AutoDateHistogram(auto) = &spec.kind {
            // The largest inner interval below years is 30.
            let ceiling = ctx.max_buckets() / 30;
            if auto.buckets as u64 > ceiling {
                return Err(QuorixError::IllegalArgument {
                    reason: format!("buckets must be less than {ceiling}"),
                });
            }
        }
        match spec.kind {
            AggKind::Metric(MetricAggSpec::Cardinality(ref c)) if c.script.is_some() => {
                let script = c.script.as_ref().expect("checked is_some");
                let (result, state) = crate::scripted::execute_script_cardinality_state(
                    script,
                    c.precision_threshold,
                    segments,
                    sec,
                    ctx,
                    &mut fill_mask,
                )?;
                if let Some(run) = ctx.partial() {
                    run.keep(name, state, &mut out)?;
                }
                out.insert(name.clone(), AggResult::Metric(result));
            }
            AggKind::Metric(
                ref m @ (MetricAggSpec::ValueCount(_) | MetricAggSpec::Cardinality(_)),
            ) if crate::range_values::is_range_value_metric(m, segments, sec) => {
                let (count, sketch) =
                    crate::range_values::range_value_metric(m, segments, sec, &mut fill_mask)?;
                let result = match sketch {
                    Some(mut sketch) => {
                        let value = sketch.finalize_estimate();
                        if let Some(run) = ctx.partial() {
                            run.keep(name, sketch.into_state(), &mut out)?;
                        }
                        MetricResult::Cardinality { value }
                    }
                    None => {
                        if let Some(run) = ctx.partial() {
                            let state = MetricState::Numbers {
                                count,
                                values: Vec::new(),
                            };
                            run.keep(name, state, &mut out)?;
                        }
                        MetricResult::ValueCount { value: count }
                    }
                };
                out.insert(name.clone(), AggResult::Metric(result));
            }
            AggKind::Metric(
                ref m @ (MetricAggSpec::Cardinality(_)
                | MetricAggSpec::Percentiles(_)
                | MetricAggSpec::PercentileRanks(_)),
            ) => {
                sketch_aggs.push((name, m));
            }
            AggKind::Metric(
                ref m @ (MetricAggSpec::TopHits(_)
                | MetricAggSpec::TopMetrics(_)
                | MetricAggSpec::GeoBounds(_)
                | MetricAggSpec::GeoCentroid(_)
                | MetricAggSpec::MatrixStats(_)
                | MetricAggSpec::MedianAbsoluteDeviation(_)
                | MetricAggSpec::VariableWidthHistogram(_)),
            ) => {
                advanced_aggs.push((name, m, &spec.sub_aggs));
            }
            AggKind::Metric(ref m)
                if matches!(
                    m,
                    MetricAggSpec::Sum(f)
                        | MetricAggSpec::Avg(f)
                        | MetricAggSpec::Min(f)
                        | MetricAggSpec::Max(f)
                        | MetricAggSpec::Stats(f)
                        | MetricAggSpec::ValueCount(f)
                        if f.script.is_some()
                ) =>
            {
                let (script, fmt) = match m {
                    MetricAggSpec::Sum(f)
                    | MetricAggSpec::Avg(f)
                    | MetricAggSpec::Min(f)
                    | MetricAggSpec::Max(f)
                    | MetricAggSpec::Stats(f)
                    | MetricAggSpec::ValueCount(f) => (
                        f.script.as_ref().expect("checked is_some"),
                        f.format.as_deref(),
                    ),
                    _ => unreachable!(),
                };
                let (result, state) = crate::scripted::execute_script_metric_agg_with_state(
                    m,
                    script,
                    fmt,
                    segments,
                    sec,
                    ctx,
                    &mut fill_mask,
                )?;
                if let Some(run) = ctx.partial() {
                    run.keep(name, state, &mut out)?;
                }
                out.insert(name.clone(), AggResult::Metric(result));
            }
            AggKind::ScriptedMetric(ref sm_spec) => {
                let states = crate::scripted::combined_script_states(
                    sm_spec,
                    segments,
                    sec,
                    ctx,
                    &mut fill_mask,
                )?;
                let result = if let Some(run) = ctx.partial() {
                    run.keep(name, MetricState::Scripts(states), &mut out)?;
                    quorix_query::ScriptValue::Null
                } else {
                    crate::scripted::reduce_script_states(sm_spec, &states)?
                };
                out.insert(
                    name.clone(),
                    AggResult::ScriptedMetric(crate::ast::ScriptedMetricResult { value: result }),
                );
            }
            AggKind::Metric(ref metric_spec) => {
                let acc = AnyMetricAccumulator::from_spec(metric_spec);
                tracker.reserve(acc.estimated_bytes())?;
                global_accs.push((name.clone(), acc));
                metric_specs.push(metric_spec);
            }
            AggKind::Terms(_)
            | AggKind::MultiTerms(_)
            | AggKind::RareTerms(_)
            | AggKind::SignificantTerms(_)
            | AggKind::SignificantText(_)
            | AggKind::AdjacencyMatrix(_)
            | AggKind::Histogram(_)
            | AggKind::DateHistogram(_)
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
            | AggKind::Pipeline(_) => {}
        }
    }

    let mut fused_sketches: Vec<(&String, &MetricAggSpec)> = Vec::new();
    let mut remaining_sketches: Vec<(&String, &MetricAggSpec)> = Vec::new();
    for (name, spec) in sketch_aggs {
        if matches!(
            spec,
            MetricAggSpec::Percentiles(_) | MetricAggSpec::PercentileRanks(_)
        ) {
            fused_sketches.push((name, spec));
        } else {
            remaining_sketches.push((name, spec));
        }
    }
    let sketch_aggs = remaining_sketches;
    let mut fused_globals: Vec<(String, FusedSketchAcc)> = Vec::with_capacity(fused_sketches.len());
    for (name, spec) in &fused_sketches {
        let acc = FusedSketchAcc::new(spec);
        tracker.reserve(acc.estimated_bytes())?;
        fused_globals.push(((*name).clone(), acc));
    }

    if !global_accs.is_empty() || !fused_sketches.is_empty() {
        // Reserve working-set scratch buffer (1024-doc batch mask + packed f64 buffer).
        let scratch_bytes = (core::mem::size_of::<SelectionMask>()
            + MICRO_BATCH_DOCS * core::mem::size_of::<f64>()) as u64;
        tracker.reserve(scratch_bytes)?;

        struct SegmentMetricOutcome {
            metric_accs: Vec<AnyMetricAccumulator>,
            sketches: Vec<FusedSketchAcc>,
        }

        // Percentile sketches and compensated sums must see the values in document order, as
        // the reference does; only very large inputs trade that for parallel workers.
        let order_sensitive = !fused_sketches.is_empty()
            || (metric_specs.iter().any(|m| {
                matches!(
                    m,
                    MetricAggSpec::Sum(_)
                        | MetricAggSpec::Avg(_)
                        | MetricAggSpec::Stats(_)
                        | MetricAggSpec::ExtendedStats(_)
                        | MetricAggSpec::WeightedAvg(_)
                )
            }) && segments
                .iter()
                .map(|s| u64::from(s.effective_live_docs(sec).max_doc()))
                .sum::<u64>()
                < ORDERED_SUM_PARALLEL_MIN_DOCS);
        if !order_sensitive
            && (should_parallelize(segments, sec)
                || should_parallelize_intra_segment(segments, sec))
        {
            let owned_source;
            let source: &MatchSource = match matches {
                Some(m) => m,
                None => {
                    owned_source = MatchSource::from_fill_mask(segments, sec, &mut fill_mask);
                    &owned_source
                }
            };
            let metric_specs_ref = &metric_specs;
            let fused_ref = &fused_sketches;
            let run_window_slice = |seg_idx: usize,
                                    segment: &dyn SegmentReader,
                                    win_range: std::ops::Range<usize>|
             -> QuorixResult<Option<SegmentMetricOutcome>> {
                if win_range.is_empty() {
                    return Ok(None);
                }
                let seg_matches = matches_or_none(source, seg_idx);
                if seg_matches.is_empty() {
                    return Ok(None);
                }
                let mut cursor = seg_matches.cursor();
                let seg_max_doc = segment.effective_live_docs(sec).max_doc();
                let mut window_mask = SelectionMask::new_empty();
                let mut local_tracker = AggMemoryTracker::new(ctx.breaker());
                let mut seg_accs: Vec<AnyMetricAccumulator> =
                    Vec::with_capacity(metric_specs_ref.len());
                for metric_spec in metric_specs_ref {
                    let acc = AnyMetricAccumulator::from_spec(metric_spec);
                    local_tracker.reserve(acc.estimated_bytes())?;
                    seg_accs.push(acc);
                }
                let mut seg_sketches: Vec<FusedSketchAcc> = Vec::with_capacity(fused_ref.len());
                let mut last_reserved = vec![0_u64; fused_ref.len()];
                let mut runners = Vec::with_capacity(fused_ref.len());
                for (_, spec) in fused_ref {
                    let (field, missing) = sketch_field_and_missing(spec);
                    runners.push(NumericSketchRunner::new(field, missing, segment, sec)?);
                    let acc = FusedSketchAcc::new(spec);
                    local_tracker.reserve(acc.estimated_bytes())?;
                    seg_sketches.push(acc);
                }
                let (shared_groups, unshared_accs, unshared_sketches) =
                    build_shared_numeric_groups(&seg_accs, fused_ref, &runners);
                let mut raw_f64 = [0.0_f64; MICRO_BATCH_DOCS];
                let mut packed_f64 = [0.0_f64; MICRO_BATCH_DOCS];
                for win_idx in win_range {
                    let base_doc = (win_idx as u32) * MICRO_BATCH_DOCS as u32;
                    if !cursor.fill(base_doc, seg_max_doc, &mut window_mask) {
                        continue;
                    }
                    let window_mask = &window_mask;
                    if !shared_groups.is_empty() {
                        let (eff_mask, active_docs) =
                            effective_mask_1024(segment, sec, base_doc, window_mask);
                        if active_docs > 0 {
                            for group in &shared_groups {
                                let Some(dv) = runners[group.sketch_with_dv].dv() else {
                                    continue;
                                };
                                let mut presence = [0_u64; MICRO_BATCH_WORDS];
                                load_single_valued_f64_batch(
                                    dv,
                                    base_doc,
                                    &eff_mask,
                                    &mut presence,
                                    &mut raw_f64,
                                )?;
                                let (count, present_docs) =
                                    compact_f64_window(&raw_f64, &presence, &mut packed_f64);
                                let missing_docs =
                                    u64::from(active_docs.saturating_sub(present_docs));
                                for &acc_idx in &group.acc_indices {
                                    let acc = &mut seg_accs[acc_idx];
                                    if group.render != crate::metrics::Render::Plain {
                                        acc.mark_render(&group.render);
                                    }
                                    if count > 0 {
                                        acc.push_batch(&packed_f64[..count]);
                                    }
                                    if missing_docs > 0
                                        && let Some(m) = acc.field_spec().and_then(|s| s.missing)
                                    {
                                        acc.push_missing(m, missing_docs);
                                    }
                                }
                                for &sk_idx in &group.sketch_indices {
                                    let sk = &mut seg_sketches[sk_idx];
                                    if count > 0 {
                                        sk.sketch_mut().push_slice(&packed_f64[..count]);
                                    }
                                    if missing_docs > 0
                                        && let Some(m) = runners[sk_idx].missing()
                                    {
                                        sk.sketch_mut().push_repeated(m, missing_docs);
                                    }
                                    account_sketch_growth(
                                        sk.sketch(),
                                        &mut last_reserved[sk_idx],
                                        &mut local_tracker,
                                    )?;
                                }
                            }
                        }
                    }
                    for &acc_idx in &unshared_accs {
                        seg_accs[acc_idx].accumulate_batch(base_doc, window_mask, segment, sec)?;
                    }
                    for &idx in &unshared_sketches {
                        let sk = &mut seg_sketches[idx];
                        runners[idx].accumulate_batch(
                            sk.sketch_mut(),
                            base_doc,
                            window_mask,
                            segment,
                            sec,
                        )?;
                        account_sketch_growth(
                            sk.sketch(),
                            &mut last_reserved[idx],
                            &mut local_tracker,
                        )?;
                    }
                }
                Ok(Some(SegmentMetricOutcome {
                    metric_accs: seg_accs,
                    sketches: seg_sketches,
                }))
            };
            let results = if should_parallelize(segments, sec) {
                parallel_map_indices(segments.len(), |seg_idx| {
                    let segment = segments[seg_idx].as_ref();
                    let max_doc = segment.effective_live_docs(sec).max_doc();
                    run_window_slice(
                        seg_idx,
                        segment,
                        0..(max_doc as usize).div_ceil(MICRO_BATCH_DOCS),
                    )
                })
            } else {
                let segment = segments[0].as_ref();
                let max_doc = segment.effective_live_docs(sec).max_doc();
                let window_count = (max_doc as usize).div_ceil(MICRO_BATCH_DOCS);
                let workers = intra_segment_worker_count(max_doc);
                parallel_window_chunks(window_count, workers, |_chunk_idx, range| {
                    run_window_slice(0, segment, range)
                })
            };
            let mut outcomes = Vec::with_capacity(results.len());
            for result in results {
                outcomes.push(result?);
            }
            for outcome in outcomes.into_iter().flatten() {
                // Re-account returned segment/chunk memory on the shard tracker before merging.
                for seg_acc in &outcome.metric_accs {
                    tracker.reserve(seg_acc.estimated_bytes())?;
                }
                for ((_, global_acc), seg_acc) in
                    global_accs.iter_mut().zip(outcome.metric_accs.iter())
                {
                    global_acc.merge_same(seg_acc);
                }
                for (idx, sketch) in outcome.sketches.iter().enumerate() {
                    tracker.reserve(sketch.estimated_bytes())?;
                    let (_, global) = &mut fused_globals[idx];
                    global.merge(sketch);
                    global.account_growth(&mut tracker)?;
                }
            }
        } else {
            let mut mask = SelectionMask::new_empty();
            let mut last_owner: Option<usize> = None;
            for (seg_idx, segment) in segments.iter().enumerate() {
                let max_doc = segment.effective_live_docs(sec).max_doc();
                if max_doc == 0 {
                    continue;
                }

                // Build per-segment accumulators and account memory under BreakerKind::Request.
                // Values go straight into the global accumulators so a compensated sum runs
                // over all documents in order, as in the reference.
                let mut seg_accs: Vec<AnyMetricAccumulator> = global_accs
                    .iter_mut()
                    .zip(&metric_specs)
                    .map(|((_, g), spec)| {
                        std::mem::replace(g, AnyMetricAccumulator::from_spec(spec))
                    })
                    .collect();
                // The global sketches take the values of every segment in order; the digest
                // is not merged per segment.
                let mut seg_sketches: Vec<FusedSketchAcc> =
                    Vec::with_capacity(fused_sketches.len());
                let mut runners: Vec<NumericSketchRunner<'_>> =
                    Vec::with_capacity(fused_sketches.len());
                let mut last_reserved = vec![0_u64; fused_sketches.len()];
                let owner = ctx.owner(seg_idx);
                let new_index = last_owner.is_some_and(|o| o != owner);
                last_owner = Some(owner);
                for ((_, spec), global) in fused_sketches.iter().zip(fused_globals.iter_mut()) {
                    if new_index {
                        global.1.next_shard();
                    }
                    let (field, missing) = sketch_field_and_missing(spec);
                    runners.push(NumericSketchRunner::new(
                        field,
                        missing,
                        segment.as_ref(),
                        sec,
                    )?);
                    seg_sketches.push(std::mem::replace(&mut global.1, FusedSketchAcc::new(spec)));
                }
                for (reserved, sk) in last_reserved.iter_mut().zip(&seg_sketches) {
                    *reserved = sk.estimated_bytes();
                }
                let (shared_groups, unshared_accs, unshared_sketches) =
                    build_shared_numeric_groups(&seg_accs, &fused_sketches, &runners);
                let mut raw_f64 = [0.0_f64; MICRO_BATCH_DOCS];
                let mut packed_f64 = [0.0_f64; MICRO_BATCH_DOCS];

                let mut base_doc = 0_u32;
                while base_doc < max_doc {
                    mask.clear_all();
                    fill_mask(seg_idx, base_doc, &mut mask);
                    let remaining = (max_doc - base_doc) as usize;
                    if remaining < MICRO_BATCH_DOCS {
                        mask.mask_tail(remaining);
                    }
                    if !mask.is_empty() {
                        if !shared_groups.is_empty() {
                            let (eff_mask, active_docs) =
                                effective_mask_1024(segment.as_ref(), sec, base_doc, &mask);
                            if active_docs > 0 {
                                for group in &shared_groups {
                                    let Some(dv) = runners[group.sketch_with_dv].dv() else {
                                        continue;
                                    };
                                    let mut presence = [0_u64; MICRO_BATCH_WORDS];
                                    load_single_valued_f64_batch(
                                        dv,
                                        base_doc,
                                        &eff_mask,
                                        &mut presence,
                                        &mut raw_f64,
                                    )?;
                                    let (count, present_docs) =
                                        compact_f64_window(&raw_f64, &presence, &mut packed_f64);
                                    let missing_docs =
                                        u64::from(active_docs.saturating_sub(present_docs));
                                    for &acc_idx in &group.acc_indices {
                                        let acc = &mut seg_accs[acc_idx];
                                        if group.render != crate::metrics::Render::Plain {
                                            acc.mark_render(&group.render);
                                        }
                                        if count > 0 {
                                            acc.push_batch(&packed_f64[..count]);
                                        }
                                        if missing_docs > 0
                                            && let Some(m) =
                                                acc.field_spec().and_then(|s| s.missing)
                                        {
                                            acc.push_missing(m, missing_docs);
                                        }
                                    }
                                    for &sk_idx in &group.sketch_indices {
                                        let sk = &mut seg_sketches[sk_idx];
                                        if count > 0 {
                                            sk.sketch_mut().push_slice(&packed_f64[..count]);
                                        }
                                        if missing_docs > 0
                                            && let Some(m) = runners[sk_idx].missing()
                                        {
                                            sk.sketch_mut().push_repeated(m, missing_docs);
                                        }
                                        account_sketch_growth(
                                            sk.sketch(),
                                            &mut last_reserved[sk_idx],
                                            &mut tracker,
                                        )?;
                                    }
                                }
                            }
                        }
                        for &acc_idx in &unshared_accs {
                            seg_accs[acc_idx].accumulate_batch(
                                base_doc,
                                &mask,
                                segment.as_ref(),
                                sec,
                            )?;
                        }
                        for &idx in &unshared_sketches {
                            let sk = &mut seg_sketches[idx];
                            runners[idx].accumulate_batch(
                                sk.sketch_mut(),
                                base_doc,
                                &mask,
                                segment.as_ref(),
                                sec,
                            )?;
                            account_sketch_growth(
                                sk.sketch(),
                                &mut last_reserved[idx],
                                &mut tracker,
                            )?;
                        }
                    }
                    let Some(next) = base_doc.checked_add(MICRO_BATCH_DOCS as u32) else {
                        break;
                    };
                    base_doc = next;
                }

                // Shard-reduce phase: merge per-segment accumulators into global accumulators.
                for ((_, global_acc), seg_acc) in global_accs.iter_mut().zip(seg_accs) {
                    *global_acc = seg_acc;
                }
                for (global, mut seg_sk) in fused_globals.iter_mut().zip(seg_sketches) {
                    seg_sk.account_growth(&mut tracker)?;
                    global.1 = seg_sk;
                }
            }
        }
    }

    for (name, mut acc) in global_accs {
        let render = acc.unrendered_zero_sum().and_then(|field| {
            if segments.is_empty() {
                return ctx
                    .declared(field)
                    .map(|(kind, format)| crate::metrics::Render::for_column(kind, format));
            }
            segments.iter().find_map(|segment| {
                let fid = segment.field_id_by_name(field, sec)?;
                let kind = segment.agg_doc_values(fid, sec)?.column_kind();
                let format = (kind == ColumnKind::DateMillis)
                    .then(|| segment.date_format(fid, sec))
                    .flatten();
                Some(crate::metrics::Render::for_column(kind, format.as_deref()))
            })
        });
        if let Some(render) = render {
            acc.mark_render(&render);
        }
        if let Some(run) = ctx.partial()
            && let Some((count, values)) = acc.numbers()
        {
            run.keep(&name, MetricState::Numbers { count, values }, &mut out)?;
        }
        out.insert(name, AggResult::Metric(acc.finalize()));
    }
    for (name, acc) in fused_globals {
        if let Some(run) = ctx.partial() {
            run.keep(&name, acc.state(), &mut out)?;
        }
        out.insert(name, AggResult::Metric(acc.finalize()));
    }

    // Execute sketch aggregations (cardinality, percentiles, percentile_ranks) per segment and
    // reduce associatively across segments.
    for (name, metric_spec) in sketch_aggs {
        match metric_spec {
            MetricAggSpec::Cardinality(spec) => {
                let mut global = CardinalityAccumulator::new(spec.clone());
                tracker.reserve(global.estimated_bytes())?;
                for (seg_idx, segment) in segments.iter().enumerate() {
                    let mut seg_acc = CardinalityAccumulator::new(spec.clone());
                    tracker.reserve(seg_acc.estimated_bytes())?;
                    seg_acc.accumulate_segment(
                        seg_idx,
                        segment.as_ref(),
                        sec,
                        &mut tracker,
                        &mut fill_mask,
                    )?;
                    global.merge(&seg_acc);
                    global.account_growth(&mut tracker)?;
                }
                out.insert(name.clone(), AggResult::Metric(global.finalize()));
                if let Some(run) = ctx.partial() {
                    run.keep(name, global.sketch().clone().into_state(), &mut out)?;
                }
            }
            MetricAggSpec::Percentiles(spec) => {
                let mut global = PercentilesAccumulator::new(spec.clone());
                tracker.reserve(global.estimated_bytes())?;
                for (seg_idx, segment) in segments.iter().enumerate() {
                    global.accumulate_segment(
                        seg_idx,
                        segment.as_ref(),
                        sec,
                        &mut tracker,
                        &mut fill_mask,
                    )?;
                    global.account_growth(&mut tracker)?;
                }
                out.insert(name.clone(), AggResult::Metric(global.finalize()));
            }
            MetricAggSpec::PercentileRanks(spec) => {
                let mut global = PercentileRanksAccumulator::new(spec.clone());
                tracker.reserve(global.estimated_bytes())?;
                for (seg_idx, segment) in segments.iter().enumerate() {
                    global.accumulate_segment(
                        seg_idx,
                        segment.as_ref(),
                        sec,
                        &mut tracker,
                        &mut fill_mask,
                    )?;
                    global.account_growth(&mut tracker)?;
                }
                out.insert(name.clone(), AggResult::Metric(global.finalize()));
            }
            _ => {}
        }
    }

    // Execute advanced metric aggregations (top_hits, top_metrics, geo_bounds, geo_centroid,
    // matrix_stats).
    for (name, metric_spec, own_sub_aggs) in advanced_aggs {
        match metric_spec {
            MetricAggSpec::TopHits(spec) => {
                let mut collector = TopHitsCollector::new(spec.clone(), &mut tracker)?;
                for (seg_idx, segment) in segments.iter().enumerate() {
                    collector.accumulate_segment(
                        seg_idx,
                        segment.as_ref(),
                        sec,
                        ctx,
                        &mut tracker,
                        &mut fill_mask,
                    )?;
                }
                let keys = ctx.partial().map(|run| (run, collector.ranked_keys()));
                let res = collector.finalize_sync(segments, sec)?;
                if let Some((run, keys)) = keys {
                    let state = MetricState::Rows {
                        total: res.hits.total.value,
                        max_score: res.hits.max_score,
                        rows: crate::top_hits::rows_of_hits(keys, &res),
                    };
                    run.keep(name, state, &mut out)?;
                }
                out.insert(
                    name.clone(),
                    AggResult::Metric(MetricResult::TopHits(Box::new(res))),
                );
            }
            MetricAggSpec::TopMetrics(spec) => {
                let mut collector = TopMetricsCollector::new(spec.clone(), &mut tracker)?;
                for (seg_idx, segment) in segments.iter().enumerate() {
                    collector.accumulate_segment(
                        seg_idx,
                        segment.as_ref(),
                        sec,
                        ctx,
                        &mut tracker,
                        &mut fill_mask,
                    )?;
                }
                let keys = ctx.partial().map(|run| (run, collector.ranked_keys()));
                let res = collector.finalize(segments, sec)?;
                if let Some((run, keys)) = keys {
                    let state = MetricState::Rows {
                        total: 0,
                        max_score: None,
                        rows: crate::top_hits::rows_of_metrics(keys, &res),
                    };
                    run.keep(name, state, &mut out)?;
                }
                out.insert(
                    name.clone(),
                    AggResult::Metric(MetricResult::TopMetrics(res)),
                );
            }
            MetricAggSpec::GeoBounds(spec) => {
                crate::term_filters::require_geo_field("geo_bounds", &spec.field, segments, sec)?;
                let mut global = GeoBoundsAccumulator::new(spec.clone());
                tracker.reserve(MetricAccumulator::estimated_bytes(&global))?;
                let mut mask = SelectionMask::new_empty();
                for (seg_idx, segment) in segments.iter().enumerate() {
                    let max_doc = segment.effective_live_docs(sec).max_doc();
                    let mut seg_acc = GeoBoundsAccumulator::new(spec.clone());
                    let mut base_doc = 0_u32;
                    while base_doc < max_doc {
                        mask.clear_all();
                        fill_mask(seg_idx, base_doc, &mut mask);
                        let rem = (max_doc - base_doc) as usize;
                        if rem < MICRO_BATCH_DOCS {
                            mask.mask_tail(rem);
                        }
                        if !mask.is_empty() {
                            seg_acc.accumulate_batch(base_doc, &mask, segment.as_ref(), sec)?;
                        }
                        let Some(next) = base_doc.checked_add(MICRO_BATCH_DOCS as u32) else {
                            break;
                        };
                        base_doc = next;
                    }
                    global.merge(&seg_acc);
                }
                if let Some(run) = ctx.partial() {
                    let (count, values) = global.numbers();
                    run.keep(name, MetricState::Numbers { count, values }, &mut out)?;
                }
                out.insert(name.clone(), AggResult::Metric(global.finalize()));
            }
            MetricAggSpec::GeoCentroid(spec) => {
                crate::term_filters::require_geo_field("geo_centroid", &spec.field, segments, sec)?;
                let mut global = GeoCentroidAccumulator::new(spec.clone());
                tracker.reserve(MetricAccumulator::estimated_bytes(&global))?;
                let mut mask = SelectionMask::new_empty();
                for (seg_idx, segment) in segments.iter().enumerate() {
                    let max_doc = segment.effective_live_docs(sec).max_doc();
                    let mut seg_acc = GeoCentroidAccumulator::new(spec.clone());
                    let mut base_doc = 0_u32;
                    while base_doc < max_doc {
                        mask.clear_all();
                        fill_mask(seg_idx, base_doc, &mut mask);
                        let rem = (max_doc - base_doc) as usize;
                        if rem < MICRO_BATCH_DOCS {
                            mask.mask_tail(rem);
                        }
                        if !mask.is_empty() {
                            seg_acc.accumulate_batch(base_doc, &mask, segment.as_ref(), sec)?;
                        }
                        let Some(next) = base_doc.checked_add(MICRO_BATCH_DOCS as u32) else {
                            break;
                        };
                        base_doc = next;
                    }
                    global.merge(&seg_acc);
                }
                if let Some(run) = ctx.partial() {
                    let (count, values) = global.numbers();
                    run.keep(name, MetricState::Numbers { count, values }, &mut out)?;
                }
                out.insert(name.clone(), AggResult::Metric(global.finalize()));
            }
            MetricAggSpec::MatrixStats(spec) => {
                let mut global = MatrixStatsAccumulator::new(spec.clone());
                tracker.reserve(MetricAccumulator::estimated_bytes(&global))?;
                let mut mask = SelectionMask::new_empty();
                for (seg_idx, segment) in segments.iter().enumerate() {
                    let max_doc = segment.effective_live_docs(sec).max_doc();
                    let mut seg_acc = MatrixStatsAccumulator::new(spec.clone());
                    tracker.reserve(MetricAccumulator::estimated_bytes(&seg_acc))?;
                    let mut base_doc = 0_u32;
                    while base_doc < max_doc {
                        mask.clear_all();
                        fill_mask(seg_idx, base_doc, &mut mask);
                        let rem = (max_doc - base_doc) as usize;
                        if rem < MICRO_BATCH_DOCS {
                            mask.mask_tail(rem);
                        }
                        if !mask.is_empty() {
                            seg_acc.accumulate_batch(base_doc, &mask, segment.as_ref(), sec)?;
                        }
                        let Some(next) = base_doc.checked_add(MICRO_BATCH_DOCS as u32) else {
                            break;
                        };
                        base_doc = next;
                    }
                    global.merge(&seg_acc);
                }
                if let Some(run) = ctx.partial() {
                    let (count, values) = global.numbers();
                    run.keep(name, MetricState::Numbers { count, values }, &mut out)?;
                }
                out.insert(name.clone(), AggResult::Metric(global.finalize()));
            }
            MetricAggSpec::MedianAbsoluteDeviation(spec) => {
                let (res, state) = execute_median_absolute_deviation(
                    spec,
                    segments,
                    sec,
                    &mut fill_mask,
                    ctx.partial().is_some(),
                )?;
                if let (Some(run), Some(state)) = (ctx.partial(), state) {
                    run.keep(name, state, &mut out)?;
                }
                out.insert(name.clone(), AggResult::Metric(res));
            }
            MetricAggSpec::VariableWidthHistogram(spec) => {
                let res = crate::vwh::execute_variable_width_histogram(
                    name,
                    spec,
                    own_sub_aggs,
                    segments,
                    sec,
                    ctx,
                    &mut fill_mask,
                )?;
                out.insert(name.clone(), AggResult::Metric(res));
            }
            _ => {}
        }
    }

    let mut fused_skip: hashbrown::HashSet<&str> = hashbrown::HashSet::new();
    if !segments.is_empty() {
        let mut fused_terms = Vec::new();
        let mut fused_histos = Vec::new();
        for (name, spec) in tree.iter() {
            match &spec.kind {
                AggKind::Terms(terms_spec) => {
                    let vt = spec
                        .value_sources
                        .iter()
                        .find(|source| source.slot == 0)
                        .and_then(|source| source.value_type.as_deref());
                    if let Some(plan) = crate::terms::FusedI64TermsPlan::try_new(
                        name,
                        terms_spec,
                        vt,
                        &spec.sub_aggs,
                        segments,
                        sec,
                    )? {
                        fused_terms.push(plan);
                    }
                }
                AggKind::DateHistogram(dh_spec) => {
                    if let Some(plan) = crate::histogram::FusedFixedUtcHistoPlan::try_new(
                        name,
                        dh_spec,
                        &spec.sub_aggs,
                        segments,
                        sec,
                        now_ms,
                    )? {
                        fused_histos.push(plan);
                    }
                }
                _ => {}
            }
        }
        if fused_terms.len() + fused_histos.len() >= 2 {
            execute_fused_siblings(
                &fused_terms,
                &fused_histos,
                segments,
                sec,
                ctx,
                &mut tracker,
                matches,
                &mut fill_mask,
                &mut out,
            )?;
            for plan in &fused_terms {
                if let Some((k, _)) = tree.iter().find(|(k, _)| k.as_str() == plan.name.as_str()) {
                    fused_skip.insert(k.as_str());
                }
            }
            for plan in &fused_histos {
                if let Some((k, _)) = tree.iter().find(|(k, _)| k.as_str() == plan.name.as_str()) {
                    fused_skip.insert(k.as_str());
                }
            }
        }
    }

    let mut one_pass_skip: hashbrown::HashSet<String> = hashbrown::HashSet::new();
    if !ctx.skip_one_pass() && !segments.is_empty() {
        let mut one_pass_tracker = AggMemoryTracker::new(ctx.breaker());
        let mut one_pass_out = BTreeMap::new();
        match crate::batch_agg::try_execute_one_pass(
            tree,
            segments,
            sec,
            ctx,
            &mut one_pass_tracker,
            now_ms,
            matches,
            &mut fill_mask,
            &mut one_pass_out,
        ) {
            Ok(handled) => {
                one_pass_skip = handled;
                for (k, v) in one_pass_out {
                    out.insert(k, v);
                }
            }
            // If the one-pass engine exhausts the request *memory* breaker while holding all
            // bucket state simultaneously, drop its tracker to release everything and let the
            // per-bucket reference path answer within the same breaker limit. Never swallow
            // `too_many_buckets_exception`.
            Err(QuorixError::CircuitBreaking { reason, .. })
                if !reason.contains(crate::traits::TOO_MANY_BUCKETS_MARKER) =>
            {
                drop(one_pass_out);
                drop(one_pass_tracker);
            }
            Err(e) => return Err(e),
        }
    }

    for (name, spec) in tree.iter() {
        if fused_skip.contains(name.as_str()) || one_pass_skip.contains(name.as_str()) {
            continue;
        }
        match spec.kind {
            AggKind::Terms(ref terms_spec) if terms_spec.script.is_some() => {
                let script = terms_spec.script.as_ref().expect("checked is_some");
                let result = crate::scripted::execute_script_terms_agg_ordered(
                    script,
                    crate::scripted::ScriptTermsParams {
                        size: terms_spec.size,
                        min_doc_count: terms_spec.min_doc_count,
                        order: &terms_spec.order,
                        numeric_as_double: !terms_spec.field.is_empty(),
                    },
                    segments,
                    sec,
                    ctx,
                    &mut fill_mask,
                )?;
                out.insert(name.clone(), AggResult::Terms(result));
            }
            AggKind::Terms(ref terms_spec) => {
                crate::term_filters::reject_pattern_on_non_string(
                    name,
                    &terms_spec.field,
                    terms_spec.include.as_ref(),
                    terms_spec.exclude.as_ref(),
                    segments,
                    sec,
                )?;
                let sub = strip_pipeline_sub_aggs(&spec.sub_aggs);
                let mut result = execute_terms_agg_matched(
                    terms_spec,
                    &sub,
                    segments,
                    sec,
                    ctx,
                    &mut tracker,
                    &mut fill_mask,
                    matches,
                )?;
                crate::term_filters::apply_value_type(
                    &mut result,
                    spec.value_sources
                        .iter()
                        .find(|source| source.slot == 0)
                        .and_then(|source| source.value_type.as_deref()),
                );
                out.insert(name.clone(), AggResult::Terms(result));
            }
            AggKind::MultiTerms(ref mt_spec) => {
                let sub = strip_pipeline_sub_aggs(&spec.sub_aggs);
                let result = execute_multi_terms_agg(
                    mt_spec,
                    &sub,
                    segments,
                    sec,
                    ctx,
                    &mut tracker,
                    &mut fill_mask,
                )?;
                out.insert(name.clone(), AggResult::MultiTerms(result));
            }
            AggKind::RareTerms(ref rt_spec) => {
                crate::term_filters::reject_pattern_on_non_string(
                    name,
                    &rt_spec.field,
                    rt_spec.include.as_ref(),
                    rt_spec.exclude.as_ref(),
                    segments,
                    sec,
                )?;
                let sub = strip_pipeline_sub_aggs(&spec.sub_aggs);
                let (result, frequent) = rare_terms_and_frequent(
                    rt_spec,
                    &sub,
                    segments,
                    sec,
                    ctx,
                    &mut tracker,
                    &mut fill_mask,
                )?;
                if let Some(run) = ctx.partial() {
                    run.keep(name, MetricState::Hashes(frequent), &mut out)?;
                }
                out.insert(name.clone(), AggResult::RareTerms(result));
            }
            AggKind::SignificantTerms(ref st_spec) => {
                crate::term_filters::reject_pattern_on_non_string(
                    name,
                    &st_spec.field,
                    st_spec.include.as_ref(),
                    st_spec.exclude.as_ref(),
                    segments,
                    sec,
                )?;
                let sub = strip_pipeline_sub_aggs(&spec.sub_aggs);
                let result = execute_significant_terms_agg(
                    st_spec,
                    &sub,
                    segments,
                    sec,
                    ctx,
                    &mut tracker,
                    &mut fill_mask,
                )?;
                out.insert(name.clone(), AggResult::SignificantTerms(result));
            }
            AggKind::SignificantText(ref st_spec) => {
                let sub = strip_pipeline_sub_aggs(&spec.sub_aggs);
                let result = execute_significant_text_agg(
                    st_spec,
                    &sub,
                    segments,
                    sec,
                    ctx,
                    &mut tracker,
                    &mut fill_mask,
                )?;
                out.insert(name.clone(), AggResult::SignificantText(result));
            }
            AggKind::AdjacencyMatrix(ref am_spec) => {
                let sub = strip_pipeline_sub_aggs(&spec.sub_aggs);
                let result = execute_adjacency_matrix_agg(
                    am_spec,
                    &sub,
                    segments,
                    sec,
                    ctx,
                    &mut tracker,
                    &mut fill_mask,
                )?;
                out.insert(name.clone(), AggResult::AdjacencyMatrix(result));
            }
            AggKind::Histogram(ref hist_spec) if hist_spec.script.is_some() => {
                let script = hist_spec.script.as_ref().expect("checked is_some");
                let result = crate::scripted::execute_script_histogram_agg(
                    script,
                    hist_spec.interval,
                    hist_spec.offset,
                    hist_spec.min_doc_count,
                    segments,
                    sec,
                    ctx,
                    &mut fill_mask,
                )?;
                out.insert(name.clone(), AggResult::Histogram(result));
            }
            AggKind::Histogram(ref hist_spec) => {
                let sub = strip_pipeline_sub_aggs(&spec.sub_aggs);
                let result = execute_histogram_agg(
                    hist_spec,
                    &sub,
                    segments,
                    sec,
                    ctx,
                    &mut tracker,
                    &mut fill_mask,
                )?;
                out.insert(name.clone(), AggResult::Histogram(result));
            }
            AggKind::DateHistogram(ref dh_spec) => {
                let sub = strip_pipeline_sub_aggs(&spec.sub_aggs);
                let result = execute_date_histogram_agg_matched(
                    dh_spec,
                    &sub,
                    segments,
                    sec,
                    ctx,
                    &mut tracker,
                    &mut fill_mask,
                    now_ms,
                    matches,
                )?;
                out.insert(name.clone(), AggResult::DateHistogram(result));
            }
            AggKind::AutoDateHistogram(ref adh_spec) => {
                let sub = strip_pipeline_sub_aggs(&spec.sub_aggs);
                let (result, times) = auto_date_histogram_with_times(
                    adh_spec,
                    &sub,
                    segments,
                    sec,
                    ctx,
                    &mut tracker,
                    &mut fill_mask,
                    now_ms,
                )?;
                if let Some(run) = ctx.partial() {
                    let times = times.map_or_else(Vec::new, |(lo, hi)| vec![lo as u64, hi as u64]);
                    run.keep(name, MetricState::Hashes(times), &mut out)?;
                }
                out.insert(name.clone(), AggResult::AutoDateHistogram(result));
            }
            AggKind::Range(ref range_spec) => {
                let sub = strip_pipeline_sub_aggs(&spec.sub_aggs);
                let result = execute_range_agg(
                    range_spec,
                    &sub,
                    segments,
                    sec,
                    ctx,
                    &mut tracker,
                    &mut fill_mask,
                )?;
                out.insert(name.clone(), AggResult::Range(result));
            }
            AggKind::DateRange(ref dr_spec) => {
                let sub = strip_pipeline_sub_aggs(&spec.sub_aggs);
                let result = execute_date_range_agg(
                    dr_spec,
                    &sub,
                    segments,
                    sec,
                    ctx,
                    &mut tracker,
                    &mut fill_mask,
                    now_ms,
                )?;
                out.insert(name.clone(), AggResult::DateRange(result));
            }
            AggKind::IpRange(ref ir_spec) => {
                let sub = strip_pipeline_sub_aggs(&spec.sub_aggs);
                let result = execute_ip_range_agg(
                    ir_spec,
                    &sub,
                    segments,
                    sec,
                    ctx,
                    &mut tracker,
                    &mut fill_mask,
                )?;
                out.insert(name.clone(), AggResult::IpRange(result));
            }
            AggKind::Composite(ref comp_spec) => {
                let sub = strip_pipeline_sub_aggs(&spec.sub_aggs);
                let result = execute_composite_agg(
                    comp_spec,
                    &sub,
                    segments,
                    sec,
                    ctx,
                    &mut tracker,
                    &mut fill_mask,
                )?;
                out.insert(name.clone(), AggResult::Composite(result));
            }
            AggKind::Filter(ref filter_spec) => {
                let sub = strip_pipeline_sub_aggs(&spec.sub_aggs);
                let result =
                    execute_filter_agg(filter_spec, &sub, segments, sec, ctx, &mut fill_mask)?;
                out.insert(name.clone(), AggResult::Filter(Box::new(result)));
            }
            AggKind::Filters(ref filters_spec) => {
                let sub = strip_pipeline_sub_aggs(&spec.sub_aggs);
                let result = execute_filters_agg(
                    filters_spec,
                    &sub,
                    segments,
                    sec,
                    ctx,
                    &mut tracker,
                    &mut fill_mask,
                )?;
                out.insert(name.clone(), AggResult::Filters(result));
            }
            AggKind::Missing(ref missing_spec) => {
                let sub = strip_pipeline_sub_aggs(&spec.sub_aggs);
                let result =
                    execute_missing_agg(missing_spec, &sub, segments, sec, ctx, &mut fill_mask)?;
                out.insert(name.clone(), AggResult::Missing(Box::new(result)));
            }
            AggKind::Global(_) => {
                let sub = strip_pipeline_sub_aggs(&spec.sub_aggs);
                let result = execute_global_agg(&sub, segments, sec, ctx)?;
                out.insert(name.clone(), AggResult::Global(Box::new(result)));
            }
            AggKind::Sampler(ref sampler_spec) => {
                let sub = strip_pipeline_sub_aggs(&spec.sub_aggs);
                let result = execute_sampler_agg(
                    sampler_spec,
                    &sub,
                    segments,
                    sec,
                    ctx,
                    &mut tracker,
                    &mut fill_mask,
                )?;
                out.insert(name.clone(), AggResult::Sampler(Box::new(result)));
            }
            AggKind::DiversifiedSampler(ref ds_spec) => {
                let sub = strip_pipeline_sub_aggs(&spec.sub_aggs);
                let result = execute_diversified_sampler_agg(
                    ds_spec,
                    &sub,
                    segments,
                    sec,
                    ctx,
                    &mut tracker,
                    &mut fill_mask,
                )?;
                out.insert(
                    name.clone(),
                    AggResult::DiversifiedSampler(Box::new(result)),
                );
            }
            AggKind::GeoDistance(ref gd_spec) => {
                let sub = strip_pipeline_sub_aggs(&spec.sub_aggs);
                let result = execute_geo_distance_agg(
                    gd_spec,
                    &sub,
                    segments,
                    sec,
                    ctx,
                    &mut tracker,
                    &mut fill_mask,
                )?;
                out.insert(name.clone(), AggResult::GeoDistance(result));
            }
            AggKind::GeohashGrid(ref gh_spec) => {
                let sub = strip_pipeline_sub_aggs(&spec.sub_aggs);
                let result = execute_geohash_grid_agg(
                    gh_spec,
                    &sub,
                    segments,
                    sec,
                    ctx,
                    &mut tracker,
                    &mut fill_mask,
                )?;
                out.insert(name.clone(), AggResult::GeohashGrid(result));
            }
            AggKind::GeotileGrid(ref gt_spec) => {
                let sub = strip_pipeline_sub_aggs(&spec.sub_aggs);
                let result = execute_geotile_grid_agg(
                    gt_spec,
                    &sub,
                    segments,
                    sec,
                    ctx,
                    &mut tracker,
                    &mut fill_mask,
                )?;
                out.insert(name.clone(), AggResult::GeotileGrid(result));
            }
            AggKind::GeohexGrid(ref hx_spec) => {
                let sub = strip_pipeline_sub_aggs(&spec.sub_aggs);
                let result = execute_geohex_grid_agg(
                    hx_spec,
                    &sub,
                    segments,
                    sec,
                    ctx,
                    &mut tracker,
                    &mut fill_mask,
                )?;
                out.insert(name.clone(), AggResult::GeohexGrid(result));
            }
            AggKind::Nested(ref nested_spec) => {
                let sub = strip_pipeline_sub_aggs(&spec.sub_aggs);
                let result = crate::joining::execute_nested_agg(
                    nested_spec,
                    &sub,
                    segments,
                    sec,
                    ctx,
                    &mut tracker,
                    &mut fill_mask,
                )?;
                out.insert(name.clone(), AggResult::Nested(Box::new(result)));
            }
            AggKind::ReverseNested(ref reverse_spec) => {
                let sub = strip_pipeline_sub_aggs(&spec.sub_aggs);
                let result = crate::joining::execute_reverse_nested_agg(
                    reverse_spec,
                    &sub,
                    segments,
                    sec,
                    ctx,
                    &mut tracker,
                    &mut fill_mask,
                )?;
                out.insert(name.clone(), AggResult::ReverseNested(Box::new(result)));
            }
            AggKind::Children(ref children_spec) => {
                let sub = strip_pipeline_sub_aggs(&spec.sub_aggs);
                let result = crate::joining::execute_children_agg(
                    children_spec,
                    &sub,
                    segments,
                    sec,
                    ctx,
                    &mut tracker,
                    &mut fill_mask,
                )?;
                out.insert(name.clone(), AggResult::Children(Box::new(result)));
            }
            AggKind::Parent(ref parent_spec) => {
                let sub = strip_pipeline_sub_aggs(&spec.sub_aggs);
                let result = crate::joining::execute_parent_agg(
                    parent_spec,
                    &sub,
                    segments,
                    sec,
                    ctx,
                    &mut tracker,
                    &mut fill_mask,
                )?;
                out.insert(name.clone(), AggResult::Parent(Box::new(result)));
            }
            AggKind::Metric(_) | AggKind::Pipeline(_) | AggKind::ScriptedMetric(_) => {}
        }
    }

    if ctx.partial().is_some() {
        // Pipelines and formats need the merged buckets.
        return Ok(out);
    }

    // Post-reduce phase: execute parent and sibling pipeline aggregations in topological order.
    resolve_and_execute_pipelines(tree, &mut out)?;

    crate::key_format::apply_formats(tree, segments, sec, None, &mut out)?;
    Ok(out)
}

/// Async counterpart to [`execute_aggs`] that properly `.await`s
/// [`SegmentReader::fetch_stored_sources`] for top-level `top_hits` aggregations.
pub async fn execute_aggs_async(
    tree: &AggTree,
    segments: &[Arc<dyn SegmentReader>],
    sec: &SecurityContext,
    breaker: Option<&CircuitBreakerRegistry>,
) -> QuorixResult<BTreeMap<String, AggResult>> {
    execute_aggs_with_masks_async(tree, segments, sec, breaker, |_seg, _base, mask| {
        mask.set_all();
    })
    .await
}

/// Async counterpart to [`execute_aggs_with_masks`] that `.await`s
/// [`SegmentReader::fetch_stored_sources`] for top-level `top_hits` aggregations.
pub async fn execute_aggs_with_masks_async<F>(
    tree: &AggTree,
    segments: &[Arc<dyn SegmentReader>],
    sec: &SecurityContext,
    breaker: Option<&CircuitBreakerRegistry>,
    mut fill_mask: F,
) -> QuorixResult<BTreeMap<String, AggResult>>
where
    F: FnMut(usize, u32, &mut SelectionMask),
{
    let mut non_async_tree = AggTree::new();
    let mut top_hits_specs = Vec::new();
    let mut sig_text_specs = Vec::new();
    for (name, spec) in tree.iter() {
        match &spec.kind {
            AggKind::Metric(MetricAggSpec::TopHits(th)) => {
                top_hits_specs.push((name.clone(), th.clone()));
            }
            AggKind::SignificantText(st) => {
                sig_text_specs.push((
                    name.clone(),
                    st.clone(),
                    strip_pipeline_sub_aggs(&spec.sub_aggs),
                ));
            }
            _ => {
                non_async_tree.insert(name.clone(), spec.clone());
            }
        }
    }

    let mut out = if non_async_tree.is_empty() {
        BTreeMap::new()
    } else {
        execute_aggs_with_masks(
            &non_async_tree,
            segments,
            sec,
            breaker,
            |seg_idx, base_doc, mask| fill_mask(seg_idx, base_doc, mask),
        )?
    };

    if !top_hits_specs.is_empty() || !sig_text_specs.is_empty() {
        let ctx = AggContext::new(breaker);
        let mut tracker = AggMemoryTracker::new(breaker);
        for (name, spec) in top_hits_specs {
            let mut collector = TopHitsCollector::new(spec, &mut tracker)?;
            for (seg_idx, segment) in segments.iter().enumerate() {
                collector.accumulate_segment(
                    seg_idx,
                    segment.as_ref(),
                    sec,
                    ctx,
                    &mut tracker,
                    &mut fill_mask,
                )?;
            }
            let res = collector.finalize_async(segments, sec).await?;
            out.insert(
                name,
                AggResult::Metric(MetricResult::TopHits(Box::new(res))),
            );
        }
        for (name, spec, sub) in sig_text_specs {
            let res = execute_significant_text_agg_async(
                &spec,
                &sub,
                segments,
                sec,
                ctx,
                &mut tracker,
                &mut fill_mask,
            )
            .await?;
            out.insert(name, AggResult::SignificantText(res));
        }
    }

    Ok(out)
}

/// Serializes an aggregation result map as an OpenSearch 3.10.1 JSON `aggregations` object string.
pub fn format_aggregations_json(
    results: &BTreeMap<String, AggResult>,
) -> Result<String, serde_json::Error> {
    serde_json::to_string(results)
}

/// [`format_aggregations_json`] that also writes back the `meta` of the aggregations of `tree`.
pub fn format_aggregations_json_with_meta(
    results: &BTreeMap<String, AggResult>,
    tree: &AggTree,
) -> Result<String, serde_json::Error> {
    let text = serde_json::to_string(results)?;
    if !has_meta(tree) {
        return Ok(text);
    }
    let mut value = serde_json::to_value(results)?;
    attach_meta(tree, &mut value);
    crate::key_order::write_aggregations_in_order(&text, &value, tree)
}

fn has_meta(tree: &AggTree) -> bool {
    tree.iter()
        .any(|(_, spec)| spec.meta.is_some() || has_meta(&spec.sub_aggs))
}

/// Writes `meta` into the result objects of the aggregations of `tree`; `node` is the object
/// that holds their results (the response, a bucket, or a single-bucket aggregation).
fn attach_meta(tree: &AggTree, node: &mut serde_json::Value) {
    let Some(map) = node.as_object_mut() else {
        return;
    };
    for (name, spec) in tree.iter() {
        let Some(child) = map.get_mut(name) else {
            continue;
        };
        if let (Some(meta), Some(object)) = (&spec.meta, child.as_object_mut()) {
            object.insert("meta".to_owned(), meta.clone());
        }
        if !spec.sub_aggs.is_empty() {
            attach_meta(&spec.sub_aggs, child);
        }
    }
    match map.get_mut("buckets") {
        Some(serde_json::Value::Array(items)) => {
            for bucket in items {
                attach_meta(tree, bucket);
            }
        }
        Some(serde_json::Value::Object(keyed)) => {
            for bucket in keyed.values_mut() {
                attach_meta(tree, bucket);
            }
        }
        _ => {}
    }
}

fn collect_numeric_values(
    field: &str,
    missing: Option<f64>,
    segments: &[Arc<dyn SegmentReader>],
    sec: &SecurityContext,
    fill_mask: &mut dyn FnMut(usize, u32, &mut SelectionMask),
) -> QuorixResult<Vec<f64>> {
    let mut values = Vec::new();
    let mut mask = SelectionMask::new_empty();
    for (seg_idx, segment) in segments.iter().enumerate() {
        let max_doc = segment.effective_live_docs(sec).max_doc();
        if max_doc == 0 {
            continue;
        }
        let dv_opt = segment
            .field_id_by_name(field, sec)
            .and_then(|fid| segment.agg_doc_values(fid, sec));
        if let Some(ref dv) = dv_opt
            && !dv.is_numeric()
        {
            return Err(QuorixError::IllegalArgument {
                reason: format!(
                    "field [{field}] has non-numeric Doc Values kind [{:?}]",
                    dv.column_kind()
                ),
            });
        }
        let mut base_doc = 0_u32;
        while base_doc < max_doc {
            mask.clear_all();
            fill_mask(seg_idx, base_doc, &mut mask);
            let rem = (max_doc - base_doc) as usize;
            if rem < MICRO_BATCH_DOCS {
                mask.mask_tail(rem);
            }
            if !mask.is_empty() {
                let (eff_mask, active) =
                    crate::terms::effective_mask_1024(segment.as_ref(), sec, base_doc, &mask);
                if active > 0 {
                    let Some(dv) = &dv_opt else {
                        if let Some(m) = missing
                            && m.is_finite()
                        {
                            values.extend(std::iter::repeat_n(m, active as usize));
                        }
                        let Some(next) = base_doc.checked_add(MICRO_BATCH_DOCS as u32) else {
                            break;
                        };
                        base_doc = next;
                        continue;
                    };
                    if !dv.is_multi_valued() {
                        let mut presence = [0_u64; MICRO_BATCH_WORDS];
                        let present = match dv.column_kind() {
                            ColumnKind::NumericI64 | ColumnKind::DateMillis => {
                                let mut raw = [0_i64; MICRO_BATCH_DOCS];
                                let p = dv.extract_batch_1024_i64(
                                    base_doc,
                                    &eff_mask,
                                    &mut presence,
                                    &mut raw,
                                )?;
                                for (word_idx, mut word) in presence.into_iter().enumerate() {
                                    while word != 0 {
                                        let bit = word.trailing_zeros() as usize;
                                        word &= word - 1;
                                        values.push(raw[(word_idx << 6) | bit] as f64);
                                    }
                                }
                                p
                            }
                            ColumnKind::NumericU64 => {
                                let mut raw = [0_u64; MICRO_BATCH_DOCS];
                                let p = dv.extract_batch_1024_u64(
                                    base_doc,
                                    &eff_mask,
                                    &mut presence,
                                    &mut raw,
                                )?;
                                for (word_idx, mut word) in presence.into_iter().enumerate() {
                                    while word != 0 {
                                        let bit = word.trailing_zeros() as usize;
                                        word &= word - 1;
                                        values.push(raw[(word_idx << 6) | bit] as f64);
                                    }
                                }
                                p
                            }
                            ColumnKind::NumericF64 => {
                                let mut raw = [0.0_f64; MICRO_BATCH_DOCS];
                                let p = dv.extract_batch_1024_f64(
                                    base_doc,
                                    &eff_mask,
                                    &mut presence,
                                    &mut raw,
                                )?;
                                for (word_idx, mut word) in presence.into_iter().enumerate() {
                                    while word != 0 {
                                        let bit = word.trailing_zeros() as usize;
                                        word &= word - 1;
                                        let v = raw[(word_idx << 6) | bit];
                                        if v.is_finite() {
                                            values.push(v);
                                        }
                                    }
                                }
                                p
                            }
                            ColumnKind::Boolean => {
                                let mut raw = [false; MICRO_BATCH_DOCS];
                                let p = dv.extract_batch_1024_bool(
                                    base_doc,
                                    &eff_mask,
                                    &mut presence,
                                    &mut raw,
                                )?;
                                for (word_idx, mut word) in presence.into_iter().enumerate() {
                                    while word != 0 {
                                        let bit = word.trailing_zeros() as usize;
                                        word &= word - 1;
                                        values.push(if raw[(word_idx << 6) | bit] {
                                            1.0
                                        } else {
                                            0.0
                                        });
                                    }
                                }
                                p
                            }
                            ColumnKind::SortedKeyword => 0,
                        };
                        if let Some(m) = missing
                            && m.is_finite()
                        {
                            let miss = active.saturating_sub(present) as usize;
                            if miss > 0 {
                                values.extend(std::iter::repeat_n(m, miss));
                            }
                        }
                    } else {
                        let mut seen = [0_u64; MICRO_BATCH_WORDS];
                        match dv.column_kind() {
                            ColumnKind::NumericI64 | ColumnKind::DateMillis => {
                                dv.for_each_batch_1024_i64(base_doc, &eff_mask, |doc_id, vals| {
                                    let rel = (doc_id - base_doc) as usize;
                                    seen[rel >> 6] |= 1_u64 << (rel & 63);
                                    for &v in vals {
                                        values.push(v as f64);
                                    }
                                })?;
                            }
                            ColumnKind::NumericU64 => {
                                dv.for_each_batch_1024_u64(base_doc, &eff_mask, |doc_id, vals| {
                                    let rel = (doc_id - base_doc) as usize;
                                    seen[rel >> 6] |= 1_u64 << (rel & 63);
                                    for &v in vals {
                                        values.push(v as f64);
                                    }
                                })?;
                            }
                            ColumnKind::NumericF64 => {
                                dv.for_each_batch_1024_f64(base_doc, &eff_mask, |doc_id, vals| {
                                    let rel = (doc_id - base_doc) as usize;
                                    seen[rel >> 6] |= 1_u64 << (rel & 63);
                                    for &v in vals {
                                        if v.is_finite() {
                                            values.push(v);
                                        }
                                    }
                                })?;
                            }
                            ColumnKind::Boolean => {
                                dv.for_each_batch_1024_bool(
                                    base_doc,
                                    &eff_mask,
                                    |doc_id, vals| {
                                        let rel = (doc_id - base_doc) as usize;
                                        seen[rel >> 6] |= 1_u64 << (rel & 63);
                                        for &v in vals {
                                            values.push(if v { 1.0 } else { 0.0 });
                                        }
                                    },
                                )?;
                            }
                            ColumnKind::SortedKeyword => {}
                        }
                        if let Some(m) = missing
                            && m.is_finite()
                        {
                            let mut missing_docs = 0_usize;
                            for (&e, &s) in eff_mask.iter().zip(seen.iter()) {
                                missing_docs += (e & !s).count_ones() as usize;
                            }
                            if missing_docs > 0 {
                                values.extend(std::iter::repeat_n(m, missing_docs));
                            }
                        }
                    }
                }
            }
            let Some(next) = base_doc.checked_add(MICRO_BATCH_DOCS as u32) else {
                break;
            };
            base_doc = next;
        }
    }
    Ok(values)
}

fn execute_median_absolute_deviation(
    spec: &MedianAbsoluteDeviationSpec,
    segments: &[Arc<dyn SegmentReader>],
    sec: &SecurityContext,
    fill_mask: &mut dyn FnMut(usize, u32, &mut SelectionMask),
    keep_state: bool,
) -> QuorixResult<(MetricResult, Option<MetricState>)> {
    let values = collect_numeric_values(&spec.field, spec.missing, segments, sec, fill_mask)?;
    let mut digest = TDigest::new(spec.compression);
    for value in values {
        digest.push(value);
    }
    let mad = digest_absolute_deviation(&mut digest, spec.compression);
    let state = keep_state.then(|| MetricState::digest_of(&digest, mad));
    let value_as_string = format_optional_value(mad, spec.format.as_deref());
    let result = MetricResult::Single {
        value: mad,
        value_as_string,
    };
    Ok((result, state))
}
