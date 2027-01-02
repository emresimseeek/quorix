//! Wrapper and sampling bucket aggregations: `filter`, `filters`, `missing`, `global`,
//! `sampler`, and `diversified_sampler`.
//!
//! All operators enforce fail-closed `&SecurityContext` scoping via `effective_live_docs(sec)`
//! (including `global`, which ignores only the enclosing query mask while still applying
//! `EffectiveLiveDocs = live_docs & dls_bitset` and FLS).

use std::cmp::Ordering;
use std::collections::{BTreeMap, BTreeSet, BinaryHeap};
use std::sync::Arc;

use hashbrown::{HashMap, HashSet};
use quorix_common::{QuorixError, QuorixResult, SecurityContext};
use quorix_index::{ColumnKind, ScopedDocValues, SegmentReader};
use quorix_query::{
    AnalyzerRegistry, MICRO_BATCH_DOCS, Query, QueryExecOptions, SelectionMask,
    execute_query_to_bitset,
};

use crate::ast::{
    AggTree, DEFAULT_DIVERSIFIED_MAX_DOCS_PER_VALUE, DEFAULT_FILTERS_OTHER_BUCKET_KEY,
    DEFAULT_SAMPLER_SHARD_SIZE, DiversifiedSamplerSpec, FilterSpec, FiltersInput, FiltersResult,
    FiltersSpec, MissingSpec, SamplerSpec, SingleBucketResult,
};
use crate::geo_buckets::run_doc_list_sub_aggs;
use crate::traits::{AggContext, AggMemoryTracker};

/// Collects the effective `(doc_id)` mask intersected with `fill_mask` for a single segment.
fn effective_mask_1024(
    segment: &dyn SegmentReader,
    sec: &SecurityContext,
    base_doc: u32,
    caller_mask: &SelectionMask,
) -> ([u64; 16], usize) {
    let eff = segment.effective_live_docs(sec);
    let mut words = *caller_mask.as_words();
    let max_doc = eff.max_doc();
    let mut active = 0usize;
    for (w_idx, word) in words.iter_mut().enumerate() {
        let mut out = 0_u64;
        let mut bits = *word;
        while bits != 0 {
            let bit = bits.trailing_zeros() as usize;
            bits &= bits - 1;
            let doc_id = base_doc + (w_idx * 64 + bit) as u32;
            if doc_id < max_doc && eff.is_live(doc_id) {
                out |= 1_u64 << bit;
                active += 1;
            }
        }
        *word = out;
    }
    (words, active)
}

/// `query` with the matches of its `has_child` and `has_parent` clauses found over all segments,
/// so that a segment-wise evaluation sees relatives of other segments.
pub(crate) fn with_joins_resolved<'q>(
    query: &'q Query,
    segments: &[Arc<dyn SegmentReader>],
    sec: &SecurityContext,
    analyzers: &AnalyzerRegistry,
    breakers: Option<&quorix_common::CircuitBreakerRegistry>,
    cancel: Option<&quorix_common::CancellationToken>,
) -> QuorixResult<std::borrow::Cow<'q, Query>> {
    let has_join = quorix_query::join_scope::contains_join(query);
    let has_knn = quorix_query::join_scope::contains_knn(query);
    let readers: Vec<&dyn SegmentReader> = segments.iter().map(|s| s.as_ref()).collect();
    let mut owned =
        quorix_query::rewrite_multi_terms_on_shard(query, &readers, sec, cancel, breakers)?;
    if !has_join && !has_knn {
        return Ok(std::borrow::Cow::Owned(owned));
    }
    if has_join {
        owned = quorix_query::join_scope::resolve_joins(
            owned,
            &readers,
            sec,
            analyzers,
            QueryExecOptions::default().bm25,
        )?;
    }
    if has_knn {
        let owned_cancel;
        let eff_cancel = match cancel {
            Some(c) => c,
            None => {
                owned_cancel = quorix_common::CancellationToken::new();
                &owned_cancel
            }
        };
        owned = quorix_query::knn_rewrite::rewrite_knn_on_shard(
            owned,
            &quorix_query::knn_rewrite::KnnRewriteContext {
                segments: &readers,
                sec,
                analyzers,
                cancel: eff_cancel,
                breakers,
                keep_explain_meta: false,
                index_ef_search: None,
            },
        )?;
    }
    Ok(std::borrow::Cow::Owned(owned))
}

/// Evaluates an embedded `quorix_query::Query` on each segment, returning sorted per-segment
/// `doc_id` lists intersected with both `effective_live_docs(sec)` and `fill_mask`.
fn eval_query_per_segment<F>(
    query: &Query,
    segments: &[Arc<dyn SegmentReader>],
    sec: &SecurityContext,
    analyzers: &AnalyzerRegistry,
    breakers: Option<&quorix_common::CircuitBreakerRegistry>,
    cancel: Option<&quorix_common::CancellationToken>,
    fill_mask: &mut F,
) -> QuorixResult<(Vec<Vec<u32>>, u64)>
where
    F: FnMut(usize, u32, &mut SelectionMask),
{
    let opts = QueryExecOptions {
        knn_checked: true,
        ..QueryExecOptions::default()
    };
    let query = &*with_joins_resolved(query, segments, sec, analyzers, breakers, cancel)?;
    let mut per_seg = vec![Vec::new(); segments.len()];
    let mut total = 0_u64;
    let mut mask = SelectionMask::new_empty();

    for (seg_idx, segment) in segments.iter().enumerate() {
        let mut allowed = HashSet::new();
        let max_doc = segment.effective_live_docs(sec).max_doc();
        let mut base_doc = 0_u32;
        while base_doc < max_doc {
            mask.clear_all();
            fill_mask(seg_idx, base_doc, &mut mask);
            let rem = (max_doc - base_doc) as usize;
            if rem < MICRO_BATCH_DOCS {
                mask.mask_tail(rem);
            }
            let (eff, active) = effective_mask_1024(segment.as_ref(), sec, base_doc, &mask);
            if active > 0 {
                for (w_idx, mut word) in eff.into_iter().enumerate() {
                    while word != 0 {
                        let bit = word.trailing_zeros() as usize;
                        word &= word - 1;
                        allowed.insert(base_doc + (w_idx * 64 + bit) as u32);
                    }
                }
            }
            let Some(next) = base_doc.checked_add(MICRO_BATCH_DOCS as u32) else {
                break;
            };
            base_doc = next;
        }
        if allowed.is_empty() {
            continue;
        }

        let (bits, _) = execute_query_to_bitset(query, segment.as_ref(), sec, analyzers, opts)?;
        let mut docs = Vec::new();
        bits.for_each_set_bit(|doc_id| {
            if allowed.contains(&doc_id) {
                docs.push(doc_id);
            }
        });
        total += docs.len() as u64;
        per_seg[seg_idx] = docs;
    }

    Ok((per_seg, total))
}

/// Executes a `filter` single-bucket aggregation.
pub fn execute_filter_agg<F>(
    spec: &FilterSpec,
    sub_aggs: &AggTree,
    segments: &[Arc<dyn SegmentReader>],
    sec: &SecurityContext,
    ctx: AggContext<'_>,
    fill_mask: &mut F,
) -> QuorixResult<SingleBucketResult>
where
    F: FnMut(usize, u32, &mut SelectionMask),
{
    let owned_analyzers;
    let analyzers = match ctx.analyzers() {
        Some(reg) => reg,
        None => {
            owned_analyzers = AnalyzerRegistry::with_builtins();
            &owned_analyzers
        }
    };
    let (per_seg, doc_count) = eval_query_per_segment(
        &spec.filter,
        segments,
        sec,
        analyzers,
        ctx.breaker(),
        ctx.cancel(),
        fill_mask,
    )?;
    let sub_res = if !sub_aggs.is_empty() {
        run_doc_list_sub_aggs(sub_aggs, segments, sec, ctx, &per_seg)?
    } else {
        BTreeMap::new()
    };
    Ok(SingleBucketResult {
        doc_count,
        sub_aggs: sub_res,
    })
}

/// Executes a `filters` multi-bucket aggregation (keyed map or anonymous array, optional
/// `other_bucket` / `other_bucket_key`).
pub fn execute_filters_agg<F>(
    spec: &FiltersSpec,
    sub_aggs: &AggTree,
    segments: &[Arc<dyn SegmentReader>],
    sec: &SecurityContext,
    ctx: AggContext<'_>,
    tracker: &mut AggMemoryTracker<'_>,
    fill_mask: &mut F,
) -> QuorixResult<FiltersResult>
where
    F: FnMut(usize, u32, &mut SelectionMask),
{
    let owned_analyzers;
    let analyzers = match ctx.analyzers() {
        Some(reg) => reg,
        None => {
            owned_analyzers = AnalyzerRegistry::with_builtins();
            &owned_analyzers
        }
    };
    let (keys, queries): (Vec<Option<String>>, Vec<&Query>) = match &spec.filters {
        FiltersInput::Keyed(map) => (
            map.keys().map(|k| Some(k.clone())).collect(),
            map.values().collect(),
        ),
        FiltersInput::Anonymous(list) => {
            (list.iter().map(|_| None).collect(), list.iter().collect())
        }
    };

    tracker.reserve((queries.len() as u64).saturating_mul(64))?;

    let mut per_filter_docs: Vec<Vec<Vec<u32>>> = Vec::with_capacity(queries.len());
    let mut per_filter_counts: Vec<u64> = Vec::with_capacity(queries.len());
    let mut matched_per_seg: Vec<HashSet<u32>> = vec![HashSet::new(); segments.len()];

    for query in &queries {
        let (docs, count) = eval_query_per_segment(
            query,
            segments,
            sec,
            analyzers,
            ctx.breaker(),
            ctx.cancel(),
            fill_mask,
        )?;
        if spec.other_bucket {
            for (seg_idx, seg_docs) in docs.iter().enumerate() {
                for &d in seg_docs {
                    matched_per_seg[seg_idx].insert(d);
                }
            }
        }
        per_filter_counts.push(count);
        per_filter_docs.push(docs);
    }

    let other_result = if spec.other_bucket {
        let mut other_docs = vec![Vec::new(); segments.len()];
        let mut other_count = 0_u64;
        let mut mask = SelectionMask::new_empty();
        for (seg_idx, segment) in segments.iter().enumerate() {
            let max_doc = segment.effective_live_docs(sec).max_doc();
            let mut base_doc = 0_u32;
            while base_doc < max_doc {
                mask.clear_all();
                fill_mask(seg_idx, base_doc, &mut mask);
                let rem = (max_doc - base_doc) as usize;
                if rem < MICRO_BATCH_DOCS {
                    mask.mask_tail(rem);
                }
                let (eff, active) = effective_mask_1024(segment.as_ref(), sec, base_doc, &mask);
                if active > 0 {
                    for (w_idx, mut word) in eff.into_iter().enumerate() {
                        while word != 0 {
                            let bit = word.trailing_zeros() as usize;
                            word &= word - 1;
                            let doc_id = base_doc + (w_idx * 64 + bit) as u32;
                            if !matched_per_seg[seg_idx].contains(&doc_id) {
                                other_docs[seg_idx].push(doc_id);
                                other_count += 1;
                            }
                        }
                    }
                }
                let Some(next) = base_doc.checked_add(MICRO_BATCH_DOCS as u32) else {
                    break;
                };
                base_doc = next;
            }
            other_docs[seg_idx].sort_unstable();
        }
        let sub_res = if !sub_aggs.is_empty() {
            run_doc_list_sub_aggs(sub_aggs, segments, sec, ctx, &other_docs)?
        } else {
            BTreeMap::new()
        };
        Some(SingleBucketResult {
            doc_count: other_count,
            sub_aggs: sub_res,
        })
    } else {
        None
    };

    match &spec.filters {
        FiltersInput::Keyed(_) => {
            let mut buckets = indexmap::IndexMap::new();
            for ((key_opt, docs), count) in
                keys.into_iter().zip(per_filter_docs).zip(per_filter_counts)
            {
                let sub_res = if !sub_aggs.is_empty() {
                    run_doc_list_sub_aggs(sub_aggs, segments, sec, ctx, &docs)?
                } else {
                    BTreeMap::new()
                };
                if let Some(k) = key_opt {
                    buckets.insert(
                        k,
                        SingleBucketResult {
                            doc_count: count,
                            sub_aggs: sub_res,
                        },
                    );
                }
            }
            if let Some(other) = other_result {
                let other_key = spec
                    .other_bucket_key
                    .clone()
                    .unwrap_or_else(|| DEFAULT_FILTERS_OTHER_BUCKET_KEY.to_owned());
                buckets.insert(other_key, other);
            }
            Ok(FiltersResult::Keyed { buckets })
        }
        FiltersInput::Anonymous(_) => {
            let mut buckets =
                Vec::with_capacity(per_filter_docs.len() + usize::from(spec.other_bucket));
            for (docs, count) in per_filter_docs.into_iter().zip(per_filter_counts) {
                let sub_res = if !sub_aggs.is_empty() {
                    run_doc_list_sub_aggs(sub_aggs, segments, sec, ctx, &docs)?
                } else {
                    BTreeMap::new()
                };
                buckets.push(SingleBucketResult {
                    doc_count: count,
                    sub_aggs: sub_res,
                });
            }
            if let Some(other) = other_result {
                buckets.push(other);
            }
            Ok(FiltersResult::Anonymous { buckets })
        }
    }
}

/// Executes a `missing` single-bucket aggregation collecting documents with no value in
/// `spec.field`.
pub fn execute_missing_agg<F>(
    spec: &MissingSpec,
    sub_aggs: &AggTree,
    segments: &[Arc<dyn SegmentReader>],
    sec: &SecurityContext,
    ctx: AggContext<'_>,
    fill_mask: &mut F,
) -> QuorixResult<SingleBucketResult>
where
    F: FnMut(usize, u32, &mut SelectionMask),
{
    let mut per_seg = vec![Vec::new(); segments.len()];
    let mut doc_count = 0_u64;
    let mut mask = SelectionMask::new_empty();

    for (seg_idx, segment) in segments.iter().enumerate() {
        let dv_opt = segment
            .field_id_by_name(&spec.field, sec)
            .and_then(|id| segment.agg_doc_values(id, sec));
        let range_docs =
            crate::range_values::docs_with_range_values(segment.as_ref(), &spec.field, sec)?;
        let max_doc = segment.effective_live_docs(sec).max_doc();
        let mut base_doc = 0_u32;

        while base_doc < max_doc {
            mask.clear_all();
            fill_mask(seg_idx, base_doc, &mut mask);
            let rem = (max_doc - base_doc) as usize;
            if rem < MICRO_BATCH_DOCS {
                mask.mask_tail(rem);
            }
            let (eff, active) = effective_mask_1024(segment.as_ref(), sec, base_doc, &mask);
            if active == 0 {
                let Some(next) = base_doc.checked_add(MICRO_BATCH_DOCS as u32) else {
                    break;
                };
                base_doc = next;
                continue;
            }

            let mut present_words = [0_u64; 16];
            if let Some(ref docs) = range_docs {
                for (w_idx, word) in present_words.iter_mut().enumerate() {
                    let mut bits = eff[w_idx];
                    while bits != 0 {
                        let bit = bits.trailing_zeros() as usize;
                        bits &= bits - 1;
                        if docs.contains(&(base_doc + (w_idx * 64 + bit) as u32)) {
                            *word |= 1_u64 << bit;
                        }
                    }
                }
            }
            if let Some(ref dv) = dv_opt {
                match dv.column_kind() {
                    ColumnKind::NumericI64 | ColumnKind::DateMillis => {
                        dv.for_each_batch_1024_i64(base_doc, &eff, |doc_id, vals| {
                            if !vals.is_empty() {
                                let off = (doc_id - base_doc) as usize;
                                present_words[off / 64] |= 1_u64 << (off % 64);
                            }
                        })
                        .map_err(|e| QuorixError::IllegalArgument {
                            reason: format!("missing agg error reading i64 doc values: {e}"),
                        })?;
                    }
                    ColumnKind::Boolean => {
                        dv.for_each_batch_1024_bool(base_doc, &eff, |doc_id, vals| {
                            if !vals.is_empty() {
                                let off = (doc_id - base_doc) as usize;
                                present_words[off / 64] |= 1_u64 << (off % 64);
                            }
                        })
                        .map_err(|e| QuorixError::IllegalArgument {
                            reason: format!("missing agg error reading bool doc values: {e}"),
                        })?;
                    }
                    ColumnKind::NumericU64 => {
                        dv.for_each_batch_1024_u64(base_doc, &eff, |doc_id, vals| {
                            if !vals.is_empty() {
                                let off = (doc_id - base_doc) as usize;
                                present_words[off / 64] |= 1_u64 << (off % 64);
                            }
                        })
                        .map_err(|e| QuorixError::IllegalArgument {
                            reason: format!("missing agg error reading u64 doc values: {e}"),
                        })?;
                    }
                    ColumnKind::NumericF64 => {
                        dv.for_each_batch_1024_f64(base_doc, &eff, |doc_id, vals| {
                            if !vals.is_empty() {
                                let off = (doc_id - base_doc) as usize;
                                present_words[off / 64] |= 1_u64 << (off % 64);
                            }
                        })
                        .map_err(|e| QuorixError::IllegalArgument {
                            reason: format!("missing agg error reading f64 doc values: {e}"),
                        })?;
                    }
                    ColumnKind::SortedKeyword => {
                        dv.for_each_batch_1024_ordinals(base_doc, &eff, |doc_id, _ord| {
                            let off = (doc_id - base_doc) as usize;
                            present_words[off / 64] |= 1_u64 << (off % 64);
                        })
                        .map_err(|e| QuorixError::IllegalArgument {
                            reason: format!("missing agg error reading keyword doc values: {e}"),
                        })?;
                    }
                }
            }

            for w_idx in 0..16 {
                let mut missing_word = eff[w_idx] & !present_words[w_idx];
                while missing_word != 0 {
                    let bit = missing_word.trailing_zeros() as usize;
                    missing_word &= missing_word - 1;
                    let doc_id = base_doc + (w_idx * 64 + bit) as u32;
                    per_seg[seg_idx].push(doc_id);
                    doc_count += 1;
                }
            }

            let Some(next) = base_doc.checked_add(MICRO_BATCH_DOCS as u32) else {
                break;
            };
            base_doc = next;
        }
    }

    let sub_res = if !sub_aggs.is_empty() {
        run_doc_list_sub_aggs(sub_aggs, segments, sec, ctx, &per_seg)?
    } else {
        BTreeMap::new()
    };

    Ok(SingleBucketResult {
        doc_count,
        sub_aggs: sub_res,
    })
}

/// Executes a `global` single-bucket aggregation.
///
/// Ignores the enclosing query mask while **STILL enforcing**
/// `EffectiveLiveDocs = live_docs & dls_bitset` and FLS via `&SecurityContext`.
pub fn execute_global_agg(
    sub_aggs: &AggTree,
    segments: &[Arc<dyn SegmentReader>],
    sec: &SecurityContext,
    ctx: AggContext<'_>,
) -> QuorixResult<SingleBucketResult> {
    let mut doc_count = 0_u64;
    for segment in segments {
        let eff = segment.effective_live_docs(sec);
        let bj = segment.block_join(sec);
        let root_bits = bj.as_ref().and_then(|b| b.parent_bitset(0));
        let max_doc = eff.max_doc();
        for doc_id in 0..max_doc {
            if eff.is_live(doc_id) && root_bits.is_none_or(|pb| pb.is_parent(doc_id)) {
                doc_count += 1;
            }
        }
    }

    let sub_res = if !sub_aggs.is_empty() {
        crate::executor::execute_sub_aggs(sub_aggs, segments, sec, ctx, |s, b, m| {
            if let Some(seg) = segments.get(s)
                && let Some(bj) = seg.block_join(sec)
                && let Some(pb) = bj.parent_bitset(0)
            {
                m.clear_all();
                let max_doc = seg.effective_live_docs(sec).max_doc();
                let rem = (max_doc.saturating_sub(b) as usize).min(MICRO_BATCH_DOCS);
                for rel in 0..rem {
                    if pb.is_parent(b + rel as u32) {
                        m.set(rel);
                    }
                }
            } else {
                m.set_all();
            }
        })?
    } else {
        BTreeMap::new()
    };

    Ok(SingleBucketResult {
        doc_count,
        sub_aggs: sub_res,
    })
}

/// A document that competes for a place in a sample. The best one (highest score, then first in
/// the shard) orders first.
#[derive(Debug, Clone, Copy)]
struct SampledDoc {
    score: f32,
    segment: usize,
    doc_id: u32,
}

impl PartialEq for SampledDoc {
    fn eq(&self, other: &Self) -> bool {
        self.cmp(other) == Ordering::Equal
    }
}

impl Eq for SampledDoc {}

impl PartialOrd for SampledDoc {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl Ord for SampledDoc {
    fn cmp(&self, other: &Self) -> Ordering {
        other
            .score
            .total_cmp(&self.score)
            .then_with(|| self.segment.cmp(&other.segment))
            .then_with(|| self.doc_id.cmp(&other.doc_id))
    }
}

/// Visits every matching document of all segments with its score.
fn for_each_scored_doc<F>(
    segments: &[Arc<dyn SegmentReader>],
    sec: &SecurityContext,
    ctx: AggContext<'_>,
    fill_mask: &mut F,
    mut visit: impl FnMut(SampledDoc) -> QuorixResult<()>,
) -> QuorixResult<()>
where
    F: FnMut(usize, u32, &mut SelectionMask),
{
    let mut mask = SelectionMask::new_empty();
    for (seg_idx, segment) in segments.iter().enumerate() {
        let max_doc = segment.effective_live_docs(sec).max_doc();
        for base_doc in (0..max_doc).step_by(MICRO_BATCH_DOCS) {
            mask.clear_all();
            fill_mask(seg_idx, base_doc, &mut mask);
            let rem = (max_doc - base_doc) as usize;
            if rem < MICRO_BATCH_DOCS {
                mask.mask_tail(rem);
            }
            let (words, active) = effective_mask_1024(segment.as_ref(), sec, base_doc, &mask);
            if active == 0 {
                continue;
            }
            for (w_idx, mut word) in words.into_iter().enumerate() {
                while word != 0 {
                    let bit = word.trailing_zeros() as usize;
                    word &= word - 1;
                    let doc_id = base_doc + (w_idx * 64 + bit) as u32;
                    visit(SampledDoc {
                        score: ctx.score(seg_idx, doc_id),
                        segment: seg_idx,
                        doc_id,
                    })?;
                }
            }
        }
    }
    Ok(())
}

/// Runs the sub-aggregations over the sampled documents.
fn sample_result(
    sample: impl Iterator<Item = SampledDoc>,
    sub_aggs: &AggTree,
    segments: &[Arc<dyn SegmentReader>],
    sec: &SecurityContext,
    ctx: AggContext<'_>,
) -> QuorixResult<SingleBucketResult> {
    let mut per_seg = vec![Vec::new(); segments.len()];
    let mut doc_count = 0_u64;
    for doc in sample {
        per_seg[doc.segment].push(doc.doc_id);
        doc_count += 1;
    }
    for docs in &mut per_seg {
        docs.sort_unstable();
    }
    let sub_aggs = if !sub_aggs.is_empty() {
        run_doc_list_sub_aggs(sub_aggs, segments, sec, ctx, &per_seg)?
    } else {
        BTreeMap::new()
    };
    Ok(SingleBucketResult {
        doc_count,
        sub_aggs,
    })
}

/// Executes a `sampler` bucket aggregation over the `shard_size` best documents of the shard.
#[allow(clippy::too_many_arguments)]
pub fn execute_sampler_agg<F>(
    spec: &SamplerSpec,
    sub_aggs: &AggTree,
    segments: &[Arc<dyn SegmentReader>],
    sec: &SecurityContext,
    ctx: AggContext<'_>,
    tracker: &mut AggMemoryTracker<'_>,
    fill_mask: &mut F,
) -> QuorixResult<SingleBucketResult>
where
    F: FnMut(usize, u32, &mut SelectionMask),
{
    let shard_size = spec.shard_size.unwrap_or(DEFAULT_SAMPLER_SHARD_SIZE);
    tracker.reserve((shard_size as u64).saturating_mul(size_of::<SampledDoc>() as u64))?;

    // Every index samples on its own; the worst document of a sample is on top.
    let mut heaps: BTreeMap<usize, BinaryHeap<SampledDoc>> = BTreeMap::new();
    for_each_scored_doc(segments, sec, ctx, fill_mask, |doc| {
        let heap = heaps.entry(ctx.owner(doc.segment)).or_default();
        if heap.len() < shard_size {
            heap.push(doc);
        } else if let Some(mut worst) = heap.peek_mut()
            && doc < *worst
        {
            *worst = doc;
        }
        Ok(())
    })?;
    sample_result(heaps.into_values().flatten(), sub_aggs, segments, sec, ctx)
}

/// Value that limits how often similar documents are sampled. Documents without a value share
/// one key.
#[derive(Debug, Clone, PartialEq, Eq, Hash, PartialOrd, Ord)]
enum SampleKey {
    Missing,
    Number(i64),
    Term(Vec<u8>),
}

fn sample_key(dv: Option<&ScopedDocValues<'_>>, doc_id: u32) -> QuorixResult<SampleKey> {
    fn single<T>(
        mut values: impl Iterator<Item = T>,
        key: impl Fn(T) -> SampleKey,
    ) -> QuorixResult<SampleKey> {
        let Some(value) = values.next() else {
            return Ok(SampleKey::Missing);
        };
        if values.next().is_some() {
            return Err(QuorixError::IllegalArgument {
                reason: "Sample diversifying key must be a single valued-field".to_owned(),
            });
        }
        Ok(key(value))
    }
    let Some(dv) = dv else {
        return Ok(SampleKey::Missing);
    };
    match dv.column_kind() {
        ColumnKind::NumericI64 | ColumnKind::DateMillis => {
            single(dv.iter_doc_values_i64(doc_id)?, SampleKey::Number)
        }
        ColumnKind::NumericU64 => single(dv.iter_doc_values_u64(doc_id)?, |v| {
            SampleKey::Number(v.cast_signed())
        }),
        // Fractions are cut off, as in OpenSearch.
        ColumnKind::NumericF64 => single(dv.iter_doc_values_f64(doc_id)?, |v| {
            SampleKey::Number(v as i64)
        }),
        ColumnKind::Boolean => single(dv.iter_doc_values_bool(doc_id)?, |v| {
            SampleKey::Number(i64::from(v))
        }),
        _ => single(dv.doc_terms(doc_id)?.into_iter(), SampleKey::Term),
    }
}

/// The best documents of a shard with at most `max_per_key` documents per key.
struct DiverseSample {
    size: usize,
    max_per_key: usize,
    best: BTreeMap<SampledDoc, SampleKey>,
    per_key: HashMap<SampleKey, BTreeSet<SampledDoc>>,
}

impl DiverseSample {
    /// Whether the sample is full and `doc` is worse than all of its documents.
    fn rejects(&self, doc: &SampledDoc) -> bool {
        self.best.len() >= self.size
            && self
                .best
                .last_key_value()
                .is_none_or(|(worst, _)| doc > worst)
    }

    fn insert(&mut self, doc: SampledDoc, key: SampleKey) {
        let of_key = self.per_key.entry(key.clone()).or_default();
        if of_key.len() >= self.max_per_key {
            if of_key.last().is_none_or(|worst| doc > *worst) {
                return;
            }
            if let Some(worst) = of_key.pop_last() {
                self.best.remove(&worst);
            }
        }
        of_key.insert(doc);
        self.best.insert(doc, key);
        if self.best.len() > self.size
            && let Some((worst, key)) = self.best.pop_last()
            && let Some(of_key) = self.per_key.get_mut(&key)
        {
            of_key.remove(&worst);
            if of_key.is_empty() {
                self.per_key.remove(&key);
            }
        }
    }
}

/// Executes a `diversified_sampler` bucket aggregation over the `shard_size` best documents of
/// the shard, with at most `max_docs_per_value` documents for each value of `spec.field`.
#[allow(clippy::too_many_arguments)]
pub fn execute_diversified_sampler_agg<F>(
    spec: &DiversifiedSamplerSpec,
    sub_aggs: &AggTree,
    segments: &[Arc<dyn SegmentReader>],
    sec: &SecurityContext,
    ctx: AggContext<'_>,
    tracker: &mut AggMemoryTracker<'_>,
    fill_mask: &mut F,
) -> QuorixResult<SingleBucketResult>
where
    F: FnMut(usize, u32, &mut SelectionMask),
{
    let shard_size = spec.shard_size.unwrap_or(DEFAULT_SAMPLER_SHARD_SIZE);
    let columns: Vec<Option<ScopedDocValues<'_>>> = segments
        .iter()
        .map(|segment| {
            let field = spec.field.as_deref()?;
            segment.agg_doc_values(segment.field_id_by_name(field, sec)?, sec)
        })
        .collect();
    let max_per_key = spec
        .max_docs_per_value
        .unwrap_or(DEFAULT_DIVERSIFIED_MAX_DOCS_PER_VALUE);
    // Every index keeps a sample of its own.
    let mut samples: BTreeMap<usize, DiverseSample> = BTreeMap::new();
    tracker.reserve((shard_size as u64).saturating_mul(4 * size_of::<SampledDoc>() as u64))?;

    // A field that no segment of an index has cannot tell its documents apart; the sample of
    // that index stays empty.
    let with_field: BTreeSet<usize> = (0..segments.len())
        .filter(|&segment| columns[segment].is_some())
        .map(|segment| ctx.owner(segment))
        .collect();
    let owners: Vec<Option<usize>> = (0..segments.len())
        .map(|segment| Some(ctx.owner(segment)).filter(|owner| with_field.contains(owner)))
        .collect();
    if max_per_key > 0 && !with_field.is_empty() {
        for_each_scored_doc(segments, sec, ctx, fill_mask, |doc| {
            let Some(owner) = owners[doc.segment] else {
                return Ok(());
            };
            let sample = samples.entry(owner).or_insert_with(|| DiverseSample {
                size: shard_size,
                max_per_key,
                best: BTreeMap::new(),
                per_key: HashMap::new(),
            });
            if !sample.rejects(&doc) {
                let key = sample_key(columns[doc.segment].as_ref(), doc.doc_id)?;
                sample.insert(doc, key);
            }
            Ok(())
        })?;
    }
    sample_result(
        samples
            .into_values()
            .flat_map(|sample| sample.best.into_keys()),
        sub_aggs,
        segments,
        sec,
        ctx,
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample(
        size: usize,
        max_per_key: usize,
        docs: &[(f32, usize, u32, &str)],
    ) -> Vec<(usize, u32)> {
        let mut sample = DiverseSample {
            size,
            max_per_key,
            best: BTreeMap::new(),
            per_key: HashMap::new(),
        };
        for &(score, segment, doc_id, key) in docs {
            let doc = SampledDoc {
                score,
                segment,
                doc_id,
            };
            let key = if key.is_empty() {
                SampleKey::Missing
            } else {
                SampleKey::Term(key.as_bytes().to_vec())
            };
            if !sample.rejects(&doc) {
                sample.insert(doc, key);
            }
        }
        sample
            .best
            .into_keys()
            .map(|d| (d.segment, d.doc_id))
            .collect()
    }

    #[test]
    fn a_diverse_sample_keeps_the_best_documents_of_every_key_over_all_segments() {
        let docs = [
            (1.0, 0, 0, "a"),
            (3.0, 0, 1, "a"),
            (2.0, 1, 0, "a"),
            (2.0, 1, 1, "b"),
            (0.5, 1, 2, ""),
            (4.0, 2, 0, ""),
            (0.1, 2, 1, "c"),
        ];
        assert_eq!(sample(10, 1, &docs), [(2, 0), (0, 1), (1, 1), (2, 1)]);
        assert_eq!(sample(3, 1, &docs), [(2, 0), (0, 1), (1, 1)]);
        assert_eq!(sample(3, 2, &docs), [(2, 0), (0, 1), (1, 0)]);
        assert_eq!(sample(2, 9, &docs), [(2, 0), (0, 1)]);
    }

    #[test]
    fn equal_scores_keep_the_first_documents() {
        let docs = [
            (1.0, 0, 5, "a"),
            (1.0, 0, 6, "b"),
            (1.0, 1, 0, "c"),
            (1.0, 1, 1, "a"),
        ];
        assert_eq!(sample(2, 1, &docs), [(0, 5), (0, 6)]);
    }
}
