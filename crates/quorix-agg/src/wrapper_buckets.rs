//! Wrapper and sampling bucket aggregations: `filter`, `filters`, `missing`, `global`,
//! `sampler`, and `diversified_sampler`.
//!
//! All operators enforce fail-closed `&SecurityContext` scoping via `effective_live_docs(sec)`
//! (including `global`, which ignores only the enclosing query mask while still applying
//! `EffectiveLiveDocs = live_docs & dls_bitset` and FLS).

use std::cmp::Ordering;
use std::collections::{BTreeMap, BinaryHeap};
use std::sync::Arc;

use hashbrown::{HashMap, HashSet};
use quorix_common::{CircuitBreakerRegistry, QuorixError, QuorixResult, SecurityContext};
use quorix_index::{ColumnKind, SegmentReader};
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
use crate::traits::AggMemoryTracker;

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

/// Evaluates an embedded `quorix_query::Query` on each segment, returning sorted per-segment
/// `doc_id` lists intersected with both `effective_live_docs(sec)` and `fill_mask`.
fn eval_query_per_segment<F>(
    query: &Query,
    segments: &[Arc<dyn SegmentReader>],
    sec: &SecurityContext,
    analyzers: &AnalyzerRegistry,
    fill_mask: &mut F,
) -> QuorixResult<(Vec<Vec<u32>>, u64)>
where
    F: FnMut(usize, u32, &mut SelectionMask),
{
    let opts = QueryExecOptions::default();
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
    breaker: Option<&CircuitBreakerRegistry>,
    fill_mask: &mut F,
) -> QuorixResult<SingleBucketResult>
where
    F: FnMut(usize, u32, &mut SelectionMask),
{
    let analyzers = AnalyzerRegistry::with_builtins();
    let (per_seg, doc_count) =
        eval_query_per_segment(&spec.filter, segments, sec, &analyzers, fill_mask)?;
    let sub_res = if !sub_aggs.is_empty() && doc_count > 0 {
        run_doc_list_sub_aggs(sub_aggs, segments, sec, breaker, &per_seg)?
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
    breaker: Option<&CircuitBreakerRegistry>,
    tracker: &mut AggMemoryTracker<'_>,
    fill_mask: &mut F,
) -> QuorixResult<FiltersResult>
where
    F: FnMut(usize, u32, &mut SelectionMask),
{
    let analyzers = AnalyzerRegistry::with_builtins();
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
        let (docs, count) = eval_query_per_segment(query, segments, sec, &analyzers, fill_mask)?;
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
        let sub_res = if !sub_aggs.is_empty() && other_count > 0 {
            run_doc_list_sub_aggs(sub_aggs, segments, sec, breaker, &other_docs)?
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
            let mut buckets = BTreeMap::new();
            for ((key_opt, docs), count) in
                keys.into_iter().zip(per_filter_docs).zip(per_filter_counts)
            {
                let sub_res = if !sub_aggs.is_empty() && count > 0 {
                    run_doc_list_sub_aggs(sub_aggs, segments, sec, breaker, &docs)?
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
                let sub_res = if !sub_aggs.is_empty() && count > 0 {
                    run_doc_list_sub_aggs(sub_aggs, segments, sec, breaker, &docs)?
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
    breaker: Option<&CircuitBreakerRegistry>,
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

    let sub_res = if !sub_aggs.is_empty() && doc_count > 0 {
        run_doc_list_sub_aggs(sub_aggs, segments, sec, breaker, &per_seg)?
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
    breaker: Option<&CircuitBreakerRegistry>,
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

    let sub_res = if !sub_aggs.is_empty() && doc_count > 0 {
        crate::executor::execute_aggs_with_masks(sub_aggs, segments, sec, breaker, |s, b, m| {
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

/// Min-heap wrapper keeping the top-`k` `(score DESC, doc_id ASC)` entries.
#[derive(Debug, Clone, Copy)]
struct ScoredDoc {
    score: f32,
    doc_id: u32,
}

impl PartialEq for ScoredDoc {
    fn eq(&self, other: &Self) -> bool {
        self.score.to_bits() == other.score.to_bits() && self.doc_id == other.doc_id
    }
}

impl Eq for ScoredDoc {}

impl PartialOrd for ScoredDoc {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl Ord for ScoredDoc {
    fn cmp(&self, other: &Self) -> Ordering {
        // Reversed for `BinaryHeap` (min-heap on score, max-heap on doc_id so worst is on top).
        let s_cmp = other.score.total_cmp(&self.score);
        if s_cmp != Ordering::Equal {
            return s_cmp;
        }
        self.doc_id.cmp(&other.doc_id)
    }
}

/// Executes a `sampler` bucket aggregation selecting the top `shard_size` scored documents per
/// shard/segment.
#[allow(clippy::too_many_arguments)]
pub fn execute_sampler_agg<F, S>(
    spec: &SamplerSpec,
    sub_aggs: &AggTree,
    segments: &[Arc<dyn SegmentReader>],
    sec: &SecurityContext,
    breaker: Option<&CircuitBreakerRegistry>,
    tracker: &mut AggMemoryTracker<'_>,
    fill_mask: &mut F,
    score_for_doc: &mut S,
) -> QuorixResult<SingleBucketResult>
where
    F: FnMut(usize, u32, &mut SelectionMask),
    S: FnMut(usize, u32) -> f32,
{
    let shard_size = spec.shard_size.unwrap_or(DEFAULT_SAMPLER_SHARD_SIZE);
    tracker.reserve((shard_size as u64).saturating_mul(16))?;

    let mut per_seg = vec![Vec::new(); segments.len()];
    let mut doc_count = 0_u64;
    let mut mask = SelectionMask::new_empty();

    for (seg_idx, segment) in segments.iter().enumerate() {
        let mut heap: BinaryHeap<ScoredDoc> = BinaryHeap::new();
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
                        let score = score_for_doc(seg_idx, doc_id);
                        let candidate = ScoredDoc { score, doc_id };
                        if heap.len() < shard_size {
                            heap.push(candidate);
                        } else if let Some(worst) = heap.peek()
                            && candidate < *worst
                        {
                            heap.pop();
                            heap.push(candidate);
                        }
                    }
                }
            }
            let Some(next) = base_doc.checked_add(MICRO_BATCH_DOCS as u32) else {
                break;
            };
            base_doc = next;
        }

        let mut docs: Vec<u32> = heap.into_iter().map(|sd| sd.doc_id).collect();
        docs.sort_unstable();
        doc_count += docs.len() as u64;
        per_seg[seg_idx] = docs;
    }

    let sub_res = if !sub_aggs.is_empty() && doc_count > 0 {
        run_doc_list_sub_aggs(sub_aggs, segments, sec, breaker, &per_seg)?
    } else {
        BTreeMap::new()
    };

    Ok(SingleBucketResult {
        doc_count,
        sub_aggs: sub_res,
    })
}

/// Executes a `diversified_sampler` bucket aggregation selecting up to `shard_size` top-scored
/// documents per shard while capping each distinct value of `spec.field` at
/// `max_docs_per_value`.
#[allow(clippy::too_many_arguments)]
pub fn execute_diversified_sampler_agg<F, S>(
    spec: &DiversifiedSamplerSpec,
    sub_aggs: &AggTree,
    segments: &[Arc<dyn SegmentReader>],
    sec: &SecurityContext,
    breaker: Option<&CircuitBreakerRegistry>,
    tracker: &mut AggMemoryTracker<'_>,
    fill_mask: &mut F,
    score_for_doc: &mut S,
) -> QuorixResult<SingleBucketResult>
where
    F: FnMut(usize, u32, &mut SelectionMask),
    S: FnMut(usize, u32) -> f32,
{
    let Some(ref field) = spec.field else {
        return execute_sampler_agg(
            &SamplerSpec {
                shard_size: spec.shard_size,
            },
            sub_aggs,
            segments,
            sec,
            breaker,
            tracker,
            fill_mask,
            score_for_doc,
        );
    };

    let shard_size = spec.shard_size.unwrap_or(DEFAULT_SAMPLER_SHARD_SIZE);
    let max_per_value = spec
        .max_docs_per_value
        .unwrap_or(DEFAULT_DIVERSIFIED_MAX_DOCS_PER_VALUE);
    tracker.reserve((shard_size as u64).saturating_mul(24))?;

    let mut per_seg = vec![Vec::new(); segments.len()];
    let mut doc_count = 0_u64;
    let mut mask = SelectionMask::new_empty();

    for (seg_idx, segment) in segments.iter().enumerate() {
        let mut candidates: Vec<ScoredDoc> = Vec::new();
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
                        let score = score_for_doc(seg_idx, doc_id);
                        candidates.push(ScoredDoc { score, doc_id });
                    }
                }
            }
            let Some(next) = base_doc.checked_add(MICRO_BATCH_DOCS as u32) else {
                break;
            };
            base_doc = next;
        }

        // Sort highest score first, then doc_id ascending.
        candidates.sort_by(|a, b| {
            b.score
                .total_cmp(&a.score)
                .then_with(|| a.doc_id.cmp(&b.doc_id))
        });

        let dv_opt = segment
            .field_id_by_name(field, sec)
            .and_then(|id| segment.agg_doc_values(id, sec));
        let mut doc_keys: HashMap<u32, Vec<Vec<u8>>> = HashMap::new();
        if let Some(ref dv) = dv_opt {
            let mut full_base = 0_u32;
            while full_base < max_doc {
                let mut batch_mask = SelectionMask::new_empty();
                fill_mask(seg_idx, full_base, &mut batch_mask);
                let rem = (max_doc - full_base) as usize;
                if rem < MICRO_BATCH_DOCS {
                    batch_mask.mask_tail(rem);
                }
                let (eff, active) =
                    effective_mask_1024(segment.as_ref(), sec, full_base, &batch_mask);
                if active > 0 {
                    match dv.column_kind() {
                        ColumnKind::SortedKeyword => {
                            let mut scratch = Vec::with_capacity(32);
                            let _ = dv.for_each_batch_1024_ordinals(full_base, &eff, |d, ord| {
                                scratch.clear();
                                if let Ok(true) = dv.decode_ord_into(ord, &mut scratch) {
                                    doc_keys.entry(d).or_default().push(scratch.clone());
                                }
                            });
                        }
                        ColumnKind::NumericI64 => {
                            let _ = dv.for_each_batch_1024_i64(full_base, &eff, |d, vals| {
                                doc_keys
                                    .entry(d)
                                    .or_default()
                                    .extend(vals.iter().map(|v| v.to_le_bytes().to_vec()));
                            });
                        }
                        ColumnKind::NumericU64 => {
                            let _ = dv.for_each_batch_1024_u64(full_base, &eff, |d, vals| {
                                doc_keys
                                    .entry(d)
                                    .or_default()
                                    .extend(vals.iter().map(|v| v.to_le_bytes().to_vec()));
                            });
                        }
                        ColumnKind::NumericF64 => {
                            let _ = dv.for_each_batch_1024_f64(full_base, &eff, |d, vals| {
                                doc_keys.entry(d).or_default().extend(
                                    vals.iter().map(|v| v.to_bits().to_le_bytes().to_vec()),
                                );
                            });
                        }
                        _ => {}
                    }
                }
                let Some(next) = full_base.checked_add(MICRO_BATCH_DOCS as u32) else {
                    break;
                };
                full_base = next;
            }
        }

        let mut value_counts: HashMap<Vec<u8>, usize> = HashMap::new();
        let mut selected = Vec::with_capacity(shard_size.min(candidates.len()));
        for cand in candidates {
            if selected.len() >= shard_size {
                break;
            }
            if let Some(keys) = doc_keys.get(&cand.doc_id)
                && !keys.is_empty()
            {
                let allowed = keys
                    .iter()
                    .all(|k| value_counts.get(k).copied().unwrap_or(0) < max_per_value);
                if allowed {
                    for k in keys {
                        *value_counts.entry(k.clone()).or_insert(0) += 1;
                    }
                    selected.push(cand.doc_id);
                }
            } else {
                // Document missing the diversification field: still eligible.
                selected.push(cand.doc_id);
            }
        }

        selected.sort_unstable();
        doc_count += selected.len() as u64;
        per_seg[seg_idx] = selected;
    }

    let sub_res = if !sub_aggs.is_empty() && doc_count > 0 {
        run_doc_list_sub_aggs(sub_aggs, segments, sec, breaker, &per_seg)?
    } else {
        BTreeMap::new()
    };

    Ok(SingleBucketResult {
        doc_count,
        sub_aggs: sub_res,
    })
}
