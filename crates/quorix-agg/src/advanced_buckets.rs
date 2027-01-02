//! Advanced bucket aggregations:
//! - `multi_terms` (composite key across multiple fields)
//! - `rare_terms` (bounded low-count filter with OpenSearch `1..=100` limit)
//! - `significant_terms` (5 significance heuristics + optional `background_filter`)
//! - `significant_text` (foreground `_source` re-analysis via `quorix_query::AnalyzerRegistry`
//!   + `analyze_phrase_tokens` with zero-DOM `sonic-rs` SAX extraction)
//! - `adjacency_matrix` (named filter intersections with OpenSearch `<= 100` filter limit)
//!
//! Strictly 100% safe Rust (`#![deny(unsafe_code)]`, zero `unsafe` blocks), zero JSON DOM
//! allocations, fail-closed `SecurityContext` enforcement, and `AggMemoryTracker` circuit-breaker
//! reservations on all dynamic bucket maps.

use std::cmp::Ordering;
use std::collections::{BTreeMap, BTreeSet};
use std::hash::{Hash, Hasher};
use std::sync::Arc;
use std::task::{Context, Poll, Waker};

use hashbrown::{HashMap, HashSet};
use quorix_common::{QuorixError, QuorixResult, SecurityContext};
use quorix_index::{ColumnKind, SegmentReader};
use quorix_query::{
    AnalyzerRegistry, MICRO_BATCH_DOCS, MICRO_BATCH_WORDS, Query, QueryExecOptions, SelectionMask,
    analyze_phrase_tokens, execute_query_to_bitset,
};
use sonic_rs::{
    Read,
    parser::{Parser, Reference},
};

use crate::ast::{
    AdjacencyMatrixResult, AdjacencyMatrixSpec, AggResult, AggTree, BucketKey,
    MAX_ADJACENCY_MATRIX_FILTERS, MAX_RARE_TERMS_MAX_DOC_COUNT, MultiTermsBucket, MultiTermsResult,
    MultiTermsSpec, RareTermsResult, RareTermsSpec, SignificanceHeuristic, SignificantTermsBucket,
    SignificantTermsResult, SignificantTermsSpec, SignificantTextSpec, TermsBucket, TermsMissing,
    TermsOrderCriterion, TermsOrderDir, TermsOrderKey, UNBOUNDED_ERROR, has_unbounded_error,
};
use crate::executor::execute_sub_aggs;
use crate::parallel::MonotonicDocCursor;
use crate::terms::{
    CompiledFilterPair, compare_bucket_keys, compare_opt_f64, effective_mask_1024,
    resolve_sub_agg_metric,
};
use crate::traits::{AggContext, AggMemoryTracker};

/// Canonical hashable/eq wrapper around [`BucketKey`] (`-0.0` and `+0.0` stay distinct).
#[derive(Debug, Clone)]
enum HashBucketKey {
    String(String),
    Integer(i64),
    Unsigned(u64),
    Float(u64),
    Bool(bool),
}

impl HashBucketKey {
    #[inline]
    fn from_bucket_key(key: &BucketKey) -> Self {
        match key {
            BucketKey::String(s) => Self::String(s.clone()),
            BucketKey::Integer(v) => Self::Integer(*v),
            BucketKey::Unsigned(v) => Self::Unsigned(*v),
            BucketKey::Float(v) => Self::Float(v.to_bits()),
            BucketKey::Bool(v) => Self::Bool(*v),
        }
    }

    #[inline]
    fn from_missing(missing: &TermsMissing) -> Self {
        Self::from_bucket_key(&missing.to_bucket_key())
    }

    #[inline]
    fn to_bucket_key(&self) -> BucketKey {
        match self {
            Self::String(s) => BucketKey::String(s.clone()),
            Self::Integer(v) => BucketKey::Integer(*v),
            Self::Unsigned(v) => BucketKey::Unsigned(*v),
            Self::Float(bits) => BucketKey::Float(f64::from_bits(*bits)),
            Self::Bool(v) => BucketKey::Bool(*v),
        }
    }

    #[inline]
    fn as_filter_string(&self) -> std::borrow::Cow<'_, str> {
        match self {
            Self::String(s) => std::borrow::Cow::Borrowed(s.as_str()),
            Self::Integer(v) => std::borrow::Cow::Owned(v.to_string()),
            Self::Unsigned(v) => std::borrow::Cow::Owned(v.to_string()),
            Self::Float(bits) => std::borrow::Cow::Owned(f64::from_bits(*bits).to_string()),
            Self::Bool(v) => std::borrow::Cow::Borrowed(if *v { "true" } else { "false" }),
        }
    }

    #[inline]
    fn estimated_bytes(&self) -> u64 {
        let extra = match self {
            Self::String(s) => s.len() as u64,
            _ => 0,
        };
        (core::mem::size_of::<Self>() as u64).saturating_add(extra)
    }
}

impl PartialEq for HashBucketKey {
    fn eq(&self, other: &Self) -> bool {
        match (self, other) {
            (Self::String(a), Self::String(b)) => a == b,
            (Self::Integer(a), Self::Integer(b)) => a == b,
            (Self::Unsigned(a), Self::Unsigned(b)) => a == b,
            (Self::Float(a), Self::Float(b)) => a == b,
            (Self::Bool(a), Self::Bool(b)) => a == b,
            _ => false,
        }
    }
}

impl Eq for HashBucketKey {}

impl Hash for HashBucketKey {
    fn hash<H: Hasher>(&self, state: &mut H) {
        core::mem::discriminant(self).hash(state);
        match self {
            Self::String(s) => s.hash(state),
            Self::Integer(v) => v.hash(state),
            Self::Unsigned(v) => v.hash(state),
            Self::Float(bits) => bits.hash(state),
            Self::Bool(v) => v.hash(state),
        }
    }
}

/// Extracts all distinct Doc Values for `field` across active docs in `[base_doc, base_doc + 1024)`.
/// Returns a map from local offset (`doc_id - base_doc`) to the doc's values.
fn extract_batch_field_keys(
    segment: &dyn SegmentReader,
    sec: &SecurityContext,
    field: &str,
    base_doc: u32,
    eff_mask: &[u64; MICRO_BATCH_WORDS],
) -> QuorixResult<HashMap<u16, Vec<HashBucketKey>>> {
    let mut out: HashMap<u16, Vec<HashBucketKey>> = HashMap::new();
    let Some(dv) = segment
        .field_id_by_name(field, sec)
        .and_then(|fid| segment.agg_doc_values(fid, sec))
    else {
        return Ok(out);
    };

    if dv.is_sorted_keyword() {
        let mut term_buf = Vec::with_capacity(64);
        let mut ord_cache: HashMap<u32, String> = HashMap::new();
        let mut decode_err: Option<QuorixError> = None;
        dv.for_each_batch_1024_ordinals(base_doc, eff_mask, |doc_id, ord| {
            if decode_err.is_some() {
                return;
            }
            let s = if let Some(cached) = ord_cache.get(&ord) {
                cached.clone()
            } else {
                term_buf.clear();
                match dv.decode_ord_into(ord, &mut term_buf) {
                    Ok(true) => {
                        let text = String::from_utf8_lossy(&term_buf).into_owned();
                        ord_cache.insert(ord, text.clone());
                        text
                    }
                    Ok(false) => return,
                    Err(e) => {
                        decode_err = Some(e.into());
                        return;
                    }
                }
            };
            let local = (doc_id - base_doc) as u16;
            out.entry(local).or_default().push(HashBucketKey::String(s));
        })?;
        if let Some(e) = decode_err {
            return Err(e);
        }
    } else {
        match dv.column_kind() {
            ColumnKind::NumericI64 | ColumnKind::DateMillis => {
                dv.for_each_batch_1024_i64(base_doc, eff_mask, |doc_id, vals| {
                    let local = (doc_id - base_doc) as u16;
                    let entry = out.entry(local).or_default();
                    for &v in vals {
                        entry.push(HashBucketKey::Integer(v));
                    }
                })?;
            }
            ColumnKind::NumericU64 => {
                dv.for_each_batch_1024_u64(base_doc, eff_mask, |doc_id, vals| {
                    let local = (doc_id - base_doc) as u16;
                    let entry = out.entry(local).or_default();
                    for &v in vals {
                        entry.push(HashBucketKey::Unsigned(v));
                    }
                })?;
            }
            ColumnKind::NumericF64 => {
                dv.for_each_batch_1024_f64(base_doc, eff_mask, |doc_id, vals| {
                    let local = (doc_id - base_doc) as u16;
                    let entry = out.entry(local).or_default();
                    for &v in vals {
                        entry.push(HashBucketKey::Float(v.to_bits()));
                    }
                })?;
            }
            ColumnKind::Boolean => {
                dv.for_each_batch_1024_bool(base_doc, eff_mask, |doc_id, vals| {
                    let local = (doc_id - base_doc) as u16;
                    let entry = out.entry(local).or_default();
                    for &v in vals {
                        entry.push(HashBucketKey::Bool(v));
                    }
                })?;
            }
            ColumnKind::SortedKeyword => {
                let mut term_buf = Vec::with_capacity(64);
                dv.for_each_batch_1024_ordinals(base_doc, eff_mask, |doc_id, ord| {
                    term_buf.clear();
                    if let Ok(true) = dv.decode_ord_into(ord, &mut term_buf) {
                        let local = (doc_id - base_doc) as u16;
                        out.entry(local).or_default().push(HashBucketKey::String(
                            String::from_utf8_lossy(&term_buf).into_owned(),
                        ));
                    }
                })?;
            }
        }
    }

    Ok(out)
}

/// Evaluates `sub_aggs` for a list of per-bucket `(seg_idx -> sorted doc_ids)` vectors.
fn evaluate_sub_aggs_for_buckets(
    bucket_seg_docs: &[Vec<Vec<u32>>],
    sub_aggs: &AggTree,
    segments: &[Arc<dyn SegmentReader>],
    sec: &SecurityContext,
    ctx: AggContext<'_>,
) -> QuorixResult<Vec<BTreeMap<String, AggResult>>> {
    if bucket_seg_docs.is_empty() || sub_aggs.is_empty() {
        return Ok(vec![BTreeMap::new(); bucket_seg_docs.len()]);
    }
    let mut results = Vec::with_capacity(bucket_seg_docs.len());
    for seg_docs in bucket_seg_docs {
        let mut cursors: Vec<MonotonicDocCursor<'_>> = seg_docs
            .iter()
            .map(|docs| MonotonicDocCursor::new(docs))
            .collect();
        let sub_res = execute_sub_aggs(sub_aggs, segments, sec, ctx, |s_idx, base_doc, m| {
            if let Some(cursor) = cursors.get_mut(s_idx) {
                cursor.fill_window(base_doc, m);
            }
        })?;
        results.push(sub_res);
    }
    Ok(results)
}

/// Evaluates a `Query` across `segments` returning a per-segment sorted `Vec<u32>` of matching
/// live/permitted doc IDs (fail-closed via `SecurityContext`).
fn eval_query_doc_ids(
    query: &Query,
    segments: &[Arc<dyn SegmentReader>],
    sec: &SecurityContext,
    analyzers: &AnalyzerRegistry,
    breakers: Option<&quorix_common::CircuitBreakerRegistry>,
    cancel: Option<&quorix_common::CancellationToken>,
) -> QuorixResult<Vec<Vec<u32>>> {
    let opts = QueryExecOptions {
        knn_checked: true,
        ..QueryExecOptions::default()
    };
    let query = &*crate::wrapper_buckets::with_joins_resolved(
        query, segments, sec, analyzers, breakers, cancel,
    )?;
    let mut per_seg = Vec::with_capacity(segments.len());
    for seg in segments {
        let (bits, exec_stats) =
            execute_query_to_bitset(query, seg.as_ref(), sec, analyzers, opts)?;
        let mut docs: Vec<u32> =
            Vec::with_capacity(usize::try_from(exec_stats.docs_matched).unwrap_or(0));
        bits.for_each_set_bit(|doc_id| docs.push(doc_id));
        per_seg.push(docs);
    }
    Ok(per_seg)
}

/// Collects all live/permitted doc IDs matching `fill_mask` per segment.
fn collect_masked_doc_ids<F>(
    segments: &[Arc<dyn SegmentReader>],
    sec: &SecurityContext,
    fill_mask: &mut F,
) -> Vec<Vec<u32>>
where
    F: FnMut(usize, u32, &mut SelectionMask),
{
    let mut per_seg = Vec::with_capacity(segments.len());
    let mut mask = SelectionMask::new_empty();
    for (seg_idx, segment) in segments.iter().enumerate() {
        let max_doc = segment.effective_live_docs(sec).max_doc();
        let mut docs = Vec::new();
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
                        docs.push(base_doc + (w_idx * 64 + bit) as u32);
                    }
                }
            }
            let Some(next) = base_doc.checked_add(MICRO_BATCH_DOCS as u32) else {
                break;
            };
            base_doc = next;
        }
        per_seg.push(docs);
    }
    per_seg
}

/// Why the frequencies of a significance score are not usable.
fn check_frequencies(
    subset_freq: u64,
    subset_size: u64,
    superset_freq: u64,
    superset_size: u64,
    name: &str,
) -> QuorixResult<()> {
    if subset_freq > subset_size {
        return Err(QuorixError::IllegalArgument {
            reason: format!("subsetFreq > subsetSize, in {name}"),
        });
    }
    if superset_freq > superset_size {
        return Err(QuorixError::IllegalArgument {
            reason: format!("supersetFreq > supersetSize, in {name}"),
        });
    }
    Ok(())
}

const BACKGROUND_NOT_SUPERSET_HINT: &str = ", does your background filter not include all documents in the bucket? If so and it is intentional, set \"background_is_superset\": false";

/// Document counts of the classes a term and a subset split the documents into.
struct Frequencies {
    n00: f64,
    n01: f64,
    n10: f64,
    n11: f64,
    n0_: f64,
    n1_: f64,
    n_0: f64,
    n_1: f64,
    n: f64,
}

fn nxy_frequencies(
    subset_freq: u64,
    subset_size: u64,
    superset_freq: u64,
    superset_size: u64,
    background_is_superset: bool,
    name: &str,
) -> QuorixResult<Frequencies> {
    check_frequencies(subset_freq, subset_size, superset_freq, superset_size, name)?;
    let to_i = |v: u64| i64::try_from(v).unwrap_or(i64::MAX);
    let (sf, ss, pf, ps) = (
        to_i(subset_freq),
        to_i(subset_size),
        to_i(superset_freq),
        to_i(superset_size),
    );
    let f = |v: i64| v as f64;
    if background_is_superset {
        let hint = |what: &str| QuorixError::IllegalArgument {
            reason: format!("{what}{BACKGROUND_NOT_SUPERSET_HINT}"),
        };
        if sf > pf {
            return Err(hint("subsetFreq > supersetFreq"));
        }
        if ss > ps {
            return Err(hint("subsetSize > supersetSize"));
        }
        if pf - sf > ps - ss {
            return Err(hint(
                "supersetFreq - subsetFreq > supersetSize - subsetSize",
            ));
        }
        Ok(Frequencies {
            n00: f(ps - pf - (ss - sf)),
            n01: f(ss - sf),
            n10: f(pf - sf),
            n11: f(sf),
            n0_: f(ps - pf),
            n1_: f(pf),
            n_0: f(ps - ss),
            n_1: f(ss),
            n: f(ps),
        })
    } else {
        Ok(Frequencies {
            n00: f(ps - pf),
            n01: f(ss - sf),
            n10: f(pf),
            n11: f(sf),
            n0_: f(ps - pf + ss - sf),
            n1_: f(pf + sf),
            n_0: f(ps),
            n_1: f(ss),
            n: f(ps + ss),
        })
    }
}

/// One cell of the mutual information sum, `0` where the counts are (nearly) zero.
fn mutual_information_term(nxy: f64, nx_: f64, n_y: f64, n: f64) -> f64 {
    let numerator = (n * nxy).abs();
    let denominator = (nx_ * n_y).abs();
    let factor = (nxy / n).abs();
    if numerator < 1.0e-7 && factor < 1.0e-7 {
        0.0
    } else {
        factor * (numerator / denominator).ln()
    }
}

/// Scores a term with a significance heuristic, as OpenSearch does.
///
/// `subset_*` count the foreground, `superset_*` the background. A score that is not above
/// zero (including `-inf`) means the term is not significant.
pub fn compute_significance_score(
    heuristic: &SignificanceHeuristic,
    subset_freq: u64,
    subset_size: u64,
    superset_freq: u64,
    superset_size: u64,
) -> QuorixResult<f64> {
    SignificanceScorer::new(heuristic).score(subset_freq, subset_size, superset_freq, superset_size)
}

/// Scores many terms with one heuristic; a `script_heuristic` is compiled once.
pub struct SignificanceScorer<'a> {
    heuristic: &'a SignificanceHeuristic,
    script: Option<quorix_query::CompiledSearchScript>,
}

impl<'a> SignificanceScorer<'a> {
    pub fn new(heuristic: &'a SignificanceHeuristic) -> Self {
        Self {
            heuristic,
            script: None,
        }
    }

    pub fn score(
        &mut self,
        subset_freq: u64,
        subset_size: u64,
        superset_freq: u64,
        superset_size: u64,
    ) -> QuorixResult<f64> {
        let heuristic = self.heuristic;
        score_term(
            heuristic,
            &mut self.script,
            subset_freq,
            subset_size,
            superset_freq,
            superset_size,
        )
    }
}

fn score_term(
    heuristic: &SignificanceHeuristic,
    script_cache: &mut Option<quorix_query::CompiledSearchScript>,
    subset_freq: u64,
    subset_size: u64,
    superset_freq: u64,
    superset_size: u64,
) -> QuorixResult<f64> {
    match heuristic {
        SignificanceHeuristic::Jlh => {
            check_frequencies(
                subset_freq,
                subset_size,
                superset_freq,
                superset_size,
                "JLHScore",
            )?;
            if subset_size == 0 || superset_size == 0 {
                return Ok(0.0);
            }
            let superset_freq = superset_freq.max(1);
            let subset_probability = subset_freq as f64 / subset_size as f64;
            let superset_probability = superset_freq as f64 / superset_size as f64;
            let absolute_change = subset_probability - superset_probability;
            if absolute_change <= 0.0 {
                return Ok(0.0);
            }
            Ok(absolute_change * (subset_probability / superset_probability))
        }
        SignificanceHeuristic::Percentage => {
            check_frequencies(
                subset_freq,
                subset_size,
                superset_freq,
                superset_size,
                "PercentageScore",
            )?;
            if superset_freq == 0 {
                return Ok(0.0);
            }
            Ok(subset_freq as f64 / superset_freq as f64)
        }
        SignificanceHeuristic::MutualInformation {
            include_negatives,
            background_is_superset,
        } => {
            let q = nxy_frequencies(
                subset_freq,
                subset_size,
                superset_freq,
                superset_size,
                *background_is_superset,
                "MutualInformation",
            )?;
            let mut score = (mutual_information_term(q.n00, q.n0_, q.n_0, q.n)
                + mutual_information_term(q.n01, q.n0_, q.n_1, q.n)
                + mutual_information_term(q.n10, q.n1_, q.n_0, q.n)
                + mutual_information_term(q.n11, q.n1_, q.n_1, q.n))
                / std::f64::consts::LN_2;
            if score.is_nan() {
                score = f64::NEG_INFINITY;
            }
            if !include_negatives && q.n11 / q.n_1 < q.n10 / q.n_0 {
                score = f64::NEG_INFINITY;
            }
            Ok(score)
        }
        SignificanceHeuristic::ChiSquare {
            include_negatives,
            background_is_superset,
        } => {
            let q = nxy_frequencies(
                subset_freq,
                subset_size,
                superset_freq,
                superset_size,
                *background_is_superset,
                "ChiSquare",
            )?;
            if !include_negatives && q.n11 / q.n_1 < q.n10 / q.n_0 {
                return Ok(f64::NEG_INFINITY);
            }
            Ok(q.n * (q.n11 * q.n00 - q.n01 * q.n10).powf(2.0) / (q.n_1 * q.n1_ * q.n0_ * q.n_0))
        }
        SignificanceHeuristic::Gnd {
            background_is_superset,
        } => {
            let q = nxy_frequencies(
                subset_freq,
                subset_size,
                superset_freq,
                superset_size,
                *background_is_superset,
                "GND",
            )?;
            let (fx, fy, fxy, n) = (q.n1_, q.n_1, q.n11, q.n);
            if fxy == 0.0 {
                return Ok(0.0);
            }
            if fx == fy && fx == fxy {
                return Ok(1.0);
            }
            let score = (fx.ln().max(fy.ln()) - fxy.ln()) / (n.ln() - fx.ln().min(fy.ln()));
            Ok((-score).exp())
        }
        SignificanceHeuristic::Script(script) => {
            let to_i =
                |v: u64| quorix_query::ScriptParam::Int(i64::try_from(v).unwrap_or(i64::MAX));
            let compiled = match script_cache {
                Some(compiled) => compiled,
                None => script_cache.insert(quorix_query::CompiledSearchScript::compile(
                    script,
                    quorix_painless::ScriptContext::Aggs,
                )?),
            };
            let params = [
                ("_subset_freq".to_owned(), to_i(subset_freq)),
                ("_subset_size".to_owned(), to_i(subset_size)),
                ("_superset_freq".to_owned(), to_i(superset_freq)),
                ("_superset_size".to_owned(), to_i(superset_size)),
            ];
            let value = compiled.eval_with_params(&params, None)?;
            value.as_f64().ok_or_else(|| QuorixError::IllegalArgument {
                reason: "script_heuristic must return a number".to_owned(),
            })
        }
    }
}

// ============================================================================
// 1. multi_terms
// ============================================================================

/// Executes a `multi_terms` composite-key bucket aggregation.
pub fn execute_multi_terms_agg<F>(
    spec: &MultiTermsSpec,
    sub_aggs: &AggTree,
    segments: &[Arc<dyn SegmentReader>],
    sec: &SecurityContext,
    ctx: AggContext<'_>,
    tracker: &mut AggMemoryTracker<'_>,
    fill_mask: &mut F,
) -> QuorixResult<MultiTermsResult>
where
    F: FnMut(usize, u32, &mut SelectionMask),
{
    if spec.terms.is_empty() {
        return Err(QuorixError::IllegalArgument {
            reason: "multi_terms aggregation requires at least one entry in [terms]".to_owned(),
        });
    }

    let allow_zero = sec.can_use_min_doc_count_zero();
    let final_min_doc = if !allow_zero && spec.min_doc_count == 0 {
        1
    } else {
        spec.min_doc_count
    };
    let effective_min_doc = if !allow_zero && spec.effective_shard_min_doc_count() == 0 {
        1
    } else {
        spec.effective_shard_min_doc_count().min(final_min_doc)
    };

    let num_fields = spec.terms.len();
    let excludes: Vec<Option<CompiledFilterPair>> = spec
        .terms
        .iter()
        .map(|t| {
            t.exclude
                .as_ref()
                .map(|e| CompiledFilterPair::from_options(None, Some(e)))
                .transpose()
        })
        .collect::<QuorixResult<_>>()?;
    let mut counts: HashMap<Vec<HashBucketKey>, u64> = HashMap::new();
    let mut mask = SelectionMask::new_empty();

    // Pass 1: count composite keys across all live/permitted docs.
    // With `min_doc_count` 0 a second walk over every live doc adds the keys the query missed.
    let passes = if final_min_doc == 0 { 2 } else { 1 };
    for pass in 0..passes {
        let zero_pass = pass == 1;
        let add = u64::from(!zero_pass);
        for (seg_idx, segment) in segments.iter().enumerate() {
            let max_doc = segment.effective_live_docs(sec).max_doc();
            let mut base_doc = 0_u32;
            while base_doc < max_doc {
                mask.clear_all();
                if zero_pass {
                    mask = SelectionMask::new_all();
                } else {
                    fill_mask(seg_idx, base_doc, &mut mask);
                }
                let rem = (max_doc - base_doc) as usize;
                if rem < MICRO_BATCH_DOCS {
                    mask.mask_tail(rem);
                }
                let (eff, active) = effective_mask_1024(segment.as_ref(), sec, base_doc, &mask);
                if active > 0 {
                    let mut field_maps = Vec::with_capacity(num_fields);
                    for (f_idx, term_field) in spec.terms.iter().enumerate() {
                        let mut keys = extract_batch_field_keys(
                            segment.as_ref(),
                            sec,
                            &term_field.field,
                            base_doc,
                            &eff,
                        )?;
                        if let Some(excl) = &excludes[f_idx] {
                            for vals in keys.values_mut() {
                                vals.retain(|k| excl.accepts(&k.as_filter_string()));
                            }
                        }
                        field_maps.push(keys);
                    }

                    for (w_idx, mut word) in eff.into_iter().enumerate() {
                        while word != 0 {
                            let bit = word.trailing_zeros() as usize;
                            word &= word - 1;
                            let local = (w_idx * 64 + bit) as u16;
                            let mut per_field_vals: Vec<Vec<HashBucketKey>> =
                                Vec::with_capacity(num_fields);
                            let mut skip_doc = false;
                            for (f_idx, term_field) in spec.terms.iter().enumerate() {
                                if let Some(vals) = field_maps[f_idx].get(&local)
                                    && !vals.is_empty()
                                {
                                    per_field_vals.push(vals.clone());
                                } else if let Some(ref missing) = term_field.missing {
                                    per_field_vals.push(vec![HashBucketKey::from_missing(missing)]);
                                } else {
                                    skip_doc = true;
                                    break;
                                }
                            }
                            if skip_doc {
                                continue;
                            }

                            // Cartesian product deduplicated per doc.
                            let mut tuples: Vec<Vec<HashBucketKey>> =
                                vec![Vec::with_capacity(num_fields)];
                            for vals in &per_field_vals {
                                let mut next = Vec::with_capacity(tuples.len() * vals.len());
                                for prefix in &tuples {
                                    for v in vals {
                                        let mut t = prefix.clone();
                                        t.push(v.clone());
                                        next.push(t);
                                    }
                                }
                                tuples = next;
                            }

                            let mut seen_doc: HashSet<Vec<HashBucketKey>> =
                                HashSet::with_capacity(tuples.len());
                            for tuple in tuples {
                                if !seen_doc.insert(tuple.clone()) {
                                    continue;
                                }
                                if let Some(c) = counts.get_mut(&tuple) {
                                    *c += add;
                                } else {
                                    let est = tuple
                                        .iter()
                                        .map(HashBucketKey::estimated_bytes)
                                        .fold(64_u64, u64::saturating_add);
                                    tracker.reserve(est)?;
                                    counts.insert(tuple, add);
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
    }

    let has_sub_order = spec
        .order
        .iter()
        .any(|o| matches!(o.key, TermsOrderKey::SubAgg(_)));

    let mut qualifying: Vec<(Vec<HashBucketKey>, u64)> = counts
        .into_iter()
        .filter(|(_, c)| *c >= effective_min_doc)
        .collect();

    if !has_sub_order {
        qualifying.sort_by(|a, b| {
            compare_multi_tuples(&a.0, a.1, &b.0, b.1, &spec.order, compare_key_slices)
        });
    } else {
        qualifying.sort_by(|a, b| match b.1.cmp(&a.1) {
            Ordering::Equal => compare_key_slices(&a.0, &b.0),
            other => other,
        });
    }

    let distinct = qualifying.len();
    let candidate_limit = if has_sub_order {
        qualifying.len()
    } else {
        qualifying.len().min(spec.size)
    };

    let mut sum_other_doc_count: u64 = qualifying
        .iter()
        .skip(spec.size)
        .filter(|(_, c)| *c >= final_min_doc)
        .map(|(_, c)| *c)
        .sum();

    let winners: Vec<(Vec<HashBucketKey>, u64)> = qualifying
        .into_iter()
        .take(candidate_limit)
        .filter(|(_, c)| *c >= final_min_doc)
        .collect();

    let mut buckets: Vec<MultiTermsBucket> = winners
        .iter()
        .map(|(tuple, doc_count)| {
            let raw = tuple.iter().map(HashBucketKey::to_bucket_key).collect();
            let key = if ctx.partial().is_some() {
                raw
            } else {
                zoned_multi_key(spec, raw)
            };
            let key_as_string = multi_key_text(&key);
            MultiTermsBucket {
                key,
                key_as_string,
                doc_count: *doc_count,
                doc_count_error_upper_bound: spec.show_term_doc_count_error.then_some(0),
                sub_aggs: BTreeMap::new(),
            }
        })
        .collect();

    // Pass 2: evaluate sub-aggs only for winning composite buckets.
    if !sub_aggs.is_empty() && !winners.is_empty() {
        let mut winner_index: HashMap<Vec<HashBucketKey>, usize> =
            HashMap::with_capacity(winners.len());
        for (i, (t, _)) in winners.iter().enumerate() {
            winner_index.insert(t.clone(), i);
        }
        let mut bucket_seg_docs: Vec<Vec<Vec<u32>>> =
            vec![vec![Vec::new(); segments.len()]; winners.len()];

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
                    let mut field_maps = Vec::with_capacity(num_fields);
                    for (f_idx, term_field) in spec.terms.iter().enumerate() {
                        let mut keys = extract_batch_field_keys(
                            segment.as_ref(),
                            sec,
                            &term_field.field,
                            base_doc,
                            &eff,
                        )?;
                        if let Some(excl) = &excludes[f_idx] {
                            for vals in keys.values_mut() {
                                vals.retain(|k| excl.accepts(&k.as_filter_string()));
                            }
                        }
                        field_maps.push(keys);
                    }
                    for (w_idx, mut word) in eff.into_iter().enumerate() {
                        while word != 0 {
                            let bit = word.trailing_zeros() as usize;
                            word &= word - 1;
                            let local = (w_idx * 64 + bit) as u16;
                            let doc_id = base_doc + (w_idx * 64 + bit) as u32;
                            let mut per_field_vals: Vec<Vec<HashBucketKey>> =
                                Vec::with_capacity(num_fields);
                            let mut skip_doc = false;
                            for (f_idx, term_field) in spec.terms.iter().enumerate() {
                                if let Some(vals) = field_maps[f_idx].get(&local)
                                    && !vals.is_empty()
                                {
                                    per_field_vals.push(vals.clone());
                                } else if let Some(ref missing) = term_field.missing {
                                    per_field_vals.push(vec![HashBucketKey::from_missing(missing)]);
                                } else {
                                    skip_doc = true;
                                    break;
                                }
                            }
                            if skip_doc {
                                continue;
                            }
                            let mut tuples: Vec<Vec<HashBucketKey>> =
                                vec![Vec::with_capacity(num_fields)];
                            for vals in &per_field_vals {
                                let mut next = Vec::with_capacity(tuples.len() * vals.len());
                                for prefix in &tuples {
                                    for v in vals {
                                        let mut t = prefix.clone();
                                        t.push(v.clone());
                                        next.push(t);
                                    }
                                }
                                tuples = next;
                            }
                            let mut seen_idx: HashSet<usize> = HashSet::new();
                            for tuple in tuples {
                                if let Some(&b_idx) = winner_index.get(&tuple)
                                    && seen_idx.insert(b_idx)
                                {
                                    bucket_seg_docs[b_idx][seg_idx].push(doc_id);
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

        let sub_results =
            evaluate_sub_aggs_for_buckets(&bucket_seg_docs, sub_aggs, segments, sec, ctx)?;
        for (bucket, sub) in buckets.iter_mut().zip(sub_results) {
            bucket.sub_aggs = sub;
        }
    }

    if has_sub_order {
        buckets.sort_by(|a, b| compare_multi_values(a, b, &spec.order));
        // The dropped ones are known only now.
        sum_other_doc_count = buckets
            .drain(spec.size.min(buckets.len())..)
            .map(|b| b.doc_count)
            .sum();
    }

    // Several indices are counted together and exactly.
    let one_index = (1..segments.len()).all(|at| ctx.owner(at) == ctx.owner(0));
    let shard_size = spec
        .shard_size
        .unwrap_or_else(|| crate::partial::default_shard_size(spec.size))
        .max(spec.size);
    let mut error = 0;
    if one_index && has_unbounded_error(&spec.order, distinct, shard_size) {
        error = UNBOUNDED_ERROR;
        for bucket in &mut buckets {
            bucket.doc_count_error_upper_bound = bucket.doc_count_error_upper_bound.map(|_| error);
        }
    }

    Ok(MultiTermsResult {
        doc_count_error_upper_bound: error,
        sum_other_doc_count,
        buckets,
    })
}

/// Dates of a term with a time zone are shown as text.
fn zoned_multi_key(spec: &MultiTermsSpec, key: Vec<BucketKey>) -> Vec<BucketKey> {
    key.into_iter()
        .zip(&spec.terms)
        .map(|(key, term)| match (key, term.time_zone.as_deref()) {
            (BucketKey::Integer(ms), Some(zone)) => crate::histogram::resolve_time_zone(Some(zone))
                .map_or(BucketKey::Integer(ms), |tz| {
                    BucketKey::String(crate::histogram::format_epoch_millis_with_format(
                        ms, &tz, None,
                    ))
                }),
            (other, _) => other,
        })
        .collect()
}

fn multi_key_text(key: &[BucketKey]) -> String {
    key.iter()
        .map(|k| k.as_filter_string().into_owned())
        .collect::<Vec<_>>()
        .join("|")
}

/// Order of buckets that values of sub-aggregations decide.
fn compare_multi_values(
    a: &MultiTermsBucket,
    b: &MultiTermsBucket,
    order: &[TermsOrderCriterion],
) -> Ordering {
    for crit in order {
        let ord = match &crit.key {
            TermsOrderKey::Count => match crit.dir {
                TermsOrderDir::Asc => a.doc_count.cmp(&b.doc_count),
                TermsOrderDir::Desc => b.doc_count.cmp(&a.doc_count),
            },
            TermsOrderKey::Key => {
                let c = a.key_as_string.cmp(&b.key_as_string);
                match crit.dir {
                    TermsOrderDir::Asc => c,
                    TermsOrderDir::Desc => c.reverse(),
                }
            }
            TermsOrderKey::SubAgg(path) => compare_opt_f64(
                resolve_sub_agg_metric(&a.sub_aggs, path),
                resolve_sub_agg_metric(&b.sub_aggs, path),
                crit.dir,
            ),
        };
        if ord != Ordering::Equal {
            return ord;
        }
    }
    a.key_as_string.cmp(&b.key_as_string)
}

/// Orders the merged buckets of parts, whose keys are those of the columns, shows their keys and
/// cuts them to `size`. Gives the documents of the dropped buckets too.
pub(crate) fn order_multi_terms<T>(
    spec: &MultiTermsSpec,
    mut rows: Vec<(MultiTermsBucket, T)>,
) -> (Vec<(MultiTermsBucket, T)>, u64) {
    let by_value = spec
        .order
        .iter()
        .any(|o| matches!(o.key, TermsOrderKey::SubAgg(_)));
    if !by_value {
        rows.sort_by(|(a, _), (b, _)| {
            compare_multi_tuples(
                &a.key,
                a.doc_count,
                &b.key,
                b.doc_count,
                &spec.order,
                compare_plain_keys,
            )
        });
    }
    for (bucket, _) in &mut rows {
        bucket.key = zoned_multi_key(spec, std::mem::take(&mut bucket.key));
        bucket.key_as_string = multi_key_text(&bucket.key);
    }
    if by_value {
        rows.sort_by(|(a, _), (b, _)| compare_multi_values(a, b, &spec.order));
    }
    let dropped = rows
        .drain(spec.size.min(rows.len())..)
        .map(|(b, _)| b.doc_count)
        .fold(0, u64::saturating_add);
    (rows, dropped)
}

fn compare_plain_keys(a: &[BucketKey], b: &[BucketKey]) -> Ordering {
    a.iter()
        .zip(b)
        .map(|(ka, kb)| compare_bucket_keys(ka, kb))
        .find(|ord| ord.is_ne())
        .unwrap_or_else(|| a.len().cmp(&b.len()))
}

fn compare_key_slices(a: &[HashBucketKey], b: &[HashBucketKey]) -> Ordering {
    for (ka, kb) in a.iter().zip(b.iter()) {
        let c = compare_bucket_keys(&ka.to_bucket_key(), &kb.to_bucket_key());
        if c != Ordering::Equal {
            return c;
        }
    }
    a.len().cmp(&b.len())
}

fn compare_multi_tuples<K>(
    a_key: &[K],
    a_cnt: u64,
    b_key: &[K],
    b_cnt: u64,
    order: &[TermsOrderCriterion],
    compare_keys: fn(&[K], &[K]) -> Ordering,
) -> Ordering {
    if order.is_empty() {
        return match b_cnt.cmp(&a_cnt) {
            Ordering::Equal => compare_keys(a_key, b_key),
            other => other,
        };
    }
    for crit in order {
        let ord = match &crit.key {
            TermsOrderKey::Count => match crit.dir {
                TermsOrderDir::Asc => a_cnt.cmp(&b_cnt),
                TermsOrderDir::Desc => b_cnt.cmp(&a_cnt),
            },
            TermsOrderKey::Key => {
                let c = compare_keys(a_key, b_key);
                match crit.dir {
                    TermsOrderDir::Asc => c,
                    TermsOrderDir::Desc => c.reverse(),
                }
            }
            TermsOrderKey::SubAgg(_) => Ordering::Equal,
        };
        if ord != Ordering::Equal {
            return ord;
        }
    }
    compare_keys(a_key, b_key)
}

/// Column kind and mapped date format of `field`, taken from the first segment that has it.
fn rare_column_render(
    field: &str,
    segments: &[Arc<dyn SegmentReader>],
    sec: &SecurityContext,
) -> (Option<ColumnKind>, Option<String>) {
    for segment in segments {
        let Some(fid) = segment.field_id_by_name(field, sec) else {
            continue;
        };
        let Some(dv) = segment.agg_doc_values(fid, sec) else {
            continue;
        };
        let kind = dv.column_kind();
        let fmt = (kind == ColumnKind::DateMillis)
            .then(|| segment.date_format(fid, sec))
            .flatten();
        return (Some(kind), fmt);
    }
    (None, None)
}

/// `rare_terms` bucket key and `key_as_string` per column kind: dates and booleans carry a
/// string companion, `unsigned_long` keys are the wrapped signed long with the unsigned text.
fn rare_key_render(
    key: &HashBucketKey,
    kind: Option<ColumnKind>,
    date_format: Option<&str>,
) -> (BucketKey, Option<String>) {
    match (key, kind) {
        (HashBucketKey::Integer(v), Some(ColumnKind::DateMillis)) => (
            BucketKey::Integer(*v),
            Some(
                date_format
                    .and_then(|f| quorix_index::format_epoch_millis_with_format(*v, f))
                    .unwrap_or_else(|| {
                        crate::histogram::format_epoch_millis(*v, &jiff::tz::TimeZone::UTC)
                    }),
            ),
        ),
        (HashBucketKey::Bool(b), _) => (
            BucketKey::Integer(i64::from(*b)),
            Some(if *b { "true" } else { "false" }.to_owned()),
        ),
        (HashBucketKey::Unsigned(u), _) => (BucketKey::Integer(*u as i64), Some(u.to_string())),
        _ => (key.to_bucket_key(), None),
    }
}

// ============================================================================
// 2. rare_terms
// ============================================================================

/// Executes a `rare_terms` bounded low-count bucket aggregation.
pub fn execute_rare_terms_agg<F>(
    spec: &RareTermsSpec,
    sub_aggs: &AggTree,
    segments: &[Arc<dyn SegmentReader>],
    sec: &SecurityContext,
    ctx: AggContext<'_>,
    tracker: &mut AggMemoryTracker<'_>,
    fill_mask: &mut F,
) -> QuorixResult<RareTermsResult>
where
    F: FnMut(usize, u32, &mut SelectionMask),
{
    rare_terms_and_frequent(spec, sub_aggs, segments, sec, ctx, tracker, fill_mask)
        .map(|(result, _)| result)
}

/// The result of a `rare_terms`. A partial run also gives the hashes of the terms that are not
/// rare: another part may hold few documents of them.
pub(crate) fn rare_terms_and_frequent<F>(
    spec: &RareTermsSpec,
    sub_aggs: &AggTree,
    segments: &[Arc<dyn SegmentReader>],
    sec: &SecurityContext,
    ctx: AggContext<'_>,
    tracker: &mut AggMemoryTracker<'_>,
    fill_mask: &mut F,
) -> QuorixResult<(RareTermsResult, Vec<u64>)>
where
    F: FnMut(usize, u32, &mut SelectionMask),
{
    if spec.max_doc_count == 0 || spec.max_doc_count > MAX_RARE_TERMS_MAX_DOC_COUNT {
        return Err(QuorixError::IllegalArgument {
            reason: format!(
                "rare_terms [max_doc_count] must be between 1 and {MAX_RARE_TERMS_MAX_DOC_COUNT}, got {}",
                spec.max_doc_count
            ),
        });
    }
    if !spec.precision.is_finite() || spec.precision <= 0.0 || spec.precision > 1.0 {
        return Err(QuorixError::IllegalArgument {
            reason: format!(
                "rare_terms [precision] must be in (0.0, 1.0], got {}",
                spec.precision
            ),
        });
    }

    let floating = segments.iter().any(|segment| {
        segment
            .field_id_by_name(&spec.field, sec)
            .and_then(|fid| segment.agg_doc_values(fid, sec))
            .is_some_and(|dv| dv.column_kind() == ColumnKind::NumericF64)
    });
    if floating {
        return Err(QuorixError::IllegalArgument {
            reason: "RareTerms aggregation does not support floating point fields.".to_owned(),
        });
    }

    let (col_kind, col_format) = rare_column_render(&spec.field, segments, sec);
    let (include, exclude) = if col_kind == Some(ColumnKind::DateMillis) {
        (
            crate::term_filters::dates_to_millis(spec.include.as_ref(), col_format.as_deref()),
            crate::term_filters::dates_to_millis(spec.exclude.as_ref(), col_format.as_deref()),
        )
    } else {
        (spec.include.clone(), spec.exclude.clone())
    };
    let filters = CompiledFilterPair::from_options(include.as_ref(), exclude.as_ref())?;
    let mut counts: HashMap<HashBucketKey, u64> = HashMap::new();
    let mut mask = SelectionMask::new_empty();
    let cap = spec.max_doc_count + 1;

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
                let field_map =
                    extract_batch_field_keys(segment.as_ref(), sec, &spec.field, base_doc, &eff)?;
                for (w_idx, mut word) in eff.into_iter().enumerate() {
                    while word != 0 {
                        let bit = word.trailing_zeros() as usize;
                        word &= word - 1;
                        let local = (w_idx * 64 + bit) as u16;
                        let keys: Vec<HashBucketKey> = if let Some(vals) = field_map.get(&local)
                            && !vals.is_empty()
                        {
                            vals.clone()
                        } else if let Some(ref missing) = spec.missing {
                            vec![HashBucketKey::from_missing(missing)]
                        } else {
                            continue;
                        };
                        let mut seen_doc = HashSet::with_capacity(keys.len());
                        for k in keys {
                            let s = k.as_filter_string();
                            if !filters.accepts(&s) {
                                continue;
                            }
                            if !seen_doc.insert(k.clone()) {
                                continue;
                            }
                            if let Some(c) = counts.get_mut(&k) {
                                if *c < cap {
                                    *c += 1;
                                }
                            } else {
                                let est = k.estimated_bytes().saturating_add(32);
                                tracker.reserve(est)?;
                                counts.insert(k, 1);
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

    let (col_kind, date_format) = rare_column_render(&spec.field, segments, sec);
    let frequent: Vec<u64> = if ctx.partial().is_some() {
        counts
            .iter()
            .filter(|(_, c)| **c > spec.max_doc_count)
            .map(|(k, _)| crate::partial::term_hash(&rare_key_render(k, col_kind, None).0))
            .collect()
    } else {
        Vec::new()
    };
    let mut winners: Vec<(HashBucketKey, u64)> = counts
        .into_iter()
        .filter(|(_, c)| *c >= 1 && *c <= spec.max_doc_count)
        .collect();
    winners.sort_by(|a, b| match a.1.cmp(&b.1) {
        Ordering::Equal => compare_bucket_keys(
            &rare_key_render(&a.0, col_kind, None).0,
            &rare_key_render(&b.0, col_kind, None).0,
        ),
        other => other,
    });

    let mut buckets: Vec<TermsBucket> = winners
        .iter()
        .map(|(k, c)| {
            let (key, key_as_string) = rare_key_render(k, col_kind, date_format.as_deref());
            TermsBucket {
                key,
                key_as_string,
                doc_count: *c,
                doc_count_error_upper_bound: None,
                sub_aggs: BTreeMap::new(),
            }
        })
        .collect();

    if !sub_aggs.is_empty() && !winners.is_empty() {
        let mut winner_index: HashMap<HashBucketKey, usize> = HashMap::with_capacity(winners.len());
        for (i, (k, _)) in winners.iter().enumerate() {
            winner_index.insert(k.clone(), i);
        }
        let mut bucket_seg_docs: Vec<Vec<Vec<u32>>> =
            vec![vec![Vec::new(); segments.len()]; winners.len()];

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
                    let field_map = extract_batch_field_keys(
                        segment.as_ref(),
                        sec,
                        &spec.field,
                        base_doc,
                        &eff,
                    )?;
                    for (w_idx, mut word) in eff.into_iter().enumerate() {
                        while word != 0 {
                            let bit = word.trailing_zeros() as usize;
                            word &= word - 1;
                            let local = (w_idx * 64 + bit) as u16;
                            let doc_id = base_doc + (w_idx * 64 + bit) as u32;
                            let keys: Vec<HashBucketKey> = if let Some(vals) = field_map.get(&local)
                                && !vals.is_empty()
                            {
                                vals.clone()
                            } else if let Some(ref missing) = spec.missing {
                                vec![HashBucketKey::from_missing(missing)]
                            } else {
                                continue;
                            };
                            let mut seen_idx = HashSet::new();
                            for k in keys {
                                if let Some(&b_idx) = winner_index.get(&k)
                                    && seen_idx.insert(b_idx)
                                {
                                    bucket_seg_docs[b_idx][seg_idx].push(doc_id);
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

        let sub_results =
            evaluate_sub_aggs_for_buckets(&bucket_seg_docs, sub_aggs, segments, sec, ctx)?;
        for (bucket, sub) in buckets.iter_mut().zip(sub_results) {
            bucket.sub_aggs = sub;
        }
    }

    Ok((RareTermsResult { buckets }, frequent))
}

/// Orders the merged buckets of a `rare_terms` and gives them the text of their column.
pub(crate) fn order_rare_terms(
    buckets: &mut [TermsBucket],
    kind: Option<ColumnKind>,
    date_format: Option<&str>,
) {
    buckets.sort_by(|a, b| {
        a.doc_count
            .cmp(&b.doc_count)
            .then_with(|| compare_bucket_keys(&a.key, &b.key))
    });
    for bucket in buckets {
        let BucketKey::Integer(value) = bucket.key else {
            continue;
        };
        bucket.key_as_string = match kind {
            // Its keys are wrapped into signed numbers.
            Some(ColumnKind::NumericU64) => Some((value as u64).to_string()),
            Some(kind) => crate::terms::key_text(&bucket.key, kind, date_format),
            None => None,
        };
    }
}

// ============================================================================
// 3. significant_terms
// ============================================================================

/// Executes a `significant_terms` bucket aggregation.
pub fn execute_significant_terms_agg<F>(
    spec: &SignificantTermsSpec,
    sub_aggs: &AggTree,
    segments: &[Arc<dyn SegmentReader>],
    sec: &SecurityContext,
    ctx: AggContext<'_>,
    tracker: &mut AggMemoryTracker<'_>,
    fill_mask: &mut F,
) -> QuorixResult<SignificantTermsResult>
where
    F: FnMut(usize, u32, &mut SelectionMask),
{
    // A field no segment maps answers with an empty bucket list and no totals. In a partial run
    // another part may map it, and then these documents count too.
    if ctx.partial().is_none()
        && spec.mapped_by.is_empty()
        && !segments.is_empty()
        && segments
            .iter()
            .all(|s| s.field_id_by_name(&spec.field, sec).is_none())
    {
        return Ok(SignificantTermsResult {
            doc_count: None,
            bg_count: None,
            buckets: Vec::new(),
        });
    }
    let filters = CompiledFilterPair::from_options(spec.include.as_ref(), spec.exclude.as_ref())?;
    let allow_zero = sec.can_use_min_doc_count_zero();
    let min_doc = if !allow_zero && spec.min_doc_count == 0 {
        1
    } else {
        spec.min_doc_count
    };

    // Documents of an index that does not have the field count neither here nor there.
    let with_field: HashSet<usize> = segments
        .iter()
        .enumerate()
        .filter(|(_, segment)| segment.field_id_by_name(&spec.field, sec).is_some())
        .map(|(at, _)| ctx.owner(at))
        .collect();
    let counts = |at: usize| {
        let owner = ctx.owner(at);
        with_field.contains(&owner)
            || match ctx.index_name(owner) {
                Some(name) => spec.mapped_by.iter().any(|index| index == name),
                // A run without names is over one index.
                None => !spec.mapped_by.is_empty(),
            }
    };
    let mut fg_seg_docs = collect_masked_doc_ids(segments, sec, fill_mask);
    for (at, docs) in fg_seg_docs.iter_mut().enumerate() {
        if !counts(at) {
            docs.clear();
        }
    }
    let fg_total: u64 = fg_seg_docs.iter().map(|d| d.len() as u64).sum();

    let mut bg_seg_docs: Vec<Vec<u32>> = if let Some(ref bg_query) = spec.background_filter {
        let owned_analyzers;
        let analyzers = match ctx.analyzers() {
            Some(reg) => reg,
            None => {
                owned_analyzers = AnalyzerRegistry::with_builtins();
                &owned_analyzers
            }
        };
        eval_query_doc_ids(
            bg_query,
            segments,
            sec,
            analyzers,
            ctx.breaker(),
            ctx.cancel(),
        )?
    } else {
        collect_masked_doc_ids(segments, sec, &mut |_s, _b, m| m.set_all())
    };
    for (at, docs) in bg_seg_docs.iter_mut().enumerate() {
        if !counts(at) {
            docs.clear();
        }
    }
    let bg_total: u64 = if spec.background_filter.is_some() || !sec.can_use_min_doc_count_zero() {
        bg_seg_docs.iter().map(|d| d.len() as u64).sum()
    } else {
        segments
            .iter()
            .enumerate()
            .filter(|(at, _)| counts(*at))
            .map(|(_, s)| u64::from(s.effective_live_docs(sec).max_doc()))
            .sum()
    };

    let fg_counts = count_field_terms_for_doc_lists(
        &spec.field,
        &fg_seg_docs,
        &filters,
        segments,
        sec,
        tracker,
    )?;
    let bg_counts = count_field_terms_for_doc_lists(
        &spec.field,
        &bg_seg_docs,
        &filters,
        segments,
        sec,
        tracker,
    )?;

    let mut scorer = SignificanceScorer::new(&spec.heuristic);
    let mut scored: Vec<Scored<HashBucketKey>> = Vec::new();
    for (k, fg_c) in fg_counts {
        if fg_c < min_doc {
            continue;
        }
        let bg_c = bg_counts.get(&k).copied().unwrap_or(0);
        let score = scorer.score(fg_c, fg_total, bg_c, bg_total)?;
        // Terms that are not over-represented in the foreground score <= 0 and are dropped, but
        // not before all parts are known.
        if score > 0.0 || ctx.partial().is_some() {
            scored.push((k.to_bucket_key(), fg_c, bg_c, score, k));
        }
    }

    let scored = rank_significant(scored, spec.shard_size, spec.size, true);

    let mut buckets: Vec<SignificantTermsBucket> = scored
        .iter()
        .map(|(key, fg_c, bg_c, score, _)| SignificantTermsBucket {
            key: key.clone(),
            key_as_string: None,
            doc_count: *fg_c,
            score: *score,
            bg_count: *bg_c,
            sub_aggs: BTreeMap::new(),
        })
        .collect();

    if !sub_aggs.is_empty() && !scored.is_empty() {
        let mut winner_index: HashMap<HashBucketKey, usize> = HashMap::with_capacity(scored.len());
        for (i, (.., k)) in scored.iter().enumerate() {
            winner_index.insert(k.clone(), i);
        }
        let mut bucket_seg_docs: Vec<Vec<Vec<u32>>> =
            vec![vec![Vec::new(); segments.len()]; scored.len()];
        let mut mask = SelectionMask::new_empty();

        for (seg_idx, segment) in segments.iter().enumerate() {
            let docs = &fg_seg_docs[seg_idx];
            if docs.is_empty() {
                continue;
            }
            let max_doc = segment.effective_live_docs(sec).max_doc();
            let mut cursor = MonotonicDocCursor::new(docs);
            let mut base_doc = 0_u32;
            while base_doc < max_doc {
                mask.clear_all();
                cursor.fill_window(base_doc, &mut mask);
                if !mask.is_empty() {
                    let (eff, active) = effective_mask_1024(segment.as_ref(), sec, base_doc, &mask);
                    if active > 0 {
                        let field_map = extract_batch_field_keys(
                            segment.as_ref(),
                            sec,
                            &spec.field,
                            base_doc,
                            &eff,
                        )?;
                        for (&local, vals) in &field_map {
                            let doc_id = base_doc + u32::from(local);
                            let mut seen_idx = HashSet::new();
                            for k in vals {
                                if let Some(&b_idx) = winner_index.get(k)
                                    && seen_idx.insert(b_idx)
                                {
                                    bucket_seg_docs[b_idx][seg_idx].push(doc_id);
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
        for seg_lists in &mut bucket_seg_docs {
            for docs in seg_lists {
                docs.sort_unstable();
            }
        }

        let sub_results =
            evaluate_sub_aggs_for_buckets(&bucket_seg_docs, sub_aggs, segments, sec, ctx)?;
        for (bucket, sub) in buckets.iter_mut().zip(sub_results) {
            bucket.sub_aggs = sub;
        }
    }

    Ok(SignificantTermsResult {
        doc_count: Some(fg_total),
        bg_count: Some(bg_total),
        buckets,
    })
}

/// A term with its foreground and background count, its score and what else belongs to it.
pub(crate) type Scored<T> = (BucketKey, u64, u64, f64, T);

/// The best `size` significant terms in their order. With `hash_order` equal scores of text come
/// out in the order of the reference's heaps and hash table.
pub(crate) fn rank_significant<T>(
    mut scored: Vec<Scored<T>>,
    shard_size: Option<usize>,
    size: usize,
    hash_order: bool,
) -> Vec<Scored<T>> {
    if hash_order && scored.iter().all(|s| matches!(s.0, BucketKey::String(_))) {
        scored.sort_by(|a, b| compare_bucket_keys(&a.0, &b.0));
        return crate::sig_order::reference_order(
            scored,
            |s| s.3,
            |s| match &s.0 {
                BucketKey::String(text) => text.clone(),
                _ => String::new(),
            },
            shard_size.unwrap_or_else(|| default_significant_shard_size(size)),
            size,
        );
    }
    scored.sort_by(|a, b| {
        b.3.total_cmp(&a.3)
            .then_with(|| b.1.cmp(&a.1))
            .then_with(|| compare_bucket_keys(&a.0, &b.0))
    });
    scored.truncate(shard_size.map_or(size, |shard| shard.min(size)));
    scored
}

/// How many significant terms a shard keeps when the request does not say it.
pub(crate) fn default_significant_shard_size(size: usize) -> usize {
    2 * (size.saturating_mul(3) / 2 + 10)
}

fn count_field_terms_for_doc_lists(
    field: &str,
    seg_docs: &[Vec<u32>],
    filters: &CompiledFilterPair,
    segments: &[Arc<dyn SegmentReader>],
    sec: &SecurityContext,
    tracker: &mut AggMemoryTracker<'_>,
) -> QuorixResult<HashMap<HashBucketKey, u64>> {
    let mut counts: HashMap<HashBucketKey, u64> = HashMap::new();
    let mut mask = SelectionMask::new_empty();

    for (seg_idx, segment) in segments.iter().enumerate() {
        let docs = &seg_docs[seg_idx];
        if docs.is_empty() {
            continue;
        }
        let max_doc = segment.effective_live_docs(sec).max_doc();
        let mut cursor = MonotonicDocCursor::new(docs);
        let mut base_doc = 0_u32;
        while base_doc < max_doc {
            mask.clear_all();
            cursor.fill_window(base_doc, &mut mask);
            if !mask.is_empty() {
                let (eff, active) = effective_mask_1024(segment.as_ref(), sec, base_doc, &mask);
                if active > 0 {
                    let field_map =
                        extract_batch_field_keys(segment.as_ref(), sec, field, base_doc, &eff)?;
                    for vals in field_map.values() {
                        let mut seen_doc = HashSet::with_capacity(vals.len());
                        for k in vals {
                            let s = k.as_filter_string();
                            if !filters.accepts(&s) {
                                continue;
                            }
                            if !seen_doc.insert(k.clone()) {
                                continue;
                            }
                            if let Some(c) = counts.get_mut(k) {
                                *c += 1;
                            } else {
                                let est = k.estimated_bytes().saturating_add(32);
                                tracker.reserve(est)?;
                                counts.insert(k.clone(), 1);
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

    Ok(counts)
}

// ============================================================================
// 4. significant_text (zero-DOM SAX _source extraction + AnalyzerRegistry)
// ============================================================================

/// Zero-DOM `sonic_rs::parser::Parser` extractor returning all string values for `target_fields`
/// inside a single `_source` JSON object. Never allocates `sonic_rs::Value` or `serde_json::Value`.
fn extract_source_texts_sax(bytes: &[u8], target_fields: &[&str]) -> Vec<String> {
    let mut out = Vec::new();
    let mut parser = Parser::new(Read::from(bytes));
    if parser.skip_space() != Some(b'{') {
        return out;
    }
    let mut key_buf = Vec::with_capacity(32);
    let mut val_buf = Vec::with_capacity(128);
    let mut first = true;

    loop {
        match parser.skip_space() {
            Some(b'}') => break,
            Some(b',') if !first => {
                if parser.skip_space() != Some(b'"') {
                    break;
                }
            }
            Some(b'"') if first => {}
            _ => break,
        }
        first = false;

        key_buf.clear();
        let Ok(key_ref) = parser.parse_str(&mut key_buf) else {
            break;
        };
        let key_str = match key_ref {
            Reference::Copied(s) | Reference::Borrowed(s) => s,
        };
        let wanted = target_fields.contains(&key_str);

        if parser.skip_space() != Some(b':') {
            break;
        }

        if !wanted {
            if parser.skip_one(true).is_err() {
                break;
            }
            continue;
        }

        match parser.skip_space() {
            Some(b'"') => {
                val_buf.clear();
                if let Ok(r) = parser.parse_str(&mut val_buf) {
                    let s = match r {
                        Reference::Copied(s) | Reference::Borrowed(s) => s,
                    };
                    if !s.is_empty() {
                        out.push(s.to_owned());
                    }
                }
            }
            Some(b'[') => {
                let mut arr_first = true;
                while let Some(b) = parser.skip_space() {
                    let elem = match b {
                        b']' => break,
                        b',' if !arr_first => match parser.skip_space() {
                            Some(next) => next,
                            None => break,
                        },
                        other if arr_first => other,
                        _ => break,
                    };
                    arr_first = false;
                    if elem == b'"' {
                        val_buf.clear();
                        if let Ok(r) = parser.parse_str(&mut val_buf) {
                            let s = match r {
                                Reference::Copied(s) | Reference::Borrowed(s) => s,
                            };
                            if !s.is_empty() {
                                out.push(s.to_owned());
                            }
                        }
                    } else if parser.skip_one(true).is_err() {
                        break;
                    }
                }
            }
            _ => {
                if parser.skip_one(true).is_err() {
                    break;
                }
            }
        }
    }

    out
}

/// Spots token sequences seen before (`filter_duplicate_text`): every token is reduced to one
/// byte and a run of six bytes that occurred earlier marks its tokens as copied text.
#[derive(Default)]
struct DuplicateSpotter {
    seen: HashMap<[u8; DuplicateSpotter::DEPTH], u16>,
    window: [u8; DuplicateSpotter::DEPTH],
    filled: usize,
}

impl DuplicateSpotter {
    const DEPTH: usize = 6;

    /// Forgets the bytes of the previous document; counted sequences stay.
    fn start_new_sequence(&mut self) {
        self.filled = 0;
    }

    /// Adds a byte; returns how often the run ending here was seen before.
    fn add_byte(&mut self, byte: u8) -> u16 {
        self.window.rotate_left(1);
        self.window[Self::DEPTH - 1] = byte;
        self.filled = (self.filled + 1).min(Self::DEPTH);
        if self.filled < Self::DEPTH {
            return 0;
        }
        let count = self.seen.entry(self.window).or_insert(0);
        let before = *count;
        *count = count.saturating_add(1);
        before
    }

    /// Keeps the tokens of `terms` that are not part of a sequence seen before.
    fn retain_new(&mut self, terms: &[String]) -> Vec<bool> {
        let mut dup = vec![false; terms.len()];
        for (at, term) in terms.iter().enumerate() {
            let byte = (crate::cardinality::hash64(term.as_bytes()) & 0xFF) as u8;
            if self.add_byte(byte) >= 1 {
                for flag in &mut dup[at.saturating_sub(Self::DEPTH - 1)..=at] {
                    *flag = true;
                }
            }
        }
        dup.iter().map(|d| !d).collect()
    }
}

fn fetch_sources_batch_sync(
    segment: &dyn SegmentReader,
    doc_ids: &[u32],
    sec: &SecurityContext,
) -> QuorixResult<Vec<Option<Vec<u8>>>> {
    if doc_ids.is_empty() {
        return Ok(Vec::new());
    }
    let waker = Waker::noop();
    let mut cx = Context::from_waker(waker);
    let mut fut = segment.fetch_stored_sources(doc_ids, sec);
    let batch = match fut.as_mut().poll(&mut cx) {
        Poll::Ready(res) => res?,
        Poll::Pending => {
            return Err(QuorixError::Internal {
                reason: "SegmentReader::fetch_stored_sources returned Poll::Pending in sync execute_aggs; use execute_aggs_async".to_owned(),
                caused_by: None,
            });
        }
    };
    Ok(batch
        .into_iter()
        .map(|opt| opt.map(|b| b.as_ref().to_vec()))
        .collect())
}

async fn fetch_sources_batch_async(
    segment: &dyn SegmentReader,
    doc_ids: &[u32],
    sec: &SecurityContext,
) -> QuorixResult<Vec<Option<Vec<u8>>>> {
    if doc_ids.is_empty() {
        return Ok(Vec::new());
    }
    let batch = segment.fetch_stored_sources(doc_ids, sec).await?;
    Ok(batch
        .into_iter()
        .map(|opt| opt.map(|b| b.as_ref().to_vec()))
        .collect())
}

struct SignificantTextPrep {
    fg_seg_docs: Vec<Vec<u32>>,
    bg_seg_docs: Vec<Vec<u32>>,
    fg_total: u64,
    bg_total: u64,
}

fn prepare_significant_text<F>(
    spec: &SignificantTextSpec,
    segments: &[Arc<dyn SegmentReader>],
    sec: &SecurityContext,
    ctx: AggContext<'_>,
    analyzers: &AnalyzerRegistry,
    fill_mask: &mut F,
) -> QuorixResult<SignificantTextPrep>
where
    F: FnMut(usize, u32, &mut SelectionMask),
{
    let fg_seg_docs = collect_masked_doc_ids(segments, sec, fill_mask);
    let fg_total: u64 = fg_seg_docs.iter().map(|d| d.len() as u64).sum();
    let bg_seg_docs = if let Some(ref bg_query) = spec.background_filter {
        eval_query_doc_ids(
            bg_query,
            segments,
            sec,
            analyzers,
            ctx.breaker(),
            ctx.cancel(),
        )?
    } else {
        collect_masked_doc_ids(segments, sec, &mut |_s, _b, m| m.set_all())
    };
    let bg_total: u64 = if spec.background_filter.is_some() || !sec.can_use_min_doc_count_zero() {
        bg_seg_docs.iter().map(|d| d.len() as u64).sum()
    } else {
        segments
            .iter()
            .map(|s| u64::from(s.effective_live_docs(sec).max_doc()))
            .sum()
    };
    Ok(SignificantTextPrep {
        fg_seg_docs,
        bg_seg_docs,
        fg_total,
        bg_total,
    })
}

#[allow(clippy::too_many_arguments)]
fn finalize_significant_text(
    spec: &SignificantTextSpec,
    sub_aggs: &AggTree,
    prep: SignificantTextPrep,
    fg_sources: Vec<Vec<Option<Vec<u8>>>>,
    bg_sources: Vec<Vec<Option<Vec<u8>>>>,
    segments: &[Arc<dyn SegmentReader>],
    sec: &SecurityContext,
    ctx: AggContext<'_>,
    tracker: &mut AggMemoryTracker<'_>,
    analyzers: &AnalyzerRegistry,
) -> QuorixResult<SignificantTermsResult> {
    let filters = CompiledFilterPair::from_options(spec.include.as_ref(), spec.exclude.as_ref())?;
    let source_fields = spec.effective_source_fields();
    let allow_zero = sec.can_use_min_doc_count_zero();
    let min_doc = if !allow_zero && spec.min_doc_count == 0 {
        1
    } else {
        spec.min_doc_count
    };

    let mut spotter = spec.filter_duplicate_text.then(DuplicateSpotter::default);
    let mut fg_counts: HashMap<String, u64> = HashMap::new();
    let mut fg_doc_tokens: Vec<Vec<Vec<String>>> = Vec::with_capacity(segments.len());

    for seg_src_list in &fg_sources {
        let mut per_doc_tokens: Vec<Vec<String>> = Vec::with_capacity(seg_src_list.len());
        for src_opt in seg_src_list {
            let mut doc_terms_set: BTreeSet<String> = BTreeSet::new();
            if let Some(bytes) = src_opt {
                let texts = extract_source_texts_sax(bytes, &source_fields);
                for text in texts {
                    let tokens = analyze_phrase_tokens(analyzers, &spec.analyzer, &text)?;
                    let keep = match spotter.as_mut() {
                        Some(spotter) => {
                            let terms: Vec<String> =
                                tokens.iter().map(|t| t.term.clone()).collect();
                            spotter.retain_new(&terms)
                        }
                        None => vec![true; tokens.len()],
                    };
                    for (tok, keep) in tokens.into_iter().zip(keep) {
                        if keep && filters.accepts(&tok.term) {
                            doc_terms_set.insert(tok.term);
                        }
                    }
                }
            }
            if let Some(spotter) = spotter.as_mut() {
                spotter.start_new_sequence();
            }
            for term in &doc_terms_set {
                if let Some(c) = fg_counts.get_mut(term) {
                    *c += 1;
                } else {
                    tracker.reserve((term.len() as u64).saturating_add(48))?;
                    fg_counts.insert(term.clone(), 1);
                }
            }
            per_doc_tokens.push(doc_terms_set.into_iter().collect());
        }
        fg_doc_tokens.push(per_doc_tokens);
    }

    let mut bg_counts: HashMap<String, u64> = HashMap::new();
    for seg_src_list in &bg_sources {
        for src_opt in seg_src_list {
            let Some(bytes) = src_opt else {
                continue;
            };
            let mut doc_terms_set: BTreeSet<String> = BTreeSet::new();
            let texts = extract_source_texts_sax(bytes, &source_fields);
            for text in texts {
                let tokens = analyze_phrase_tokens(analyzers, &spec.analyzer, &text)?;
                for tok in tokens {
                    if fg_counts.contains_key(&tok.term) {
                        doc_terms_set.insert(tok.term);
                    }
                }
            }
            for term in doc_terms_set {
                *bg_counts.entry(term).or_insert(0) += 1;
            }
        }
    }

    let mut scorer = SignificanceScorer::new(&spec.heuristic);
    let mut scored: Vec<Scored<()>> = Vec::new();
    for (term, fg_c) in fg_counts {
        if fg_c < min_doc {
            continue;
        }
        let bg_c = bg_counts.get(&term).copied().unwrap_or(0);
        let score = scorer.score(fg_c, prep.fg_total, bg_c, prep.bg_total)?;
        if score > 0.0 || ctx.partial().is_some() {
            scored.push((BucketKey::String(term), fg_c, bg_c, score, ()));
        }
    }

    let scored = rank_significant(scored, spec.shard_size, spec.size, false);

    let mut buckets: Vec<SignificantTermsBucket> = scored
        .iter()
        .map(|(key, fg_c, bg_c, score, ())| SignificantTermsBucket {
            key: key.clone(),
            key_as_string: None,
            doc_count: *fg_c,
            score: *score,
            bg_count: *bg_c,
            sub_aggs: BTreeMap::new(),
        })
        .collect();

    if !sub_aggs.is_empty() && !scored.is_empty() {
        let mut winner_index: HashMap<&str, usize> = HashMap::with_capacity(scored.len());
        for (i, (key, ..)) in scored.iter().enumerate() {
            if let BucketKey::String(term) = key {
                winner_index.insert(term.as_str(), i);
            }
        }
        let mut bucket_seg_docs: Vec<Vec<Vec<u32>>> =
            vec![vec![Vec::new(); segments.len()]; scored.len()];
        for (seg_idx, doc_ids) in prep.fg_seg_docs.iter().enumerate() {
            for (pos, &doc_id) in doc_ids.iter().enumerate() {
                for term in &fg_doc_tokens[seg_idx][pos] {
                    if let Some(&b_idx) = winner_index.get(term.as_str()) {
                        bucket_seg_docs[b_idx][seg_idx].push(doc_id);
                    }
                }
            }
        }
        let sub_results =
            evaluate_sub_aggs_for_buckets(&bucket_seg_docs, sub_aggs, segments, sec, ctx)?;
        for (bucket, sub) in buckets.iter_mut().zip(sub_results) {
            bucket.sub_aggs = sub;
        }
    }

    Ok(SignificantTermsResult {
        doc_count: Some(prep.fg_total),
        bg_count: Some(prep.bg_total),
        buckets,
    })
}

/// Executes a `significant_text` aggregation synchronously using `Waker::noop` on ready
/// `SegmentReader::fetch_stored_sources` futures.
pub fn execute_significant_text_agg<F>(
    spec: &SignificantTextSpec,
    sub_aggs: &AggTree,
    segments: &[Arc<dyn SegmentReader>],
    sec: &SecurityContext,
    ctx: AggContext<'_>,
    tracker: &mut AggMemoryTracker<'_>,
    fill_mask: &mut F,
) -> QuorixResult<SignificantTermsResult>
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
    let prep = prepare_significant_text(spec, segments, sec, ctx, analyzers, fill_mask)?;

    let mut fg_sources = Vec::with_capacity(segments.len());
    let mut bg_sources = Vec::with_capacity(segments.len());
    for (seg_idx, segment) in segments.iter().enumerate() {
        fg_sources.push(fetch_sources_batch_sync(
            segment.as_ref(),
            &prep.fg_seg_docs[seg_idx],
            sec,
        )?);
        bg_sources.push(fetch_sources_batch_sync(
            segment.as_ref(),
            &prep.bg_seg_docs[seg_idx],
            sec,
        )?);
    }

    finalize_significant_text(
        spec, sub_aggs, prep, fg_sources, bg_sources, segments, sec, ctx, tracker, analyzers,
    )
}

/// Executes a `significant_text` aggregation asynchronously, `.await`ing
/// `SegmentReader::fetch_stored_sources`.
pub async fn execute_significant_text_agg_async<F>(
    spec: &SignificantTextSpec,
    sub_aggs: &AggTree,
    segments: &[Arc<dyn SegmentReader>],
    sec: &SecurityContext,
    ctx: AggContext<'_>,
    tracker: &mut AggMemoryTracker<'_>,
    fill_mask: &mut F,
) -> QuorixResult<SignificantTermsResult>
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
    let prep = prepare_significant_text(spec, segments, sec, ctx, analyzers, fill_mask)?;

    let mut fg_sources = Vec::with_capacity(segments.len());
    let mut bg_sources = Vec::with_capacity(segments.len());
    for (seg_idx, segment) in segments.iter().enumerate() {
        fg_sources.push(
            fetch_sources_batch_async(segment.as_ref(), &prep.fg_seg_docs[seg_idx], sec).await?,
        );
        bg_sources.push(
            fetch_sources_batch_async(segment.as_ref(), &prep.bg_seg_docs[seg_idx], sec).await?,
        );
    }

    finalize_significant_text(
        spec, sub_aggs, prep, fg_sources, bg_sources, segments, sec, ctx, tracker, analyzers,
    )
}

// ============================================================================
// 5. adjacency_matrix
// ============================================================================

/// Executes an `adjacency_matrix` named-filter intersection bucket aggregation.
pub fn execute_adjacency_matrix_agg<F>(
    spec: &AdjacencyMatrixSpec,
    sub_aggs: &AggTree,
    segments: &[Arc<dyn SegmentReader>],
    sec: &SecurityContext,
    ctx: AggContext<'_>,
    tracker: &mut AggMemoryTracker<'_>,
    fill_mask: &mut F,
) -> QuorixResult<AdjacencyMatrixResult>
where
    F: FnMut(usize, u32, &mut SelectionMask),
{
    if spec.filters.len() > MAX_ADJACENCY_MATRIX_FILTERS {
        return Err(QuorixError::IllegalArgument {
            reason: format!(
                "Number of filters is too large, must be less than or equal to: [{MAX_ADJACENCY_MATRIX_FILTERS}] but was [{}]",
                spec.filters.len()
            ),
        });
    }
    if spec.filters.is_empty() {
        return Ok(AdjacencyMatrixResult {
            buckets: Vec::new(),
        });
    }

    let owned_analyzers;
    let analyzers = match ctx.analyzers() {
        Some(reg) => reg,
        None => {
            owned_analyzers = AnalyzerRegistry::with_builtins();
            &owned_analyzers
        }
    };
    let opts = QueryExecOptions {
        knn_checked: true,
        ..QueryExecOptions::default()
    };

    // `BTreeMap` guarantees lexicographical filter name order.
    let filter_names: Vec<&str> = spec.filters.keys().map(String::as_str).collect();
    let resolved_filters: Vec<std::borrow::Cow<'_, Query>> = spec
        .filters
        .values()
        .map(|q| {
            crate::wrapper_buckets::with_joins_resolved(
                q,
                segments,
                sec,
                analyzers,
                ctx.breaker(),
                ctx.cancel(),
            )
        })
        .collect::<QuorixResult<_>>()?;
    let filter_queries: Vec<&Query> = resolved_filters.iter().map(|q| &**q).collect();
    let num_filters = filter_names.len();

    let mut counts: BTreeMap<String, u64> = BTreeMap::new();
    let mut bucket_docs: BTreeMap<String, Vec<Vec<u32>>> = BTreeMap::new();
    let mut mask = SelectionMask::new_empty();

    for (seg_idx, segment) in segments.iter().enumerate() {
        // Compute caller-masked live doc set for this segment.
        let mut allowed_docs: HashSet<u32> = HashSet::new();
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
                        allowed_docs.insert(base_doc + (w_idx * 64 + bit) as u32);
                    }
                }
            }
            let Some(next) = base_doc.checked_add(MICRO_BATCH_DOCS as u32) else {
                break;
            };
            base_doc = next;
        }
        if allowed_docs.is_empty() {
            continue;
        }

        // Map each matching doc_id -> sorted list of matching filter indices.
        let mut doc_matches: HashMap<u32, Vec<usize>> = HashMap::new();
        for (f_idx, query) in filter_queries.iter().enumerate() {
            let (bits, _) = execute_query_to_bitset(query, segment.as_ref(), sec, analyzers, opts)?;
            bits.for_each_set_bit(|doc_id| {
                if allowed_docs.contains(&doc_id) {
                    doc_matches.entry(doc_id).or_default().push(f_idx);
                }
            });
        }

        for (doc_id, mut matched) in doc_matches {
            matched.sort_unstable();
            matched.dedup();
            for (pos, &i) in matched.iter().enumerate() {
                // Single-filter bucket.
                if !spec.show_only_intersecting {
                    let single_key = filter_names[i].to_owned();
                    if let Some(c) = counts.get_mut(&single_key) {
                        *c += 1;
                    } else {
                        tracker.reserve((single_key.len() as u64).saturating_add(48))?;
                        counts.insert(single_key.clone(), 1);
                    }
                    if !sub_aggs.is_empty() {
                        bucket_docs
                            .entry(single_key)
                            .or_insert_with(|| vec![Vec::new(); segments.len()])[seg_idx]
                            .push(doc_id);
                    }
                }

                // Pairwise intersection buckets (`i < j`).
                for &j in &matched[pos + 1..] {
                    let pair_key =
                        format!("{}{}{}", filter_names[i], spec.separator, filter_names[j]);
                    if let Some(c) = counts.get_mut(&pair_key) {
                        *c += 1;
                    } else {
                        tracker.reserve((pair_key.len() as u64).saturating_add(48))?;
                        counts.insert(pair_key.clone(), 1);
                    }
                    if !sub_aggs.is_empty() {
                        bucket_docs
                            .entry(pair_key)
                            .or_insert_with(|| vec![Vec::new(); segments.len()])[seg_idx]
                            .push(doc_id);
                    }
                }
            }
        }
    }

    let _ = num_filters;
    let mut buckets: Vec<TermsBucket> = Vec::with_capacity(counts.len());
    let mut seg_doc_lists: Vec<Vec<Vec<u32>>> = Vec::with_capacity(counts.len());

    // `counts` is a `BTreeMap`, so iteration is already lexicographical by key.
    for (key, doc_count) in counts {
        if !sub_aggs.is_empty() {
            let mut lists = bucket_docs
                .remove(&key)
                .unwrap_or_else(|| vec![Vec::new(); segments.len()]);
            for docs in &mut lists {
                docs.sort_unstable();
                docs.dedup();
            }
            seg_doc_lists.push(lists);
        }
        buckets.push(TermsBucket {
            key: BucketKey::String(key),
            key_as_string: None,
            doc_count,
            doc_count_error_upper_bound: None,
            sub_aggs: BTreeMap::new(),
        });
    }

    if !sub_aggs.is_empty() && !buckets.is_empty() {
        let sub_results =
            evaluate_sub_aggs_for_buckets(&seg_doc_lists, sub_aggs, segments, sec, ctx)?;
        for (bucket, sub) in buckets.iter_mut().zip(sub_results) {
            bucket.sub_aggs = sub;
        }
    }

    Ok(AdjacencyMatrixResult { buckets })
}

#[cfg(test)]
mod duplicate_spotter_tests {
    use super::DuplicateSpotter;

    #[test]
    fn repeated_run_of_six_tokens_is_dropped_on_second_document() {
        let doc: Vec<String> = ["a", "b", "c", "d", "e", "f", "g"]
            .iter()
            .map(|t| (*t).to_owned())
            .collect();
        let mut spotter = DuplicateSpotter::default();
        spotter.start_new_sequence();
        assert!(spotter.retain_new(&doc).iter().all(|keep| *keep));
        spotter.start_new_sequence();
        let kept = spotter.retain_new(&doc);
        assert!(kept.iter().filter(|keep| **keep).count() < doc.len());
    }

    #[test]
    fn short_documents_are_never_duplicates() {
        let doc: Vec<String> = ["a", "b", "c"].iter().map(|t| (*t).to_owned()).collect();
        let mut spotter = DuplicateSpotter::default();
        for _ in 0..3 {
            spotter.start_new_sequence();
            assert!(spotter.retain_new(&doc).iter().all(|keep| *keep));
        }
    }
}
