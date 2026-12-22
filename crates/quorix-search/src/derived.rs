//! OpenSearch 3.10.1 `derived` field execution across `fields`, two-phase `query`, `sort`,
//! and `aggs`.
//!
//! Enforces fail-closed [`SecurityContext`] FLS and all four [`MaskingAlgorithm`] variants via
//! [`SourceProjector`] before lazy `params._source` hydration enters Painless `ScriptArena`.

#![deny(unsafe_code)]

use std::collections::BTreeMap;

use quorix_common::{QuorixError, QuorixResult, SecurityContext};
use quorix_index::{DerivedFieldSpec, SegmentReader};
use quorix_query::{
    AnalyzerRegistry, DerivedFieldEvaluator, Query, QueryExecOptions, ScriptValue,
    SegmentDocValuesBridge, build_prefilter_query, emitted_value_to_sort_f64,
    emitted_value_to_sort_string, emitted_values_match_query, execute_query_on_segment,
};

use crate::coordinator::{block_on_fetch, fetch_sec_for_projection};
use crate::request::{SortOrder, SourceFilter};
use crate::response::FieldValue;
use crate::source_filter::SourceProjector;

/// Projects raw stored `_source` bytes through [`SourceProjector`] with `SourceFilter::All` and
/// `sec`, enforcing fail-closed FLS and all four `MaskingAlgorithm` variants (`Redact`,
/// `Sha256Hash`, `Blake2bHash`, `RegexReplace`) prior to `ScriptArena` hydration.
pub fn project_source_for_script(raw_bytes: &[u8], sec: &SecurityContext) -> QuorixResult<Vec<u8>> {
    if !sec.has_fls() && !sec.has_masking() {
        return Ok(raw_bytes.to_vec());
    }
    let projector = SourceProjector::compile(&SourceFilter::All, sec)?;
    let raw = bytes::Bytes::copy_from_slice(raw_bytes);
    Ok(projector
        .project(&raw)?
        .map_or_else(|| b"{}".to_vec(), |b| b.to_vec()))
}

fn fetch_projected_sources(
    segment: &dyn SegmentReader,
    doc_ids: &[u32],
    sec: &SecurityContext,
) -> QuorixResult<Vec<Option<Vec<u8>>>> {
    let fetch_sec = if sec.has_fls() || sec.has_masking() {
        fetch_sec_for_projection(sec)
    } else {
        sec.clone()
    };
    let raw_sources = block_on_fetch(segment.fetch_stored_sources(doc_ids, &fetch_sec))?;
    raw_sources
        .into_iter()
        .map(|maybe| {
            maybe
                .map(|b| project_source_for_script(&b, sec))
                .transpose()
        })
        .collect()
}

/// Evaluates requested `derived` fields for one winning hit `(segment, doc_id)` and inserts
/// emitted values into `out[name]`.
///
/// `_source` is fetched and FLS/mask-projected **lazily** — only if at least one requested
/// derived script actually references `params._source` (or `_source`).
pub fn extract_derived_fields(
    segment: &dyn SegmentReader,
    doc_id: u32,
    derived_defs: &BTreeMap<String, DerivedFieldSpec>,
    requested_fields: &[String],
    sec: &SecurityContext,
    out: &mut BTreeMap<String, Vec<FieldValue>>,
) -> QuorixResult<()> {
    if derived_defs.is_empty() || requested_fields.is_empty() {
        return Ok(());
    }

    let mut evaluators = Vec::new();
    let mut needs_source = false;
    for req_name in requested_fields {
        let Some(spec) = derived_defs.get(req_name) else {
            continue;
        };
        let eval = DerivedFieldEvaluator::compile(req_name.as_str(), spec.clone())?;
        needs_source |= eval.references_source();
        evaluators.push(eval);
    }
    if evaluators.is_empty() {
        return Ok(());
    }

    let projected_source: Option<Vec<u8>> = if needs_source {
        fetch_projected_sources(segment, &[doc_id], sec)?
            .into_iter()
            .next()
            .flatten()
    } else {
        None
    };

    for eval in &mut evaluators {
        let emitted =
            eval_derived_for_doc(segment, doc_id, eval, sec, projected_source.as_deref())?;
        let values: Vec<FieldValue> = emitted
            .into_iter()
            .flat_map(script_value_to_field_values)
            .collect();
        if !values.is_empty() {
            out.insert(eval.name().to_owned(), values);
        }
    }
    Ok(())
}

/// Evaluates one compiled [`DerivedFieldEvaluator`] on `(segment, doc_id)`.
pub fn eval_derived_for_doc(
    segment: &dyn SegmentReader,
    doc_id: u32,
    eval: &mut DerivedFieldEvaluator,
    sec: &SecurityContext,
    projected_source: Option<&[u8]>,
) -> QuorixResult<Vec<ScriptValue>> {
    let mut bridge = SegmentDocValuesBridge::new(segment, sec, eval.referenced_fields());
    if !bridge.load_doc(doc_id) {
        return Ok(Vec::new());
    }
    let source_bytes = if eval.references_source() {
        projected_source
    } else {
        None
    };
    bridge.with_provider(|provider| eval.emit_values(Some(provider), sec, source_bytes, None))
}

/// Outcome of executing a two-phase query targeting a `derived` field.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DerivedQueryResult {
    /// Segment-local doc IDs matching the derived query.
    pub matching_docs: Vec<u32>,
    /// Number of candidate docs surviving Phase-1 `prefilter_field` pruning.
    pub prefilter_candidates: usize,
    /// Total number of times the derived Painless `emit(...)` script was invoked.
    pub script_invocations: u64,
}

/// Executes a two-phase query (`term`, `terms`, `range`, `prefix`, `exists`, `match`) against a
/// `derived` field on `segment`.
///
/// - **Phase 1:** If `spec.prefilter_field` is configured, executes the rewritten query on the
///   indexed `prefilter_field` to prune non-matching candidates cheaply via inverted index / BKD.
/// - **Phase 2:** Executes the Painless `emit(...)` script only on Phase-1 surviving candidates,
///   lazily fetching and FLS/mask-projecting `_source` only when `references_source()` is `true`.
pub fn execute_derived_query_on_segment(
    segment: &dyn SegmentReader,
    field_name: &str,
    spec: &DerivedFieldSpec,
    query: &Query,
    sec: &SecurityContext,
    analyzers: &AnalyzerRegistry,
) -> QuorixResult<DerivedQueryResult> {
    let mut eval = DerivedFieldEvaluator::compile(field_name, spec.clone())?;

    // Phase 1: Candidate generation via optional prefilter_field.
    let opts = QueryExecOptions::default();
    let candidates: Vec<u32> = if let Some(ref pf) = spec.prefilter_field
        && let Some(pf_query) = build_prefilter_query(query, pf)
    {
        let res = execute_query_on_segment(&pf_query, segment, sec, analyzers, opts)?;
        res.hits.into_iter().map(|h| h.doc_id).collect()
    } else {
        let all_query = Query::MatchAll(quorix_query::MatchAllQuery::default());
        let res = execute_query_on_segment(&all_query, segment, sec, analyzers, opts)?;
        res.hits.into_iter().map(|h| h.doc_id).collect()
    };

    let prefilter_candidates = candidates.len();
    if candidates.is_empty() {
        return Ok(DerivedQueryResult {
            matching_docs: Vec::new(),
            prefilter_candidates: 0,
            script_invocations: 0,
        });
    }

    // Lazily fetch & project _source only for surviving candidates when referenced.
    let sources: Vec<Option<Vec<u8>>> = if eval.references_source() {
        fetch_projected_sources(segment, &candidates, sec)?
    } else {
        vec![None; candidates.len()]
    };

    // Phase 2: Evaluate emit(...) script only on surviving candidates.
    let mut matching_docs = Vec::new();
    for (&doc_id, maybe_src) in candidates.iter().zip(sources.iter()) {
        let emitted = eval_derived_for_doc(segment, doc_id, &mut eval, sec, maybe_src.as_deref())?;
        if emitted_values_match_query(&emitted, query) {
            matching_docs.push(doc_id);
        }
    }

    Ok(DerivedQueryResult {
        matching_docs,
        prefilter_candidates,
        script_invocations: eval.invocations(),
    })
}

/// Returns the target field name if `query` directly queries a field defined in `derived_defs`.
#[must_use]
pub fn derived_query_field<'a>(
    query: &'a Query,
    derived_defs: &BTreeMap<String, DerivedFieldSpec>,
) -> Option<&'a str> {
    let field = match query {
        Query::Term(q) => q.field.as_str(),
        Query::Terms(q) => q.field.as_str(),
        Query::Range(q) => q.field.as_str(),
        Query::Prefix(q) => q.field.as_str(),
        Query::Exists(q) => q.field.as_str(),
        Query::Match(q) => q.field.as_str(),
        _ => return None,
    };
    derived_defs.contains_key(field).then_some(field)
}

/// Evaluates a derived field across `(segment, doc_id)` pairs and returns indices ordered by
/// emitted value (`Asc` or `Desc`). Missing values always sort last.
pub fn sort_docs_by_derived_field(
    segment: &dyn SegmentReader,
    doc_ids: &[u32],
    field_name: &str,
    spec: &DerivedFieldSpec,
    order: SortOrder,
    sec: &SecurityContext,
) -> QuorixResult<Vec<u32>> {
    let mut eval = DerivedFieldEvaluator::compile(field_name, spec.clone())?;
    let sources: Vec<Option<Vec<u8>>> = if eval.references_source() {
        fetch_projected_sources(segment, doc_ids, sec)?
    } else {
        vec![None; doc_ids.len()]
    };

    if spec.field_type.is_numeric()
        || matches!(spec.field_type, quorix_index::DerivedFieldType::Boolean)
    {
        let mut keyed: Vec<(u32, Option<f64>)> = Vec::with_capacity(doc_ids.len());
        for (&doc_id, maybe_src) in doc_ids.iter().zip(sources.iter()) {
            let emitted =
                eval_derived_for_doc(segment, doc_id, &mut eval, sec, maybe_src.as_deref())?;
            keyed.push((doc_id, emitted_value_to_sort_f64(&emitted)));
        }
        keyed.sort_by(|a, b| match (a.1, b.1) {
            (Some(x), Some(y)) => {
                let cmp = x.partial_cmp(&y).unwrap_or(std::cmp::Ordering::Equal);
                if matches!(order, SortOrder::Desc) {
                    cmp.reverse()
                } else {
                    cmp
                }
            }
            (Some(_), None) => std::cmp::Ordering::Less,
            (None, Some(_)) => std::cmp::Ordering::Greater,
            (None, None) => a.0.cmp(&b.0),
        });
        Ok(keyed.into_iter().map(|(d, _)| d).collect())
    } else {
        let mut keyed: Vec<(u32, Option<String>)> = Vec::with_capacity(doc_ids.len());
        for (&doc_id, maybe_src) in doc_ids.iter().zip(sources.iter()) {
            let emitted =
                eval_derived_for_doc(segment, doc_id, &mut eval, sec, maybe_src.as_deref())?;
            keyed.push((doc_id, emitted_value_to_sort_string(&emitted)));
        }
        keyed.sort_by(|a, b| match (&a.1, &b.1) {
            (Some(x), Some(y)) => {
                let cmp = x.cmp(y);
                if matches!(order, SortOrder::Desc) {
                    cmp.reverse()
                } else {
                    cmp
                }
            }
            (Some(_), None) => std::cmp::Ordering::Less,
            (None, Some(_)) => std::cmp::Ordering::Greater,
            (None, None) => a.0.cmp(&b.0),
        });
        Ok(keyed.into_iter().map(|(d, _)| d).collect())
    }
}

/// Result of a numeric stats aggregation (`sum`, `avg`, `min`, `max`, `stats`) over a derived field.
#[derive(Debug, Clone, PartialEq)]
pub struct DerivedStatsAgg {
    pub count: u64,
    pub sum: f64,
    pub min: Option<f64>,
    pub max: Option<f64>,
    pub avg: Option<f64>,
}

/// Computes `terms` bucket counts over emitted values of a derived field (descending by count,
/// ties broken lexicographically by key).
pub fn agg_derived_terms(
    segment: &dyn SegmentReader,
    doc_ids: &[u32],
    field_name: &str,
    spec: &DerivedFieldSpec,
    size: usize,
    sec: &SecurityContext,
) -> QuorixResult<Vec<(String, u64)>> {
    let mut eval = DerivedFieldEvaluator::compile(field_name, spec.clone())?;
    let sources: Vec<Option<Vec<u8>>> = if eval.references_source() {
        fetch_projected_sources(segment, doc_ids, sec)?
    } else {
        vec![None; doc_ids.len()]
    };

    let mut counts: BTreeMap<String, u64> = BTreeMap::new();
    for (&doc_id, maybe_src) in doc_ids.iter().zip(sources.iter()) {
        let emitted = eval_derived_for_doc(segment, doc_id, &mut eval, sec, maybe_src.as_deref())?;
        for val in emitted {
            if let Some(key) = val.to_sort_string() {
                *counts.entry(key).or_insert(0) += 1;
            }
        }
    }

    let mut buckets: Vec<(String, u64)> = counts.into_iter().collect();
    buckets.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
    buckets.truncate(size);
    Ok(buckets)
}

/// Computes numeric `stats` (`count`, `sum`, `min`, `max`, `avg`) over emitted values of a derived
/// field.
pub fn agg_derived_stats(
    segment: &dyn SegmentReader,
    doc_ids: &[u32],
    field_name: &str,
    spec: &DerivedFieldSpec,
    sec: &SecurityContext,
) -> QuorixResult<DerivedStatsAgg> {
    let mut eval = DerivedFieldEvaluator::compile(field_name, spec.clone())?;
    let sources: Vec<Option<Vec<u8>>> = if eval.references_source() {
        fetch_projected_sources(segment, doc_ids, sec)?
    } else {
        vec![None; doc_ids.len()]
    };

    let mut count = 0u64;
    let mut sum = 0.0f64;
    let mut min: Option<f64> = None;
    let mut max: Option<f64> = None;

    for (&doc_id, maybe_src) in doc_ids.iter().zip(sources.iter()) {
        let emitted = eval_derived_for_doc(segment, doc_id, &mut eval, sec, maybe_src.as_deref())?;
        for val in emitted {
            if let Some(v) = val.as_f64() {
                count += 1;
                sum += v;
                min = Some(min.map_or(v, |m| m.min(v)));
                max = Some(max.map_or(v, |m| m.max(v)));
            }
        }
    }

    Ok(DerivedStatsAgg {
        count,
        sum,
        min,
        max,
        avg: (count > 0).then_some(sum / count as f64),
    })
}

/// Computes numeric `histogram` bucket counts over emitted values of a derived field.
pub fn agg_derived_histogram(
    segment: &dyn SegmentReader,
    doc_ids: &[u32],
    field_name: &str,
    spec: &DerivedFieldSpec,
    interval: f64,
    sec: &SecurityContext,
) -> QuorixResult<Vec<(f64, u64)>> {
    if !interval.is_finite() || interval <= 0.0 {
        return Err(QuorixError::IllegalArgument {
            reason: format!("histogram interval must be finite and > 0, got {interval}"),
        });
    }
    let mut eval = DerivedFieldEvaluator::compile(field_name, spec.clone())?;
    let sources: Vec<Option<Vec<u8>>> = if eval.references_source() {
        fetch_projected_sources(segment, doc_ids, sec)?
    } else {
        vec![None; doc_ids.len()]
    };

    let mut buckets: BTreeMap<i64, u64> = BTreeMap::new();
    for (&doc_id, maybe_src) in doc_ids.iter().zip(sources.iter()) {
        let emitted = eval_derived_for_doc(segment, doc_id, &mut eval, sec, maybe_src.as_deref())?;
        for val in emitted {
            if let Some(v) = val.as_f64() {
                let bucket_idx = (v / interval).floor() as i64;
                *buckets.entry(bucket_idx).or_insert(0) += 1;
            }
        }
    }

    Ok(buckets
        .into_iter()
        .map(|(idx, count)| (idx as f64 * interval, count))
        .collect())
}

fn script_value_to_field_values(val: ScriptValue) -> Vec<FieldValue> {
    match val {
        ScriptValue::Null => Vec::new(),
        ScriptValue::Bool(b) => vec![FieldValue::Bool(b)],
        ScriptValue::Int(i) => vec![FieldValue::I64(i)],
        ScriptValue::Float(f) => vec![FieldValue::F64(f)],
        ScriptValue::String(s) => vec![FieldValue::Keyword(s)],
        ScriptValue::Array(items) => items
            .into_iter()
            .flat_map(script_value_to_field_values)
            .collect(),
        ScriptValue::Object(_) => Vec::new(),
    }
}
