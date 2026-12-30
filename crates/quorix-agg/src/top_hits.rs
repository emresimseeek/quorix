//! Bounded priority-queue `top_hits` (batched winning-hit `_source` fetch) and zero-`_source`
//! Doc Values `top_metrics` aggregations.
//!
//! Strictly 100% safe Rust (`#![deny(unsafe_code)]`, zero `unsafe` blocks, zero JSON DOM).

use std::cmp::Ordering;
use std::collections::{BTreeMap, BinaryHeap};
use std::sync::Arc;
use std::task::{Context, Poll, Waker};

use quorix_common::sort_mode::{SortMode, reduce_bool, reduce_f64, reduce_i64, reduce_u64};
use quorix_common::{QuorixError, QuorixResult, SecurityContext};
use quorix_index::{ColumnKind, ScopedDocValues, SegmentReader};
use quorix_query::{MICRO_BATCH_DOCS, SelectionMask};
use sonic_rs::Read;
use sonic_rs::parser::Parser;
use sonic_rs::reader::Reader as _;

use crate::ast::{
    BucketKey, RawJsonSource, TopHitEntry, TopHitsHitsBlock, TopHitsResult, TopHitsSourceSpec,
    TopHitsSpec, TopHitsTotal, TopMetricEntry, TopMetricsResult, TopMetricsSpec, TopSortMissing,
    TopSortOrder, TopSortSpec, TopValue,
};
use crate::traits::{AggContext, AggMemoryTracker};

/// Hidden keyword column that holds the routing a document was written with.
pub const ROUTING_COLUMN: &str = "_quorix_routing";

/// Comparable sort key extracted from a document's Doc Values or metadata.
#[derive(Debug, Clone)]
enum SortKey {
    Missing,
    Bool(bool),
    I64(i64),
    U64(u64),
    F64(f64),
    String(String),
}

impl SortKey {
    fn estimated_bytes(&self) -> usize {
        core::mem::size_of::<Self>()
            + match self {
                Self::String(s) => s.capacity(),
                _ => 0,
            }
    }

    fn is_missing(&self) -> bool {
        matches!(self, Self::Missing)
    }

    fn into_top_value(self) -> TopValue {
        match self {
            Self::Missing => TopValue::Null,
            Self::Bool(b) => TopValue::Bool(b),
            Self::I64(v) => TopValue::I64(v),
            Self::U64(v) => TopValue::U64(v),
            Self::F64(v) => {
                if v.is_finite() {
                    TopValue::F64(v)
                } else {
                    TopValue::Null
                }
            }
            Self::String(s) => TopValue::String(s),
        }
    }

    fn cmp_present(&self, other: &Self) -> Ordering {
        match (self, other) {
            (Self::I64(a), Self::I64(b)) => a.cmp(b),
            (Self::U64(a), Self::U64(b)) => a.cmp(b),
            (Self::F64(a), Self::F64(b)) => a.total_cmp(b),
            (Self::Bool(a), Self::Bool(b)) => a.cmp(b),
            (Self::String(a), Self::String(b)) => a.cmp(b),
            // Mixed numeric fallbacks.
            (Self::I64(a), Self::F64(b)) => (*a as f64).total_cmp(b),
            (Self::F64(a), Self::I64(b)) => a.total_cmp(&(*b as f64)),
            (Self::U64(a), Self::F64(b)) => (*a as f64).total_cmp(b),
            (Self::F64(a), Self::U64(b)) => a.total_cmp(&(*b as f64)),
            (Self::I64(a), Self::U64(b)) => {
                if *a < 0 {
                    Ordering::Less
                } else {
                    (*a as u64).cmp(b)
                }
            }
            (Self::U64(a), Self::I64(b)) => {
                if *b < 0 {
                    Ordering::Greater
                } else {
                    a.cmp(&(*b as u64))
                }
            }
            _ => Ordering::Equal,
        }
    }
}

impl From<SortKey> for Option<BucketKey> {
    fn from(key: SortKey) -> Self {
        Some(match key {
            SortKey::Missing => return None,
            SortKey::Bool(v) => BucketKey::Bool(v),
            SortKey::I64(v) => BucketKey::Integer(v),
            SortKey::U64(v) => BucketKey::Unsigned(v),
            SortKey::F64(v) => BucketKey::Float(v),
            SortKey::String(v) => BucketKey::String(v),
        })
    }
}

impl From<Option<BucketKey>> for SortKey {
    fn from(key: Option<BucketKey>) -> Self {
        match key {
            None => Self::Missing,
            Some(BucketKey::Bool(v)) => Self::Bool(v),
            Some(BucketKey::Integer(v)) => Self::I64(v),
            Some(BucketKey::Unsigned(v)) => Self::U64(v),
            Some(BucketKey::Float(v)) => Self::F64(v),
            Some(BucketKey::String(v)) => Self::String(v),
        }
    }
}

/// A row of a `top_hits` or `top_metrics` on its way to the node that merges it. The metrics of
/// a `top_metrics` are the `fields` of the hit.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct SentRow {
    /// What the rows are sorted by.
    pub(crate) keys: Vec<Option<BucketKey>>,
    /// The hit without its sort values, which follow from the keys.
    pub(crate) hit: TopHitEntry,
}

/// The sort of a `top_hits`, or of a `top_metrics` with the sort `without`.
fn sort_or(sort: &[TopSortSpec], without: TopSortSpec) -> Vec<TopSortSpec> {
    if sort.is_empty() {
        vec![without]
    } else {
        sort.to_vec()
    }
}

/// The best `limit` of `rows`; of equal ones the earlier comes first.
fn best_rows(mut rows: Vec<SentRow>, sort: &[TopSortSpec], limit: usize) -> Vec<SentRow> {
    rows.sort_by_cached_key(|row| RowRank {
        keys: row.keys.iter().cloned().map(SortKey::from).collect(),
        sort,
    });
    rows.truncate(limit);
    rows
}

struct RowRank<'a> {
    keys: Vec<SortKey>,
    sort: &'a [TopSortSpec],
}

impl Ord for RowRank<'_> {
    fn cmp(&self, other: &Self) -> Ordering {
        self.keys
            .iter()
            .zip(&other.keys)
            .zip(self.sort)
            .map(|((a, b), spec)| compare_sort_key(a, b, spec))
            .find(|ord| ord.is_ne())
            .unwrap_or(Ordering::Equal)
    }
}

impl PartialOrd for RowRank<'_> {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl PartialEq for RowRank<'_> {
    fn eq(&self, other: &Self) -> bool {
        self.cmp(other).is_eq()
    }
}

impl Eq for RowRank<'_> {}

/// The rows of several parts that a `top_hits` needs.
pub(crate) fn merge_hits(spec: &TopHitsSpec, rows: Vec<SentRow>) -> Vec<SentRow> {
    let sort = sort_or(&spec.sort, TopSortSpec::new("_score", TopSortOrder::Desc));
    best_rows(rows, &sort, spec.from.saturating_add(spec.size))
}

/// The rows of several parts that a `top_metrics` needs.
pub(crate) fn merge_metric_rows(spec: &TopMetricsSpec, rows: Vec<SentRow>) -> Vec<SentRow> {
    let sort = sort_or(&spec.sort, TopSortSpec::new("_doc", TopSortOrder::Asc));
    best_rows(rows, &sort, spec.size)
}

fn shown_sort(keys: Vec<Option<BucketKey>>) -> Vec<TopValue> {
    keys.into_iter()
        .map(|key| SortKey::from(key).into_top_value())
        .collect()
}

/// The result of a `top_hits` over `total` documents from its merged rows.
pub(crate) fn hits_of_rows(
    spec: &TopHitsSpec,
    total: u64,
    max_score: Option<f64>,
    rows: Vec<SentRow>,
) -> TopHitsResult {
    let ranked_by_score = ranks_by_score(&spec.sort);
    let hits = rows
        .into_iter()
        .skip(spec.from)
        .take(spec.size)
        .map(|row| TopHitEntry {
            sort: if ranked_by_score {
                Vec::new()
            } else {
                shown_sort(row.keys)
            },
            ..row.hit
        })
        .collect();
    TopHitsResult {
        hits: TopHitsHitsBlock {
            total: TopHitsTotal {
                value: total,
                relation: "eq".to_owned(),
            },
            max_score,
            hits,
        },
    }
}

/// The result of a `top_metrics` from its merged rows.
pub(crate) fn metrics_of_rows(rows: Vec<SentRow>) -> TopMetricsResult {
    let top = rows
        .into_iter()
        .map(|row| TopMetricEntry {
            sort: shown_sort(row.keys),
            metrics: row
                .hit
                .fields
                .into_iter()
                .map(|(name, values)| (name, values.into_iter().next().unwrap_or(TopValue::Null)))
                .collect(),
        })
        .collect();
    TopMetricsResult { top }
}

/// The rows to send for the hits with these `keys`.
pub(crate) fn rows_of_hits(
    keys: Vec<Vec<Option<BucketKey>>>,
    result: &TopHitsResult,
) -> Vec<SentRow> {
    keys.into_iter()
        .zip(&result.hits.hits)
        .map(|(keys, hit)| SentRow {
            keys,
            hit: TopHitEntry {
                sort: Vec::new(),
                ..hit.clone()
            },
        })
        .collect()
}

/// The rows to send for the metrics with these `keys`.
pub(crate) fn rows_of_metrics(
    keys: Vec<Vec<Option<BucketKey>>>,
    result: &TopMetricsResult,
) -> Vec<SentRow> {
    keys.into_iter()
        .zip(&result.top)
        .map(|(keys, entry)| SentRow {
            keys,
            hit: TopHitEntry {
                index: None,
                id: String::new(),
                score: None,
                version: None,
                seq_no: None,
                primary_term: None,
                routing: None,
                source: None,
                fields: entry
                    .metrics
                    .iter()
                    .map(|(name, value)| (name.clone(), vec![value.clone()]))
                    .collect(),
                sort: Vec::new(),
                nested: None,
            },
        })
        .collect()
}

/// The sort keys of the collected candidates, the best one first.
fn ranked_keys(heap: &BinaryHeap<RankedCandidate>) -> Vec<Vec<Option<BucketKey>>> {
    let mut ranked: Vec<&RankedCandidate> = heap.iter().collect();
    ranked.sort();
    ranked
        .into_iter()
        .map(|c| c.sort_keys.iter().cloned().map(Into::into).collect())
        .collect()
}

/// Compares two sort keys under `(order, missing)`.
///
/// Returns `Ordering::Less` when `a` should appear BEFORE `b` (i.e. `a` is better),
/// and `Ordering::Greater` when `a` is worse than `b`.
fn compare_sort_key(a: &SortKey, b: &SortKey, spec: &TopSortSpec) -> Ordering {
    match (a.is_missing(), b.is_missing()) {
        (true, true) => Ordering::Equal,
        (true, false) => match spec.missing {
            Some(TopSortMissing::First) => Ordering::Less,
            Some(TopSortMissing::Last) => Ordering::Greater,
            None => match spec.order {
                TopSortOrder::Asc => Ordering::Greater,
                TopSortOrder::Desc => Ordering::Less,
            },
        },
        (false, true) => match spec.missing {
            Some(TopSortMissing::First) => Ordering::Greater,
            Some(TopSortMissing::Last) => Ordering::Less,
            None => match spec.order {
                TopSortOrder::Asc => Ordering::Less,
                TopSortOrder::Desc => Ordering::Greater,
            },
        },
        (false, false) => match spec.order {
            TopSortOrder::Asc => a.cmp_present(b),
            TopSortOrder::Desc => b.cmp_present(a),
        },
    }
}

/// Candidate held in a bounded max-heap where the WORST hit sits at `peek()`.
#[derive(Debug)]
struct RankedCandidate {
    seg_idx: usize,
    doc_id: u32,
    score: f32,
    sort_keys: Vec<SortKey>,
    sorts: Arc<[TopSortSpec]>,
}

impl RankedCandidate {
    fn estimated_bytes(&self) -> u64 {
        let keys_bytes: usize = self.sort_keys.iter().map(SortKey::estimated_bytes).sum();
        (core::mem::size_of::<Self>() + keys_bytes) as u64
    }

    fn cmp_rank(&self, other: &Self) -> Ordering {
        for ((a, b), spec) in self
            .sort_keys
            .iter()
            .zip(other.sort_keys.iter())
            .zip(self.sorts.iter())
        {
            let ord = compare_sort_key(a, b, spec);
            if ord != Ordering::Equal {
                return ord;
            }
        }
        // Deterministic tie-breaker: lower (seg_idx, doc_id) is better (Less).
        self.seg_idx
            .cmp(&other.seg_idx)
            .then_with(|| self.doc_id.cmp(&other.doc_id))
    }
}

impl PartialEq for RankedCandidate {
    fn eq(&self, other: &Self) -> bool {
        self.seg_idx == other.seg_idx && self.doc_id == other.doc_id
    }
}

impl Eq for RankedCandidate {}

impl PartialOrd for RankedCandidate {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl Ord for RankedCandidate {
    fn cmp(&self, other: &Self) -> Ordering {
        self.cmp_rank(other)
    }
}

/// The `f64` that prints like `score` does as an `f32`.
fn shortest_f64(score: f32) -> f64 {
    score.to_string().parse().unwrap_or(f64::from(score))
}

/// Reads the single sort key for `doc_id` from a Doc Values column or special metadata field.
fn read_sort_key(
    spec: &TopSortSpec,
    dv_opt: Option<&ScopedDocValues<'_>>,
    doc_id: u32,
    score: f32,
    scratch: &mut Vec<u8>,
    ids: Option<(&dyn SegmentReader, &SecurityContext)>,
) -> QuorixResult<SortKey> {
    if spec.field == "_doc" {
        return Ok(SortKey::U64(u64::from(doc_id)));
    }
    if spec.field == "_id"
        && let Some((segment, sec)) = ids
    {
        return Ok(SortKey::String(resolve_doc_id(segment, doc_id, sec)));
    }
    if spec.field == "_score" {
        return Ok(SortKey::F64(shortest_f64(score)));
    }
    let Some(dv) = dv_opt else {
        return Ok(SortKey::Missing);
    };
    read_doc_values_as_sort_key(dv, doc_id, spec.effective_mode(), scratch)
}

/// Reads the values of `doc_id` and reduces them to the sort key of `mode`. A keyword knows only
/// the smallest and the largest value.
fn read_doc_values_as_sort_key(
    dv: &ScopedDocValues<'_>,
    doc_id: u32,
    mode: SortMode,
    scratch: &mut Vec<u8>,
) -> QuorixResult<SortKey> {
    match dv.column_kind() {
        ColumnKind::NumericI64 | ColumnKind::DateMillis => {
            let vals: Vec<i64> = dv
                .iter_doc_values_i64(doc_id)
                .map_err(|e| QuorixError::Internal {
                    reason: format!("doc_values i64 error: {e}"),
                    caused_by: None,
                })?
                .collect();
            Ok(reduce_i64(&vals, mode).map_or(SortKey::Missing, SortKey::I64))
        }
        ColumnKind::NumericU64 => {
            let vals: Vec<u64> = dv
                .iter_doc_values_u64(doc_id)
                .map_err(|e| QuorixError::Internal {
                    reason: format!("doc_values u64 error: {e}"),
                    caused_by: None,
                })?
                .collect();
            Ok(reduce_u64(&vals, mode).map_or(SortKey::Missing, SortKey::U64))
        }
        ColumnKind::NumericF64 => {
            let vals: Vec<f64> = dv
                .iter_doc_values_f64(doc_id)
                .map_err(|e| QuorixError::Internal {
                    reason: format!("doc_values f64 error: {e}"),
                    caused_by: None,
                })?
                .filter(|v| v.is_finite())
                .collect();
            Ok(reduce_f64(&vals, mode).map_or(SortKey::Missing, SortKey::F64))
        }
        ColumnKind::Boolean => {
            let vals: Vec<bool> = dv
                .iter_doc_values_bool(doc_id)
                .map_err(|e| QuorixError::Internal {
                    reason: format!("doc_values bool error: {e}"),
                    caused_by: None,
                })?
                .collect();
            Ok(reduce_bool(&vals, mode).map_or(SortKey::Missing, SortKey::Bool))
        }
        ColumnKind::SortedKeyword => {
            let mut ords = Vec::with_capacity(2);
            dv.doc_ordinals(doc_id, &mut ords)
                .map_err(|e| QuorixError::Internal {
                    reason: format!("doc_values ordinals error: {e}"),
                    caused_by: None,
                })?;
            let picked = match mode {
                SortMode::Min => ords.iter().min(),
                _ => ords.iter().max(),
            };
            let Some(&ord) = picked else {
                return Ok(SortKey::Missing);
            };
            scratch.clear();
            if dv
                .decode_ord_into(ord, scratch)
                .map_err(|e| QuorixError::Internal {
                    reason: format!("doc_values keyword decode error: {e}"),
                    caused_by: None,
                })?
            {
                let s = String::from_utf8_lossy(scratch).into_owned();
                Ok(SortKey::String(s))
            } else {
                Ok(SortKey::Missing)
            }
        }
    }
}

fn read_all_doc_values_as_top_values(
    dv: &ScopedDocValues<'_>,
    doc_id: u32,
    scratch: &mut Vec<u8>,
) -> QuorixResult<Vec<TopValue>> {
    let mut out = Vec::new();
    match dv.column_kind() {
        ColumnKind::NumericI64 | ColumnKind::DateMillis => {
            for v in dv
                .iter_doc_values_i64(doc_id)
                .map_err(|e| QuorixError::Internal {
                    reason: format!("doc_values i64 error: {e}"),
                    caused_by: None,
                })?
            {
                out.push(TopValue::I64(v));
            }
        }
        ColumnKind::NumericU64 => {
            for v in dv
                .iter_doc_values_u64(doc_id)
                .map_err(|e| QuorixError::Internal {
                    reason: format!("doc_values u64 error: {e}"),
                    caused_by: None,
                })?
            {
                out.push(TopValue::U64(v));
            }
        }
        ColumnKind::NumericF64 => {
            for v in dv
                .iter_doc_values_f64(doc_id)
                .map_err(|e| QuorixError::Internal {
                    reason: format!("doc_values f64 error: {e}"),
                    caused_by: None,
                })?
            {
                if v.is_finite() {
                    out.push(TopValue::F64(v));
                }
            }
        }
        ColumnKind::Boolean => {
            for v in dv
                .iter_doc_values_bool(doc_id)
                .map_err(|e| QuorixError::Internal {
                    reason: format!("doc_values bool error: {e}"),
                    caused_by: None,
                })?
            {
                out.push(TopValue::Bool(v));
            }
        }
        ColumnKind::SortedKeyword => {
            let mut ords = Vec::with_capacity(2);
            dv.doc_ordinals(doc_id, &mut ords)
                .map_err(|e| QuorixError::Internal {
                    reason: format!("doc_values ordinals error: {e}"),
                    caused_by: None,
                })?;
            for ord in ords {
                scratch.clear();
                if dv
                    .decode_ord_into(ord, scratch)
                    .map_err(|e| QuorixError::Internal {
                        reason: format!("doc_values keyword decode error: {e}"),
                        caused_by: None,
                    })?
                {
                    out.push(TopValue::String(
                        String::from_utf8_lossy(scratch).into_owned(),
                    ));
                }
            }
        }
    }
    Ok(out)
}

/// Simple wildcard pattern matching (`*` matches any sequence of characters).
fn wildcard_match(pattern: &str, text: &str) -> bool {
    let p = pattern.as_bytes();
    let t = text.as_bytes();
    let (mut pi, mut ti) = (0usize, 0usize);
    let mut star_pi: Option<usize> = None;
    let mut match_ti = 0usize;
    while ti < t.len() {
        if pi < p.len() && p[pi] == t[ti] {
            pi += 1;
            ti += 1;
        } else if pi < p.len() && p[pi] == b'*' {
            star_pi = Some(pi);
            pi += 1;
            match_ti = ti;
        } else if let Some(sp) = star_pi {
            pi = sp + 1;
            match_ti += 1;
            ti = match_ti;
        } else {
            return false;
        }
    }
    while pi < p.len() && p[pi] == b'*' {
        pi += 1;
    }
    pi == p.len()
}

fn source_field_allowed(field: &str, includes: &[String], excludes: &[String]) -> bool {
    if excludes.iter().any(|pat| wildcard_match(pat, field)) {
        return false;
    }
    if includes.is_empty() {
        return true;
    }
    includes.iter().any(|pat| wildcard_match(pat, field))
}

/// Zero-DOM `_source` JSON object projector applying `includes` / `excludes` wildcard patterns.
///
/// Streams raw key/value spans directly via `sonic_rs::parser::Parser` without allocating any
/// `sonic_rs::Value` or `serde_json::Value`.
pub fn filter_source_json(raw: &[u8], includes: &[String], excludes: &[String]) -> String {
    if includes.is_empty() && excludes.is_empty() {
        return String::from_utf8_lossy(raw).into_owned();
    }
    let mut parser = Parser::new(Read::from(raw));
    let Some(b'{') = parser.skip_space() else {
        return String::from_utf8_lossy(raw).into_owned();
    };

    let mut out = String::with_capacity(raw.len());
    out.push('{');
    let mut first_out = true;
    let mut key_buf = Vec::with_capacity(32);

    loop {
        match parser.skip_space() {
            Some(b'}') | None => break,
            Some(b',') => continue,
            Some(b'"') => {
                key_buf.clear();
                let key: String = match parser.parse_str(&mut key_buf) {
                    Ok(r) => (*r).to_owned(),
                    Err(_) => return String::from_utf8_lossy(raw).into_owned(),
                };
                if parser.skip_space() != Some(b':') {
                    return String::from_utf8_lossy(raw).into_owned();
                }
                while let Some(b) = parser.read.peek() {
                    if matches!(b, b' ' | b'\t' | b'\r' | b'\n') {
                        parser.read.eat(1);
                    } else {
                        break;
                    }
                }
                let val_start = parser.offset();
                if parser.skip_one(true).is_err() {
                    return String::from_utf8_lossy(raw).into_owned();
                }
                let val_end = parser.offset();
                let val_bytes = &raw[val_start..val_end.min(raw.len())];

                if source_field_allowed(&key, includes, excludes) {
                    if !first_out {
                        out.push(',');
                    }
                    first_out = false;
                    if let Ok(quoted_key) = serde_json::to_string(&key) {
                        out.push_str(&quoted_key);
                    } else {
                        out.push('"');
                        out.push_str(&key);
                        out.push('"');
                    }
                    out.push(':');
                    out.push_str(&String::from_utf8_lossy(val_bytes));
                }
            }
            Some(_) => {
                return String::from_utf8_lossy(raw).into_owned();
            }
        }
    }
    out.push('}');
    out
}

fn project_source_bytes(bytes: &[u8], spec: &TopHitsSourceSpec) -> Option<RawJsonSource> {
    match spec {
        TopHitsSourceSpec::None => None,
        TopHitsSourceSpec::All => Some(RawJsonSource(String::from_utf8_lossy(bytes).into_owned())),
        TopHitsSourceSpec::Filter { includes, excludes } => {
            Some(RawJsonSource(filter_source_json(bytes, includes, excludes)))
        }
    }
}

/// Resolves document `_id` from the segment's primary index, falling back to numeric `doc_id`.
fn resolve_doc_id(segment: &dyn SegmentReader, doc_id: u32, sec: &SecurityContext) -> String {
    if let Some(id) = segment.primary_id_for_doc(doc_id, sec) {
        return id.to_owned();
    }
    for (id, entry) in segment.id_primary_index(sec).iter().flatten() {
        if entry.doc_id == doc_id {
            return id.to_owned();
        }
    }
    doc_id.to_string()
}

// ============================================================================
// top_hits
// ============================================================================

/// Collector for `top_hits` maintaining a bounded priority queue (`from + size`) and deferring
/// `_source` fetches strictly to winning `from..from+size` hits.
pub struct TopHitsCollector {
    spec: TopHitsSpec,
    sorts: Arc<[TopSortSpec]>,
    cap: usize,
    total_hits: u64,
    /// Whether the scores of the documents matter for the order or the output.
    uses_scores: bool,
    max_score: f32,
    heap: BinaryHeap<RankedCandidate>,
    reserved_bytes: u64,
    /// Path of the nested documents the hits are, when the aggregation sits below `nested`.
    nested_path: Option<String>,
    /// Index of every scanned segment, by segment position.
    index_names: BTreeMap<usize, String>,
}

/// Whether the hits of a `top_hits` are ordered by their score alone, which is also the meaning
/// of an explicit descending `_score`.
fn ranks_by_score(sort: &[TopSortSpec]) -> bool {
    match sort {
        [] => true,
        [only] => only.field == "_score" && only.order == TopSortOrder::Desc,
        _ => false,
    }
}

impl TopHitsCollector {
    /// Creates a new `top_hits` collector, reserving bounded queue memory up front.
    pub fn new(spec: TopHitsSpec, tracker: &mut AggMemoryTracker<'_>) -> QuorixResult<Self> {
        let cap = spec.from.saturating_add(spec.size);
        if cap == 0 {
            return Err(QuorixError::IllegalArgument {
                reason: "numHits must be > 0; please use TotalHitCountCollectorManager if you \
                         just need the total hit count"
                    .to_owned(),
            });
        }
        let sorts_vec = if spec.sort.is_empty() {
            vec![TopSortSpec::new("_score", TopSortOrder::Desc)]
        } else {
            spec.sort.clone()
        };
        let sorts: Arc<[TopSortSpec]> = sorts_vec.into();
        let entry_est = (core::mem::size_of::<RankedCandidate>()
            + sorts.len() * core::mem::size_of::<SortKey>()) as u64;
        let base_reserve = (cap as u64).saturating_mul(entry_est);
        tracker.reserve(base_reserve)?;
        let uses_scores = spec.track_scores || sorts.iter().any(|s| s.field == "_score");
        Ok(Self {
            spec,
            sorts,
            cap,
            total_hits: 0,
            uses_scores,
            max_score: f32::NEG_INFINITY,
            heap: BinaryHeap::with_capacity(cap.min(1024)),
            reserved_bytes: base_reserve,
            nested_path: None,
            index_names: BTreeMap::new(),
        })
    }

    /// Scans one segment's matching documents (filtered by `fill_mask` and `effective_live_docs`).
    pub fn accumulate_segment<F>(
        &mut self,
        seg_idx: usize,
        segment: &dyn SegmentReader,
        sec: &SecurityContext,
        ctx: AggContext<'_>,
        tracker: &mut AggMemoryTracker<'_>,
        fill_mask: &mut F,
    ) -> QuorixResult<()>
    where
        F: FnMut(usize, u32, &mut SelectionMask),
    {
        if self.nested_path.is_none() {
            self.nested_path = ctx.nested_path().map(str::to_owned);
        }
        if let Some(name) = ctx.index_name(ctx.owner(seg_idx)) {
            self.index_names.insert(seg_idx, name.to_owned());
        }
        let live = segment.effective_live_docs(sec);
        let max_doc = live.max_doc();
        if max_doc == 0 {
            return Ok(());
        }
        let sort_dvs: Vec<Option<ScopedDocValues<'_>>> = self
            .sorts
            .iter()
            .map(|s| {
                if s.field == "_score" || s.field == "_doc" || s.field == "_id" {
                    None
                } else {
                    segment
                        .field_id_by_name(&s.field, sec)
                        .and_then(|id| segment.doc_values(id, sec))
                }
            })
            .collect();

        let mut mask = SelectionMask::new_empty();
        let mut scratch = Vec::with_capacity(32);
        let mut base_doc = 0_u32;

        while base_doc < max_doc {
            mask.clear_all();
            fill_mask(seg_idx, base_doc, &mut mask);
            let remaining = (max_doc - base_doc) as usize;
            if remaining < MICRO_BATCH_DOCS {
                mask.mask_tail(remaining);
            }
            if !mask.is_empty() {
                for (wi, &word) in mask.as_words().iter().enumerate() {
                    let mut w = word;
                    while w != 0 {
                        let tz = w.trailing_zeros();
                        let offset = (wi * 64 + tz as usize) as u32;
                        if offset >= MICRO_BATCH_DOCS as u32 {
                            break;
                        }
                        let doc_id = base_doc + offset;
                        if live.is_live(doc_id) {
                            self.total_hits = self.total_hits.saturating_add(1);
                            let score = if self.uses_scores {
                                scored_doc(&ctx, segment, seg_idx, doc_id, sec)
                            } else {
                                0.0
                            };
                            self.max_score = self.max_score.max(score);
                            if self.cap > 0 {
                                let mut sort_keys = Vec::with_capacity(self.sorts.len());
                                for (s_spec, dv_opt) in self.sorts.iter().zip(&sort_dvs) {
                                    sort_keys.push(read_sort_key(
                                        s_spec,
                                        dv_opt.as_ref(),
                                        doc_id,
                                        score,
                                        &mut scratch,
                                        Some((segment, sec)),
                                    )?);
                                }
                                let cand = RankedCandidate {
                                    seg_idx,
                                    doc_id,
                                    score,
                                    sort_keys,
                                    sorts: Arc::clone(&self.sorts),
                                };
                                self.push_candidate(cand, tracker)?;
                            }
                        }
                        w &= w - 1;
                    }
                }
            }
            let Some(next) = base_doc.checked_add(MICRO_BATCH_DOCS as u32) else {
                break;
            };
            base_doc = next;
        }
        Ok(())
    }

    fn push_candidate(
        &mut self,
        cand: RankedCandidate,
        tracker: &mut AggMemoryTracker<'_>,
    ) -> QuorixResult<()> {
        if self.heap.len() < self.cap {
            let extra = cand.estimated_bytes();
            let projected = self.heap_bytes().saturating_add(extra);
            if projected > self.reserved_bytes {
                tracker.reserve(projected - self.reserved_bytes)?;
                self.reserved_bytes = projected;
            }
            self.heap.push(cand);
        } else if let Some(worst) = self.heap.peek()
            && cand.cmp_rank(worst) == Ordering::Less
        {
            self.heap.pop();
            self.heap.push(cand);
        }
        Ok(())
    }

    /// Adds a single live, matching document to this collector (used by one-pass batched execution).
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn push_doc(
        &mut self,
        seg_idx: usize,
        doc_id: u32,
        segment: &dyn SegmentReader,
        sec: &SecurityContext,
        ctx: AggContext<'_>,
        sort_dvs: &[Option<&ScopedDocValues<'_>>],
        scratch: &mut Vec<u8>,
        tracker: &mut AggMemoryTracker<'_>,
    ) -> QuorixResult<()> {
        if self.nested_path.is_none() {
            self.nested_path = ctx.nested_path().map(str::to_owned);
        }
        if let Some(name) = ctx.index_name(ctx.owner(seg_idx)) {
            self.index_names
                .entry(seg_idx)
                .or_insert_with(|| name.to_owned());
        }
        self.total_hits = self.total_hits.saturating_add(1);
        let score = if self.uses_scores {
            scored_doc(&ctx, segment, seg_idx, doc_id, sec)
        } else {
            0.0
        };
        self.max_score = self.max_score.max(score);
        if self.cap > 0 {
            let mut sort_keys = Vec::with_capacity(self.sorts.len());
            for (s_spec, dv_opt) in self.sorts.iter().zip(sort_dvs) {
                sort_keys.push(read_sort_key(
                    s_spec,
                    *dv_opt,
                    doc_id,
                    score,
                    scratch,
                    Some((segment, sec)),
                )?);
            }
            let cand = RankedCandidate {
                seg_idx,
                doc_id,
                score,
                sort_keys,
                sorts: Arc::clone(&self.sorts),
            };
            self.push_candidate(cand, tracker)?;
        }
        Ok(())
    }

    /// The sort keys of the collected hits, the best one first.
    pub(crate) fn ranked_keys(&self) -> Vec<Vec<Option<BucketKey>>> {
        ranked_keys(&self.heap)
    }

    fn heap_bytes(&self) -> u64 {
        self.heap.iter().map(RankedCandidate::estimated_bytes).sum()
    }

    fn select_winners(self) -> (HitTotals, TopHitsSpec, Vec<RankedCandidate>) {
        let totals = HitTotals {
            count: self.total_hits,
            max_score: self.max_score,
        };
        let sorted = self.heap.into_sorted_vec();
        let winners: Vec<RankedCandidate> = sorted
            .into_iter()
            .skip(self.spec.from)
            .take(self.spec.size)
            .collect();
        (totals, self.spec, winners)
    }

    fn origin(&self) -> HitOrigin {
        HitOrigin {
            nested_path: self.nested_path.clone(),
            index_names: self.index_names.clone(),
        }
    }

    /// Finalizes `top_hits` synchronously, fetching `_source` **only** for winning `from..from+size`
    /// hits by polling the ready `BoxFuture` returned by `SegmentReader::fetch_stored_sources`
    /// with [`Waker::noop`].
    pub fn finalize_sync(
        self,
        segments: &[Arc<dyn SegmentReader>],
        sec: &SecurityContext,
    ) -> QuorixResult<TopHitsResult> {
        let origin = self.origin();
        let (totals, spec, winners) = self.select_winners();
        let fetched_sources =
            if matches!(spec.source, TopHitsSourceSpec::None) || winners.is_empty() {
                vec![None; winners.len()]
            } else {
                fetch_winning_sources_sync(&winners, segments, sec)?
            };
        build_top_hits_result(
            totals,
            &spec,
            winners,
            fetched_sources,
            segments,
            sec,
            &origin,
        )
    }

    /// Finalizes `top_hits` asynchronously, `.await`ing `SegmentReader::fetch_stored_sources`
    /// strictly for winning `from..from+size` hits.
    pub async fn finalize_async(
        self,
        segments: &[Arc<dyn SegmentReader>],
        sec: &SecurityContext,
    ) -> QuorixResult<TopHitsResult> {
        let origin = self.origin();
        let (totals, spec, winners) = self.select_winners();
        let fetched_sources =
            if matches!(spec.source, TopHitsSourceSpec::None) || winners.is_empty() {
                vec![None; winners.len()]
            } else {
                fetch_winning_sources_async(&winners, segments, sec).await?
            };
        build_top_hits_result(
            totals,
            &spec,
            winners,
            fetched_sources,
            segments,
            sec,
            &origin,
        )
    }
}

/// Groups winning `(seg_idx, doc_id)` pairs by segment for batched `fetch_stored_sources` calls.
fn group_winners_by_segment(winners: &[RankedCandidate]) -> BTreeMap<usize, Vec<(usize, u32)>> {
    let mut grouped: BTreeMap<usize, Vec<(usize, u32)>> = BTreeMap::new();
    for (winner_idx, cand) in winners.iter().enumerate() {
        grouped
            .entry(cand.seg_idx)
            .or_default()
            .push((winner_idx, cand.doc_id));
    }
    grouped
}

type SourceFetchTrace = Vec<(usize, Vec<u32>)>;

std::thread_local! {
    static SOURCE_FETCH_TRACE: std::cell::RefCell<Option<SourceFetchTrace>> =
        const { std::cell::RefCell::new(None) };
}

/// Enables thread-local recording of batched `(seg_idx, doc_ids)` `_source` fetches for tests.
#[doc(hidden)]
pub fn start_source_fetch_trace() {
    SOURCE_FETCH_TRACE.with(|cell| {
        *cell.borrow_mut() = Some(Vec::new());
    });
}

/// Stops thread-local recording and returns all `(seg_idx, doc_ids)` batches fetched.
#[doc(hidden)]
#[must_use]
pub fn take_source_fetch_trace() -> Vec<(usize, Vec<u32>)> {
    SOURCE_FETCH_TRACE.with(|cell| cell.borrow_mut().take().unwrap_or_default())
}

fn record_source_fetch(seg_idx: usize, doc_ids: &[u32]) {
    SOURCE_FETCH_TRACE.with(|cell| {
        if let Some(log) = cell.borrow_mut().as_mut() {
            log.push((seg_idx, doc_ids.to_vec()));
        }
    });
}

fn fetch_winning_sources_sync(
    winners: &[RankedCandidate],
    segments: &[Arc<dyn SegmentReader>],
    sec: &SecurityContext,
) -> QuorixResult<Vec<Option<Vec<u8>>>> {
    let mut out: Vec<Option<Vec<u8>>> = vec![None; winners.len()];
    let grouped = group_winners_by_segment(winners);
    let waker = Waker::noop();
    let mut cx = Context::from_waker(waker);

    for (seg_idx, entries) in grouped {
        let Some(segment) = segments.get(seg_idx) else {
            continue;
        };
        let doc_ids: Vec<u32> = entries.iter().map(|&(_, d)| d).collect();
        record_source_fetch(seg_idx, &doc_ids);
        let mut fut = segment.fetch_stored_sources(&doc_ids, sec);
        let batch = match fut.as_mut().poll(&mut cx) {
            Poll::Ready(res) => res?,
            Poll::Pending => {
                return Err(QuorixError::Internal {
                    reason: "SegmentReader::fetch_stored_sources returned Poll::Pending in sync execute_aggs; use execute_aggs_async".to_owned(),
                    caused_by: None,
                });
            }
        };
        for ((winner_idx, _), src_opt) in entries.into_iter().zip(batch) {
            out[winner_idx] = src_opt.map(|b| b.as_ref().to_vec());
        }
    }
    Ok(out)
}

async fn fetch_winning_sources_async(
    winners: &[RankedCandidate],
    segments: &[Arc<dyn SegmentReader>],
    sec: &SecurityContext,
) -> QuorixResult<Vec<Option<Vec<u8>>>> {
    let mut out: Vec<Option<Vec<u8>>> = vec![None; winners.len()];
    let grouped = group_winners_by_segment(winners);

    for (seg_idx, entries) in grouped {
        let Some(segment) = segments.get(seg_idx) else {
            continue;
        };
        let doc_ids: Vec<u32> = entries.iter().map(|&(_, d)| d).collect();
        record_source_fetch(seg_idx, &doc_ids);
        let batch = segment.fetch_stored_sources(&doc_ids, sec).await?;
        for ((winner_idx, _), src_opt) in entries.into_iter().zip(batch) {
            out[winner_idx] = src_opt.map(|b| b.as_ref().to_vec());
        }
    }
    Ok(out)
}

/// Where the documents of a `top_hits` come from.
struct HitOrigin {
    nested_path: Option<String>,
    index_names: BTreeMap<usize, String>,
}

/// Number and best score of all documents a `top_hits` has seen.
#[derive(Clone, Copy)]
struct HitTotals {
    count: u64,
    max_score: f32,
}

/// The score of `doc`; a nested child takes the score of its root document.
fn scored_doc(
    ctx: &AggContext<'_>,
    segment: &dyn SegmentReader,
    seg_idx: usize,
    doc: u32,
    sec: &SecurityContext,
) -> f32 {
    let target = if ctx.nested_path().is_some() {
        segment
            .block_join(sec)
            .and_then(|bj| bj.parent_bitset(0).and_then(|pb| pb.next_set_bit(doc)))
            .unwrap_or(doc)
    } else {
        doc
    };
    ctx.score(seg_idx, target)
}

/// `_id` of the root document of a nested document and its `_nested` place in it.
fn nested_identity(
    segment: &dyn SegmentReader,
    doc: u32,
    path: &str,
    sec: &SecurityContext,
) -> (String, Option<serde_json::Value>) {
    let fields: Vec<&str> = path.split('.').collect();
    let root = segment
        .block_join(sec)
        .and_then(|bj| bj.parent_bitset(0).and_then(|pb| pb.next_set_bit(doc)))
        .unwrap_or(doc);
    let id = resolve_doc_id(segment, root, sec);
    let offsets = quorix_query::nested_offsets(segment, sec, doc, fields.len() - 1);
    let mut identity: Option<serde_json::Value> = None;
    for (i, field) in fields.iter().enumerate().rev() {
        let mut entry = serde_json::json!({
            "field": field,
            "offset": offsets.get(i).copied().unwrap_or(0),
        });
        if let Some(child) = identity.take() {
            entry["_nested"] = child;
        }
        identity = Some(entry);
    }
    (id, identity)
}

fn build_top_hits_result(
    totals: HitTotals,
    spec: &TopHitsSpec,
    winners: Vec<RankedCandidate>,
    fetched_sources: Vec<Option<Vec<u8>>>,
    segments: &[Arc<dyn SegmentReader>],
    sec: &SecurityContext,
    origin: &HitOrigin,
) -> QuorixResult<TopHitsResult> {
    let ranked_by_score = ranks_by_score(&spec.sort);
    let show_scores = ranked_by_score || spec.track_scores;
    let mut hits = Vec::with_capacity(winners.len());
    let mut scratch = Vec::with_capacity(32);

    for (cand, raw_src) in winners.into_iter().zip(fetched_sources) {
        let segment = &segments[cand.seg_idx];
        let (id, nested) = match origin.nested_path.as_deref() {
            Some(path) => nested_identity(segment.as_ref(), cand.doc_id, path, sec),
            None => (resolve_doc_id(segment.as_ref(), cand.doc_id, sec), None),
        };
        // Only the hit of a whole document names its routing.
        let routing = segment
            .field_id_by_name(ROUTING_COLUMN, sec)
            .filter(|_| nested.is_none())
            .and_then(|fid| segment.doc_values(fid, sec))
            .and_then(|dv| dv.doc_terms(cand.doc_id).ok())
            .and_then(|terms| terms.into_iter().next())
            .and_then(|term| String::from_utf8(term).ok());
        let source = raw_src.and_then(|bytes| project_source_bytes(&bytes, &spec.source));

        let mut fields = BTreeMap::new();
        for dv_field in &spec.docvalue_fields {
            if let Some(fid) = segment.field_id_by_name(dv_field, sec)
                && let Some(dv) = segment.doc_values(fid, sec)
            {
                let vals = read_all_doc_values_as_top_values(&dv, cand.doc_id, &mut scratch)?;
                if !vals.is_empty() {
                    fields.insert(dv_field.clone(), vals);
                }
            }
        }
        let sort = if ranked_by_score {
            Vec::new()
        } else {
            cand.sort_keys
                .into_iter()
                .map(SortKey::into_top_value)
                .collect()
        };

        hits.push(TopHitEntry {
            index: origin.index_names.get(&cand.seg_idx).cloned(),
            id,
            score: show_scores.then(|| shortest_f64(cand.score)),
            version: spec.version.then_some(1),
            seq_no: spec.seq_no_primary_term.then_some(u64::from(cand.doc_id)),
            primary_term: spec.seq_no_primary_term.then_some(1),
            routing,
            source,
            fields,
            sort,
            nested,
        });
    }

    Ok(TopHitsResult {
        hits: TopHitsHitsBlock {
            total: TopHitsTotal {
                value: totals.count,
                relation: "eq".to_owned(),
            },
            max_score: (show_scores && totals.count > 0).then(|| shortest_f64(totals.max_score)),
            hits,
        },
    })
}

// ============================================================================
// top_metrics (Zero _source fetch — Doc Values only)
// ============================================================================

/// Collector for `top_metrics` reading strictly from Doc Values (zero `_source` fetches).
pub struct TopMetricsCollector {
    spec: TopMetricsSpec,
    sorts: Arc<[TopSortSpec]>,
    heap: BinaryHeap<RankedCandidate>,
    reserved_bytes: u64,
}

impl TopMetricsCollector {
    /// Creates a new `top_metrics` collector bounded to `spec.size`.
    pub fn new(spec: TopMetricsSpec, tracker: &mut AggMemoryTracker<'_>) -> QuorixResult<Self> {
        let sorts_vec = if spec.sort.is_empty() {
            vec![TopSortSpec::new("_doc", TopSortOrder::Asc)]
        } else {
            spec.sort.clone()
        };
        let sorts: Arc<[TopSortSpec]> = sorts_vec.into();
        let entry_est = (core::mem::size_of::<RankedCandidate>()
            + sorts.len() * core::mem::size_of::<SortKey>()) as u64;
        let base_reserve = (spec.size as u64).saturating_mul(entry_est);
        tracker.reserve(base_reserve)?;
        let heap_cap = spec.size.min(1024);
        Ok(Self {
            spec,
            sorts,
            heap: BinaryHeap::with_capacity(heap_cap),
            reserved_bytes: base_reserve,
        })
    }

    /// Scans one segment's matching documents using Doc Values only.
    pub fn accumulate_segment<F>(
        &mut self,
        seg_idx: usize,
        segment: &dyn SegmentReader,
        sec: &SecurityContext,
        ctx: AggContext<'_>,
        tracker: &mut AggMemoryTracker<'_>,
        fill_mask: &mut F,
    ) -> QuorixResult<()>
    where
        F: FnMut(usize, u32, &mut SelectionMask),
    {
        if self.spec.size == 0 {
            return Ok(());
        }
        let live = segment.effective_live_docs(sec);
        let max_doc = live.max_doc();
        if max_doc == 0 {
            return Ok(());
        }
        let sort_dvs: Vec<Option<ScopedDocValues<'_>>> = self
            .sorts
            .iter()
            .map(|s| {
                if s.field == "_score" || s.field == "_doc" || s.field == "_id" {
                    None
                } else {
                    segment
                        .field_id_by_name(&s.field, sec)
                        .and_then(|id| segment.doc_values(id, sec))
                }
            })
            .collect();

        let by_score = self.sorts.iter().any(|s| s.field == "_score");
        let mut mask = SelectionMask::new_empty();
        let mut scratch = Vec::with_capacity(32);
        let mut base_doc = 0_u32;

        while base_doc < max_doc {
            mask.clear_all();
            fill_mask(seg_idx, base_doc, &mut mask);
            let remaining = (max_doc - base_doc) as usize;
            if remaining < MICRO_BATCH_DOCS {
                mask.mask_tail(remaining);
            }
            if !mask.is_empty() {
                for (wi, &word) in mask.as_words().iter().enumerate() {
                    let mut w = word;
                    while w != 0 {
                        let tz = w.trailing_zeros();
                        let offset = (wi * 64 + tz as usize) as u32;
                        if offset >= MICRO_BATCH_DOCS as u32 {
                            break;
                        }
                        let doc_id = base_doc + offset;
                        if live.is_live(doc_id) {
                            let score = if by_score {
                                scored_doc(&ctx, segment, seg_idx, doc_id, sec)
                            } else {
                                0.0
                            };
                            let mut sort_keys = Vec::with_capacity(self.sorts.len());
                            for (s_spec, dv_opt) in self.sorts.iter().zip(&sort_dvs) {
                                sort_keys.push(read_sort_key(
                                    s_spec,
                                    dv_opt.as_ref(),
                                    doc_id,
                                    score,
                                    &mut scratch,
                                    Some((segment, sec)),
                                )?);
                            }
                            let cand = RankedCandidate {
                                seg_idx,
                                doc_id,
                                score,
                                sort_keys,
                                sorts: Arc::clone(&self.sorts),
                            };
                            self.push_candidate(cand, tracker)?;
                        }
                        w &= w - 1;
                    }
                }
            }
            let Some(next) = base_doc.checked_add(MICRO_BATCH_DOCS as u32) else {
                break;
            };
            base_doc = next;
        }
        Ok(())
    }

    fn push_candidate(
        &mut self,
        cand: RankedCandidate,
        tracker: &mut AggMemoryTracker<'_>,
    ) -> QuorixResult<()> {
        if self.heap.len() < self.spec.size {
            let extra = cand.estimated_bytes();
            let projected = self
                .heap
                .iter()
                .map(RankedCandidate::estimated_bytes)
                .sum::<u64>()
                .saturating_add(extra);
            if projected > self.reserved_bytes {
                tracker.reserve(projected - self.reserved_bytes)?;
                self.reserved_bytes = projected;
            }
            self.heap.push(cand);
        } else if let Some(worst) = self.heap.peek()
            && cand.cmp_rank(worst) == Ordering::Less
        {
            self.heap.pop();
            self.heap.push(cand);
        }
        Ok(())
    }

    /// The sort keys of the collected rows, the best one first.
    pub(crate) fn ranked_keys(&self) -> Vec<Vec<Option<BucketKey>>> {
        ranked_keys(&self.heap)
    }

    /// Finalizes `top_metrics` strictly from Doc Values without touching `_source`.
    pub fn finalize(
        self,
        segments: &[Arc<dyn SegmentReader>],
        sec: &SecurityContext,
    ) -> QuorixResult<TopMetricsResult> {
        let winners = self.heap.into_sorted_vec();
        let mut top = Vec::with_capacity(winners.len());
        let mut scratch = Vec::with_capacity(32);

        for cand in winners {
            let segment = &segments[cand.seg_idx];
            let mut metrics = BTreeMap::new();
            for m in &self.spec.metrics {
                let val = if let Some(fid) = segment.field_id_by_name(&m.field, sec)
                    && let Some(dv) = segment.doc_values(fid, sec)
                {
                    read_doc_values_as_sort_key(&dv, cand.doc_id, SortMode::Min, &mut scratch)?
                        .into_top_value()
                } else {
                    TopValue::Null
                };
                metrics.insert(m.field.clone(), val);
            }
            top.push(TopMetricEntry {
                sort: cand
                    .sort_keys
                    .into_iter()
                    .map(SortKey::into_top_value)
                    .collect(),
                metrics,
            });
        }
        Ok(TopMetricsResult { top })
    }
}
