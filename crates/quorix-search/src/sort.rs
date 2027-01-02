//! Per-1024-doc-window DocValues sort key extraction, comparison, `search_after` cursor
//! filtering, and `docvalue_fields` extraction.

use std::cmp::Ordering;
use std::collections::BTreeMap;

use quorix_common::sort_mode::{reduce_bool, reduce_f64, reduce_i64, reduce_u64};
use quorix_common::{CancellationToken, QuorixError, QuorixResult, SecurityContext};
use quorix_index::{ColumnKind, ScopedDocValues, SegmentReader};
use quorix_query::{MICRO_BATCH_DOCS, SelectionMask, geo_distance_meters};

use crate::numeric_type::NumericCast;
use crate::request::{
    DocValueFieldSpec, ScriptSortType, SortField, SortMissing, SortMode, SortOrder, SortSpec,
};
use crate::response::{FieldValue, SortValue};

/// Internal candidate hit carrying its extracted sort key vector for bounded Top-K merging.
#[derive(Debug, Clone)]
pub struct SortCandidate {
    /// Segment ordinal inside the shard slice.
    pub segment_index: usize,
    /// Segment-local document ID.
    pub doc_id: u32,
    /// Relevance score (always recorded internally; omitted from response if not requested).
    pub score: f32,
    /// Extracted sort keys aligned 1:1 with the effective `SortSpec` slice.
    pub sort_keys: Vec<SortValue>,
    /// What each `rescore` clause did to the score; recorded only for `explain`.
    pub rescore_trace: Option<Box<[RescoreStep]>>,
}

/// One `rescore` clause applied to a candidate.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RescoreStep {
    /// Score before the clause.
    pub first: f32,
    /// Whether the candidate was among the rescored window.
    pub in_window: bool,
    /// Score of the rescore query, when it matched the candidate.
    pub second: Option<f32>,
}

/// Validates `search_after` length against the effective sort specification length.
pub fn validate_search_after(
    sort_specs: &[SortSpec],
    search_after: Option<&[SortValue]>,
) -> QuorixResult<()> {
    let Some(cursor) = search_after else {
        return Ok(());
    };
    let expected = if sort_specs.is_empty() {
        1
    } else {
        sort_specs.len()
    };
    if cursor.len() != expected {
        return Err(QuorixError::IllegalArgument {
            reason: format!(
                "search_after has {} values but sort clause expects {expected}",
                cursor.len()
            ),
        });
    }
    Ok(())
}

/// Returns the effective sort specification list (defaulting empty `sort` to `[_score DESC]`).
#[must_use]
pub fn effective_sort_specs(sort: &[SortSpec]) -> Vec<SortSpec> {
    if sort.is_empty() {
        vec![SortSpec::score_desc()]
    } else {
        sort.to_vec()
    }
}

/// Returns the effective sort specification list for PIT / Scroll pagination, automatically
/// appending `_shard_doc ASC` as a deterministic tie-breaker when not already present.
#[must_use]
pub fn effective_sort_specs_with_shard_doc(sort: &[SortSpec]) -> Vec<SortSpec> {
    let mut specs = effective_sort_specs(sort);
    if !specs.iter().any(|s| s.field == SortField::ShardDoc) {
        specs.push(SortSpec::shard_doc_asc());
    }
    specs
}

/// Returns `true` when `sort` requires computing relevance scores (`needs_score`).
#[must_use]
pub fn sort_needs_score(sort: &[SortSpec]) -> bool {
    sort.is_empty() || sort.iter().any(|s| s.field == SortField::Score)
}

/// Returns `true` when the request can take the fast score-only `execute_top_k_on_shard` path.
#[must_use]
pub fn is_fast_score_only_sort(sort: &[SortSpec]) -> bool {
    if sort.is_empty() {
        return true;
    }
    sort.len() == 1 && sort[0].field == SortField::Score && sort[0].order == SortOrder::Desc
}

/// Returns `true` when `spec` sorts by the document `_id` metadata field.
#[must_use]
pub fn is_id_sort_spec(spec: &SortSpec) -> bool {
    matches!(&spec.field, SortField::Field(name) if name == "_id")
}

/// Compares the leading `len` sort keys of two key vectors (the keys that precede the first
/// `_id` key). Returns the first non-equal ordering, or `Equal` when the prefixes tie.
#[must_use]
pub(crate) fn compare_key_prefix(
    a: &[SortValue],
    b: &[SortValue],
    sort_specs: &[SortSpec],
    len: usize,
) -> Ordering {
    for ((va, vb), spec) in a.iter().zip(b.iter()).zip(sort_specs.iter()).take(len) {
        let ord = compare_sort_value(va, vb, spec);
        if ord != Ordering::Equal {
            return ord;
        }
    }
    Ordering::Equal
}

/// Resolves document `_id` strings for one segment through the [`SecurityContext`]-scoped
/// reader, falling back to a one-time scan of the primary id index when the reader has no O(1)
/// doc-id to id table. Documents invisible to the context resolve to their ordinal like the
/// fetch phase does.
pub(crate) struct SegmentIdResolver<'a> {
    segment: &'a dyn SegmentReader,
    sec: &'a SecurityContext,
    scanned: Option<Option<ScannedIds>>,
}

/// Compact fallback table: every id of the segment in one arena plus `(start, len)` spans, so a
/// reader without an O(1) table pays the id bytes and 24 bytes per document, not one heap
/// `String` per document.
struct ScannedIds {
    arena: String,
    spans: std::collections::HashMap<u32, (usize, usize)>,
}

impl<'a> SegmentIdResolver<'a> {
    pub(crate) fn new(segment: &'a dyn SegmentReader, sec: &'a SecurityContext) -> Self {
        Self {
            segment,
            sec,
            scanned: None,
        }
    }

    /// Runs `f` on the `_id` of `doc_id` without allocating when the reader can lend it.
    pub(crate) fn with_id<R>(&mut self, doc_id: u32, f: impl FnOnce(&str) -> R) -> R {
        if let Some(id) = self.segment.primary_id_for_doc(doc_id, self.sec) {
            return f(id);
        }
        let (segment, sec) = (self.segment, self.sec);
        let table = self.scanned.get_or_insert_with(|| {
            let id_index = segment.id_primary_index(sec);
            if !id_index.is_present() {
                return None;
            }
            let mut table = ScannedIds {
                arena: String::new(),
                spans: std::collections::HashMap::new(),
            };
            for (id, entry) in id_index.iter().flatten() {
                if let std::collections::hash_map::Entry::Vacant(slot) =
                    table.spans.entry(entry.doc_id)
                {
                    slot.insert((table.arena.len(), id.len()));
                    table.arena.push_str(id);
                }
            }
            Some(table)
        });
        match table.as_ref().and_then(|t| {
            t.spans
                .get(&doc_id)
                .map(|&(start, len)| &t.arena[start..start + len])
        }) {
            Some(id) => f(id),
            None => f(&doc_id.to_string()),
        }
    }

    /// Returns the `_id` of `doc_id` as an owned string.
    pub(crate) fn id(&mut self, doc_id: u32) -> String {
        self.with_id(doc_id, str::to_owned)
    }
}

/// Orders a borrowed `_id` against an already resolved `_id` sort key (raw UTF-8 bytes, honoring
/// the sort direction). Returns `Equal` when the key is not a resolved keyword.
pub(crate) fn compare_id_to_key(id: &str, key: Option<&SortValue>, spec: &SortSpec) -> Ordering {
    let Some(SortValue::Keyword(other)) = key else {
        return Ordering::Equal;
    };
    let raw = id.as_bytes().cmp(other.as_bytes());
    match spec.order {
        SortOrder::Asc => raw,
        SortOrder::Desc => raw.reverse(),
    }
}

/// Compares two [`SortValue`]s for a single [`SortSpec`] (returns `Ordering::Less` when `a`
/// should appear *before* `b` in the final result list).
#[must_use]
pub fn compare_sort_value(a: &SortValue, b: &SortValue, spec: &SortSpec) -> Ordering {
    match (a.is_missing(), b.is_missing()) {
        (true, true) => return Ordering::Equal,
        (true, false) => {
            // OpenSearch replaces missing `_geo_distance` values with `+Infinity`, so they sort
            // last ascending and first descending.
            if matches!(spec.field, SortField::GeoDistance(_)) {
                return match spec.order {
                    SortOrder::Asc => Ordering::Greater,
                    SortOrder::Desc => Ordering::Less,
                };
            }
            return match spec.missing {
                SortMissing::First => Ordering::Less,
                SortMissing::Last => Ordering::Greater,
                SortMissing::Custom(_) => Ordering::Greater,
            };
        }
        (false, true) => {
            if matches!(spec.field, SortField::GeoDistance(_)) {
                return match spec.order {
                    SortOrder::Asc => Ordering::Less,
                    SortOrder::Desc => Ordering::Greater,
                };
            }
            return match spec.missing {
                SortMissing::First => Ordering::Greater,
                SortMissing::Last => Ordering::Less,
                SortMissing::Custom(_) => Ordering::Less,
            };
        }
        (false, false) => {}
    }

    let raw_cmp = match (a, b) {
        // `_id` compares as raw UTF-8 bytes (Lucene `BytesRef` order), never as an IP address.
        (SortValue::Keyword(x), SortValue::Keyword(y)) if is_id_sort_spec(spec) => {
            x.as_bytes().cmp(y.as_bytes())
        }
        _ => compare_present_values(a, b),
    };
    match spec.order {
        SortOrder::Asc => raw_cmp,
        SortOrder::Desc => raw_cmp.reverse(),
    }
}

#[inline]
fn ip_to_sort_bytes(ip: std::net::IpAddr) -> [u8; 16] {
    match ip {
        std::net::IpAddr::V4(v4) => v4.to_ipv6_mapped().octets(),
        std::net::IpAddr::V6(v6) => v6.octets(),
    }
}

#[inline]
fn looks_like_ip(s: &str) -> bool {
    s.bytes()
        .next()
        .is_some_and(|b| b.is_ascii_hexdigit() || b == b':')
        && (s.contains('.') || s.contains(':'))
}

fn normalize_ip_display(raw: &str) -> String {
    match raw.parse::<std::net::IpAddr>() {
        Ok(std::net::IpAddr::V4(v4)) => v4.to_string(),
        Ok(std::net::IpAddr::V6(v6)) => match v6.to_ipv4_mapped() {
            Some(v4) => v4.to_string(),
            None => v6.to_string(),
        },
        Err(_) => raw.to_owned(),
    }
}

fn compare_present_values(a: &SortValue, b: &SortValue) -> Ordering {
    match (a, b) {
        (SortValue::Score(x), SortValue::Score(y)) => x.total_cmp(y),
        (SortValue::Doc(x), SortValue::Doc(y)) => x.cmp(y),
        (SortValue::ShardDoc(x), SortValue::ShardDoc(y)) => x.cmp(y),
        (SortValue::ShardDoc(x), SortValue::I64(y)) => x.cmp(y),
        (SortValue::I64(x), SortValue::ShardDoc(y)) => x.cmp(y),
        (SortValue::ShardDoc(x), SortValue::U64(y)) => {
            if *x < 0 {
                Ordering::Less
            } else {
                (*x as u64).cmp(y)
            }
        }
        (SortValue::U64(x), SortValue::ShardDoc(y)) => {
            if *y < 0 {
                Ordering::Greater
            } else {
                x.cmp(&(*y as u64))
            }
        }
        (SortValue::I64(x), SortValue::I64(y)) => x.cmp(y),
        (SortValue::U64(x), SortValue::U64(y)) => x.cmp(y),
        (SortValue::F64(x), SortValue::F64(y)) => x.total_cmp(y),
        (SortValue::Bool(x), SortValue::Bool(y)) => x.cmp(y),
        (SortValue::Keyword(x), SortValue::Keyword(y)) => {
            if looks_like_ip(x)
                && looks_like_ip(y)
                && let (Ok(ix), Ok(iy)) =
                    (x.parse::<std::net::IpAddr>(), y.parse::<std::net::IpAddr>())
            {
                return ip_to_sort_bytes(ix).cmp(&ip_to_sort_bytes(iy));
            }
            x.cmp(y)
        }
        // Cross-numeric comparisons (e.g., custom missing or mixed cursor types).
        (SortValue::I64(x), SortValue::F64(y)) => (*x as f64).total_cmp(y),
        (SortValue::F64(x), SortValue::I64(y)) => x.total_cmp(&(*y as f64)),
        (SortValue::U64(x), SortValue::F64(y)) => (*x as f64).total_cmp(y),
        (SortValue::F64(x), SortValue::U64(y)) => x.total_cmp(&(*y as f64)),
        (SortValue::I64(x), SortValue::U64(y)) => {
            if *x < 0 {
                Ordering::Less
            } else {
                (*x as u64).cmp(y)
            }
        }
        (SortValue::U64(x), SortValue::I64(y)) => {
            if *y < 0 {
                Ordering::Greater
            } else {
                x.cmp(&(*y as u64))
            }
        }
        (SortValue::Score(x), SortValue::F64(y)) => f64::from(*x).total_cmp(y),
        (SortValue::F64(x), SortValue::Score(y)) => x.total_cmp(&f64::from(*y)),
        _ => Ordering::Equal,
    }
}

/// Compares two candidates strictly according to `sort_specs`, breaking ties by
/// `(segment_index ASC, doc_id ASC)`. Returns `Ordering::Less` when `a` ranks ahead of `b`.
#[must_use]
pub fn compare_candidates(
    a: &SortCandidate,
    b: &SortCandidate,
    sort_specs: &[SortSpec],
) -> Ordering {
    for ((va, vb), spec) in a
        .sort_keys
        .iter()
        .zip(b.sort_keys.iter())
        .zip(sort_specs.iter())
    {
        let ord = compare_sort_value(va, vb, spec);
        if ord != Ordering::Equal {
            return ord;
        }
    }
    a.segment_index
        .cmp(&b.segment_index)
        .then_with(|| a.doc_id.cmp(&b.doc_id))
}

/// Returns `true` when `candidate_keys` comes strictly *after* `search_after` in sort order.
#[must_use]
pub fn is_after_cursor(
    candidate_keys: &[SortValue],
    search_after: &[SortValue],
    sort_specs: &[SortSpec],
) -> bool {
    for ((cand, cur), spec) in candidate_keys
        .iter()
        .zip(search_after.iter())
        .zip(sort_specs.iter())
    {
        match compare_sort_value(cand, cur, spec) {
            Ordering::Greater => return true,
            Ordering::Less => return false,
            Ordering::Equal => continue,
        }
    }
    // Exact tie with `search_after`: OpenSearch excludes the cursor document itself.
    false
}

/// Sort key of the whole numbers of one document, read as the `numeric_type` of the clause.
fn sort_key_i64(vals: &[i64], mode: SortMode, cast: Option<NumericCast>) -> Option<SortValue> {
    match cast {
        Some(cast) => cast.reduce(vals, SortValue::I64, mode),
        None => reduce_i64(vals, mode).map(SortValue::I64),
    }
}

/// [`sort_key_i64`] for floating point columns.
fn sort_key_f64(vals: &[f64], mode: SortMode, cast: Option<NumericCast>) -> Option<SortValue> {
    match cast {
        Some(cast) => cast.reduce(vals, SortValue::F64, mode),
        None => reduce_f64(vals, mode).map(SortValue::F64),
    }
}

/// Extracts sort keys for every active document inside a single 1024-doc window without loading
/// entire DocValues columns into memory.
#[allow(clippy::too_many_arguments)]
pub fn extract_window_sort_keys(
    segment: &dyn SegmentReader,
    seg_doc_offset: u32,
    base_doc: u32,
    active_mask: &SelectionMask,
    sort_specs: &[SortSpec],
    scores: &[f32; MICRO_BATCH_DOCS],
    sec: &SecurityContext,
    out_per_field: &mut Vec<[SortValue; MICRO_BATCH_DOCS]>,
) -> QuorixResult<()> {
    let default_analyzers = quorix_query::AnalyzerRegistry::default();
    extract_window_sort_keys_with_analyzers(
        segment,
        seg_doc_offset,
        base_doc,
        active_mask,
        sort_specs,
        scores,
        sec,
        &default_analyzers,
        out_per_field,
    )
}

/// Extracts sort keys for every active document inside a single 1024-doc window using the
/// provided [`quorix_query::AnalyzerRegistry`] (required for `nested.filter` evaluation).
#[cfg(test)]
static TEST_NESTED_SORT_FILTER_EVALS: std::sync::atomic::AtomicUsize =
    std::sync::atomic::AtomicUsize::new(0);

#[cfg(test)]
pub(crate) fn reset_test_nested_sort_filter_evals() {
    TEST_NESTED_SORT_FILTER_EVALS.store(0, std::sync::atomic::Ordering::Relaxed);
}

#[cfg(test)]
pub(crate) fn test_nested_sort_filter_evals() -> usize {
    TEST_NESTED_SORT_FILTER_EVALS.load(std::sync::atomic::Ordering::Relaxed)
}

/// Per-search cache of evaluated `nested.filter` bitsets keyed by `(segment, sort_spec_index)`
/// so each segment evaluates a nested sort filter at most once across all 1024-doc windows,
/// rewriting multi-term queries once for the whole shard and reserving breaker bytes before
/// allocating each bitset.
#[derive(Default)]
pub struct NestedSortFilterCache {
    entries: std::collections::HashMap<
        (quorix_common::SegmentUlid, usize),
        std::sync::Arc<quorix_common::FixedBitset>,
    >,
    rewritten_filters: std::collections::HashMap<usize, quorix_query::Query>,
    breakers: Option<quorix_common::CircuitBreakerRegistry>,
    reservations: Vec<quorix_common::MemoryReservation>,
}

impl NestedSortFilterCache {
    /// Attaches a circuit breaker registry so cached bitsets are reserved against
    /// [`quorix_common::BreakerKind::Request`] before allocation.
    #[must_use]
    pub fn with_breakers(
        mut self,
        breakers: Option<quorix_common::CircuitBreakerRegistry>,
    ) -> Self {
        self.breakers = breakers;
        self
    }

    /// Rewrites scoring multi-term leaves inside every `nested.filter` once across all `segments`
    /// of the shard so `top_terms_*` and clause limits match shard-wide semantics.
    pub fn rewrite_nested_filters(
        &mut self,
        sort_specs: &[SortSpec],
        segments: &[&dyn SegmentReader],
        sec: &SecurityContext,
        cancel: Option<&quorix_common::CancellationToken>,
    ) -> QuorixResult<()> {
        for (idx, spec) in sort_specs.iter().enumerate() {
            if let Some(nested) = &spec.nested
                && let Some(filter) = &nested.filter
            {
                let rewritten = quorix_query::rewrite_multi_terms_on_shard(
                    filter,
                    segments,
                    sec,
                    cancel,
                    self.breakers.as_ref(),
                )?;
                self.rewritten_filters.insert(idx, rewritten);
            }
        }
        Ok(())
    }
}

/// Rewrites scoring multi-term leaves inside every `nested.filter` across all `segments` of a
/// shard once before per-segment sort evaluation begins.
pub(crate) fn rewrite_sort_nested_filters<'a>(
    sort_specs: &'a [SortSpec],
    segments: &[&dyn SegmentReader],
    sec: &SecurityContext,
    cancel: Option<&quorix_common::CancellationToken>,
    breakers: Option<&quorix_common::CircuitBreakerRegistry>,
) -> QuorixResult<std::borrow::Cow<'a, [SortSpec]>> {
    if !sort_specs
        .iter()
        .any(|s| s.nested.as_ref().is_some_and(|n| n.filter.is_some()))
    {
        return Ok(std::borrow::Cow::Borrowed(sort_specs));
    }
    let mut owned = sort_specs.to_vec();
    for spec in &mut owned {
        if let Some(nested) = spec.nested.as_mut()
            && let Some(filter) = nested.filter.as_ref()
        {
            nested.filter = Some(quorix_query::rewrite_multi_terms_on_shard(
                filter, segments, sec, cancel, breakers,
            )?);
        }
    }
    Ok(std::borrow::Cow::Owned(owned))
}

#[allow(clippy::too_many_arguments)]
pub fn extract_window_sort_keys_with_analyzers(
    segment: &dyn SegmentReader,
    seg_doc_offset: u32,
    base_doc: u32,
    active_mask: &SelectionMask,
    sort_specs: &[SortSpec],
    scores: &[f32; MICRO_BATCH_DOCS],
    sec: &SecurityContext,
    analyzers: &quorix_query::AnalyzerRegistry,
    out_per_field: &mut Vec<[SortValue; MICRO_BATCH_DOCS]>,
) -> QuorixResult<()> {
    extract_window_sort_keys_inner(
        segment,
        seg_doc_offset,
        0,
        0,
        base_doc,
        active_mask,
        sort_specs,
        scores,
        sec,
        analyzers,
        false,
        None,
        None,
        out_per_field,
    )
}

/// Like [`extract_window_sort_keys_with_analyzers`], reusing evaluated `nested.filter` bitsets
/// across windows via `nested_filter_cache`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn extract_window_sort_keys_with_cache(
    segment: &dyn SegmentReader,
    seg_doc_offset: u32,
    base_doc: u32,
    active_mask: &SelectionMask,
    sort_specs: &[SortSpec],
    scores: &[f32; MICRO_BATCH_DOCS],
    sec: &SecurityContext,
    analyzers: &quorix_query::AnalyzerRegistry,
    nested_filter_cache: Option<&mut NestedSortFilterCache>,
    out_per_field: &mut Vec<[SortValue; MICRO_BATCH_DOCS]>,
) -> QuorixResult<()> {
    extract_window_sort_keys_inner(
        segment,
        seg_doc_offset,
        0,
        0,
        base_doc,
        active_mask,
        sort_specs,
        scores,
        sec,
        analyzers,
        false,
        nested_filter_cache,
        None,
        out_per_field,
    )
}

/// Same as [`extract_window_sort_keys_with_analyzers`] but leaves every `_id` key column
/// [`SortValue::Missing`] so the caller can resolve ids lazily, only for documents whose earlier
/// keys tie with or beat the current bottom.
#[allow(clippy::too_many_arguments)]
pub(crate) fn extract_window_sort_keys_deferring_ids(
    segment: &dyn SegmentReader,
    seg_doc_offset: u32,
    group_base_offset: u32,
    shard_ordinal: u32,
    base_doc: u32,
    active_mask: &SelectionMask,
    sort_specs: &[SortSpec],
    scores: &[f32; MICRO_BATCH_DOCS],
    sec: &SecurityContext,
    analyzers: &quorix_query::AnalyzerRegistry,
    nested_filter_cache: Option<&mut NestedSortFilterCache>,
    cancel: Option<&CancellationToken>,
    out_per_field: &mut Vec<[SortValue; MICRO_BATCH_DOCS]>,
) -> QuorixResult<()> {
    extract_window_sort_keys_inner(
        segment,
        seg_doc_offset,
        group_base_offset,
        shard_ordinal,
        base_doc,
        active_mask,
        sort_specs,
        scores,
        sec,
        analyzers,
        true,
        nested_filter_cache,
        cancel,
        out_per_field,
    )
}

#[allow(clippy::too_many_arguments)]
fn extract_window_sort_keys_inner(
    segment: &dyn SegmentReader,
    seg_doc_offset: u32,
    group_base_offset: u32,
    shard_ordinal: u32,
    base_doc: u32,
    active_mask: &SelectionMask,
    sort_specs: &[SortSpec],
    scores: &[f32; MICRO_BATCH_DOCS],
    sec: &SecurityContext,
    analyzers: &quorix_query::AnalyzerRegistry,
    defer_ids: bool,
    mut nested_filter_cache: Option<&mut NestedSortFilterCache>,
    cancel: Option<&CancellationToken>,
    out_per_field: &mut Vec<[SortValue; MICRO_BATCH_DOCS]>,
) -> QuorixResult<()> {
    // Ensure scratch matrix matches `sort_specs.len()` and is initialized to missing/custom.
    if out_per_field.len() != sort_specs.len() {
        out_per_field.resize_with(sort_specs.len(), || {
            std::array::from_fn(|_| SortValue::Missing)
        });
    }

    for (field_idx, spec) in sort_specs.iter().enumerate() {
        let col_buf = &mut out_per_field[field_idx];
        let missing_val = match &spec.missing {
            SortMissing::Custom(v) => v.clone(),
            SortMissing::First | SortMissing::Last => SortValue::Missing,
        };
        for slot in col_buf.iter_mut() {
            *slot = missing_val.clone();
        }

        match &spec.field {
            SortField::Score => {
                active_mask.for_each_active(|rel| {
                    col_buf[rel as usize] = SortValue::Score(scores[rel as usize]);
                });
            }
            SortField::Doc => {
                let local_seg_offset = seg_doc_offset.saturating_sub(group_base_offset);
                active_mask.for_each_active(|rel| {
                    let local_doc = local_seg_offset
                        .saturating_add(base_doc)
                        .saturating_add(u32::from(rel));
                    col_buf[rel as usize] = SortValue::Doc(local_doc);
                });
            }
            SortField::ShardDoc => {
                let high = i64::from(shard_ordinal) << 32;
                let local_seg_offset = seg_doc_offset.saturating_sub(group_base_offset);
                active_mask.for_each_active(|rel| {
                    let shard_doc = local_seg_offset
                        .saturating_add(base_doc)
                        .saturating_add(u32::from(rel));
                    col_buf[rel as usize] = SortValue::ShardDoc(high | i64::from(shard_doc));
                });
            }
            SortField::Field(_) if is_id_sort_spec(spec) => {
                if !defer_ids {
                    let mut resolver = SegmentIdResolver::new(segment, sec);
                    active_mask.for_each_active(|rel| {
                        col_buf[rel as usize] =
                            SortValue::Keyword(resolver.id(base_doc + u32::from(rel)));
                    });
                }
            }
            SortField::Field(name) => {
                let constant = |col_buf: &mut [SortValue; MICRO_BATCH_DOCS]| {
                    if let Some((_, value)) = segment
                        .constant_keywords(sec)
                        .into_iter()
                        .find(|(field, _)| field == name)
                    {
                        active_mask.for_each_active(|rel| {
                            col_buf[rel as usize] = SortValue::Keyword(value.clone());
                        });
                    }
                };
                let Some(fid) = segment.field_id_by_name(name, sec) else {
                    constant(col_buf);
                    continue;
                };
                let mut is_ip = false;
                let mut cast = None;
                if let Some(fi) = segment.field_info(fid, sec) {
                    if !fi.doc_values {
                        return Err(QuorixError::IllegalArgument {
                            reason: format!(
                                "Can't load fielddata on [{name}] because fielddata is unsupported on fields of type [{}]. Use doc values instead.",
                                fi.field_type
                            ),
                        });
                    }
                    is_ip = fi.field_type == "ip";
                    cast = NumericCast::of(spec, &fi.field_type);
                }
                let Some(dv) = segment.doc_values(fid, sec) else {
                    constant(col_buf);
                    continue;
                };
                if let Some(nested) = &spec.nested {
                    extract_nested_dv_column_window(
                        segment,
                        &dv,
                        nested,
                        field_idx,
                        base_doc,
                        active_mask,
                        spec.mode,
                        is_ip,
                        cast,
                        sec,
                        analyzers,
                        nested_filter_cache.as_deref_mut(),
                        col_buf,
                    )?;
                } else {
                    extract_dv_column_window(
                        &dv,
                        base_doc,
                        active_mask,
                        spec.mode,
                        is_ip,
                        cast,
                        col_buf,
                    )?;
                }
            }
            SortField::Script(script_spec) => {
                let mut compiled = quorix_query::CompiledSearchScript::compile(
                    &script_spec.script,
                    quorix_painless::ScriptContext::Field,
                )?;
                let mut bridge = quorix_query::SegmentDocValuesBridge::new(
                    segment,
                    sec,
                    compiled.referenced_fields(),
                );
                compiled.maybe_promote_tier1(bridge.live_doc_count());
                compiled.set_cancel(cancel);
                let mut script_err: Option<QuorixError> = None;
                active_mask.for_each_active(|rel| {
                    if script_err.is_some() {
                        return;
                    }
                    let idx = rel as usize;
                    let doc_id = base_doc + u32::from(rel);
                    if !bridge.load_doc(doc_id) {
                        return;
                    }
                    match compiled.eval_value_on_bridge(&bridge, sec, scores[idx], None) {
                        Ok(quorix_query::ScriptValue::Null) => {}
                        Ok(val) => match script_spec.sort_type {
                            ScriptSortType::Number => {
                                if let Some(num) = val.as_f64() {
                                    col_buf[idx] = SortValue::F64(num);
                                } else {
                                    script_err = Some(QuorixError::IllegalArgument {
                                        reason: format!(
                                            "_script sort of type [number] must return numeric value, got {val:?}"
                                        ),
                                    });
                                }
                            }
                            ScriptSortType::String => {
                                if let Some(s) = val.to_sort_string() {
                                    col_buf[idx] = SortValue::Keyword(s);
                                }
                            }
                        },
                        Err(e) => script_err = Some(e),
                    }
                });
                if let Some(err) = script_err {
                    return Err(err);
                }
            }
            SortField::GeoDistance(geo_spec) => {
                let Some(fid) = segment.field_id_by_name(&geo_spec.field, sec) else {
                    if !geo_spec.ignore_unmapped {
                        return Err(QuorixError::IllegalArgument {
                            reason: format!(
                                "no mapping found for [{}] in order to sort on _geo_distance",
                                geo_spec.field
                            ),
                        });
                    }
                    continue;
                };
                let Some(dv) = segment.doc_values(fid, sec) else {
                    if !geo_spec.ignore_unmapped {
                        return Err(QuorixError::IllegalArgument {
                            reason: format!(
                                "no geo_point doc_values found for [{}] in order to sort on _geo_distance",
                                geo_spec.field
                            ),
                        });
                    }
                    continue;
                };
                if geo_spec.points.is_empty() {
                    continue;
                }
                // Match OpenSearch 3.10.1 GeoDistanceSortBuilder.build(): the single-point
                // ascending MIN meter sort delegates to Lucene LatLonDocValuesField.newDistanceSort,
                // which always computes arc distance even when `distance_type` is `plane`.
                let effective_distance_type = if spec.nested.is_none()
                    && spec.mode == SortMode::Min
                    && geo_spec.unit == quorix_query::GeoDistanceUnit::Meters
                    && spec.order == SortOrder::Asc
                    && geo_spec.points.len() == 1
                {
                    quorix_query::GeoDistanceType::Arc
                } else {
                    geo_spec.distance_type
                };
                let mut dist_scratch = Vec::new();
                dv.for_each_batch_1024_geo_points(
                    base_doc,
                    active_mask.as_words(),
                    |doc_id, doc_pts| {
                        let rel = (doc_id - base_doc) as usize;
                        if rel >= MICRO_BATCH_DOCS || doc_pts.is_empty() {
                            return;
                        }
                        dist_scratch.clear();
                        dist_scratch.reserve(doc_pts.len() * geo_spec.points.len());
                        for &(lat, lon) in doc_pts {
                            let dp = quorix_query::GeoPoint::new(lat, lon);
                            for &origin in &geo_spec.points {
                                dist_scratch.push(geo_distance_meters(
                                    dp,
                                    origin,
                                    effective_distance_type,
                                ));
                            }
                        }
                        if let Some(meters) = reduce_f64(&dist_scratch, spec.mode) {
                            col_buf[rel] = SortValue::F64(geo_spec.unit.from_meters(meters));
                        }
                    },
                )?;
            }
        }
    }

    Ok(())
}

/// Shortest decimal that round-trips the 32-bit value, re-read as a double. OpenSearch renders
/// `float` / `half_float` sort values this way (`1999.98`, not `1999.97998046875`).
fn shortest_f32_as_f64(v: f64) -> f64 {
    let f = v as f32;
    if !f.is_finite() {
        return v;
    }
    f.to_string().parse::<f64>().unwrap_or(v)
}

/// Renders a present sort value of a mapped numeric field the way OpenSearch does: 32-bit
/// precision for `float` / `half_float`, and the decoded double for `scaled_float`. A value that
/// was read as another `numeric_type` is shown as it was compared.
fn render_present_sort_value(field_type: &str, spec: &SortSpec, key: &mut SortValue) {
    if NumericCast::of(spec, field_type).is_some() {
        return;
    }
    match (field_type, &*key) {
        ("float" | "half_float", SortValue::F64(v)) => {
            *key = SortValue::F64(shortest_f32_as_f64(*v));
        }
        ("scaled_float", SortValue::I64(scaled)) => {
            if let Some(sf) = spec.scaled_float_factor {
                *key = SortValue::F64(quorix_index::decode_scaled_float(*scaled, sf));
            }
        }
        _ => {}
    }
}

/// Maps a rendered numeric `search_after` value back to the precision stored in the column.
fn normalize_cursor_precision(field_type: &str, spec: &SortSpec, key: &mut SortValue) {
    let as_f64 = match &*key {
        SortValue::F64(v) => *v,
        SortValue::I64(v) => *v as f64,
        SortValue::U64(v) => *v as f64,
        _ => return,
    };
    match field_type {
        "float" => *key = SortValue::F64(f64::from(as_f64 as f32)),
        "half_float" => {
            *key = SortValue::F64(f64::from(quorix_index::quantize_half_float(as_f64 as f32)));
        }
        "scaled_float" => {
            if let Some(sf) = spec.scaled_float_factor
                && let Some(l) = quorix_index::scaled_float_cursor_long(
                    as_f64,
                    sf,
                    spec.order == SortOrder::Desc,
                )
            {
                *key = SortValue::I64(l);
            }
        }
        _ => {}
    }
}

/// Replaces `SortValue::Missing` entries in `keys` with OpenSearch 3.10.1 numeric/date sentinel
/// values (`"Infinity"`, `"-Infinity"`, `i32::MAX`/`i32::MIN`, `i64::MAX`/`i64::MIN`) for response
/// serialization. Keyword/text/ip/boolean/unmapped fields remain `null` (`SortValue::Missing`).
pub fn apply_missing_sort_sentinels(
    segment: &dyn SegmentReader,
    sort_specs: &[SortSpec],
    sec: &SecurityContext,
    keys: &mut [SortValue],
) {
    for (key, spec) in keys.iter_mut().zip(sort_specs.iter()) {
        if matches!(spec.field, SortField::GeoDistance(_)) {
            if key.is_missing() {
                *key = SortValue::Keyword("Infinity".to_owned());
            }
            continue;
        }
        let SortField::Field(name) = &spec.field else {
            continue;
        };
        if key.is_missing() && matches!(spec.missing, SortMissing::Custom(_)) {
            continue;
        }
        let field_type = segment
            .field_id_by_name(name, sec)
            .and_then(|fid| segment.field_info(fid, sec))
            .map(|fi| fi.field_type.clone());
        let Some(field_type) = field_type.or_else(|| {
            // An unmapped field sorts as the type that the clause names.
            key.is_missing()
                .then(|| {
                    spec.mapped_type
                        .clone()
                        .or_else(|| spec.unmapped_type.clone())
                })
                .flatten()
        }) else {
            continue;
        };
        if !key.is_missing() {
            render_present_sort_value(field_type.as_str(), spec, key);
            continue;
        }
        let use_max = (spec.order == SortOrder::Asc) ^ matches!(spec.missing, SortMissing::First);
        let shown_type = NumericCast::of(spec, &field_type)
            .map_or(field_type.as_str(), |cast| cast.target_type());
        match shown_type {
            "float" | "double" | "half_float" | "scaled_float" => {
                *key =
                    SortValue::Keyword(if use_max { "Infinity" } else { "-Infinity" }.to_owned());
            }
            "integer" | "short" | "byte" | "boolean" => {
                *key = SortValue::I64(if use_max {
                    i64::from(i32::MAX)
                } else {
                    i64::from(i32::MIN)
                });
            }
            "long" | "unsigned_long" | "date" | "date_nanos" => {
                *key = SortValue::I64(if use_max { i64::MAX } else { i64::MIN });
            }
            _ => {}
        }
    }
}

/// Type of the field `name` in the first segment that has it.
fn mapped_field_type(
    segments: &[std::sync::Arc<dyn SegmentReader>],
    name: &str,
    sec: &SecurityContext,
) -> Option<String> {
    segments.iter().find_map(|seg| {
        let fid = seg.field_id_by_name(name, sec)?;
        seg.field_info(fid, sec).map(|fi| fi.field_type.clone())
    })
}

/// Turns the `missing` of every clause into the value the others compare with: a `missing` given with
/// `numeric_type` is read as that type, and on `unsigned_long` `_first` and `_last` are the ends of
/// the unsigned range, as in OpenSearch, so that the value shown also works as a `search_after`.
pub(crate) fn cast_custom_missing(
    segments: &[std::sync::Arc<dyn SegmentReader>],
    sort_specs: &mut [SortSpec],
    sec: &SecurityContext,
) {
    for spec in sort_specs {
        let SortField::Field(name) = &spec.field else {
            continue;
        };
        let value = match &spec.missing {
            SortMissing::Custom(value) if spec.numeric_type.is_some() => {
                mapped_field_type(segments, name, sec)
                    .or_else(|| spec.mapped_type.clone())
                    .or_else(|| spec.unmapped_type.clone())
                    .and_then(|field_type| NumericCast::of(spec, &field_type))
                    .and_then(|cast| cast.cast_missing(value))
            }
            SortMissing::Custom(_) => None,
            SortMissing::First | SortMissing::Last => (spec.numeric_type.is_none()
                && mapped_field_type(segments, name, sec)
                    .or_else(|| spec.mapped_type.clone())
                    .or_else(|| spec.unmapped_type.clone())
                    .as_deref()
                    == Some("unsigned_long"))
            .then(|| {
                let first = matches!(spec.missing, SortMissing::First);
                SortValue::U64(if (spec.order == SortOrder::Asc) ^ first {
                    u64::MAX
                } else {
                    0
                })
            }),
        };
        if let Some(value) = value {
            spec.missing = SortMissing::Custom(value);
        }
    }
}

/// Converts OpenSearch missing-sort sentinel values in a `search_after` cursor back to
/// [`SortValue::Missing`] so cursor comparisons against missing documents terminate properly.
pub fn normalize_search_after_missing_sentinels(
    segments: &[std::sync::Arc<dyn SegmentReader>],
    sort_specs: &[SortSpec],
    sec: &SecurityContext,
    cursor: &mut [SortValue],
) {
    for (key, spec) in cursor.iter_mut().zip(sort_specs.iter()) {
        if key.is_missing() {
            continue;
        }
        if matches!(spec.field, SortField::GeoDistance(_)) {
            if matches!(key, SortValue::Keyword(s) if s == "Infinity") {
                *key = SortValue::Missing;
            }
            continue;
        }
        let SortField::Field(name) = &spec.field else {
            continue;
        };
        let Some(field_type) = mapped_field_type(segments, name, sec)
            .or_else(|| spec.mapped_type.clone())
            .or_else(|| spec.unmapped_type.clone())
        else {
            continue;
        };
        let cast = NumericCast::of(spec, &field_type);
        match cast {
            Some(cast) => cast.read_cursor(key),
            None => normalize_cursor_precision(field_type.as_str(), spec, key),
        }
        if matches!(spec.missing, SortMissing::Custom(_)) {
            continue;
        }
        let use_max = (spec.order == SortOrder::Asc) ^ matches!(spec.missing, SortMissing::First);
        let shown_type = cast.map_or(field_type.as_str(), |cast| cast.target_type());
        let is_sentinel = match shown_type {
            "float" | "double" | "half_float" | "scaled_float" => matches!(
                key,
                SortValue::Keyword(s) if s == if use_max { "Infinity" } else { "-Infinity" }
            ),
            "integer" | "short" | "byte" | "boolean" => {
                let expected = if use_max {
                    i64::from(i32::MAX)
                } else {
                    i64::from(i32::MIN)
                };
                matches!(key, SortValue::I64(v) if *v == expected)
            }
            "long" | "unsigned_long" | "date" | "date_nanos" => {
                let expected = if use_max { i64::MAX } else { i64::MIN };
                matches!(key, SortValue::I64(v) if *v == expected)
            }
            _ => false,
        };
        if is_sentinel {
            *key = SortValue::Missing;
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn extract_nested_dv_column_window(
    segment: &dyn SegmentReader,
    dv: &ScopedDocValues<'_>,
    nested: &crate::request::NestedSortSpec,
    field_idx: usize,
    base_doc: u32,
    active_mask: &SelectionMask,
    mode: SortMode,
    is_ip: bool,
    cast: Option<NumericCast>,
    sec: &SecurityContext,
    analyzers: &quorix_query::AnalyzerRegistry,
    nested_filter_cache: Option<&mut NestedSortFilterCache>,
    col_buf: &mut [SortValue; MICRO_BATCH_DOCS],
) -> QuorixResult<()> {
    let Some(bj) = segment.block_join(sec) else {
        return Ok(());
    };
    let Some(parent_bits) = bj.parent_bitset(0) else {
        return Ok(());
    };

    // Evaluate optional `nested.filter` against child documents once per segment, using the
    // shard-rewritten query when available and reserving breaker bytes before allocation.
    let filter_matches: Option<std::sync::Arc<quorix_common::FixedBitset>> = if let Some(filter) =
        &nested.filter
    {
        let key = (segment.segment_ulid(), field_idx);
        if let Some(cache) = nested_filter_cache {
            if let Some(cached) = cache.entries.get(&key) {
                Some(std::sync::Arc::clone(cached))
            } else {
                let effective_filter = cache.rewritten_filters.get(&field_idx).unwrap_or(filter);
                if let Some(breakers) = &cache.breakers {
                    let max_doc = segment.effective_live_docs(sec).max_doc();
                    let bytes = (quorix_common::words_for_bits(max_doc)
                        * std::mem::size_of::<u64>()) as u64;
                    let res = breakers.reserve(quorix_common::BreakerKind::Request, bytes)?;
                    cache.reservations.push(res);
                }
                #[cfg(test)]
                TEST_NESTED_SORT_FILTER_EVALS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                let (bits, _) = quorix_query::execute_query_to_bitset(
                    effective_filter,
                    segment,
                    sec,
                    analyzers,
                    quorix_query::QueryExecOptions::default(),
                )?;
                cache.entries.insert(key, std::sync::Arc::clone(&bits));
                Some(bits)
            }
        } else {
            #[cfg(test)]
            TEST_NESTED_SORT_FILTER_EVALS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            let (bits, _) = quorix_query::execute_query_to_bitset(
                filter,
                segment,
                sec,
                analyzers,
                quorix_query::QueryExecOptions::default(),
            )?;
            Some(bits)
        }
    } else {
        None
    };

    let mut child_docs: Vec<u32> = Vec::new();
    let mut err: Option<QuorixError> = None;
    active_mask.for_each_active(|rel| {
        if err.is_some() {
            return;
        }
        let parent_doc = base_doc + u32::from(rel);
        if !parent_bits.is_parent(parent_doc) {
            return;
        }
        let first_child = if parent_doc == 0 {
            0
        } else {
            parent_bits
                .prev_set_bit(parent_doc - 1)
                .map_or(0, |prev| prev + 1)
        };
        if first_child >= parent_doc {
            return;
        }
        child_docs.clear();
        let max_children = nested.max_children.unwrap_or(usize::MAX);
        for c in first_child..parent_doc {
            if child_docs.len() >= max_children {
                break;
            }
            if let Some(ref fm) = filter_matches
                && !quorix_common::BitsetView::contains(fm.as_ref(), c)
            {
                continue;
            }
            child_docs.push(c);
        }
        if child_docs.is_empty() {
            return;
        }
        match aggregate_nested_children_dv(dv, &child_docs, mode, is_ip, cast) {
            Ok(Some(v)) => col_buf[rel as usize] = v,
            Ok(None) => {}
            Err(e) => err = Some(e),
        }
    });
    if let Some(e) = err {
        return Err(e);
    }
    Ok(())
}

fn aggregate_nested_children_dv(
    dv: &ScopedDocValues<'_>,
    child_docs: &[u32],
    mode: SortMode,
    is_ip: bool,
    cast: Option<NumericCast>,
) -> QuorixResult<Option<SortValue>> {
    match dv.raw_column_kind() {
        ColumnKind::NumericI64 | ColumnKind::DateMillis => {
            let mut vals = Vec::new();
            for &doc_id in child_docs {
                for v in dv.iter_doc_values_i64(doc_id)? {
                    vals.push(v);
                }
            }
            Ok(sort_key_i64(&vals, mode, cast))
        }
        ColumnKind::NumericU64 => {
            let mut vals = Vec::new();
            for &doc_id in child_docs {
                for v in dv.iter_doc_values_u64(doc_id)? {
                    vals.push(v);
                }
            }
            let picked = reduce_u64(&vals, mode);
            Ok(picked.map(SortValue::U64))
        }
        ColumnKind::NumericF64 => {
            let mut vals = Vec::new();
            for &doc_id in child_docs {
                for v in dv.iter_doc_values_f64(doc_id)? {
                    vals.push(v);
                }
            }
            Ok(sort_key_f64(&vals, mode, cast))
        }
        ColumnKind::Boolean => {
            let mut vals = Vec::new();
            for &doc_id in child_docs {
                for v in dv.iter_doc_values_bool(doc_id)? {
                    vals.push(v);
                }
            }
            Ok(reduce_bool(&vals, mode).map(SortValue::Bool))
        }
        ColumnKind::SortedKeyword => {
            let mut best_str: Option<String> = None;
            let mut best_ip: Option<([u8; 16], String)> = None;
            for &doc_id in child_docs {
                let base = doc_id & !((MICRO_BATCH_DOCS as u32) - 1);
                let rel = (doc_id - base) as usize;
                let mut mask = SelectionMask::new_empty();
                mask.set(rel);
                dv.for_each_batch_1024_ordinals(base, mask.as_words(), |_d, ord| {
                    if let Ok(Some(term_bytes)) = dv.get_term_owned(ord) {
                        let raw = String::from_utf8_lossy(&term_bytes);
                        if is_ip {
                            let key = raw
                                .parse::<std::net::IpAddr>()
                                .map_or([0_u8; 16], ip_to_sort_bytes);
                            let replace = match &best_ip {
                                None => true,
                                Some((cur, _)) => match mode {
                                    SortMode::Min => key < *cur,
                                    SortMode::Max
                                    | SortMode::Sum
                                    | SortMode::Avg
                                    | SortMode::Median => key > *cur,
                                },
                            };
                            if replace {
                                best_ip = Some((key, normalize_ip_display(&raw)));
                            }
                        } else {
                            let s = raw.into_owned();
                            let replace = match &best_str {
                                None => true,
                                Some(cur) => match mode {
                                    SortMode::Min => s < *cur,
                                    SortMode::Max
                                    | SortMode::Sum
                                    | SortMode::Avg
                                    | SortMode::Median => s > *cur,
                                },
                            };
                            if replace {
                                best_str = Some(s);
                            }
                        }
                    }
                })?;
            }
            if is_ip {
                Ok(best_ip.map(|(_, s)| SortValue::Keyword(s)))
            } else {
                Ok(best_str.map(SortValue::Keyword))
            }
        }
    }
}

fn extract_dv_column_window(
    dv: &ScopedDocValues<'_>,
    base_doc: u32,
    active_mask: &SelectionMask,
    mode: SortMode,
    is_ip: bool,
    cast: Option<NumericCast>,
    col_buf: &mut [SortValue; MICRO_BATCH_DOCS],
) -> QuorixResult<()> {
    let words = active_mask.as_words();
    match dv.raw_column_kind() {
        ColumnKind::NumericI64 | ColumnKind::DateMillis => {
            dv.for_each_batch_1024_i64(base_doc, words, |doc_id, vals| {
                if let Some(key) = sort_key_i64(vals, mode, cast) {
                    let rel = (doc_id - base_doc) as usize;
                    col_buf[rel] = key;
                }
            })?;
        }
        ColumnKind::NumericU64 => {
            dv.for_each_batch_1024_u64(base_doc, words, |doc_id, vals| {
                let picked = reduce_u64(vals, mode);
                if let Some(v) = picked {
                    let rel = (doc_id - base_doc) as usize;
                    col_buf[rel] = SortValue::U64(v);
                }
            })?;
        }
        ColumnKind::NumericF64 => {
            dv.for_each_batch_1024_f64(base_doc, words, |doc_id, vals| {
                if let Some(key) = sort_key_f64(vals, mode, cast) {
                    let rel = (doc_id - base_doc) as usize;
                    col_buf[rel] = key;
                }
            })?;
        }
        ColumnKind::Boolean => {
            dv.for_each_batch_1024_bool(base_doc, words, |doc_id, vals| {
                if let Some(v) = reduce_bool(vals, mode) {
                    let rel = (doc_id - base_doc) as usize;
                    col_buf[rel] = SortValue::Bool(v);
                }
            })?;
        }
        ColumnKind::SortedKeyword => {
            if is_ip {
                let mut best_ip: [Option<([u8; 16], String)>; MICRO_BATCH_DOCS] =
                    std::array::from_fn(|_| None);
                dv.for_each_batch_1024_ordinals(base_doc, words, |doc_id, ord| {
                    let rel = (doc_id - base_doc) as usize;
                    if let Ok(Some(term_bytes)) = dv.get_term_owned(ord) {
                        let raw = String::from_utf8_lossy(&term_bytes);
                        let key = raw
                            .parse::<std::net::IpAddr>()
                            .map_or([0_u8; 16], ip_to_sort_bytes);
                        let replace = match &best_ip[rel] {
                            None => true,
                            Some((cur_key, _)) => match mode {
                                SortMode::Min => key < *cur_key,
                                SortMode::Max
                                | SortMode::Sum
                                | SortMode::Avg
                                | SortMode::Median => key > *cur_key,
                            },
                        };
                        if replace {
                            best_ip[rel] = Some((key, normalize_ip_display(&raw)));
                        }
                    }
                })?;
                active_mask.for_each_active(|rel| {
                    if let Some((_, s)) = best_ip[rel as usize].take() {
                        col_buf[rel as usize] = SortValue::Keyword(s);
                    }
                });
            } else if dv.term_count()?.is_none() {
                // Masked columns hide ordinal order, so compare the masked term bytes directly.
                let mut best_terms: [Option<Vec<u8>>; MICRO_BATCH_DOCS] =
                    std::array::from_fn(|_| None);
                dv.for_each_batch_1024_ordinals(base_doc, words, |doc_id, ord| {
                    let rel = (doc_id - base_doc) as usize;
                    let Ok(Some(term_bytes)) = dv.get_term_owned(ord) else {
                        return;
                    };
                    let replace = match &best_terms[rel] {
                        None => true,
                        Some(cur) => match mode {
                            SortMode::Min => term_bytes < *cur,
                            SortMode::Max | SortMode::Sum | SortMode::Avg | SortMode::Median => {
                                term_bytes > *cur
                            }
                        },
                    };
                    if replace {
                        best_terms[rel] = Some(term_bytes);
                    }
                })?;
                active_mask.for_each_active(|rel| {
                    if let Some(term_bytes) = best_terms[rel as usize].take() {
                        let s = String::from_utf8_lossy(&term_bytes).into_owned();
                        col_buf[rel as usize] = SortValue::Keyword(s);
                    }
                });
            } else {
                let mut best_ords = [u32::MAX; MICRO_BATCH_DOCS];
                dv.for_each_batch_1024_ordinals(base_doc, words, |doc_id, ord| {
                    let rel = (doc_id - base_doc) as usize;
                    let cur = best_ords[rel];
                    let replace = if cur == u32::MAX {
                        true
                    } else {
                        match mode {
                            SortMode::Min => ord < cur,
                            SortMode::Max | SortMode::Sum | SortMode::Avg | SortMode::Median => {
                                ord > cur
                            }
                        }
                    };
                    if replace {
                        best_ords[rel] = ord;
                    }
                })?;
                active_mask.for_each_active(|rel| {
                    let ord = best_ords[rel as usize];
                    if ord != u32::MAX
                        && let Ok(Some(term_bytes)) = dv.get_term_owned(ord)
                    {
                        let s = String::from_utf8_lossy(&term_bytes).into_owned();
                        col_buf[rel as usize] = SortValue::Keyword(s);
                    }
                });
            }
        }
    }
    Ok(())
}

/// Extracts requested `docvalue_fields` for a single winning hit `(segment, doc_id)`.
/// Evaluates OpenSearch `script_fields` on one winning document and inserts `fields.<name>: [val]`.
pub fn extract_script_fields(
    segment: &dyn SegmentReader,
    doc_id: u32,
    score: f32,
    script_fields: &BTreeMap<String, quorix_query::ScriptSpec>,
    source_bytes: Option<&[u8]>,
    sec: &SecurityContext,
    out: &mut BTreeMap<String, Vec<FieldValue>>,
) -> QuorixResult<()> {
    extract_script_fields_with_source_sec(
        segment,
        doc_id,
        score,
        script_fields,
        source_bytes,
        sec,
        sec,
        out,
    )
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn extract_script_fields_with_source_sec(
    segment: &dyn SegmentReader,
    doc_id: u32,
    score: f32,
    script_fields: &BTreeMap<String, quorix_query::ScriptSpec>,
    source_bytes: Option<&[u8]>,
    sec: &SecurityContext,
    source_sec: &SecurityContext,
    out: &mut BTreeMap<String, Vec<FieldValue>>,
) -> QuorixResult<()> {
    for (name, spec) in script_fields {
        let mut compiled = quorix_query::CompiledSearchScript::compile(
            spec,
            quorix_painless::ScriptContext::Field,
        )?;
        let mut bridge =
            quorix_query::SegmentDocValuesBridge::new(segment, sec, compiled.referenced_fields());
        if !bridge.load_doc(doc_id) {
            continue;
        }
        let val = compiled.eval_value_on_bridge_with_source(
            &bridge,
            source_sec,
            score,
            None,
            source_bytes,
        )?;
        let values = script_value_to_field_values(val);
        if !values.is_empty() {
            out.insert(name.clone(), values);
        }
    }
    Ok(())
}

/// Names read through `doc[...]` by the `script_fields` scripts, compiled once per request.
pub fn script_fields_doc_references(
    script_fields: &BTreeMap<String, quorix_query::ScriptSpec>,
) -> QuorixResult<Vec<String>> {
    let mut names = Vec::new();
    for spec in script_fields.values() {
        let compiled = quorix_query::CompiledSearchScript::compile(
            spec,
            quorix_painless::ScriptContext::Field,
        )?;
        for name in compiled.referenced_fields() {
            if !names.contains(name) {
                names.push(name.clone());
            }
        }
    }
    Ok(names)
}

fn script_value_to_field_values(val: quorix_query::ScriptValue) -> Vec<FieldValue> {
    match val {
        quorix_query::ScriptValue::Null => Vec::new(),
        quorix_query::ScriptValue::Bool(b) => vec![FieldValue::Bool(b)],
        quorix_query::ScriptValue::Int(i) => vec![FieldValue::I64(i)],
        quorix_query::ScriptValue::Float(f) => vec![FieldValue::F64(f)],
        quorix_query::ScriptValue::String(s) => vec![FieldValue::Keyword(s)],
        quorix_query::ScriptValue::Array(items) => items
            .into_iter()
            .flat_map(script_value_to_field_values)
            .collect(),
        quorix_query::ScriptValue::Object(map) => vec![FieldValue::Object(
            map.into_iter()
                .filter_map(|(key, value)| {
                    let mut values = script_value_to_field_values(value);
                    match values.len() {
                        0 => None,
                        1 => values.pop().map(|one| (key, one)),
                        _ => Some((key, FieldValue::Array(values))),
                    }
                })
                .collect(),
        )],
    }
}

/// Formats epoch milliseconds as UTC ISO-8601 (`YYYY-MM-DDTHH:MM:SS.sssZ`), supporting negative
/// (BCE) years matching OpenSearch 3.10.1 output.
#[must_use]
pub(crate) fn format_epoch_millis_iso8601(ms: i64) -> String {
    const MS_PER_DAY: i64 = 86_400_000;
    let days = ms.div_euclid(MS_PER_DAY);
    let rem_ms = ms.rem_euclid(MS_PER_DAY);
    let hour = rem_ms / 3_600_000;
    let minute = (rem_ms % 3_600_000) / 60_000;
    let second = (rem_ms % 60_000) / 1_000;
    let millis = rem_ms % 1_000;
    let (year, month, day) = quorix_index::civil_from_days(days);
    if year < 0 {
        format!(
            "-{:04}-{month:02}-{day:02}T{hour:02}:{minute:02}:{second:02}.{millis:03}Z",
            year.unsigned_abs()
        )
    } else {
        format!("{year:04}-{month:02}-{day:02}T{hour:02}:{minute:02}:{second:02}.{millis:03}Z")
    }
}

/// Text of a `date_nanos` value. The default ISO form stops at milliseconds;
/// `strict_date_optional_time_nanos` has three to nine fraction digits.
fn format_nanos_field_value(epoch_nanos: i64, format: Option<&str>) -> FieldValue {
    let text = format
        .and_then(|fmt| quorix_index::format_epoch_nanos_at_offset(i128::from(epoch_nanos), 0, fmt))
        .unwrap_or_else(|| {
            let mut text = format_epoch_millis_iso8601(epoch_nanos.div_euclid(1_000_000));
            if format.is_some_and(|fmt| fmt.starts_with("strict_date_optional_time_nanos")) {
                let below_ms = format!("{:06}", epoch_nanos.rem_euclid(1_000_000));
                text.insert_str(text.len() - 1, below_ms.trim_end_matches('0'));
            }
            text
        });
    FieldValue::Keyword(text)
}

fn format_date_field_value(epoch_millis: i64, format: Option<&str>) -> FieldValue {
    match format {
        Some(fmt) => FieldValue::Keyword(
            quorix_index::format_epoch_millis_with_format(epoch_millis, fmt)
                .unwrap_or_else(|| format_epoch_millis_iso8601(epoch_millis)),
        ),
        None => FieldValue::Keyword(format_epoch_millis_iso8601(epoch_millis)),
    }
}

/// A numeric doc value rendered with a `DecimalFormat` pattern given as `format`.
fn decimal_docvalue(value: f64, format: Option<&str>) -> Option<FieldValue> {
    let pattern = format.filter(|f| *f != "use_field_mapping")?;
    quorix_agg::decimal_format::format_decimal(value, pattern).map(FieldValue::Keyword)
}

pub fn extract_docvalue_fields(
    segment: &dyn SegmentReader,
    doc_id: u32,
    specs: &[DocValueFieldSpec],
    sec: &SecurityContext,
    out: &mut BTreeMap<String, Vec<FieldValue>>,
) -> QuorixResult<()> {
    // Remember the first explicit format requested per field so a repeated entry omitting `format`
    // matches OpenSearch 3.10.1 behavior (e.g. `t_date_sec` with `epoch_second` + bare entry).
    let mut default_formats: BTreeMap<&str, &str> = BTreeMap::new();
    for spec in specs {
        if let Some(fmt) = spec.format.as_deref() {
            default_formats.entry(spec.field.as_str()).or_insert(fmt);
        }
    }
    for spec in specs {
        let Some(fid) = segment.field_id_by_name(&spec.field, sec) else {
            continue;
        };
        let mapped_format = segment.date_format(fid, sec);
        let effective_format = spec
            .format
            .as_deref()
            .or_else(|| default_formats.get(spec.field.as_str()).copied())
            .or(mapped_format.as_deref());
        let Some(dv) = segment.doc_values(fid, sec) else {
            continue;
        };
        let field_type = segment
            .field_info(fid, sec)
            .map(|info| info.field_type.as_str());
        let is_geo_point = field_type == Some("geo_point");
        let is_date_nanos = field_type == Some("date_nanos");
        let mut vals = Vec::new();
        if is_geo_point {
            if spec
                .format
                .as_deref()
                .is_some_and(|f| f != "use_field_mapping")
            {
                return Err(QuorixError::IllegalArgument {
                    reason: format!(
                        "Field [{}] of type [geo_point] does not support custom formats",
                        spec.field
                    ),
                });
            }
            let base_doc = doc_id & !((MICRO_BATCH_DOCS as u32) - 1);
            let rel = (doc_id - base_doc) as usize;
            let mut mask = SelectionMask::new_empty();
            mask.set(rel);
            let mut texts = Vec::new();
            dv.for_each_batch_1024_geo_points(base_doc, mask.as_words(), |_d, doc_pts| {
                let shown = quorix_painless::stdlib_math::java_double_to_string;
                texts.extend(
                    doc_pts
                        .iter()
                        .map(|(lat, lon)| format!("{}, {}", shown(*lat), shown(*lon))),
                );
            })?;
            // The values are sorted as texts.
            texts.sort_unstable();
            vals.extend(texts.into_iter().map(FieldValue::Keyword));
        } else {
            match dv.column_kind() {
                ColumnKind::NumericI64 => {
                    for v in sorted_values(dv.iter_doc_values_i64(doc_id)?, i64::cmp) {
                        if is_date_nanos {
                            vals.push(format_nanos_field_value(v, effective_format));
                        } else if let Some(text) = decimal_docvalue(v as f64, effective_format) {
                            vals.push(text);
                        } else {
                            vals.push(FieldValue::I64(v));
                        }
                    }
                }
                ColumnKind::DateMillis => {
                    for v in sorted_values(dv.iter_doc_values_i64(doc_id)?, i64::cmp) {
                        vals.push(format_date_field_value(v, effective_format));
                    }
                }
                ColumnKind::NumericU64 => {
                    for v in sorted_values(dv.iter_doc_values_u64(doc_id)?, u64::cmp) {
                        vals.push(FieldValue::U64(v));
                    }
                }
                ColumnKind::NumericF64 => {
                    for v in sorted_values(dv.iter_doc_values_f64(doc_id)?, f64::total_cmp) {
                        vals.push(
                            decimal_docvalue(v, effective_format).unwrap_or(FieldValue::F64(v)),
                        );
                    }
                }
                ColumnKind::Boolean => {
                    for v in sorted_values(dv.iter_doc_values_bool(doc_id)?, bool::cmp) {
                        vals.push(FieldValue::Bool(v));
                    }
                }
                ColumnKind::SortedKeyword => {
                    for term_bytes in dv.doc_terms(doc_id)? {
                        vals.push(FieldValue::Keyword(
                            String::from_utf8_lossy(&term_bytes).into_owned(),
                        ));
                    }
                }
            }
        }
        if !vals.is_empty() {
            out.entry(spec.field.clone()).or_default().extend(vals);
        }
    }
    Ok(())
}

/// The values of a multi-valued numeric doc value in ascending order, as a sorted numeric doc
/// values column stores them.
fn sorted_values<T>(
    values: impl IntoIterator<Item = T>,
    cmp: impl Fn(&T, &T) -> std::cmp::Ordering,
) -> Vec<T> {
    let mut all: Vec<T> = values.into_iter().collect();
    all.sort_by(cmp);
    all
}

pub(crate) fn wildcard_field_match(pattern: &str, text: &str) -> bool {
    let p = pattern.as_bytes();
    let t = text.as_bytes();
    let (mut pi, mut ti) = (0_usize, 0_usize);
    let mut star_pi: Option<usize> = None;
    let mut star_ti = 0_usize;
    while ti < t.len() {
        if pi < p.len() && p[pi] == t[ti] {
            pi += 1;
            ti += 1;
        } else if pi < p.len() && p[pi] == b'*' {
            star_pi = Some(pi);
            star_ti = ti;
            pi += 1;
        } else if let Some(sp) = star_pi {
            pi = sp + 1;
            star_ti += 1;
            ti = star_ti;
        } else {
            return false;
        }
    }
    while pi < p.len() && p[pi] == b'*' {
        pi += 1;
    }
    pi == p.len()
}

#[cfg(test)]
mod reduce_tests {
    use super::*;

    #[test]
    fn integer_modes_follow_opensearch() {
        let vals = [1_i64, 2, 4, 10];
        assert_eq!(reduce_i64(&vals, SortMode::Sum), Some(17));
        // 17 / 4 = 4.25 rounds to 4.
        assert_eq!(reduce_i64(&vals, SortMode::Avg), Some(4));
        // Even count: the average of the two middle values, rounded half up.
        assert_eq!(reduce_i64(&vals, SortMode::Median), Some(3));
        let odd = [7_i64, 1, 3];
        assert_eq!(reduce_i64(&odd, SortMode::Median), Some(3));
        assert_eq!(reduce_i64(&[], SortMode::Sum), None);
    }

    #[test]
    fn double_sum_adds_all_values() {
        let vals = [0.5_f64, 1.25, 2.0];
        assert_eq!(reduce_f64(&vals, SortMode::Sum), Some(3.75));
    }

    #[test]
    fn nested_sort_filter_evaluates_once_per_segment() {
        use quorix_common::{FieldId, SegmentUlid};
        use quorix_index::{
            BlockJoinBlock, BlockJoinWriter, DocValuesSectionWriter, FieldInfoEntry,
            FieldInfosProto, PostingInput, PostingsSectionWriter, QsegReader, QsegWriter,
            SectionKind, TermDictSectionWriter, TermMeta,
        };
        use std::sync::Arc;

        let parents = 800_u32; // 2,400 docs = 3 windows of 1,024
        let total_docs = parents * 3;
        let id = SegmentUlid::from_bytes([0x55; 16]);
        let mut qseg = QsegWriter::new(id, total_docs).expect("qseg");
        qseg.add_field_infos(&FieldInfosProto {
            schema_version: 1,
            fields: vec![
                FieldInfoEntry {
                    field_id: 1,
                    name: "items.price".to_owned(),
                    field_type: "long".to_owned(),
                    multi_valued: false,
                    indexed: false,
                    doc_values: true,
                    stored: false,
                    norms: false,
                    has_positions: false,
                    has_offsets: false,
                    analyzer: None,
                    similarity: None,
                },
                FieldInfoEntry {
                    field_id: 2,
                    name: "items.tag".to_owned(),
                    field_type: "keyword".to_owned(),
                    multi_valued: false,
                    indexed: true,
                    doc_values: false,
                    stored: false,
                    norms: false,
                    has_positions: false,
                    has_offsets: false,
                    analyzer: None,
                    similarity: None,
                },
            ],
        })
        .expect("fields");

        let mut prices: Vec<Option<i64>> = vec![None; total_docs as usize];
        let mut posts = Vec::new();
        let mut blocks = Vec::new();
        for p in 0..parents {
            let c0 = p * 3;
            let c1 = c0 + 1;
            let parent = c0 + 2;
            blocks.push(BlockJoinBlock::new(c0, parent).expect("block"));
            prices[c0 as usize] = Some(i64::from(p));
            prices[c1 as usize] = Some(i64::from(p * 2));
            if p % 2 == 0 {
                posts.push(PostingInput::new(c0, 1, 0));
            }
        }
        let mut dv = DocValuesSectionWriter::new(total_docs).expect("dv");
        dv.add_i64_column(FieldId::new(1), &prices).expect("prices");
        let (dv_bytes, _) = dv.finish().expect("dv finish");
        qseg.add_section(SectionKind::DocValues, dv_bytes)
            .expect("dv sec");

        let mut pw = PostingsSectionWriter::new();
        let mut tw = TermDictSectionWriter::new();
        let m = pw.write_term(&posts, false).expect("term");
        let meta = TermMeta::from(&m);
        tw.write_field(
            2,
            u64::from(total_docs),
            std::iter::once((b"keep".as_slice(), meta)),
        )
        .expect("dict");
        let (td, _) = tw.finish().expect("finish dict");
        qseg.add_section(SectionKind::TermDictFst, td)
            .expect("dict sec");
        qseg.add_section(SectionKind::Postings, pw.finish())
            .expect("post sec");
        BlockJoinWriter::from_blocks(total_docs, &blocks)
            .expect("bj")
            .write_to_qseg(&mut qseg)
            .expect("write bj");
        let (raw, _) = qseg.into_bytes().expect("bytes");
        let reader = Arc::new(QsegReader::open_bytes(raw).expect("open"));
        let seg = quorix_index::QsegSegmentReader::from_qseg(reader, None, None).expect("seg");

        let filter =
            quorix_query::parse_query_dsl(r#"{"term":{"items.tag":"keep"}}"#).expect("parse");
        let spec = SortSpec {
            field: SortField::Field("items.price".to_owned()),
            order: SortOrder::Asc,
            mode: SortMode::Min,
            missing: SortMissing::Last,
            unmapped_type: None,
            mapped_type: None,
            numeric_type: None,
            scaled_float_factor: None,
            nested: Some(crate::request::NestedSortSpec {
                path: "items".to_owned(),
                filter: Some(filter),
                max_children: None,
            }),
        };
        let specs = [spec];
        let analyzers = quorix_query::AnalyzerRegistry::with_builtins();
        let sec = SecurityContext::unrestricted();
        let scores = [0.0_f32; MICRO_BATCH_DOCS];
        let mut cache = NestedSortFilterCache::default();
        let mut out = Vec::new();
        reset_test_nested_sort_filter_evals();
        for win in 0..3_u32 {
            let mut mask = SelectionMask::new_empty();
            for p in 0..parents {
                let doc = p * 3 + 2;
                let base = win * MICRO_BATCH_DOCS as u32;
                if doc >= base && doc < base + MICRO_BATCH_DOCS as u32 {
                    mask.set((doc - base) as usize);
                }
            }
            extract_window_sort_keys_with_cache(
                &seg,
                0,
                win * MICRO_BATCH_DOCS as u32,
                &mask,
                &specs,
                &scores,
                &sec,
                &analyzers,
                Some(&mut cache),
                &mut out,
            )
            .expect("extract");
        }
        assert_eq!(test_nested_sort_filter_evals(), 1);
    }

    #[test]
    fn nested_sort_filter_top_terms_rewrites_once_for_shard_and_reserves_before_alloc() {
        use quorix_common::{
            BreakerLimits, CircuitBreakerRegistry, FieldId, MemoryBudget, MemoryProfile,
            SegmentUlid,
        };
        use quorix_index::{
            BlockJoinBlock, BlockJoinWriter, DocValuesSectionWriter, FieldInfoEntry,
            FieldInfosProto, PostingInput, PostingsSectionWriter, QsegReader, QsegWriter,
            SectionKind, TermDictSectionWriter, TermMeta,
        };
        use std::sync::Arc;

        let make_seg = |ulid_byte: u8, tag: &[u8]| {
            let total_docs = 2_u32; // doc 0 = child, doc 1 = parent
            let id = SegmentUlid::from_bytes([ulid_byte; 16]);
            let mut qseg = QsegWriter::new(id, total_docs).expect("qseg");
            qseg.add_field_infos(&FieldInfosProto {
                schema_version: 1,
                fields: vec![
                    FieldInfoEntry {
                        field_id: 1,
                        name: "items.price".to_owned(),
                        field_type: "long".to_owned(),
                        multi_valued: false,
                        indexed: false,
                        doc_values: true,
                        stored: false,
                        norms: false,
                        has_positions: false,
                        has_offsets: false,
                        analyzer: None,
                        similarity: None,
                    },
                    FieldInfoEntry {
                        field_id: 2,
                        name: "items.tag".to_owned(),
                        field_type: "keyword".to_owned(),
                        multi_valued: false,
                        indexed: true,
                        doc_values: false,
                        stored: false,
                        norms: false,
                        has_positions: false,
                        has_offsets: false,
                        analyzer: None,
                        similarity: None,
                    },
                ],
            })
            .expect("fields");
            let mut dv = DocValuesSectionWriter::new(total_docs).expect("dv");
            dv.add_i64_column(FieldId::new(1), &[Some(10), None])
                .expect("prices");
            let (dv_bytes, _) = dv.finish().expect("dv finish");
            qseg.add_section(SectionKind::DocValues, dv_bytes)
                .expect("dv sec");
            let mut pw = PostingsSectionWriter::new();
            let mut tw = TermDictSectionWriter::new();
            let m = pw
                .write_term(&[PostingInput::new(0, 1, 0)], false)
                .expect("term");
            let meta = TermMeta::from(&m);
            tw.write_field(2, u64::from(total_docs), std::iter::once((tag, meta)))
                .expect("dict");
            let (td, _) = tw.finish().expect("finish dict");
            qseg.add_section(SectionKind::TermDictFst, td)
                .expect("dict sec");
            qseg.add_section(SectionKind::Postings, pw.finish())
                .expect("post sec");
            BlockJoinWriter::from_blocks(total_docs, &[BlockJoinBlock::new(0, 1).expect("block")])
                .expect("bj")
                .write_to_qseg(&mut qseg)
                .expect("write bj");
            let (raw, _) = qseg.into_bytes().expect("bytes");
            let reader = Arc::new(QsegReader::open_bytes(raw).expect("open"));
            quorix_index::QsegSegmentReader::from_qseg(reader, None, None).expect("seg")
        };

        // Segment 0 holds `z1`, segment 1 holds `a1`: shard-wide `top_terms_1` must select `a1`.
        let seg0 = make_seg(0x61, b"z1");
        let seg1 = make_seg(0x62, b"a1");
        let filter = quorix_query::parse_query_dsl(
            r#"{"wildcard":{"items.tag":{"value":"*1","rewrite":"top_terms_1"}}}"#,
        )
        .expect("parse");
        let spec = SortSpec {
            field: SortField::Field("items.price".to_owned()),
            order: SortOrder::Asc,
            mode: SortMode::Min,
            missing: SortMissing::Last,
            unmapped_type: None,
            mapped_type: None,
            numeric_type: None,
            scaled_float_factor: None,
            nested: Some(crate::request::NestedSortSpec {
                path: "items".to_owned(),
                filter: Some(filter),
                max_children: None,
            }),
        };
        let specs = [spec];
        let sec = SecurityContext::unrestricted();
        let analyzers = quorix_query::AnalyzerRegistry::with_builtins();
        let rewritten =
            rewrite_sort_nested_filters(&specs, &[&seg0, &seg1], &sec, None, None).expect("rw");
        let chosen = rewritten[0]
            .nested
            .as_ref()
            .and_then(|n| n.filter.as_ref())
            .expect("filter");
        match chosen {
            quorix_query::Query::Term(t) => assert_eq!(t.value.as_term_string(), "a1"),
            other => panic!("expected global top_terms_1 term `a1`, got {other:?}"),
        }

        // Tiny request breaker must reject BEFORE `execute_query_to_bitset` allocates/runs.
        let budget = MemoryBudget::from_total_bytes(64 * 1024 * 1024, MemoryProfile::Balanced);
        let tiny = CircuitBreakerRegistry::with_batch_size(
            BreakerLimits {
                request: 4,
                ..BreakerLimits::from_budget(&budget)
            },
            0,
        );
        let mut cache = NestedSortFilterCache::default().with_breakers(Some(tiny));
        let mut mask = SelectionMask::new_empty();
        mask.set(1);
        let scores = [0.0_f32; MICRO_BATCH_DOCS];
        let mut out = Vec::new();
        reset_test_nested_sort_filter_evals();
        let err = extract_window_sort_keys_with_cache(
            &seg0,
            0,
            0,
            &mask,
            &rewritten,
            &scores,
            &sec,
            &analyzers,
            Some(&mut cache),
            &mut out,
        );
        assert!(matches!(err, Err(QuorixError::CircuitBreaking { .. })));
        assert_eq!(test_nested_sort_filter_evals(), 0);
    }
}
