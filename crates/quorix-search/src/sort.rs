//! Per-1024-doc-window DocValues sort key extraction, comparison, `search_after` cursor
//! filtering, and `docvalue_fields` extraction.

use std::cmp::Ordering;
use std::collections::BTreeMap;

use quorix_common::{QuorixError, QuorixResult, SecurityContext};
use quorix_index::{ColumnKind, ScopedDocValues, SegmentReader};
use quorix_query::{MICRO_BATCH_DOCS, SelectionMask, geo_distance_meters};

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
            return match spec.missing {
                SortMissing::First => Ordering::Less,
                SortMissing::Last => Ordering::Greater,
                SortMissing::Custom(_) => Ordering::Greater,
            };
        }
        (false, true) => {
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

/// Reduces the values of one document to the sort key of `mode`, rounding like OpenSearch does
/// for integer columns.
fn reduce_i64(vals: &[i64], mode: SortMode) -> Option<i64> {
    if vals.is_empty() {
        return None;
    }
    let round_half_up = |x: f64| (x + 0.5).floor() as i64;
    match mode {
        SortMode::Min => vals.iter().copied().min(),
        SortMode::Max => vals.iter().copied().max(),
        SortMode::Sum => Some(vals.iter().fold(0_i64, |acc, &v| acc.wrapping_add(v))),
        SortMode::Avg => {
            let total = vals.iter().fold(0_i64, |acc, &v| acc.wrapping_add(v));
            Some(if vals.len() > 1 {
                round_half_up(total as f64 / vals.len() as f64)
            } else {
                total
            })
        }
        SortMode::Median => {
            let mut sorted = vals.to_vec();
            sorted.sort_unstable();
            let mid = sorted.len() / 2;
            Some(if sorted.len() % 2 == 1 {
                sorted[mid]
            } else {
                round_half_up((sorted[mid - 1] as f64 + sorted[mid] as f64) / 2.0)
            })
        }
    }
}

/// [`reduce_i64`] for unsigned columns.
fn reduce_u64(vals: &[u64], mode: SortMode) -> Option<u64> {
    if vals.is_empty() {
        return None;
    }
    match mode {
        SortMode::Min => vals.iter().copied().min(),
        SortMode::Max => vals.iter().copied().max(),
        SortMode::Sum => Some(vals.iter().fold(0_u64, |acc, &v| acc.wrapping_add(v))),
        // OpenSearch adds in 64 bits, wrapping, and divides the wrapped sum.
        SortMode::Avg => {
            let total = vals.iter().fold(0_u64, |acc, &v| acc.wrapping_add(v));
            let count = vals.len() as u64;
            if count == 1 {
                return Some(total);
            }
            let (quotient, rest) = (total / count, total % count);
            Some(quotient + (rest as f64 / count as f64 + 0.5).floor() as u64)
        }
        SortMode::Median => {
            let mut sorted = vals.to_vec();
            sorted.sort_unstable();
            let mid = sorted.len() / 2;
            Some(if sorted.len() % 2 == 1 {
                sorted[mid]
            } else {
                let total = sorted[mid - 1].wrapping_add(sorted[mid]);
                (total >> 1) + (total & 1)
            })
        }
    }
}

/// Picks one boolean of a document: `min` is the smallest value, every other mode the largest.
fn reduce_bool(vals: &[bool], mode: SortMode) -> Option<bool> {
    match mode {
        SortMode::Min => vals.iter().copied().min(),
        _ => vals.iter().copied().max(),
    }
}

fn sum_ascending(vals: &[f64]) -> f64 {
    if vals.len() < 2 {
        return vals.iter().sum();
    }
    let mut sorted = vals.to_vec();
    sorted.sort_unstable_by(|a, b| a.total_cmp(b));
    sorted.iter().sum()
}

fn reduce_f64_distances(vals: &[f64], mode: SortMode) -> Option<f64> {
    if vals.is_empty() {
        return None;
    }
    match mode {
        SortMode::Min => vals.iter().copied().min_by(|a, b| a.total_cmp(b)),
        SortMode::Max => vals.iter().copied().max_by(|a, b| a.total_cmp(b)),
        // Lucene adds the values in the order a column stores them: ascending.
        SortMode::Sum => Some(sum_ascending(vals)),
        SortMode::Avg => Some(sum_ascending(vals) / (vals.len() as f64)),
        SortMode::Median => {
            let mut sorted = vals.to_vec();
            sorted.sort_unstable_by(|a, b| a.total_cmp(b));
            let mid = sorted.len() / 2;
            if sorted.len() % 2 == 1 {
                Some(sorted[mid])
            } else {
                Some((sorted[mid - 1] + sorted[mid]) * 0.5)
            }
        }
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
        base_doc,
        active_mask,
        sort_specs,
        scores,
        sec,
        analyzers,
        false,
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
        base_doc,
        active_mask,
        sort_specs,
        scores,
        sec,
        analyzers,
        true,
        out_per_field,
    )
}

#[allow(clippy::too_many_arguments)]
fn extract_window_sort_keys_inner(
    segment: &dyn SegmentReader,
    seg_doc_offset: u32,
    base_doc: u32,
    active_mask: &SelectionMask,
    sort_specs: &[SortSpec],
    scores: &[f32; MICRO_BATCH_DOCS],
    sec: &SecurityContext,
    analyzers: &quorix_query::AnalyzerRegistry,
    defer_ids: bool,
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
            SortField::Doc | SortField::ShardDoc => {
                active_mask.for_each_active(|rel| {
                    let global_doc = seg_doc_offset
                        .saturating_add(base_doc)
                        .saturating_add(u32::from(rel));
                    col_buf[rel as usize] = SortValue::Doc(global_doc);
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
                let mut field_type = String::new();
                if let Some(fi) = segment.field_info(fid, sec) {
                    field_type.clone_from(&fi.field_type);
                    if !fi.doc_values {
                        return Err(QuorixError::IllegalArgument {
                            reason: format!(
                                "Can't load fielddata on [{name}] because fielddata is unsupported on fields of type [{}]. Use doc values instead.",
                                fi.field_type
                            ),
                        });
                    }
                    is_ip = fi.field_type == "ip";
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
                        base_doc,
                        active_mask,
                        spec.mode,
                        is_ip,
                        sec,
                        analyzers,
                        col_buf,
                    )?;
                } else {
                    extract_dv_column_window(
                        &dv,
                        base_doc,
                        active_mask,
                        spec.mode,
                        is_ip,
                        col_buf,
                    )?;
                }
                if let Some(kind) = spec.numeric_type.as_deref()
                    && numeric_type_applies(&field_type, kind)
                {
                    active_mask.for_each_active(|rel| {
                        let slot = &mut col_buf[rel as usize];
                        if !slot.is_missing() {
                            convert_numeric_type(&field_type, kind, spec, slot);
                        }
                    });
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
                                    geo_spec.distance_type,
                                ));
                            }
                        }
                        if let Some(meters) = reduce_f64_distances(&dist_scratch, spec.mode) {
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

/// Whether `numeric_type` `kind` changes the values of a field of `field_type`. The conversion
/// is applied when the keys are read, so that it also decides the order and `search_after`.
fn numeric_type_applies(field_type: &str, kind: &str) -> bool {
    let floating = matches!(
        field_type,
        "scaled_float" | "float" | "half_float" | "double"
    );
    match (kind, field_type) {
        ("long" | "date" | "date_nanos", _) if floating => true,
        ("double", "date_nanos" | "long" | "integer" | "short" | "byte" | "date") => true,
        ("date_nanos", "date") | ("date", "date_nanos") => true,
        _ => false,
    }
}

/// Field type whose missing-value sentinel a converted key takes.
fn converted_type<'a>(field_type: &'a str, spec: &SortSpec) -> &'a str {
    match spec.numeric_type.as_deref() {
        Some(kind) if numeric_type_applies(field_type, kind) => match kind {
            "double" => "double",
            _ => "long",
        },
        _ => field_type,
    }
}

/// Applies `numeric_type` of a sort clause to a present value; false when the value is left as
/// it is. Floating point values become whole numbers, whole numbers become doubles, and dates
/// change their resolution.
fn convert_numeric_type(
    field_type: &str,
    kind: &str,
    spec: &SortSpec,
    key: &mut SortValue,
) -> bool {
    const NANOS_PER_MILLI: i64 = 1_000_000;
    let floating = matches!(
        field_type,
        "scaled_float" | "float" | "half_float" | "double"
    );
    let decoded = match (&*key, spec.scaled_float_factor) {
        (SortValue::I64(scaled), Some(factor)) if field_type == "scaled_float" => {
            Some(quorix_index::decode_scaled_float(*scaled, factor))
        }
        (SortValue::F64(value), _) if floating => Some(*value),
        _ => None,
    };
    let converted = match (kind, field_type) {
        ("long" | "date" | "date_nanos", _) if floating => {
            decoded.map(|value| SortValue::I64(value as i64))
        }
        ("double", "date_nanos") => match key {
            SortValue::I64(v) => Some(SortValue::F64((*v / NANOS_PER_MILLI) as f64)),
            _ => None,
        },
        ("double", "long" | "integer" | "short" | "byte" | "date") => match key {
            SortValue::I64(v) => Some(SortValue::F64(*v as f64)),
            _ => None,
        },
        ("date_nanos", "date") => match key {
            SortValue::I64(v) => Some(SortValue::I64(v.saturating_mul(NANOS_PER_MILLI))),
            _ => None,
        },
        ("date", "date_nanos") => match key {
            SortValue::I64(v) => Some(SortValue::I64(v.div_euclid(NANOS_PER_MILLI))),
            _ => None,
        },
        _ => None,
    };
    match converted {
        Some(value) => {
            *key = value;
            true
        }
        None => false,
    }
}

/// Renders a present sort value of a mapped numeric field the way OpenSearch does: 32-bit
/// precision for `float` / `half_float`, and the decoded double for `scaled_float`.
fn render_present_sort_value(field_type: &str, spec: &SortSpec, key: &mut SortValue) {
    if let Some(kind) = spec.numeric_type.as_deref()
        && numeric_type_applies(field_type, kind)
    {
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
                .then(|| spec.unmapped_type.clone())
                .flatten()
        }) else {
            continue;
        };
        if !key.is_missing() {
            render_present_sort_value(field_type.as_str(), spec, key);
            continue;
        }
        let use_max = (spec.order == SortOrder::Asc) ^ matches!(spec.missing, SortMissing::First);
        match converted_type(&field_type, spec) {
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
        let SortField::Field(name) = &spec.field else {
            continue;
        };
        let Some(field_type) = segments.iter().find_map(|seg| {
            let fid = seg.field_id_by_name(name, sec)?;
            seg.field_info(fid, sec).map(|fi| fi.field_type.clone())
        }) else {
            continue;
        };
        let field_type = if let Some(kind) = spec.numeric_type.as_deref()
            && numeric_type_applies(&field_type, kind)
        {
            converted_type(&field_type, spec).to_owned()
        } else {
            normalize_cursor_precision(field_type.as_str(), spec, key);
            field_type
        };
        if matches!(spec.missing, SortMissing::Custom(_)) {
            continue;
        }
        let use_max = (spec.order == SortOrder::Asc) ^ matches!(spec.missing, SortMissing::First);
        let is_sentinel = match field_type.as_str() {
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
    base_doc: u32,
    active_mask: &SelectionMask,
    mode: SortMode,
    is_ip: bool,
    sec: &SecurityContext,
    analyzers: &quorix_query::AnalyzerRegistry,
    col_buf: &mut [SortValue; MICRO_BATCH_DOCS],
) -> QuorixResult<()> {
    let Some(bj) = segment.block_join(sec) else {
        return Ok(());
    };
    let Some(parent_bits) = bj.parent_bitset(0) else {
        return Ok(());
    };

    // Evaluate optional `nested.filter` against child documents in this segment.
    let filter_matches: Option<std::sync::Arc<quorix_common::FixedBitset>> =
        if let Some(filter) = &nested.filter {
            let (bits, _) = quorix_query::execute_query_to_bitset(
                filter,
                segment,
                sec,
                analyzers,
                quorix_query::QueryExecOptions::default(),
            )?;
            Some(bits)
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
        match aggregate_nested_children_dv(dv, &child_docs, mode, is_ip) {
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
) -> QuorixResult<Option<SortValue>> {
    match dv.raw_column_kind() {
        ColumnKind::NumericI64 | ColumnKind::DateMillis => {
            let mut vals = Vec::new();
            for &doc_id in child_docs {
                for v in dv.iter_doc_values_i64(doc_id)? {
                    vals.push(v);
                }
            }
            let picked = reduce_i64(&vals, mode);
            Ok(picked.map(SortValue::I64))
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
            Ok(reduce_f64_distances(&vals, mode).map(SortValue::F64))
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
    col_buf: &mut [SortValue; MICRO_BATCH_DOCS],
) -> QuorixResult<()> {
    let words = active_mask.as_words();
    match dv.raw_column_kind() {
        ColumnKind::NumericI64 | ColumnKind::DateMillis => {
            dv.for_each_batch_1024_i64(base_doc, words, |doc_id, vals| {
                let picked = reduce_i64(vals, mode);
                if let Some(v) = picked {
                    let rel = (doc_id - base_doc) as usize;
                    col_buf[rel] = SortValue::I64(v);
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
                let picked = reduce_f64_distances(vals, mode);
                if let Some(v) = picked {
                    let rel = (doc_id - base_doc) as usize;
                    col_buf[rel] = SortValue::F64(v);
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
        let val =
            compiled.eval_value_on_bridge_with_source(&bridge, sec, score, None, source_bytes)?;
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
            let base_doc = doc_id & !((MICRO_BATCH_DOCS as u32) - 1);
            let rel = (doc_id - base_doc) as usize;
            let mut mask = SelectionMask::new_empty();
            mask.set(rel);
            dv.for_each_batch_1024_geo_points(base_doc, mask.as_words(), |_d, doc_pts| {
                for &(lat, lon) in doc_pts {
                    vals.push(FieldValue::GeoPoint { lat, lon });
                }
            })?;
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
                    let base_doc = doc_id & !((MICRO_BATCH_DOCS as u32) - 1);
                    let rel = (doc_id - base_doc) as usize;
                    let mut mask = SelectionMask::new_empty();
                    mask.set(rel);
                    let mut ords = Vec::new();
                    dv.for_each_batch_1024_ordinals(base_doc, mask.as_words(), |_d, ord| {
                        ords.push(ord);
                    })?;
                    ords.sort_unstable();
                    ords.dedup();
                    for ord in ords {
                        if let Some(term_bytes) = dv.get_term_owned(ord)? {
                            vals.push(FieldValue::Keyword(
                                String::from_utf8_lossy(&term_bytes).into_owned(),
                            ));
                        }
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
    fn numeric_type_changes_the_unit_of_a_value() {
        let spec = SortSpec::new(SortField::Field("f".to_owned()));
        let mut key = SortValue::F64(-2.9);
        assert!(convert_numeric_type("double", "long", &spec, &mut key));
        assert_eq!(key, SortValue::I64(-2));
        let mut key = SortValue::I64(5);
        assert!(convert_numeric_type("long", "double", &spec, &mut key));
        assert_eq!(key, SortValue::F64(5.0));
        let mut key = SortValue::I64(1_500);
        assert!(convert_numeric_type("date", "date_nanos", &spec, &mut key));
        assert_eq!(key, SortValue::I64(1_500_000_000));
        assert!(!convert_numeric_type("keyword", "long", &spec, &mut key));
    }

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
        assert_eq!(reduce_f64_distances(&vals, SortMode::Sum), Some(3.75));
    }
}
