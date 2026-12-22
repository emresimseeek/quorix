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

fn reduce_f64_distances(vals: &mut [f64], mode: SortMode) -> Option<f64> {
    if vals.is_empty() {
        return None;
    }
    match mode {
        SortMode::Min => vals.iter().copied().min_by(|a, b| a.total_cmp(b)),
        SortMode::Max => vals.iter().copied().max_by(|a, b| a.total_cmp(b)),
        SortMode::Avg => Some(vals.iter().sum::<f64>() / (vals.len() as f64)),
        SortMode::Median => {
            vals.sort_unstable_by(|a, b| a.total_cmp(b));
            let mid = vals.len() / 2;
            if vals.len() % 2 == 1 {
                Some(vals[mid])
            } else {
                Some((vals[mid - 1] + vals[mid]) * 0.5)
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
                let Some(fid) = segment.field_id_by_name(name, sec) else {
                    continue;
                };
                let mut is_ip = false;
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
                }
                let Some(dv) = segment.doc_values(fid, sec) else {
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
                        if let Some(meters) = reduce_f64_distances(&mut dist_scratch, spec.mode) {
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
/// precision for `float` / `half_float`, and the decoded double for `scaled_float`.
fn render_present_sort_value(field_type: &str, spec: &SortSpec, key: &mut SortValue) {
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
        let Some(fid) = segment.field_id_by_name(name, sec) else {
            continue;
        };
        let Some(fi) = segment.field_info(fid, sec) else {
            continue;
        };
        if !key.is_missing() {
            render_present_sort_value(fi.field_type.as_str(), spec, key);
            continue;
        }
        let use_max = (spec.order == SortOrder::Asc) ^ matches!(spec.missing, SortMissing::First);
        match fi.field_type.as_str() {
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
        normalize_cursor_precision(field_type.as_str(), spec, key);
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
            let picked = match mode {
                SortMode::Min => vals.iter().copied().min(),
                SortMode::Max => vals.iter().copied().max(),
                SortMode::Avg => (!vals.is_empty()).then(|| {
                    let sum: i128 = vals.iter().map(|&v| i128::from(v)).sum();
                    (sum / (vals.len() as i128)) as i64
                }),
                SortMode::Median => (!vals.is_empty()).then(|| {
                    vals.sort_unstable();
                    vals[vals.len() / 2]
                }),
            };
            Ok(picked.map(SortValue::I64))
        }
        ColumnKind::NumericU64 => {
            let mut vals = Vec::new();
            for &doc_id in child_docs {
                for v in dv.iter_doc_values_u64(doc_id)? {
                    vals.push(v);
                }
            }
            let picked = match mode {
                SortMode::Min => vals.iter().copied().min(),
                SortMode::Max => vals.iter().copied().max(),
                SortMode::Avg => (!vals.is_empty()).then(|| {
                    let sum: u128 = vals.iter().map(|&v| u128::from(v)).sum();
                    (sum / (vals.len() as u128)) as u64
                }),
                SortMode::Median => (!vals.is_empty()).then(|| {
                    vals.sort_unstable();
                    vals[vals.len() / 2]
                }),
            };
            Ok(picked.map(SortValue::U64))
        }
        ColumnKind::NumericF64 => {
            let mut vals = Vec::new();
            for &doc_id in child_docs {
                for v in dv.iter_doc_values_f64(doc_id)? {
                    vals.push(v);
                }
            }
            Ok(reduce_f64_distances(&mut vals, mode).map(SortValue::F64))
        }
        ColumnKind::Boolean => {
            let mut vals = Vec::new();
            for &doc_id in child_docs {
                for v in dv.iter_doc_values_bool(doc_id)? {
                    vals.push(v);
                }
            }
            let picked = match mode {
                SortMode::Min => vals.iter().copied().min(),
                SortMode::Max | SortMode::Avg | SortMode::Median => vals.iter().copied().max(),
            };
            Ok(picked.map(SortValue::Bool))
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
                                    SortMode::Max | SortMode::Avg | SortMode::Median => key > *cur,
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
                                    SortMode::Max | SortMode::Avg | SortMode::Median => s > *cur,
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
                let picked = match mode {
                    SortMode::Min => vals.iter().copied().min(),
                    SortMode::Max => vals.iter().copied().max(),
                    SortMode::Avg => (!vals.is_empty()).then(|| {
                        let sum: i128 = vals.iter().map(|&v| i128::from(v)).sum();
                        (sum / (vals.len() as i128)) as i64
                    }),
                    SortMode::Median => (!vals.is_empty()).then(|| {
                        let mut tmp = vals.to_vec();
                        tmp.sort_unstable();
                        tmp[tmp.len() / 2]
                    }),
                };
                if let Some(v) = picked {
                    let rel = (doc_id - base_doc) as usize;
                    col_buf[rel] = SortValue::I64(v);
                }
            })?;
        }
        ColumnKind::NumericU64 => {
            dv.for_each_batch_1024_u64(base_doc, words, |doc_id, vals| {
                let picked = match mode {
                    SortMode::Min => vals.iter().copied().min(),
                    SortMode::Max => vals.iter().copied().max(),
                    SortMode::Avg => (!vals.is_empty()).then(|| {
                        let sum: u128 = vals.iter().map(|&v| u128::from(v)).sum();
                        (sum / (vals.len() as u128)) as u64
                    }),
                    SortMode::Median => (!vals.is_empty()).then(|| {
                        let mut tmp = vals.to_vec();
                        tmp.sort_unstable();
                        tmp[tmp.len() / 2]
                    }),
                };
                if let Some(v) = picked {
                    let rel = (doc_id - base_doc) as usize;
                    col_buf[rel] = SortValue::U64(v);
                }
            })?;
        }
        ColumnKind::NumericF64 => {
            dv.for_each_batch_1024_f64(base_doc, words, |doc_id, vals| {
                let picked = match mode {
                    SortMode::Min => vals.iter().copied().min_by(|a, b| a.total_cmp(b)),
                    SortMode::Max => vals.iter().copied().max_by(|a, b| a.total_cmp(b)),
                    SortMode::Avg => {
                        (!vals.is_empty()).then(|| vals.iter().sum::<f64>() / (vals.len() as f64))
                    }
                    SortMode::Median => (!vals.is_empty()).then(|| {
                        let mut tmp = vals.to_vec();
                        tmp.sort_unstable_by(|a, b| a.total_cmp(b));
                        let mid = tmp.len() / 2;
                        if tmp.len() % 2 == 1 {
                            tmp[mid]
                        } else {
                            (tmp[mid - 1] + tmp[mid]) * 0.5
                        }
                    }),
                };
                if let Some(v) = picked {
                    let rel = (doc_id - base_doc) as usize;
                    col_buf[rel] = SortValue::F64(v);
                }
            })?;
        }
        ColumnKind::Boolean => {
            dv.for_each_batch_1024_bool(base_doc, words, |doc_id, vals| {
                let picked = match mode {
                    SortMode::Min => vals.iter().copied().min(),
                    SortMode::Max | SortMode::Avg | SortMode::Median => vals.iter().copied().max(),
                };
                if let Some(v) = picked {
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
                                SortMode::Max | SortMode::Avg | SortMode::Median => key > *cur_key,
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
                            SortMode::Max | SortMode::Avg | SortMode::Median => ord > cur,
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
        quorix_query::ScriptValue::Object(_) => Vec::new(),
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
                    for v in dv.iter_doc_values_i64(doc_id)? {
                        if is_date_nanos {
                            vals.push(format_nanos_field_value(v, effective_format));
                        } else {
                            vals.push(FieldValue::I64(v));
                        }
                    }
                }
                ColumnKind::DateMillis => {
                    for v in dv.iter_doc_values_i64(doc_id)? {
                        vals.push(format_date_field_value(v, effective_format));
                    }
                }
                ColumnKind::NumericU64 => {
                    for v in dv.iter_doc_values_u64(doc_id)? {
                        vals.push(FieldValue::U64(v));
                    }
                }
                ColumnKind::NumericF64 => {
                    for v in dv.iter_doc_values_f64(doc_id)? {
                        vals.push(FieldValue::F64(v));
                    }
                }
                ColumnKind::Boolean => {
                    for v in dv.iter_doc_values_bool(doc_id)? {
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

/// Extracts requested `fields` entries (such as `geo_point` as GeoJSON, `date` as ISO-8601,
/// and `_source` fallbacks for non-docvalue types like `xy_point`, `flat_object`,
/// `constant_keyword`, `date_range`, `integer_range`, `ip_range`, `geo_shape`, `rank_feature`,
/// and `search_as_you_type`) when not already populated by `docvalue_fields`, `script_fields`,
/// or `derived`.
pub fn extract_requested_fields(
    segment: &dyn SegmentReader,
    doc_id: u32,
    fields: &[String],
    source_bytes: Option<&[u8]>,
    sec: &SecurityContext,
    out: &mut BTreeMap<String, Vec<FieldValue>>,
) -> QuorixResult<()> {
    for name in fields {
        if name.contains('*') {
            if let Some(src) = source_bytes {
                let mut matched_paths = Vec::new();
                collect_wildcard_source_paths(src, "", name, &mut matched_paths);
                for path in matched_paths {
                    if out.contains_key(&path) {
                        continue;
                    }
                    let fid = segment.field_id_by_name(&path, sec);
                    let field_type = fid
                        .and_then(|id| segment.field_info(id, sec))
                        .map(|info| info.field_type.as_str());
                    if let Some(vals) = extract_fields_from_source(src, &path, field_type, sec)
                        && !vals.is_empty()
                    {
                        out.insert(path, vals);
                    }
                }
            }
            continue;
        }
        if out.contains_key(name) {
            continue;
        }
        let fid = segment.field_id_by_name(name, sec);
        let field_type = fid
            .and_then(|id| segment.field_info(id, sec))
            .map(|info| info.field_type.as_str());

        // Types whose `fields` API representation comes from `_source` rather than DocValues.
        if matches!(
            field_type,
            Some("xy_point" | "flat_object" | "constant_keyword" | "date_range")
        ) {
            if let Some(src) = source_bytes
                && let Some(vals) = extract_fields_from_source(src, name, field_type, sec)
                && !vals.is_empty()
            {
                out.insert(name.clone(), vals);
            }
            continue;
        }

        // `float` / `half_float` render the `_source` literal at 32-bit precision; a value the
        // source lookup cannot reach (`copy_to`, `null_value`, object arrays, disabled
        // `_source`) comes from doc values instead.
        if matches!(field_type, Some("float" | "half_float"))
            && let Some(src) = source_bytes
            && let Some(vals) = extract_fields_from_source(src, name, field_type, sec)
            && !vals.is_empty()
        {
            out.insert(name.clone(), vals);
            continue;
        }

        let Some(fid) = fid else {
            if let Some(src) = source_bytes
                && let Some(vals) = extract_fields_from_source(src, name, None, sec)
                && !vals.is_empty()
            {
                out.insert(name.clone(), vals);
            }
            continue;
        };
        let Some(dv) = segment.doc_values(fid, sec) else {
            if let Some(src) = source_bytes
                && let Some(vals) = extract_fields_from_source(src, name, field_type, sec)
                && !vals.is_empty()
            {
                out.insert(name.clone(), vals);
            }
            continue;
        };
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
                    let mapped_format = segment.date_format(fid, sec);
                    for v in dv.iter_doc_values_i64(doc_id)? {
                        if is_date_nanos {
                            vals.push(format_nanos_field_value(v, mapped_format.as_deref()));
                        } else {
                            vals.push(FieldValue::I64(v));
                        }
                    }
                }
                ColumnKind::DateMillis => {
                    let mapped_format = segment.date_format(fid, sec);
                    for v in dv.iter_doc_values_i64(doc_id)? {
                        vals.push(format_date_field_value(v, mapped_format.as_deref()));
                    }
                }
                ColumnKind::NumericU64 => {
                    for v in dv.iter_doc_values_u64(doc_id)? {
                        vals.push(FieldValue::U64(v));
                    }
                }
                ColumnKind::NumericF64 => {
                    for v in dv.iter_doc_values_f64(doc_id)? {
                        vals.push(FieldValue::F64(v));
                    }
                }
                ColumnKind::Boolean => {
                    for v in dv.iter_doc_values_bool(doc_id)? {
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
        // A keyword column without a value for this document dropped it (`ignore_above`) or never
        // had one; the `_source` literal is not a value of the field.
        let keyword_column =
            field_type == Some("keyword") && matches!(dv.column_kind(), ColumnKind::SortedKeyword);
        if vals.is_empty()
            && !keyword_column
            && let Some(src) = source_bytes
            && let Some(fallback) = extract_fields_from_source(src, name, field_type, sec)
        {
            vals = fallback;
        }
        if !vals.is_empty() {
            out.insert(name.clone(), vals);
        }
    }
    Ok(())
}

fn wildcard_field_match(pattern: &str, text: &str) -> bool {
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

fn collect_wildcard_source_paths(
    source: &[u8],
    prefix: &str,
    pattern: &str,
    out: &mut Vec<String>,
) {
    for item in sonic_rs::to_object_iter(source) {
        let Ok((k, v)) = item else {
            continue;
        };
        let key = k.as_ref();
        let full = if prefix.is_empty() {
            key.to_owned()
        } else {
            format!("{prefix}.{key}")
        };
        let raw = v.as_raw_str().trim();
        if raw.starts_with('{') {
            collect_wildcard_source_paths(raw.as_bytes(), &full, pattern, out);
        } else if wildcard_field_match(pattern, &full) {
            out.push(full);
        }
    }
}

fn find_json_raw_slice(source: &[u8], path: &str) -> Option<String> {
    let (head, tail) = match path.split_once('.') {
        Some((h, t)) => (h, Some(t)),
        None => (path, None),
    };
    for item in sonic_rs::to_object_iter(source) {
        let (k, v) = item.ok()?;
        if k.as_ref() != head {
            continue;
        }
        let raw = v.as_raw_str();
        return match tail {
            Some(rest) => find_json_raw_slice(raw.as_bytes(), rest),
            None => Some(raw.to_owned()),
        };
    }
    None
}

fn normalize_date_bound_iso(s: &str) -> String {
    let bytes = s.as_bytes();
    if bytes.len() == 10
        && bytes[4] == b'-'
        && bytes[7] == b'-'
        && bytes[..4].iter().all(u8::is_ascii_digit)
        && bytes[5..7].iter().all(u8::is_ascii_digit)
        && bytes[8..10].iter().all(u8::is_ascii_digit)
    {
        format!("{s}T00:00:00.000Z")
    } else {
        s.to_owned()
    }
}

fn parse_raw_json_to_field_value(raw: &str, normalize_dates: bool) -> Option<FieldValue> {
    let trimmed = raw.trim();
    if trimmed.is_empty() || trimmed == "null" {
        return None;
    }
    if trimmed.starts_with('{') {
        let mut map = BTreeMap::new();
        for item in sonic_rs::to_object_iter(trimmed.as_bytes()) {
            let (k, v) = item.ok()?;
            if let Some(parsed) = parse_raw_json_to_field_value(v.as_raw_str(), normalize_dates) {
                map.insert(k.as_ref().to_owned(), parsed);
            }
        }
        return Some(FieldValue::Object(map));
    }
    if trimmed.starts_with('[') {
        let mut items = Vec::new();
        for item in sonic_rs::to_array_iter(trimmed.as_bytes()) {
            let v = item.ok()?;
            if let Some(parsed) = parse_raw_json_to_field_value(v.as_raw_str(), normalize_dates) {
                items.push(parsed);
            }
        }
        return Some(FieldValue::Array(items));
    }
    if trimmed.starts_with('"') {
        let s: String = sonic_rs::serde::from_str(trimmed).ok()?;
        let s = if normalize_dates {
            normalize_date_bound_iso(&s)
        } else {
            s
        };
        return Some(FieldValue::Keyword(s));
    }
    if trimmed == "true" {
        return Some(FieldValue::Bool(true));
    }
    if trimmed == "false" {
        return Some(FieldValue::Bool(false));
    }
    if trimmed.contains('.') || trimmed.contains('e') || trimmed.contains('E') {
        trimmed.parse::<f64>().ok().map(FieldValue::F64)
    } else if let Ok(i) = trimmed.parse::<i64>() {
        Some(FieldValue::I64(i))
    } else if let Ok(u) = trimmed.parse::<u64>() {
        Some(FieldValue::U64(u))
    } else {
        trimmed.parse::<f64>().ok().map(FieldValue::F64)
    }
}

fn field_value_as_f64(val: &FieldValue) -> Option<f64> {
    match val {
        FieldValue::I64(v) => Some(*v as f64),
        FieldValue::U64(v) => Some(*v as f64),
        FieldValue::F64(v) => Some(*v),
        _ => None,
    }
}

fn to_xy_point(val: &FieldValue) -> Option<FieldValue> {
    match val {
        FieldValue::Object(map) => {
            let x = field_value_as_f64(map.get("x")?)?;
            let y = field_value_as_f64(map.get("y")?)?;
            Some(FieldValue::XyPoint { x, y })
        }
        FieldValue::Array(items) if items.len() == 2 => {
            let x = field_value_as_f64(&items[0])?;
            let y = field_value_as_f64(&items[1])?;
            Some(FieldValue::XyPoint { x, y })
        }
        FieldValue::Keyword(s) => {
            let (xs, ys) = s.split_once(',')?;
            let x = xs.trim().parse::<f64>().ok()?;
            let y = ys.trim().parse::<f64>().ok()?;
            Some(FieldValue::XyPoint { x, y })
        }
        _ => None,
    }
}

fn format_java_map_value(val: &FieldValue) -> String {
    match val {
        FieldValue::I64(v) => v.to_string(),
        FieldValue::U64(v) => v.to_string(),
        FieldValue::F64(v) => v.to_string(),
        FieldValue::Bool(v) => v.to_string(),
        FieldValue::Keyword(s) => s.clone(),
        FieldValue::GeoPoint { lat, lon } => format!("{lat},{lon}"),
        FieldValue::XyPoint { x, y } => format!("{x},{y}"),
        FieldValue::Array(items) => {
            let inner: Vec<String> = items.iter().map(format_java_map_value).collect();
            format!("[{}]", inner.join(", "))
        }
        FieldValue::Object(map) => {
            let inner: Vec<String> = map
                .iter()
                .map(|(k, v)| format!("{k}={}", format_java_map_value(v)))
                .collect();
            format!("{{{}}}", inner.join(", "))
        }
    }
}

/// A multi-field (`t.en` under `t`) holds the value its parent field was indexed from: the raw
/// `_source` value of the nearest ancestor path that is a leaf (not an object).
fn multi_field_parent_raw(source: &[u8], name: &str, sec: &SecurityContext) -> Option<String> {
    let mut parent = name;
    while let Some((head, _)) = parent.rsplit_once('.') {
        parent = head;
        if let Some(raw) = find_json_raw_slice(source, parent) {
            // The parent is read from the unprojected `_source`: field-level security and masking
            // of the parent apply to the child.
            return (!raw.trim_start().starts_with('{') && sec.can_access_field_unmasked(parent))
                .then_some(raw);
        }
    }
    None
}

fn extract_fields_from_source(
    source: &[u8],
    name: &str,
    field_type: Option<&str>,
    sec: &SecurityContext,
) -> Option<Vec<FieldValue>> {
    // `source` is unprojected: a field denied by FLS or covered by masking is never read from it.
    if !sec.can_access_field_unmasked(name) {
        return None;
    }
    let raw =
        find_json_raw_slice(source, name).or_else(|| multi_field_parent_raw(source, name, sec))?;
    let normalize_dates = field_type == Some("date_range");
    let parsed = parse_raw_json_to_field_value(&raw, normalize_dates)?;
    match field_type {
        Some("xy_point") => {
            if let Some(pt) = to_xy_point(&parsed) {
                return Some(vec![pt]);
            }
            if let FieldValue::Array(items) = parsed {
                let pts: Vec<FieldValue> = items.iter().filter_map(to_xy_point).collect();
                if !pts.is_empty() {
                    return Some(pts);
                }
            }
            None
        }
        Some("flat_object") => Some(vec![FieldValue::Keyword(format_java_map_value(&parsed))]),
        Some("constant_keyword") => match parsed {
            FieldValue::Array(items) => Some(vec![FieldValue::Array(items)]),
            other => Some(vec![FieldValue::Array(vec![other])]),
        },
        Some("float" | "half_float") => {
            let items = match parsed {
                FieldValue::Array(items) => items,
                other => vec![other],
            };
            // Objects (an object array on the path) hold no number: doc values answer instead.
            let numeric = !items.is_empty()
                && items
                    .iter()
                    .all(|v| !matches!(v, FieldValue::Object(_) | FieldValue::Array(_)));
            numeric.then(|| items.into_iter().map(source_value_as_f32).collect())
        }
        _ => match parsed {
            FieldValue::Array(items) => (!items.is_empty()).then_some(items),
            other => Some(vec![other]),
        },
    }
}

/// Converts a `_source` number of a `float` / `half_float` field to the 32-bit float the field
/// type parses it into, rendered by its shortest decimal form (`0.1`, not `0.10000000149011612`).
/// `half_float` values keep this precision in the `fields` response; only doc values are
/// quantized to 16 bits.
fn source_value_as_f32(value: FieldValue) -> FieldValue {
    let parsed = match &value {
        FieldValue::I64(v) => Some(*v as f64),
        FieldValue::U64(v) => Some(*v as f64),
        FieldValue::F64(v) => Some(*v),
        FieldValue::Keyword(s) => s.trim().parse::<f64>().ok(),
        _ => None,
    };
    match parsed {
        Some(v) => FieldValue::F64(shortest_f32_as_f64(v)),
        None => value,
    }
}

#[cfg(test)]
mod source_fallback_security_tests {
    use super::*;
    use quorix_common::{FlsPolicy, Principal, SecurityContext, Tenant};

    #[test]
    fn source_fallback_skips_denied_fields_and_their_multi_fields() {
        let src = br#"{"title":"secret","other":"ok"}"#;
        let sec = SecurityContext::new(Principal::new("u"), Tenant::Global, 1)
            .with_fls(FlsPolicy::Exclude(vec!["title".into()]));
        assert!(extract_fields_from_source(src, "title", None, &sec).is_none());
        assert!(extract_fields_from_source(src, "title.en", None, &sec).is_none());
        assert!(extract_fields_from_source(src, "other", None, &sec).is_some());
    }
}
