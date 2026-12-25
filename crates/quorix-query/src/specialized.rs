//! specialized query families:
//! `more_like_this`, `pinned`, `distance_feature`, `rank_feature`, and `rank_features`.
//!
//! Strictly 100% safe Rust (`#![deny(unsafe_code)]`, zero `unsafe` blocks).
//! All segment accesses flow through [`SegmentReader`] with `&SecurityContext` so
//! tombstones, DLS, and FLS are enforced fail-closed at the storage boundary.

use std::collections::{HashMap, HashSet};
use std::future::Future;
use std::pin::Pin;
use std::task::{Context, Poll, Waker};

use quorix_analysis::{AnalysisScratch, AnalyzerRegistry, TokenStream as _};
use quorix_common::{BoxFuture, QuorixError, QuorixResult, SecurityContext};
use quorix_index::{
    BkdKeyKind, BkdRangeQuery, ColumnKind, NO_MORE_DOCS, ScopedDocValues, SegmentReader, TermMeta,
    decode_date_millis_key, decode_f64_key, decode_feature_code, decode_i64_key, decode_u64_key,
};
use sonic_rs::{
    Read,
    parser::{Parser, Reference},
    reader::Reader as _,
};

use crate::batch::{MICRO_BATCH_DOCS, MICRO_BATCH_WORDS, ScoreBuffer, SelectionMask};
use crate::dsl::{
    BoolQuery, DistanceFeatureQuery, DistanceOrigin, IdsQuery, MoreLikeThisLike, MoreLikeThisQuery,
    PinnedQuery, Query, RankFeatureFunction, RankFeatureQuery, RankFeaturesQuery, TermQuery,
    TermValue,
};
use crate::exec::{QueryExecOptions, QueryExecutionResult, QueryExecutionStats, ShardStatsView};
use crate::geo::{GeoDistanceType, GeoPoint, geo_distance_meters};

/// Maximum JSON nesting depth accepted when extracting `_source` fields for `more_like_this`.
const MAX_SOURCE_DEPTH: usize = 64;

// ============================================================================
// Formula & scoring kernels
// ============================================================================

/// Reciprocal-decay scoring formula for `distance_feature`:
/// `score = boost * pivot / (pivot + distance)`.
///
/// Returns `0.0` for non-finite inputs or non-positive `pivot`.
#[must_use]
#[inline]
pub fn distance_feature_score(boost: f32, pivot: f64, distance: f64) -> f32 {
    if !pivot.is_finite() || pivot <= 0.0 || !distance.is_finite() || distance < 0.0 {
        return 0.0;
    }
    let raw = f64::from(boost) * pivot / (pivot + distance);
    if raw.is_finite() { raw as f32 } else { 0.0 }
}

/// Sound upper bound on any `distance_feature` score (attained at `distance == 0`).
#[must_use]
#[inline]
pub fn distance_feature_upper_bound(boost: f32) -> f32 {
    if boost.is_finite() && boost > 0.0 {
        boost
    } else {
        0.0
    }
}

/// Evaluates the OpenSearch 3.10.1 `rank_feature` scoring curve on positive feature value `s`.
///
/// - `saturation`: `S / (S + pivot)`
/// - `log`: `ln(scaling_factor + S)`
/// - `sigmoid`: `S^e / (S^e + pivot^e)`
/// - `linear`: `S`
///
/// Returns `None` for non-positive/non-finite feature values (positive-value validation).
#[must_use]
#[inline]
pub fn eval_rank_feature_function(function: RankFeatureFunction, s: f64) -> Option<f64> {
    if !s.is_finite() || s <= 0.0 {
        return None;
    }
    let value = match function {
        RankFeatureFunction::Saturation { pivot } => {
            if !pivot.is_finite() || pivot <= 0.0 {
                return None;
            }
            s / (s + pivot)
        }
        RankFeatureFunction::SaturationAuto => s / (s + 1.0),
        RankFeatureFunction::Log { scaling_factor } => {
            if !scaling_factor.is_finite() || scaling_factor <= 0.0 {
                return None;
            }
            (scaling_factor + s).ln()
        }
        RankFeatureFunction::Sigmoid { pivot, exponent } => {
            if !pivot.is_finite() || pivot <= 0.0 || !exponent.is_finite() || exponent <= 0.0 {
                return None;
            }
            let sp = s.powf(exponent);
            let pp = pivot.powf(exponent);
            if sp.is_finite() && pp.is_finite() && (sp + pp) > 0.0 {
                sp / (sp + pp)
            } else {
                let ratio = (pivot / s).powf(exponent);
                if ratio.is_finite() {
                    1.0 / (1.0 + ratio)
                } else if pivot > s {
                    0.0
                } else {
                    1.0
                }
            }
        }
        RankFeatureFunction::Linear => s,
    };
    value.is_finite().then_some(value)
}

/// Evaluates a `rank_feature` / `rank_features` score including `boost` scaling.
#[must_use]
#[inline]
pub fn rank_feature_score(function: RankFeatureFunction, s: f64, boost: f32) -> Option<f32> {
    let value = eval_rank_feature_function(function, s)?;
    let scaled = value * f64::from(boost);
    if scaled.is_finite() {
        Some(scaled as f32)
    } else {
        None
    }
}

/// Scores a stored feature code exactly like Lucene's `FeatureField`: the code is decoded to the
/// reduced precision float and the curve is evaluated in the same float/double steps.
///
/// Returns `None` for an unresolved [`RankFeatureFunction::SaturationAuto`], invalid curve
/// parameters or a non-finite result.
#[must_use]
pub fn feature_code_score(function: RankFeatureFunction, code: u32, boost: f32) -> Option<f32> {
    let f = decode_feature_code(code);
    let score = match function {
        RankFeatureFunction::Saturation { pivot } => {
            let pivot = pivot as f32;
            if !pivot.is_finite() || pivot <= 0.0 {
                return None;
            }
            boost * (1.0 - pivot / (f + pivot))
        }
        RankFeatureFunction::SaturationAuto => return None,
        RankFeatureFunction::Log { scaling_factor } => {
            let sf = scaling_factor as f32;
            if !sf.is_finite() || sf <= 0.0 {
                return None;
            }
            (f64::from(boost) * f64::from(sf + f).ln()) as f32
        }
        RankFeatureFunction::Sigmoid { pivot, exponent } => {
            let (pivot, exponent) = (f64::from(pivot as f32), f64::from(exponent as f32));
            if !pivot.is_finite() || pivot <= 0.0 || !exponent.is_finite() || exponent <= 0.0 {
                return None;
            }
            let pivot_pa = pivot.powf(exponent);
            (f64::from(boost) * (1.0 - pivot_pa / (f64::from(f).powf(exponent) + pivot_pa))) as f32
        }
        RankFeatureFunction::Linear => boost * f,
    };
    score.is_finite().then_some(score)
}

/// Default saturation pivot of a feature: the average stored code of the documents holding it,
/// truncated to an integer code and decoded (`total_term_freq / doc_freq`).
#[must_use]
pub fn default_feature_pivot(doc_freq: u64, total_term_freq: u64) -> f64 {
    if doc_freq == 0 {
        return 1.0;
    }
    let avg = (total_term_freq as f64 / doc_freq as f64) as f32;
    f64::from(decode_feature_code(avg as u32))
}

/// Candidate `(field holding the terms, feature term)` pairs for a feature reference: an explicit
/// `feature` on the field, or the mapped single-feature field itself, or the `field.feature` path.
fn feature_term_candidates(field: &str, feature: Option<&str>) -> Vec<(String, String)> {
    if let Some(feature) = feature {
        return vec![(field.to_owned(), feature.to_owned())];
    }
    let mut out = vec![(field.to_owned(), field.to_owned())];
    if let Some(idx) = field.rfind('.') {
        out.push((field[..idx].to_owned(), field[idx + 1..].to_owned()));
    }
    out
}

/// Finds the term of a feature in `segment`, returning its field id and metadata.
pub(crate) fn find_feature_term(
    segment: &dyn SegmentReader,
    sec: &SecurityContext,
    field: &str,
    feature: Option<&str>,
) -> QuorixResult<Option<(quorix_common::FieldId, TermMeta)>> {
    for (base_field, term) in feature_term_candidates(field, feature) {
        let Some(fid) = segment.field_id_by_name(&base_field, sec) else {
            continue;
        };
        let Some(dict) = segment.term_dict(fid, sec) else {
            continue;
        };
        if let Some(meta) = dict.seek_exact(term.as_bytes())? {
            return Ok(Some((fid, meta)));
        }
    }
    Ok(None)
}

/// Replaces an unresolved default-pivot saturation with the pivot of the whole shard, computed
/// from the document and term frequency totals of the feature across `segments`.
pub fn resolve_rank_feature_function(
    function: RankFeatureFunction,
    field: &str,
    feature: Option<&str>,
    segments: &[&dyn SegmentReader],
    sec: &SecurityContext,
) -> QuorixResult<RankFeatureFunction> {
    if function != RankFeatureFunction::SaturationAuto {
        return Ok(function);
    }
    let (mut df, mut ttf) = (0_u64, 0_u64);
    for segment in segments {
        if let Some((_, meta)) = find_feature_term(*segment, sec, field, feature)? {
            df += u64::from(meta.doc_freq);
            ttf += meta.total_term_freq;
        }
    }
    Ok(RankFeatureFunction::Saturation {
        pivot: default_feature_pivot(df, ttf),
    })
}

/// Sound block-max upper bound on `rank_feature` / `rank_features` score for any feature value
/// `S <= max_value` (all four curves are monotonically non-decreasing in `S > 0`).
#[must_use]
#[inline]
pub fn rank_feature_upper_bound(function: RankFeatureFunction, max_value: f64, boost: f32) -> f32 {
    if function == RankFeatureFunction::SaturationAuto {
        // Saturation stays below `1` whatever the pivot is.
        return if boost.is_finite() && boost > 0.0 {
            boost
        } else {
            0.0
        };
    }
    if !max_value.is_finite() || max_value <= 0.0 {
        return match function {
            RankFeatureFunction::Log { .. } => {
                // Log is defined for S -> 0+; still `<= ln(scaling_factor + max_value)`.
                if max_value <= 0.0 {
                    return 0.0;
                }
                0.0
            }
            _ => 0.0,
        };
    }
    match eval_rank_feature_function(function, max_value) {
        Some(v) => {
            let scaled = v * f64::from(boost);
            if scaled.is_finite() {
                scaled.max(0.0) as f32
            } else {
                f32::MAX
            }
        }
        None => 0.0,
    }
}

/// Computes the TF-IDF weight used by `more_like_this` term selection:
/// `tf * (ln((1 + num_docs) / (1 + df)) + 1)`.
#[must_use]
#[inline]
pub fn mlt_tf_idf(tf: u32, df: u64, num_docs: u64) -> f64 {
    if tf == 0 || df == 0 {
        return 0.0;
    }
    let n = num_docs.max(1) as f64 + 1.0;
    let d = df as f64 + 1.0;
    let idf = (n / d).ln() + 1.0;
    (tf as f64 * idf).max(0.0)
}

/// Returns the next representable `f32` strictly greater than `x`.
#[must_use]
#[inline]
pub fn next_up_f32(x: f32) -> f32 {
    if x.is_nan() || x == f32::INFINITY {
        return x;
    }
    if x == 0.0 {
        return f32::from_bits(1);
    }
    let bits = x.to_bits();
    if x > 0.0 {
        f32::from_bits(bits.saturating_add(1))
    } else {
        f32::from_bits(bits.saturating_sub(1))
    }
}

/// Computes `count` strictly decreasing `f32` scores, all strictly greater than `max_organic`,
/// where index `0` (highest rank) receives the largest score.
#[must_use]
pub fn pinned_scores_above(max_organic: f32, count: usize) -> Vec<f32> {
    if count == 0 {
        return Vec::new();
    }
    let mut scores = vec![0.0_f32; count];
    let mut cur = if max_organic.is_finite() {
        max_organic
    } else {
        0.0
    };
    for rank in (0..count).rev() {
        cur = next_up_f32(cur);
        scores[rank] = cur;
    }
    scores
}

/// Deterministic window-local pinned score for `rank` (strictly decreasing, near `f32::MAX`).
#[must_use]
#[inline]
pub fn pinned_rank_score(rank: usize) -> f32 {
    let offset = u32::try_from(rank).unwrap_or(u32::MAX);
    let bits = 0x7f7f_ffff_u32.saturating_sub(offset).max(1);
    f32::from_bits(bits)
}

// ============================================================================
// `distance_feature` / `rank_feature` / `rank_features` window evaluators
// ============================================================================

#[inline]
fn parsing_err(reason: impl Into<String>) -> QuorixError {
    QuorixError::Parsing {
        reason: reason.into(),
        line: None,
        col: None,
        caused_by: None,
    }
}

fn narrow_by_bkd_presence(
    segment: &dyn SegmentReader,
    fid: quorix_common::FieldId,
    sec: &SecurityContext,
    base_doc: u32,
    active_mask: &SelectionMask,
    stats: &mut QueryExecutionStats,
) -> QuorixResult<Option<SelectionMask>> {
    let Some(bkd) = segment.bkd_tree(fid, sec) else {
        return Ok(None);
    };
    let mut win = [0_u64; MICRO_BATCH_WORDS];
    let bkd_stats = bkd.intersect_range_window_1024(&BkdRangeQuery::all(), base_doc, &mut win)?;
    stats.bkd_cells_visited = stats
        .bkd_cells_visited
        .saturating_add(bkd_stats.leaves_visited);
    let mut present = SelectionMask::from_words(win);
    present.and_assign(active_mask);
    Ok(Some(present))
}

/// Evaluates `distance_feature` over `[base_doc, base_doc + 1024)` for numeric, date, and
/// `geo_point` fields using BKD presence pruning plus Doc Values extraction.
#[allow(clippy::too_many_arguments)]
pub fn eval_distance_feature_window(
    q: &DistanceFeatureQuery,
    segment: &dyn SegmentReader,
    sec: &SecurityContext,
    base_doc: u32,
    active_mask: &SelectionMask,
    needs_score: bool,
    out_mask: &mut SelectionMask,
    out_scores: &mut ScoreBuffer,
    stats: &mut QueryExecutionStats,
) -> QuorixResult<()> {
    if active_mask.is_empty() {
        return Ok(());
    }
    let Some(fid) = segment.field_id_by_name(&q.field, sec) else {
        return Ok(());
    };
    let Some(dv) = segment.doc_values(fid, sec) else {
        return Ok(());
    };
    let boost = distance_feature_upper_bound(q.boost);

    if let DistanceOrigin::GeoPoint(origin) = q.origin {
        if dv.column_kind() != ColumnKind::NumericU64 {
            return Ok(());
        }
        let is_geo = segment
            .field_info(fid, sec)
            .is_some_and(|fi| fi.field_type == "geo_point");
        if !is_geo {
            return Ok(());
        }
        dv.for_each_batch_1024_geo_points(base_doc, active_mask.as_words(), |doc_id, pts| {
            let mut best = f64::INFINITY;
            for &(lat, lon) in pts {
                let d = geo_distance_meters(origin, GeoPoint::new(lat, lon), GeoDistanceType::Arc);
                if d < best {
                    best = d;
                }
            }
            if best.is_finite() {
                let rel = (doc_id - base_doc) as usize;
                if rel < MICRO_BATCH_DOCS {
                    out_mask.set(rel);
                    if needs_score {
                        out_scores.0[rel] += distance_feature_score(boost, q.pivot, best);
                    }
                }
            }
        })?;
        return Ok(());
    }

    // A `date_nanos` column holds nanoseconds, while origin and pivot of a date are in milliseconds.
    let scale = if matches!(q.origin, DistanceOrigin::DateMillis(_))
        && segment
            .field_info(fid, sec)
            .is_some_and(|fi| fi.field_type == "date_nanos")
    {
        1_000_000.0
    } else {
        1.0
    };
    let pivot = q.pivot * scale;
    let origin = match q.origin {
        DistanceOrigin::Number(v) => v,
        DistanceOrigin::DateMillis(ms) => ms as f64 * scale,
        DistanceOrigin::GeoPoint(_) => return Ok(()),
    };
    let eff_mask = match narrow_by_bkd_presence(segment, fid, sec, base_doc, active_mask, stats)? {
        Some(mask) => {
            if mask.is_empty() {
                return Ok(());
            }
            mask
        }
        None => *active_mask,
    };
    let words = eff_mask.as_words();
    let score_value =
        |dist: f64, rel: usize, out_mask: &mut SelectionMask, out_scores: &mut ScoreBuffer| {
            if dist.is_finite() {
                out_mask.set(rel);
                if needs_score {
                    out_scores.0[rel] += distance_feature_score(boost, pivot, dist);
                }
            }
        };
    match dv.column_kind() {
        ColumnKind::NumericF64 => {
            dv.for_each_batch_1024_f64(base_doc, words, |doc_id, vals| {
                let mut best = f64::INFINITY;
                for &v in vals {
                    if v.is_finite() {
                        let d = (v - origin).abs();
                        if d < best {
                            best = d;
                        }
                    }
                }
                let rel = (doc_id - base_doc) as usize;
                if rel < MICRO_BATCH_DOCS {
                    score_value(best, rel, out_mask, out_scores);
                }
            })?;
        }
        ColumnKind::NumericI64 | ColumnKind::DateMillis => {
            dv.for_each_batch_1024_i64(base_doc, words, |doc_id, vals| {
                let mut best = f64::INFINITY;
                for &v in vals {
                    let d = (v as f64 - origin).abs();
                    if d < best {
                        best = d;
                    }
                }
                let rel = (doc_id - base_doc) as usize;
                if rel < MICRO_BATCH_DOCS {
                    score_value(best, rel, out_mask, out_scores);
                }
            })?;
        }
        ColumnKind::NumericU64 => {
            // Numeric unsigned column (geo_point fields are handled above).
            let is_geo_field = segment
                .field_info(fid, sec)
                .is_some_and(|fi| fi.field_type == "geo_point");
            if !is_geo_field {
                dv.for_each_batch_1024_u64(base_doc, words, |doc_id, vals| {
                    let mut best = f64::INFINITY;
                    for &v in vals {
                        let d = (v as f64 - origin).abs();
                        if d < best {
                            best = d;
                        }
                    }
                    let rel = (doc_id - base_doc) as usize;
                    if rel < MICRO_BATCH_DOCS {
                        score_value(best, rel, out_mask, out_scores);
                    }
                })?;
            }
        }
        ColumnKind::Boolean | ColumnKind::SortedKeyword => {}
    }
    Ok(())
}

#[inline]
fn max_positive_f64(vals: &[f64]) -> Option<f64> {
    let mut best: Option<f64> = None;
    for &v in vals {
        if v.is_finite() && v > 0.0 && best.is_none_or(|b| v > b) {
            best = Some(v);
        }
    }
    best
}

#[inline]
fn max_positive_i64(vals: &[i64]) -> Option<f64> {
    let mut best: Option<f64> = None;
    for &v in vals {
        if v > 0 {
            let f = v as f64;
            if best.is_none_or(|b| f > b) {
                best = Some(f);
            }
        }
    }
    best
}

#[inline]
fn max_positive_u64(vals: &[u64]) -> Option<f64> {
    let mut best: Option<f64> = None;
    for &v in vals {
        if v > 0 {
            let f = v as f64;
            if best.is_none_or(|b| f > b) {
                best = Some(f);
            }
        }
    }
    best
}

/// Evaluates a `rank_feature` query window.
#[allow(clippy::too_many_arguments)]
pub fn eval_rank_feature_window(
    q: &RankFeatureQuery,
    segment: &dyn SegmentReader,
    sec: &SecurityContext,
    base_doc: u32,
    active_mask: &SelectionMask,
    needs_score: bool,
    out_mask: &mut SelectionMask,
    out_scores: &mut ScoreBuffer,
    stats: &mut QueryExecutionStats,
) -> QuorixResult<()> {
    eval_rank_feature_common(
        &q.field,
        None,
        q.function,
        q.boost,
        segment,
        sec,
        base_doc,
        active_mask,
        needs_score,
        out_mask,
        out_scores,
        stats,
    )
}

/// Evaluates a `rank_features` sparse query window.
#[allow(clippy::too_many_arguments)]
pub fn eval_rank_features_window(
    q: &RankFeaturesQuery,
    segment: &dyn SegmentReader,
    sec: &SecurityContext,
    base_doc: u32,
    active_mask: &SelectionMask,
    needs_score: bool,
    out_mask: &mut SelectionMask,
    out_scores: &mut ScoreBuffer,
    stats: &mut QueryExecutionStats,
) -> QuorixResult<()> {
    eval_rank_feature_common(
        &q.field,
        q.feature.as_deref(),
        q.function,
        q.boost,
        segment,
        sec,
        base_doc,
        active_mask,
        needs_score,
        out_mask,
        out_scores,
        stats,
    )
}

#[allow(clippy::too_many_arguments)]
fn eval_rank_feature_common(
    field: &str,
    feature: Option<&str>,
    function: RankFeatureFunction,
    boost: f32,
    segment: &dyn SegmentReader,
    sec: &SecurityContext,
    base_doc: u32,
    active_mask: &SelectionMask,
    needs_score: bool,
    out_mask: &mut SelectionMask,
    out_scores: &mut ScoreBuffer,
    stats: &mut QueryExecutionStats,
) -> QuorixResult<()> {
    if active_mask.is_empty() {
        return Ok(());
    }

    // 1. Direct numeric Doc Values representation (dense `rank_feature` or dotted sparse path).
    if let Some(fid) = segment.field_id_by_name(field, sec)
        && let Some(dv) = segment.doc_values(fid, sec)
        && dv.is_numeric()
    {
        let eff_mask =
            match narrow_by_bkd_presence(segment, fid, sec, base_doc, active_mask, stats)? {
                Some(mask) => {
                    if mask.is_empty() {
                        return Ok(());
                    }
                    mask
                }
                None => *active_mask,
            };
        score_doc_values(
            &dv,
            function,
            boost,
            base_doc,
            &eff_mask,
            needs_score,
            out_mask,
            out_scores,
        )?;
        return Ok(());
    }

    // 2. Feature postings: term = feature name, term frequency = stored feature code.
    let Some((fid, meta)) = find_feature_term(segment, sec, field, feature)? else {
        return Ok(());
    };
    let Some(postings) = segment.postings(fid, sec) else {
        return Ok(());
    };
    let function = match function {
        RankFeatureFunction::SaturationAuto => RankFeatureFunction::Saturation {
            pivot: default_feature_pivot(u64::from(meta.doc_freq), meta.total_term_freq),
        },
        other => other,
    };
    let mut cursor = postings.open_cursor(meta.to_term_posting_meta())?;
    let win_end = base_doc.saturating_add(MICRO_BATCH_DOCS as u32);
    let mut doc = cursor.advance(base_doc);
    while doc != NO_MORE_DOCS && doc < win_end {
        let rel = (doc - base_doc) as usize;
        if rel < MICRO_BATCH_DOCS && active_mask.is_set(rel) {
            stats.visited_postings = stats.visited_postings.saturating_add(1);
            if let Some(score) = feature_code_score(function, cursor.freq(), boost) {
                out_mask.set(rel);
                if needs_score {
                    out_scores.0[rel] += score;
                }
            }
        }
        doc = cursor.next_doc();
    }
    if let Some(err) = cursor.error() {
        return Err(QuorixError::StorageCorruption {
            reason: format!("rank_features postings decode error: {err}"),
            caused_by: None,
        });
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn score_doc_values(
    dv: &ScopedDocValues<'_>,
    function: RankFeatureFunction,
    boost: f32,
    base_doc: u32,
    eff_mask: &SelectionMask,
    needs_score: bool,
    out_mask: &mut SelectionMask,
    out_scores: &mut ScoreBuffer,
) -> QuorixResult<()> {
    let words = eff_mask.as_words();
    match dv.column_kind() {
        ColumnKind::NumericF64 => {
            dv.for_each_batch_1024_f64(base_doc, words, |doc_id, vals| {
                if let Some(s) = max_positive_f64(vals)
                    && let Some(score) = rank_feature_score(function, s, boost)
                {
                    let rel = (doc_id - base_doc) as usize;
                    if rel < MICRO_BATCH_DOCS {
                        out_mask.set(rel);
                        if needs_score {
                            out_scores.0[rel] += score;
                        }
                    }
                }
            })?;
        }
        ColumnKind::NumericI64 | ColumnKind::DateMillis => {
            dv.for_each_batch_1024_i64(base_doc, words, |doc_id, vals| {
                if let Some(s) = max_positive_i64(vals)
                    && let Some(score) = rank_feature_score(function, s, boost)
                {
                    let rel = (doc_id - base_doc) as usize;
                    if rel < MICRO_BATCH_DOCS {
                        out_mask.set(rel);
                        if needs_score {
                            out_scores.0[rel] += score;
                        }
                    }
                }
            })?;
        }
        ColumnKind::NumericU64 => {
            dv.for_each_batch_1024_u64(base_doc, words, |doc_id, vals| {
                if let Some(s) = max_positive_u64(vals)
                    && let Some(score) = rank_feature_score(function, s, boost)
                {
                    let rel = (doc_id - base_doc) as usize;
                    if rel < MICRO_BATCH_DOCS {
                        out_mask.set(rel);
                        if needs_score {
                            out_scores.0[rel] += score;
                        }
                    }
                }
            })?;
        }
        ColumnKind::Boolean | ColumnKind::SortedKeyword => {}
    }
    Ok(())
}

/// Computes a sound segment-level upper bound for `rank_feature` using the BKD root maximum
/// when DLS and deletions are inactive; returns `None` when unavailable.
pub fn rank_feature_bkd_upper_bound(
    segment: &dyn SegmentReader,
    field: &str,
    function: RankFeatureFunction,
    boost: f32,
    sec: &SecurityContext,
) -> Option<f32> {
    let fid = segment.field_id_by_name(field, sec)?;
    let bkd = segment.bkd_tree(fid, sec)?;
    let max_packed = bkd.max_packed()?;
    let max_val = decode_max_packed_value(bkd.key_kind(), max_packed)?;
    Some(rank_feature_upper_bound(function, max_val, boost))
}

fn decode_max_packed_value(kind: BkdKeyKind, packed: [u8; 8]) -> Option<f64> {
    match kind {
        BkdKeyKind::I64 => Some(decode_i64_key(packed) as f64),
        BkdKeyKind::DateMillis => Some(decode_date_millis_key(packed) as f64),
        BkdKeyKind::U64 => Some(decode_u64_key(packed) as f64),
        BkdKeyKind::F64 => {
            let v = decode_f64_key(packed);
            v.is_finite().then_some(v)
        }
    }
}

// ============================================================================
// `pinned` shard execution
// ============================================================================

fn find_doc_by_id(
    segments: &[&dyn SegmentReader],
    sec: &SecurityContext,
    id: &str,
) -> Option<(usize, u32)> {
    for (seg_idx, seg) in segments.iter().enumerate() {
        let id_index = seg.id_primary_index(sec);
        if !id_index.is_present() {
            continue;
        }
        if let Some(entry) = id_index.lookup(id) {
            return Some((seg_idx, entry.doc_id));
        }
    }
    None
}

/// Executes a top-level `pinned` query across a shard, placing pinned IDs at ranks `1..N` in
/// exact input order with strictly monotonic scores above the maximum organic score.
pub fn execute_pinned_on_shard(
    q: &PinnedQuery,
    segments: &[&dyn SegmentReader],
    sec: &SecurityContext,
    analyzers: &AnalyzerRegistry,
    options: QueryExecOptions,
) -> QuorixResult<QueryExecutionResult> {
    let mut result =
        crate::exec::execute_query_on_shard(&q.organic, segments, sec, analyzers, options)?;

    let mut seen = HashSet::new();
    let mut unique_ids: Vec<&str> = Vec::new();
    for id in q.pinned_ids() {
        if seen.insert(id.to_owned()) {
            unique_ids.push(id);
        }
    }
    let located: Vec<Option<(usize, u32)>> = unique_ids
        .iter()
        .map(|id| find_doc_by_id(segments, sec, id))
        .collect();

    let mut max_organic = result
        .hits
        .iter()
        .map(|h| h.score)
        .fold(f32::NEG_INFINITY, f32::max);
    if !max_organic.is_finite() {
        max_organic = 0.0;
    }

    let mut scores = pinned_scores_above(max_organic, unique_ids.len());
    for _ in 0..8 {
        if scores.iter().all(|s| s.is_finite()) {
            break;
        }
        for hit in &mut result.hits {
            hit.score *= 0.5;
        }
        max_organic *= 0.5;
        scores = pinned_scores_above(max_organic, unique_ids.len());
    }

    let mut hit_index: HashMap<(usize, u32), usize> = result
        .hits
        .iter()
        .enumerate()
        .map(|(idx, h)| ((h.segment_index, h.doc_id), idx))
        .collect();
    for (rank, location) in located.iter().enumerate() {
        let Some((seg_idx, doc_id)) = *location else {
            continue;
        };
        let score = scores[rank];
        if let Some(&idx) = hit_index.get(&(seg_idx, doc_id)) {
            result.hits[idx].score = score;
        } else {
            let segment_ulid = segments[seg_idx].segment_ulid();
            let idx = result.hits.len();
            result.hits.push(crate::exec::SearchHit {
                segment_index: seg_idx,
                segment_ulid,
                doc_id,
                score,
            });
            hit_index.insert((seg_idx, doc_id), idx);
        }
    }

    if (q.boost - 1.0).abs() > f32::EPSILON {
        for hit in &mut result.hits {
            hit.score *= q.boost;
        }
    }

    result.hits.sort_by(|a, b| {
        b.score
            .total_cmp(&a.score)
            .then_with(|| a.segment_index.cmp(&b.segment_index))
            .then_with(|| a.doc_id.cmp(&b.doc_id))
    });
    result.stats.docs_matched = result.hits.len() as u64;
    Ok(result)
}

// ============================================================================
// `more_like_this` rewrite + streaming `_source` field extraction
// ============================================================================

fn resolve_field_analyzer(
    field: &str,
    override_name: Option<&str>,
    segments: &[&dyn SegmentReader],
    sec: &SecurityContext,
) -> String {
    if let Some(name) = override_name {
        return name.to_owned();
    }
    for seg in segments {
        if let Some(fid) = seg.field_id_by_name(field, sec)
            && let Some(info) = seg.field_info(fid, sec)
            && let Some(name) = &info.analyzer
        {
            return name.clone();
        }
    }
    // A keyword field keeps a text as one term.
    if crate::typed_lower::field_type_of(field, segments, sec).as_deref() == Some("keyword") {
        return "keyword".to_owned();
    }
    "standard".to_owned()
}

fn analyze_tokens(
    analyzers: &AnalyzerRegistry,
    analyzer_name: &str,
    text: &str,
) -> QuorixResult<Vec<String>> {
    let analyzer = analyzers
        .resolve(analyzer_name)
        .map_err(|_| parsing_err(format!("unknown analyzer [{analyzer_name}]")))?;
    let mut scratch = AnalysisScratch::with_capacity(
        text.len(),
        16,
        analyzer.char_filter_count(),
        analyzer.token_filter_count(),
    );
    let mut stream = analyzer.pipeline(text, &mut scratch);
    let mut tokens = Vec::new();
    while let Some(tok) = stream.next_token() {
        tokens.push(tok.text.to_owned());
    }
    Ok(tokens)
}

fn poll_ready<'a, T>(mut fut: BoxFuture<'a, QuorixResult<T>>) -> QuorixResult<T> {
    let waker = Waker::noop();
    let mut cx = Context::from_waker(waker);
    match Pin::new(&mut fut).as_mut().poll(&mut cx) {
        Poll::Ready(res) => res,
        Poll::Pending => Err(QuorixError::Internal {
            reason: "more_like_this stored-source fetch did not complete synchronously".to_owned(),
            caused_by: None,
        }),
    }
}

fn fetch_doc_source(
    segment: &dyn SegmentReader,
    doc_id: u32,
    sec: &SecurityContext,
) -> QuorixResult<Option<Vec<u8>>> {
    let ids = [doc_id];
    let raw = poll_ready(segment.fetch_stored_sources(&ids, sec))?;
    Ok(raw
        .into_iter()
        .next()
        .flatten()
        .map(|bytes| bytes.as_ref().to_vec()))
}

fn live_doc_freq(
    segments: &[&dyn SegmentReader],
    sec: &SecurityContext,
    field: &str,
    term: &[u8],
) -> QuorixResult<u64> {
    let mut total = 0_u64;
    for seg in segments {
        let Some(fid) = seg.field_id_by_name(field, sec) else {
            continue;
        };
        let Some(dict) = seg.term_dict(fid, sec) else {
            continue;
        };
        if let Some(meta) = dict.seek_exact(term)? {
            total = total.saturating_add(u64::from(dict.live_doc_freq(&meta)?));
        }
    }
    Ok(total)
}

fn collect_source_tokens(
    source: &[u8],
    fields: &[String],
    field_analyzers: &HashMap<String, String>,
    analyzers: &AnalyzerRegistry,
    out: &mut HashMap<String, HashMap<String, u32>>,
) -> QuorixResult<()> {
    let extracted = parse_source_fields(source, fields)?;
    for field in fields {
        let Some(values) = extracted.get(field) else {
            continue;
        };
        let analyzer = field_analyzers
            .get(field)
            .map(String::as_str)
            .unwrap_or("standard");
        for value in values {
            let entry = out.entry(field.clone()).or_default();
            for tok in analyze_tokens(analyzers, analyzer, value)? {
                *entry.entry(tok).or_insert(0) += 1;
            }
        }
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn collect_mlt_tokens(
    items: &[MoreLikeThisLike],
    fields: &[String],
    field_analyzers: &HashMap<String, String>,
    segments: &[&dyn SegmentReader],
    sec: &SecurityContext,
    analyzers: &AnalyzerRegistry,
    mut referenced_ids: Option<&mut Vec<String>>,
    shards: Option<quorix_common::ShardMath>,
) -> QuorixResult<HashMap<String, HashMap<String, u32>>> {
    let mut out: HashMap<String, HashMap<String, u32>> = HashMap::new();
    for item in items {
        match item {
            MoreLikeThisLike::Text(text) => {
                for field in fields {
                    let analyzer = field_analyzers
                        .get(field)
                        .map(String::as_str)
                        .unwrap_or("standard");
                    let tokens = analyze_tokens(analyzers, analyzer, text)?;
                    let entry = out.entry(field.clone()).or_default();
                    for tok in tokens {
                        *entry.entry(tok).or_insert(0) += 1;
                    }
                }
            }
            MoreLikeThisLike::Fetched { id, source } => {
                if let Some(ids) = referenced_ids.as_deref_mut() {
                    ids.push(id.clone());
                }
                if let Some(source) = source {
                    collect_source_tokens(
                        source.as_bytes(),
                        fields,
                        field_analyzers,
                        analyzers,
                        &mut out,
                    )?;
                }
            }
            MoreLikeThisLike::Artificial(source) => {
                let extracted = parse_source_fields(source.as_bytes(), fields)?;
                for field in fields {
                    let Some(values) = extracted.get(field) else {
                        continue;
                    };
                    let analyzer = field_analyzers
                        .get(field)
                        .map(String::as_str)
                        .unwrap_or("standard");
                    for value in values {
                        let entry = out.entry(field.clone()).or_default();
                        for tok in analyze_tokens(analyzers, analyzer, value)? {
                            *entry.entry(tok).or_insert(0) += 1;
                        }
                    }
                }
            }
            MoreLikeThisLike::Doc(doc_ref) => {
                if let Some(ids) = referenced_ids.as_deref_mut() {
                    ids.push(doc_ref.id.clone());
                }
                if let Some((seg_idx, doc_id)) = find_doc_by_id(segments, sec, &doc_ref.id) {
                    let segment = segments[seg_idx];
                    // A reference whose routing leads to another shard does not find the document.
                    let wrong_shard = shards.is_some_and(|math| {
                        let stored = crate::slice::stored_routing(segment, doc_id);
                        math.doc_shard(&doc_ref.id, stored.as_deref())
                            != math.doc_shard(&doc_ref.id, doc_ref.routing.as_deref())
                    });
                    if wrong_shard {
                        continue;
                    }
                    if let Some(raw) = fetch_doc_source(segment, doc_id, sec)? {
                        let extracted = parse_source_fields(&raw, fields)?;
                        for field in fields {
                            let Some(values) = extracted.get(field) else {
                                continue;
                            };
                            let analyzer = field_analyzers
                                .get(field)
                                .map(String::as_str)
                                .unwrap_or("standard");
                            for value in values {
                                let tokens = analyze_tokens(analyzers, analyzer, value)?;
                                let entry = out.entry(field.clone()).or_default();
                                for tok in tokens {
                                    *entry.entry(tok).or_insert(0) += 1;
                                }
                            }
                        }
                    }
                }
            }
        }
    }
    Ok(out)
}

#[inline]
fn mlt_term_allowed(q: &MoreLikeThisQuery, stop: &HashSet<String>, term: &str) -> bool {
    if stop.contains(&term.to_ascii_lowercase()) {
        return false;
    }
    let len = term.chars().count() as u32;
    if q.min_word_length > 0 && len < q.min_word_length {
        return false;
    }
    if q.max_word_length > 0 && len > q.max_word_length {
        return false;
    }
    true
}

/// Rewrites a `more_like_this` query into an optimized [`BoolQuery`] following OpenSearch
/// TF-IDF term selection semantics. Referenced documents are fetched fail-closed under `sec`
/// (FLS/masking raise `QuorixError::Forbidden`; DLS-hidden docs are skipped).
pub fn rewrite_more_like_this(
    q: &MoreLikeThisQuery,
    shard_stats: &mut ShardStatsView<'_>,
    segments: &[&dyn SegmentReader],
    sec: &SecurityContext,
    analyzers: &AnalyzerRegistry,
) -> QuorixResult<Query> {
    let expanded_fields: Vec<String>;
    let q = if q.fields.iter().any(|f| f.contains(['*', '?'])) {
        expanded_fields =
            crate::query_string::expand_query_string_fields(&q.fields, None, segments, sec)?
                .into_iter()
                .map(|f| f.name)
                .filter(|name| !quorix_index::is_hidden_text_subfield(name))
                .collect();
        let mut owned = q.clone();
        owned.fields = expanded_fields;
        std::borrow::Cow::Owned(owned)
    } else {
        std::borrow::Cow::Borrowed(q)
    };
    let q = q.as_ref();
    let field_analyzers: HashMap<String, String> = q
        .fields
        .iter()
        .map(|f| {
            (
                f.clone(),
                resolve_field_analyzer(f, q.analyzer.as_deref(), segments, sec),
            )
        })
        .collect();
    let stop: HashSet<String> = q
        .stop_words
        .iter()
        .map(|s| s.to_ascii_lowercase())
        .collect();

    let Some(first_field) = q.fields.first() else {
        return Ok(Query::match_none());
    };
    let is_text = |item: &&MoreLikeThisLike| matches!(item, MoreLikeThisLike::Text(_));
    let like_texts: Vec<_> = q.like.iter().filter(is_text).cloned().collect();
    let like_docs: Vec<_> = q.like.iter().filter(|i| !is_text(i)).cloned().collect();
    let unlike_texts: Vec<_> = q.unlike.iter().filter(is_text).cloned().collect();
    // Without a document among the `like` sources, the documents of `unlike` are not read.
    let unlike_docs: Vec<_> = q
        .unlike
        .iter()
        .filter(|item| !like_docs.is_empty() && !is_text(item))
        .cloned()
        .collect();
    // Texts are read with the analyzer of the first field only, documents field by field.
    let text_field = std::slice::from_ref(first_field);
    let mut referenced_ids: Vec<String> = Vec::new();
    let tokens = |items: &[MoreLikeThisLike], fields: &[String], ids| {
        collect_mlt_tokens(
            items,
            fields,
            &field_analyzers,
            segments,
            sec,
            analyzers,
            ids,
            q.shards,
        )
    };
    let words = tokens(&like_texts, text_field, None)?;
    let doc_terms = tokens(&like_docs, &q.fields, Some(&mut referenced_ids))?;
    let mut skipped = tokens(&unlike_docs, &q.fields, None)?;
    for (field, terms) in tokens(&unlike_texts, text_field, None)? {
        skipped.entry(field).or_default().extend(terms);
    }

    let num_docs = shard_stats.max_doc().max(1);
    // The best terms of `terms`, each searched in the field of `fields` where it is most frequent.
    let select = |terms: &HashMap<String, u32>, from: &str, fields: &[String]| {
        let mut chosen: Vec<(String, String, f64)> = Vec::new();
        for (term, &tf) in terms {
            if tf < q.min_term_freq
                || !mlt_term_allowed(q, &stop, term)
                || skipped.get(from).is_some_and(|s| s.contains_key(term))
            {
                continue;
            }
            let mut best: Option<(&String, u64)> = None;
            for field in fields {
                let df = live_doc_freq(segments, sec, field, term.as_bytes())?;
                if df > best.map_or(0, |(_, df)| df) {
                    best = Some((field, df));
                }
            }
            let Some((field, df)) = best else {
                continue;
            };
            if df < u64::from(q.min_doc_freq) || df > u64::from(q.max_doc_freq) {
                continue;
            }
            let weight = mlt_tf_idf(tf, df, num_docs);
            if weight.is_finite() && weight > 0.0 {
                chosen.push((field.clone(), term.clone(), weight));
            }
        }
        chosen.sort_by(|a, b| {
            b.2.total_cmp(&a.2)
                .then_with(|| a.0.cmp(&b.0))
                .then_with(|| a.1.cmp(&b.1))
        });
        chosen.truncate(q.max_query_terms as usize);
        // `boost_terms` weighs a term against the weakest one that was chosen.
        let weakest = chosen.last().map_or(1.0, |c| c.2);
        let clauses = chosen.into_iter().map(|(field, term, weight)| {
            // The terms are plain Lucene term queries, which score a keyword field with BM25
            // as well; a document frequency makes the term query do that.
            let doc_freq = crate::typed_lower::field_type_of(&field, segments, sec)
                .filter(|kind| crate::exec::is_constant_score_field_type(kind))
                .and_then(|_| live_doc_freq(segments, sec, &field, term.as_bytes()).ok());
            Query::Term(TermQuery {
                doc_freq,
                field,
                value: TermValue::String(term),
                boost: if q.boost_terms > 0.0 {
                    (f64::from(q.boost_terms) * weight / weakest) as f32
                } else {
                    1.0
                },
            })
        });
        QuorixResult::Ok(clauses.collect::<Vec<Query>>())
    };
    let mut groups: Vec<Vec<Query>> = Vec::with_capacity(2);
    let mut from_docs = Vec::new();
    for field in &q.fields {
        if let Some(terms) = doc_terms.get(field) {
            from_docs.extend(select(terms, field, std::slice::from_ref(field))?);
        }
    }
    groups.push(from_docs);
    if let Some(words) = words.get(first_field) {
        groups.push(select(words, first_field, &q.fields)?);
    }
    groups.retain(|group| !group.is_empty());
    if groups.is_empty() {
        return Ok(Query::match_none());
    }

    let mut must_not: Vec<Query> = Vec::new();
    if !q.include && !referenced_ids.is_empty() {
        let mut seen = HashSet::new();
        let mut unique = Vec::new();
        for id in referenced_ids {
            if seen.insert(id.clone()) {
                unique.push(id);
            }
        }
        must_not.push(Query::Ids(IdsQuery {
            values: unique,
            boost: 1.0,
        }));
    }

    let one_of = |should, must_not, minimum_should_match, boost| BoolQuery {
        must: Vec::new(),
        filter: Vec::new(),
        should,
        must_not,
        minimum_should_match,
        boost,
    };
    let minimum = &q.minimum_should_match;
    let bool_q = if groups.len() == 1 {
        let terms = groups.pop().unwrap_or_default();
        one_of(terms, must_not, minimum.clone(), q.boost)
    } else {
        // Texts and documents each have to reach `minimum_should_match` by themselves.
        let should = groups
            .into_iter()
            .map(|terms| Query::Bool(one_of(terms, Vec::new(), minimum.clone(), 1.0)))
            .collect();
        one_of(should, must_not, None, q.boost)
    };
    Ok(crate::cbo::optimize_query(Query::Bool(bool_q), shard_stats))
}

// ============================================================================
// Zero-DOM streaming `_source` field extractor
// ============================================================================

fn source_parse_error(input: &[u8], offset: usize, reason: impl Into<String>) -> QuorixError {
    let end = offset.min(input.len());
    let mut line = 1_u32;
    let mut col = 1_u32;
    for &b in &input[..end] {
        if b == b'\n' {
            line = line.saturating_add(1);
            col = 1;
        } else {
            col = col.saturating_add(1);
        }
    }
    QuorixError::Parsing {
        reason: reason.into(),
        line: Some(line),
        col: Some(col),
        caused_by: None,
    }
}

struct SourceFieldParser<'a> {
    parser: Parser<Read<'a>>,
    input: &'a [u8],
    buf: Vec<u8>,
}

impl<'a> SourceFieldParser<'a> {
    fn new(input: &'a [u8]) -> Self {
        Self {
            parser: Parser::new(Read::from(input)),
            input,
            buf: Vec::with_capacity(64),
        }
    }

    fn err_at(&self, offset: usize, reason: impl Into<String>) -> QuorixError {
        source_parse_error(self.input, offset, reason)
    }

    #[inline]
    fn error(&self, reason: impl Into<String>) -> QuorixError {
        self.err_at(self.parser.offset(), reason)
    }

    #[inline]
    fn skip_ws(&mut self) -> Option<u8> {
        self.parser.skip_space()
    }

    #[inline]
    fn peek_ws(&mut self) -> Option<u8> {
        while let Some(b) = self.parser.read.peek() {
            if matches!(b, b' ' | b'\t' | b'\r' | b'\n') {
                self.parser.read.eat(1);
            } else {
                return Some(b);
            }
        }
        None
    }

    fn check_depth(&self, depth: usize) -> QuorixResult<()> {
        if depth > MAX_SOURCE_DEPTH {
            Err(self.error(format!(
                "source JSON nesting depth exceeded maximum ({MAX_SOURCE_DEPTH})"
            )))
        } else {
            Ok(())
        }
    }

    fn expect_byte(&mut self, expected: u8, what: &str) -> QuorixResult<()> {
        match self.skip_ws() {
            Some(b) if b == expected => Ok(()),
            Some(_) => Err(self.error(format!("expected {what}"))),
            None => Err(self.error(format!("unexpected EOF while expecting {what}"))),
        }
    }

    fn read_string(&mut self) -> QuorixResult<String> {
        self.expect_byte(b'"', "JSON string")?;
        self.buf.clear();
        let input = self.input;
        let res = self.parser.parse_str(&mut self.buf);
        match res {
            Ok(Reference::Borrowed(s)) => Ok(s.to_owned()),
            Ok(Reference::Copied(s)) => Ok(s.to_owned()),
            Err(e) => Err(source_parse_error(input, e.offset(), e.to_string())),
        }
    }

    fn parse_literal_after_first(&mut self, literal: &[u8]) -> QuorixResult<()> {
        for &expected in &literal[1..] {
            match self.parser.read.next() {
                Some(b) if b == expected => {}
                _ => {
                    return Err(self.error(format!(
                        "invalid JSON literal; expected `{}`",
                        std::str::from_utf8(literal).unwrap_or("?")
                    )));
                }
            }
        }
        Ok(())
    }

    fn read_number_raw(&mut self, first: u8) -> QuorixResult<String> {
        let mut raw = String::with_capacity(16);
        raw.push(first as char);
        while let Some(b) = self.parser.read.peek() {
            if b.is_ascii_digit() || matches!(b, b'.' | b'e' | b'E' | b'+' | b'-') {
                self.parser.read.eat(1);
                raw.push(b as char);
            } else {
                break;
            }
        }
        if raw.parse::<f64>().is_err() {
            return Err(self.error(format!("invalid JSON number [{raw}]")));
        }
        Ok(raw)
    }

    fn skip_value(&mut self, depth: usize) -> QuorixResult<()> {
        self.check_depth(depth)?;
        match self.skip_ws() {
            Some(b'"') => {
                self.buf.clear();
                let input = self.input;
                if let Err(e) = self.parser.parse_str(&mut self.buf) {
                    return Err(source_parse_error(input, e.offset(), e.to_string()));
                }
                Ok(())
            }
            Some(b'{') => {
                let mut first = true;
                loop {
                    match self.peek_ws() {
                        Some(b'}') => {
                            self.parser.read.eat(1);
                            return Ok(());
                        }
                        Some(b',') if !first => {
                            self.parser.read.eat(1);
                        }
                        Some(b'"') if first => {}
                        _ => return Err(self.error("expected object key or `}`")),
                    }
                    first = false;
                    let _ = self.read_string()?;
                    self.expect_byte(b':', "`:`")?;
                    self.skip_value(depth + 1)?;
                }
            }
            Some(b'[') => {
                let mut first = true;
                loop {
                    match self.peek_ws() {
                        Some(b']') => {
                            self.parser.read.eat(1);
                            return Ok(());
                        }
                        Some(b',') if !first => {
                            self.parser.read.eat(1);
                        }
                        Some(_) if first => {}
                        _ => return Err(self.error("expected array element or `]`")),
                    }
                    first = false;
                    self.skip_value(depth + 1)?;
                }
            }
            Some(b't') => self.parse_literal_after_first(b"true"),
            Some(b'f') => self.parse_literal_after_first(b"false"),
            Some(b'n') => self.parse_literal_after_first(b"null"),
            Some(b) if b == b'-' || b.is_ascii_digit() => {
                let _ = self.read_number_raw(b)?;
                Ok(())
            }
            Some(_) => Err(self.error("unexpected character in JSON value")),
            None => Err(self.error("unexpected EOF while skipping JSON value")),
        }
    }

    fn parse_value_into(
        &mut self,
        path: &str,
        wanted: &HashSet<&str>,
        out: &mut HashMap<String, Vec<String>>,
        depth: usize,
    ) -> QuorixResult<()> {
        self.check_depth(depth)?;
        match self.peek_ws() {
            Some(b'"') => {
                let s = self.read_string()?;
                if wanted.contains(path) {
                    out.entry(path.to_owned()).or_default().push(s);
                }
                Ok(())
            }
            Some(b'[') => {
                self.expect_byte(b'[', "`[`")?;
                let mut first = true;
                loop {
                    match self.peek_ws() {
                        Some(b']') => {
                            self.parser.read.eat(1);
                            return Ok(());
                        }
                        Some(b',') if !first => {
                            self.parser.read.eat(1);
                        }
                        Some(_) if first => {}
                        _ => return Err(self.error("expected array element or `]`")),
                    }
                    first = false;
                    self.parse_value_into(path, wanted, out, depth + 1)?;
                }
            }
            Some(b'{') => self.parse_object(path, wanted, out, depth + 1),
            Some(b't') => {
                self.parser.read.eat(1);
                self.parse_literal_after_first(b"true")?;
                if wanted.contains(path) {
                    out.entry(path.to_owned())
                        .or_default()
                        .push("true".to_owned());
                }
                Ok(())
            }
            Some(b'f') => {
                self.parser.read.eat(1);
                self.parse_literal_after_first(b"false")?;
                if wanted.contains(path) {
                    out.entry(path.to_owned())
                        .or_default()
                        .push("false".to_owned());
                }
                Ok(())
            }
            Some(b'n') => {
                self.parser.read.eat(1);
                self.parse_literal_after_first(b"null")
            }
            Some(b) if b == b'-' || b.is_ascii_digit() => {
                self.parser.read.eat(1);
                let raw = self.read_number_raw(b)?;
                if wanted.contains(path) {
                    out.entry(path.to_owned()).or_default().push(raw);
                }
                Ok(())
            }
            Some(_) => Err(self.error("unexpected character in JSON value")),
            None => Err(self.error("unexpected EOF while parsing JSON value")),
        }
    }

    fn parse_object(
        &mut self,
        prefix: &str,
        wanted: &HashSet<&str>,
        out: &mut HashMap<String, Vec<String>>,
        depth: usize,
    ) -> QuorixResult<()> {
        self.check_depth(depth)?;
        self.expect_byte(b'{', "`{`")?;
        let mut first = true;
        loop {
            match self.peek_ws() {
                Some(b'}') => {
                    self.parser.read.eat(1);
                    return Ok(());
                }
                Some(b',') if !first => {
                    self.parser.read.eat(1);
                }
                Some(b'"') if first => {}
                _ => return Err(self.error("expected object key or `}`")),
            }
            first = false;
            let key = self.read_string()?;
            self.expect_byte(b':', "`:`")?;
            let path = if prefix.is_empty() {
                key
            } else {
                format!("{prefix}.{key}")
            };
            let relevant = wanted.iter().any(|w| {
                *w == path
                    || (w.len() > path.len()
                        && w.starts_with(path.as_str())
                        && w.as_bytes()[path.len()] == b'.')
            });
            if relevant {
                self.parse_value_into(&path, wanted, out, depth + 1)?;
            } else {
                self.skip_value(depth + 1)?;
            }
        }
    }
}

/// Extracts scalar values for `fields` from a raw `_source` JSON payload using streaming SAX
/// parsing with zero JSON DOM allocations.
pub fn parse_source_fields(
    raw: &[u8],
    fields: &[String],
) -> QuorixResult<HashMap<String, Vec<String>>> {
    let mut parser = SourceFieldParser::new(raw);
    if let Err(err) = parser.parser.read.check_utf8_final() {
        return Err(parser.error(format!("invalid UTF-8 in stored _source: {err}")));
    }
    let wanted: HashSet<&str> = fields.iter().map(String::as_str).collect();
    let mut out = HashMap::new();
    match parser.peek_ws() {
        Some(b'{') => parser.parse_object("", &wanted, &mut out, 0)?,
        Some(_) => return Err(parser.error("stored _source must be a JSON object")),
        None => return Ok(out),
    }
    if parser.skip_ws().is_some() {
        return Err(parser.error("trailing characters after stored _source JSON"));
    }
    Ok(out)
}
