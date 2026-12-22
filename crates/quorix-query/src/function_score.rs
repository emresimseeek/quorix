//! Vectorized 1024-doc scoring kernels for `function_score` (`weight`, `random_score`,
//! `field_value_factor`, `gauss`/`exp`/`linear` decay).
//!
//! Strictly 100% safe Rust (`#![deny(unsafe_code)]`, zero `unsafe` blocks).
//! All segment field accesses flow exclusively through [`SegmentReader::field_id_by_name`] and
//! [`SegmentReader::doc_values`] with `&SecurityContext` so FLS/DLS/tombstones are enforced
//! fail-closed at the storage boundary.

use pulp::{Arch, Simd, WithSimd};
use quorix_common::{QuorixResult, SecurityContext};
use quorix_index::{ColumnKind, ScopedDocValues, SegmentReader};

use crate::batch::{
    MICRO_BATCH_DOCS, MICRO_BATCH_WORDS, ScoreBuffer, SelectionMask, default_simd_arch,
};
use crate::dsl::{
    BoostMode, DecayFunction, DecayKind, FieldValueFactorFunction, FieldValueFactorModifier,
    MultiValueMode, RandomScoreFunction, ScoreMode,
};
use crate::geo::{GeoDistanceType, GeoPoint, geo_distance_meters};

/// Default seed used when `random_score.seed` is omitted.
const DEFAULT_RANDOM_SEED: u64 = 0x517c_c1b7_2722_0a95;

/// SplitMix64 mixer producing uniform, avalanche-quality 64-bit hashes.
#[inline]
#[must_use]
pub const fn splitmix64(mut x: u64) -> u64 {
    x = x.wrapping_add(0x9E37_79B9_7F4A_7C15);
    x = (x ^ (x >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    x ^ (x >> 31)
}

/// Deterministic `random_score` hash over `(seed, value_bits)` producing an `f32` strictly
/// inside the open interval `(0.0, 1.0)`.
///
/// Guarantees exact determinism across requests, restarts, and pagination windows.
#[inline]
#[must_use]
pub fn random_score_hash(seed: u64, value_bits: u64) -> f32 {
    const SCALE: u64 = 1_u64 << 23; // Exact f32 mantissa resolution.
    let mixed = splitmix64(seed ^ splitmix64(value_bits));
    // Restrict numerator to [1, 2^23 - 1] so IEEE-754 f32 result is strictly in (0.0, 1.0).
    let numerator = 1_u64 + (mixed % (SCALE - 1));
    (numerator as f32) / (SCALE as f32)
}

/// Applies one of the 10 OpenSearch 3.10.1 `field_value_factor` modifiers in `f64` precision.
///
/// Non-finite outputs (`NaN` / `±inf`, e.g. `log(0)` or `sqrt(-1)` or `reciprocal(0)`) are
/// sanitized to `0.0` so downstream score sorting stays total and panic-free.
#[inline]
#[must_use]
pub fn apply_fvf_modifier(v: f64, modifier: FieldValueFactorModifier) -> f64 {
    let raw = match modifier {
        FieldValueFactorModifier::None => v,
        FieldValueFactorModifier::Log => v.log10(),
        FieldValueFactorModifier::Log1p => (v + 1.0).log10(),
        FieldValueFactorModifier::Log2p => (v + 2.0).log10(),
        FieldValueFactorModifier::Ln => v.ln(),
        FieldValueFactorModifier::Ln1p => (v + 1.0).ln(),
        FieldValueFactorModifier::Ln2p => (v + 2.0).ln(),
        FieldValueFactorModifier::Square => v * v,
        FieldValueFactorModifier::Sqrt => v.sqrt(),
        FieldValueFactorModifier::Reciprocal => 1.0 / v,
    };
    if raw.is_finite() { raw } else { 0.0 }
}

/// Exact OpenSearch / Lucene decay function formula evaluated in `f64`.
///
/// Given non-negative `raw_distance = |value - origin|`:
/// - `d = (raw_distance - offset).max(0.0)`
/// - `gauss`:  `exp(-0.5 * d^2 / sigma^2)` where `sigma^2 = -(scale^2) / (2 * ln(decay))`
/// - `exp`:    `exp(lambda * d)` where `lambda = ln(decay) / scale`
/// - `linear`: `max((s - d) / s, 0.0)` where `s = scale / (1.0 - decay)`
#[inline]
#[must_use]
pub fn eval_decay_score(
    raw_distance: f64,
    kind: DecayKind,
    scale: f64,
    offset: f64,
    decay: f64,
) -> f64 {
    if !raw_distance.is_finite() || !scale.is_finite() || scale <= 0.0 {
        return 0.0;
    }
    let d = (raw_distance.abs() - offset.max(0.0)).max(0.0);
    if d == 0.0 {
        return 1.0;
    }
    let safe_decay = decay.clamp(1e-12, 1.0 - 1e-12);
    let score = match kind {
        DecayKind::Gauss => {
            let sigma_sq = -(scale * scale) / (2.0 * safe_decay.ln());
            (-0.5 * d * d / sigma_sq).exp()
        }
        DecayKind::Exp => {
            let lambda = safe_decay.ln() / scale;
            (lambda * d).exp()
        }
        DecayKind::Linear => {
            let s = scale / (1.0 - safe_decay);
            ((s - d) / s).max(0.0)
        }
    };
    if score.is_finite() { score } else { 0.0 }
}

/// Combines `query_score` and `fn_score` according to `boost_mode`.
#[inline]
#[must_use]
pub fn combine_boost_mode(query_score: f32, fn_score: f32, boost_mode: BoostMode) -> f32 {
    match boost_mode {
        BoostMode::Multiply => query_score * fn_score,
        BoostMode::Replace => fn_score,
        BoostMode::Sum => query_score + fn_score,
        BoostMode::Avg => (query_score + fn_score) * 0.5,
        BoostMode::Max => query_score.max(fn_score),
        BoostMode::Min => query_score.min(fn_score),
    }
}

/// Combines a sequence of matching function scores for a single document using `score_mode`.
#[derive(Debug, Clone, Copy)]
pub struct ScoreModeAccum {
    mode: ScoreMode,
    acc: f32,
    count: u32,
}

impl ScoreModeAccum {
    /// Creates an empty accumulator for `mode`.
    #[inline]
    #[must_use]
    pub const fn new(mode: ScoreMode) -> Self {
        let init = match mode {
            ScoreMode::Multiply => 1.0,
            ScoreMode::Sum | ScoreMode::Avg | ScoreMode::First => 0.0,
            ScoreMode::Max => f32::NEG_INFINITY,
            ScoreMode::Min => f32::INFINITY,
        };
        Self {
            mode,
            acc: init,
            count: 0,
        }
    }

    /// Incorporates one matching function score into the accumulator.
    #[inline]
    pub fn push(&mut self, score: f32) {
        if self.count == 0 {
            self.acc = score;
            self.count = 1;
            return;
        }
        self.count += 1;
        match self.mode {
            ScoreMode::Multiply => self.acc *= score,
            ScoreMode::Sum | ScoreMode::Avg => self.acc += score,
            ScoreMode::First => {} // Keep first matching score.
            ScoreMode::Max => self.acc = self.acc.max(score),
            ScoreMode::Min => self.acc = self.acc.min(score),
        }
    }

    /// Returns `Some(combined_score)` if at least one function matched, else `None`.
    #[inline]
    #[must_use]
    pub fn finish(self) -> Option<f32> {
        if self.count == 0 {
            return None;
        }
        let val = match self.mode {
            ScoreMode::Avg => self.acc / (self.count as f32),
            _ => self.acc,
        };
        Some(if val.is_finite() { val } else { 0.0 })
    }
}

/// Evaluates `field_value_factor` over a 1024-doc window using batch Doc Values extraction
/// and `pulp`-dispatched SIMD scaling for `FieldValueFactorModifier::None`.
///
/// Enforces FLS fail-closed via `segment.field_id_by_name(&fvf.field, sec)`.
pub fn eval_fvf_window(
    fvf: &FieldValueFactorFunction,
    segment: &dyn SegmentReader,
    sec: &SecurityContext,
    base_doc: u32,
    active_mask: &SelectionMask,
    out_scores: &mut ScoreBuffer,
) -> QuorixResult<()> {
    let default_score = match fvf.missing {
        Some(m) => apply_fvf_modifier(fvf.factor * m, fvf.modifier) as f32,
        None => 1.0_f32,
    };

    // Initialize all active slots to default/missing score first.
    active_mask.for_each_active(|rel| {
        out_scores.0[rel as usize] = default_score;
    });

    // FLS check: returns None if field is absent OR denied by SecurityContext.
    let Some(fid) = segment.field_id_by_name(&fvf.field, sec) else {
        return Ok(());
    };
    let Some(dv) = segment.doc_values(fid, sec) else {
        return Ok(());
    };
    if !dv.is_numeric() {
        return Ok(());
    }

    let mut presence = [0_u64; MICRO_BATCH_WORDS];
    let mut vals_f64 = [0.0_f64; MICRO_BATCH_DOCS];
    let mut has_batch = false;

    match dv.column_kind() {
        ColumnKind::NumericF64 => {
            if !dv.is_multi_valued() {
                dv.extract_batch_1024_f64(
                    base_doc,
                    active_mask.as_words(),
                    &mut presence,
                    &mut vals_f64,
                )?;
                has_batch = true;
            } else {
                dv.for_each_batch_1024_f64(base_doc, active_mask.as_words(), |doc_id, vs| {
                    if let Some(&v) = vs.first() {
                        let rel = (doc_id - base_doc) as usize;
                        vals_f64[rel] = v;
                        presence[rel >> 6] |= 1_u64 << (rel & 63);
                    }
                })?;
                has_batch = true;
            }
        }
        ColumnKind::NumericI64 | ColumnKind::DateMillis => {
            if !dv.is_multi_valued() {
                let mut tmp = [0_i64; MICRO_BATCH_DOCS];
                dv.extract_batch_1024_i64(
                    base_doc,
                    active_mask.as_words(),
                    &mut presence,
                    &mut tmp,
                )?;
                let pm = SelectionMask::from_words(presence);
                pm.for_each_active(|rel| {
                    vals_f64[rel as usize] = tmp[rel as usize] as f64;
                });
                has_batch = true;
            } else {
                dv.for_each_batch_1024_i64(base_doc, active_mask.as_words(), |doc_id, vs| {
                    if let Some(&v) = vs.first() {
                        let rel = (doc_id - base_doc) as usize;
                        vals_f64[rel] = v as f64;
                        presence[rel >> 6] |= 1_u64 << (rel & 63);
                    }
                })?;
                has_batch = true;
            }
        }
        ColumnKind::NumericU64 => {
            if !dv.is_multi_valued() {
                let mut tmp = [0_u64; MICRO_BATCH_DOCS];
                dv.extract_batch_1024_u64(
                    base_doc,
                    active_mask.as_words(),
                    &mut presence,
                    &mut tmp,
                )?;
                let pm = SelectionMask::from_words(presence);
                pm.for_each_active(|rel| {
                    vals_f64[rel as usize] = tmp[rel as usize] as f64;
                });
                has_batch = true;
            } else {
                dv.for_each_batch_1024_u64(base_doc, active_mask.as_words(), |doc_id, vs| {
                    if let Some(&v) = vs.first() {
                        let rel = (doc_id - base_doc) as usize;
                        vals_f64[rel] = v as f64;
                        presence[rel >> 6] |= 1_u64 << (rel & 63);
                    }
                })?;
                has_batch = true;
            }
        }
        ColumnKind::Boolean | ColumnKind::SortedKeyword => {}
    }

    if !has_batch {
        return Ok(());
    }

    let presence_mask = SelectionMask::from_words(presence);
    if presence_mask.is_empty() {
        return Ok(());
    }

    if fvf.modifier == FieldValueFactorModifier::None {
        // Fast vectorized SIMD path for `factor * val` over the full 1024-doc window.
        let mut scaled = [0.0_f32; MICRO_BATCH_DOCS];
        let arch = default_simd_arch();
        scale_f64_to_f32_simd(arch, &vals_f64, fvf.factor as f32, &mut scaled);
        presence_mask.for_each_active(|rel| {
            let s = scaled[rel as usize];
            out_scores.0[rel as usize] = if s.is_finite() { s } else { 0.0 };
        });
    } else {
        presence_mask.for_each_active(|rel| {
            let idx = rel as usize;
            let raw = apply_fvf_modifier(fvf.factor * vals_f64[idx], fvf.modifier);
            out_scores.0[idx] = raw as f32;
        });
    }

    Ok(())
}

/// Evaluates `gauss`, `exp`, or `linear` decay over a 1024-doc window using batch Doc Values.
///
/// Enforces FLS fail-closed via `segment.field_id_by_name(&decay.field, sec)`.
/// Missing values (or FLS-denied fields) receive neutral score `1.0` matching OpenSearch 3.10.1.
pub fn eval_decay_window(
    decay: &DecayFunction,
    segment: &dyn SegmentReader,
    sec: &SecurityContext,
    base_doc: u32,
    active_mask: &SelectionMask,
    out_scores: &mut ScoreBuffer,
) -> QuorixResult<()> {
    active_mask.for_each_active(|rel| {
        out_scores.0[rel as usize] = 1.0_f32;
    });

    // FLS check: returns None if field is absent OR denied by SecurityContext.
    let Some(fid) = segment.field_id_by_name(&decay.field, sec) else {
        return Ok(());
    };
    let Some(dv) = segment.doc_values(fid, sec) else {
        return Ok(());
    };

    if let Some(geo_origin) = decay.geo_origin {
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
            let distances = pts.iter().map(|&(lat, lon)| {
                geo_distance_meters(geo_origin, GeoPoint::new(lat, lon), GeoDistanceType::Arc)
            });
            if let Some(dist) = reduce_raw_distances(distances, decay.multi_value_mode) {
                let rel = (doc_id - base_doc) as usize;
                out_scores.0[rel] =
                    eval_decay_score(dist, decay.kind, decay.scale, decay.offset, decay.decay)
                        as f32;
            }
        })?;
        return Ok(());
    }

    match dv.column_kind() {
        ColumnKind::NumericF64 => {
            dv.for_each_batch_1024_f64(base_doc, active_mask.as_words(), |doc_id, vs| {
                if let Some(dist) =
                    reduce_distances(vs.iter().copied(), decay.origin, decay.multi_value_mode)
                {
                    let rel = (doc_id - base_doc) as usize;
                    out_scores.0[rel] =
                        eval_decay_score(dist, decay.kind, decay.scale, decay.offset, decay.decay)
                            as f32;
                }
            })?;
        }
        ColumnKind::NumericI64 | ColumnKind::DateMillis => {
            dv.for_each_batch_1024_i64(base_doc, active_mask.as_words(), |doc_id, vs| {
                if let Some(dist) = reduce_distances(
                    vs.iter().map(|&v| v as f64),
                    decay.origin,
                    decay.multi_value_mode,
                ) {
                    let rel = (doc_id - base_doc) as usize;
                    out_scores.0[rel] =
                        eval_decay_score(dist, decay.kind, decay.scale, decay.offset, decay.decay)
                            as f32;
                }
            })?;
        }
        ColumnKind::NumericU64 => {
            dv.for_each_batch_1024_u64(base_doc, active_mask.as_words(), |doc_id, vs| {
                if let Some(dist) = reduce_distances(
                    vs.iter().map(|&v| v as f64),
                    decay.origin,
                    decay.multi_value_mode,
                ) {
                    let rel = (doc_id - base_doc) as usize;
                    out_scores.0[rel] =
                        eval_decay_score(dist, decay.kind, decay.scale, decay.offset, decay.decay)
                            as f32;
                }
            })?;
        }
        ColumnKind::Boolean | ColumnKind::SortedKeyword => {}
    }

    Ok(())
}

#[inline]
fn reduce_distances(
    values: impl Iterator<Item = f64>,
    origin: f64,
    mode: MultiValueMode,
) -> Option<f64> {
    reduce_raw_distances(
        values.filter(|v| v.is_finite()).map(|v| (v - origin).abs()),
        mode,
    )
}

#[inline]
fn reduce_raw_distances(distances: impl Iterator<Item = f64>, mode: MultiValueMode) -> Option<f64> {
    let mut count = 0_u64;
    let mut min_d = f64::INFINITY;
    let mut max_d = f64::NEG_INFINITY;
    let mut sum_d = 0.0_f64;
    for d in distances {
        if !d.is_finite() {
            continue;
        }
        min_d = min_d.min(d);
        max_d = max_d.max(d);
        sum_d += d;
        count += 1;
    }
    if count == 0 {
        return None;
    }
    let result = match mode {
        MultiValueMode::Min => min_d,
        MultiValueMode::Max => max_d,
        MultiValueMode::Avg => sum_d / (count as f64),
        MultiValueMode::Sum => sum_d,
    };
    Some(result)
}

/// OpenSearch `BitMixer.mix(int, int)`: the 32-bit finalizer of MurmurHash3 over `key ^ seed`.
#[inline]
#[must_use]
pub fn random_score_mix(key: i32, seed: i32) -> i32 {
    let mut k = (key ^ seed) as u32;
    k = (k ^ (k >> 16)).wrapping_mul(0x85eb_ca6b);
    k = (k ^ (k >> 13)).wrapping_mul(0xc2b2_ae35);
    (k ^ (k >> 16)) as i32
}

/// Salted seed of `random_score`: the request `seed` mixed with the shard salt.
#[inline]
#[must_use]
pub fn random_score_salted_seed(seed: Option<u64>, shard_salt: i32) -> i32 {
    random_score_mix(seed.unwrap_or(DEFAULT_RANDOM_SEED) as i32, shard_salt)
}

/// Maps a 32-bit hash to a score in `[0, 1)` from its lower 24 bits.
#[inline]
fn random_score_unit(hash: i32) -> f32 {
    (hash & 0x00FF_FFFF) as f32 / (1_u32 << 24) as f32
}

/// `random_score` of one field value: MurmurHash3 of the value's text bytes seeded with the
/// salted seed, like OpenSearch `RandomScoreFunction`.
#[inline]
#[must_use]
pub fn random_score_of_bytes(salted_seed: i32, value: &[u8]) -> f32 {
    random_score_unit(quorix_common::murmurhash3_x86_32(value, salted_seed as u32))
}

/// Writes the Java `Double.toString` text for the values numeric doc values hold (plain decimal,
/// `.0` suffix) into `buf`, which is cleared first so one buffer serves a whole window.
fn write_java_double_text(buf: &mut String, v: f64) {
    use core::fmt::Write as _;
    buf.clear();
    // Writing into a `String` cannot fail.
    let _ = if v.is_finite() && v.fract() == 0.0 && v.abs() < 1e7 {
        write!(buf, "{v:.1}")
    } else {
        write!(buf, "{v}")
    };
}

/// Writes the decimal text of `v` into `buf`, which is cleared first.
fn write_display_text(buf: &mut String, v: impl core::fmt::Display) {
    use core::fmt::Write as _;
    buf.clear();
    // Writing into a `String` cannot fail.
    let _ = write!(buf, "{v}");
}

/// Evaluates `random_score` over a 1024-doc window the way OpenSearch does: with a `field`, the
/// first value of every document is hashed (documents without a value share the salted seed);
/// without one, a `seed` hashes the `_id` and otherwise the segment document number is mixed.
pub fn eval_random_score_window(
    rs: &RandomScoreFunction,
    segment: &dyn SegmentReader,
    sec: &SecurityContext,
    base_doc: u32,
    active_mask: &SelectionMask,
    out_scores: &mut ScoreBuffer,
) -> QuorixResult<()> {
    let salted = random_score_salted_seed(rs.seed, segment.random_score_salt());

    // A seed without a field hashes the document `_id`, so scores survive merges. Sequence numbers
    // have no doc values column and use the `_id` as well.
    let by_id = match rs.field.as_deref() {
        None => rs.seed.is_some(),
        Some(field) => matches!(field, "_id" | "_seq_no"),
    };
    if by_id {
        active_mask.for_each_active(|rel| {
            let id = segment.primary_id_for_doc(base_doc + u32::from(rel), sec);
            out_scores.0[rel as usize] =
                random_score_of_bytes(salted, id.unwrap_or_default().as_bytes());
        });
        return Ok(());
    }
    let Some(field_name) = rs.field.as_deref() else {
        active_mask.for_each_active(|rel| {
            let doc_id = base_doc + u32::from(rel);
            out_scores.0[rel as usize] = random_score_unit(random_score_mix(doc_id as i32, salted));
        });
        return Ok(());
    };
    // Documents without a readable value (absent column, or denied by FLS) hash the seed alone.
    let no_value = random_score_unit(salted);
    active_mask.for_each_active(|rel| out_scores.0[rel as usize] = no_value);
    // The score is a public hash of the raw value, so a masked field must not feed it: it would
    // let a caller confirm guesses of values they are only allowed to see masked.
    if !sec.can_access_field_unmasked(field_name) {
        return Ok(());
    }
    let Some(fid) = segment.field_id_by_name(field_name, sec) else {
        return Ok(());
    };
    let Some(dv) = segment.doc_values(fid, sec) else {
        return Ok(());
    };

    eval_random_score_from_dv(salted, &dv, base_doc, active_mask, out_scores)
}

fn eval_random_score_from_dv(
    salted: i32,
    dv: &ScopedDocValues<'_>,
    base_doc: u32,
    active_mask: &SelectionMask,
    out_scores: &mut ScoreBuffer,
) -> QuorixResult<()> {
    // One text buffer is reused for every document of the window, so scoring does not allocate
    // per document.
    let mut text = String::new();
    match dv.column_kind() {
        ColumnKind::NumericI64 | ColumnKind::DateMillis => {
            dv.for_each_batch_1024_i64(base_doc, active_mask.as_words(), |doc_id, vs| {
                if let Some(&v) = vs.first() {
                    let rel = (doc_id - base_doc) as usize;
                    write_display_text(&mut text, v);
                    out_scores.0[rel] = random_score_of_bytes(salted, text.as_bytes());
                }
            })?;
        }
        ColumnKind::NumericU64 => {
            dv.for_each_batch_1024_u64(base_doc, active_mask.as_words(), |doc_id, vs| {
                if let Some(&v) = vs.first() {
                    let rel = (doc_id - base_doc) as usize;
                    write_display_text(&mut text, v);
                    out_scores.0[rel] = random_score_of_bytes(salted, text.as_bytes());
                }
            })?;
        }
        ColumnKind::NumericF64 => {
            dv.for_each_batch_1024_f64(base_doc, active_mask.as_words(), |doc_id, vs| {
                if let Some(&v) = vs.first() {
                    let rel = (doc_id - base_doc) as usize;
                    write_java_double_text(&mut text, v);
                    out_scores.0[rel] = random_score_of_bytes(salted, text.as_bytes());
                }
            })?;
        }
        ColumnKind::Boolean => {
            dv.for_each_batch_1024_bool(base_doc, active_mask.as_words(), |doc_id, vs| {
                if let Some(&v) = vs.first() {
                    let rel = (doc_id - base_doc) as usize;
                    let text: &[u8] = if v { b"true" } else { b"false" };
                    out_scores.0[rel] = random_score_of_bytes(salted, text);
                }
            })?;
        }
        ColumnKind::SortedKeyword => {
            let mut error = None;
            let mut term = Vec::new();
            dv.for_each_batch_1024_ordinals(base_doc, active_mask.as_words(), |doc_id, ord| {
                let rel = (doc_id - base_doc) as usize;
                match dv.decode_ord_into(ord, &mut term) {
                    Ok(true) => out_scores.0[rel] = random_score_of_bytes(salted, &term),
                    Ok(false) => {}
                    Err(e) => error = Some(e),
                }
            })?;
            if let Some(e) = error {
                return Err(e.into());
            }
        }
    }
    Ok(())
}

/// Converts a 1024-lane `f64` array to `f32` and multiplies by `factor` using `pulp` SIMD.
#[inline]
pub fn scale_f64_to_f32_simd(
    arch: Arch,
    src: &[f64; MICRO_BATCH_DOCS],
    factor: f32,
    out: &mut [f32; MICRO_BATCH_DOCS],
) {
    // Convert f64 -> f32 first, then multiply with runtime-dispatched SIMD.
    for (dst, &v) in out.iter_mut().zip(src.iter()) {
        *dst = v as f32;
    }
    arch.dispatch(MulConstF32Kernel { dst: out, factor });
}

struct MulConstF32Kernel<'a> {
    dst: &'a mut [f32; MICRO_BATCH_DOCS],
    factor: f32,
}

impl WithSimd for MulConstF32Kernel<'_> {
    type Output = ();

    #[inline(always)]
    fn with_simd<S: Simd>(self, simd: S) -> Self::Output {
        let f_vec = simd.splat_f32s(self.factor);
        let (head, tail) = S::as_mut_simd_f32s(self.dst);
        for v in head {
            *v = simd.mul_f32s(*v, f_vec);
        }
        for v in tail {
            *v *= self.factor;
        }
    }
}

#[cfg(test)]
mod random_score_tests {
    use super::*;

    #[test]
    fn field_value_hash_matches_opensearch() {
        // Index `tmp_fix_wide`, shard 0, seed 3, field value `66` (observed on OpenSearch 3.x).
        let name_hash = "tmp_fix_wide"
            .encode_utf16()
            .fold(0_i32, |h, u| h.wrapping_mul(31).wrapping_add(i32::from(u)));
        let salted = random_score_salted_seed(Some(3), name_hash << 10);
        let score = random_score_of_bytes(salted, b"66");
        assert!((score - 0.991_331_64).abs() < 1e-7, "{score}");
    }
}
