//! Multi-source paginated `composite` bucket aggregation.
//!
//! Supports `terms`, `histogram`, `date_histogram`, and `geotile_grid` sources with per-source
//! `order` (`asc`/`desc`), `missing_bucket`, deterministic `after_key` cursor pagination,
//! `AggMemoryTracker` circuit-breaker reservations, and recursive `sub_aggs`.

use std::cmp::Ordering;
use std::collections::BTreeMap;
use std::sync::Arc;

use hashbrown::HashMap;
use quorix_common::{QuorixError, QuorixResult, SecurityContext};
use quorix_index::{ColumnKind, SegmentReader};
use quorix_query::{MICRO_BATCH_DOCS, SelectionMask};

use crate::ast::{
    AggTree, CompositeBucket, CompositeKeyValue, CompositeMissingOrder, CompositeResult,
    CompositeSourceOrder, CompositeSourceSpec, CompositeSpec,
};
use crate::geo_buckets::{encode_geotile, for_each_geo_point_doc_batch, run_doc_list_sub_aggs};
use crate::histogram::{floor_calendar_ms, parse_offset_ms, resolve_time_zone};
use crate::traits::{AggContext, AggMemoryTracker};

/// Canonical hashable/comparable wrapper for [`CompositeKeyValue`].
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
enum CanonicalKeyVal {
    String(String),
    Bool(bool),
    Integer(i64),
    /// `unsigned_long` value above `i64::MAX`; smaller ones are `Integer`.
    Unsigned(u64),
    Float(u64), // f64 bits; -0.0 and +0.0 stay distinct
    /// A `geotile_grid` cell as `zoom << 58 | x << 29 | y`, which is the order of its keys.
    GeoTile(u64),
    Null,
}

fn geotile_code(text: &str) -> Option<u64> {
    let mut parts = text.split('/').map(str::parse::<u64>);
    let (zoom, x, y) = (
        parts.next()?.ok()?,
        parts.next()?.ok()?,
        parts.next()?.ok()?,
    );
    parts
        .next()
        .is_none()
        .then_some((zoom << 58) | (x << 29) | y)
}

fn geotile_text(code: u64) -> String {
    format!(
        "{}/{}/{}",
        code >> 58,
        (code >> 29) & ((1 << 29) - 1),
        code & ((1 << 29) - 1)
    )
}

impl CanonicalKeyVal {
    fn from_kv(kv: &CompositeKeyValue) -> Self {
        match kv {
            CompositeKeyValue::String(s) => Self::String(s.clone()),
            CompositeKeyValue::Bool(b) => Self::Bool(*b),
            CompositeKeyValue::Integer(i) => Self::Integer(*i),
            CompositeKeyValue::Unsigned(u) => Self::from_u64(*u),
            CompositeKeyValue::Float(f) => Self::Float(f.to_bits()),
            CompositeKeyValue::Null => Self::Null,
        }
    }

    fn from_u64(v: u64) -> Self {
        i64::try_from(v).map_or(Self::Unsigned(v), Self::Integer)
    }

    fn to_kv(&self) -> CompositeKeyValue {
        match self {
            Self::String(s) => CompositeKeyValue::String(s.clone()),
            Self::Bool(b) => CompositeKeyValue::Bool(*b),
            Self::Integer(i) => CompositeKeyValue::Integer(*i),
            Self::Unsigned(u) => CompositeKeyValue::Unsigned(*u),
            Self::Float(bits) => CompositeKeyValue::Float(f64::from_bits(*bits)),
            Self::GeoTile(code) => CompositeKeyValue::String(geotile_text(*code)),
            Self::Null => CompositeKeyValue::Null,
        }
    }

    fn cmp_with_order(
        &self,
        other: &Self,
        order: CompositeSourceOrder,
        missing: CompositeMissingOrder,
    ) -> Ordering {
        // A missing (`Null`) key is the smallest value by default: first in ascending, last in
        // descending order; `missing_order` pins it to either end.
        let null_first = matches!(
            (missing, order),
            (CompositeMissingOrder::First, _)
                | (CompositeMissingOrder::Default, CompositeSourceOrder::Asc)
        );
        match (self, other) {
            (Self::Null, Self::Null) => return Ordering::Equal,
            (Self::Null, _) => {
                return if null_first {
                    Ordering::Less
                } else {
                    Ordering::Greater
                };
            }
            (_, Self::Null) => {
                return if null_first {
                    Ordering::Greater
                } else {
                    Ordering::Less
                };
            }
            _ => {}
        }
        let base = match (self, other) {
            (Self::String(a), Self::String(b)) => a.cmp(b),
            (Self::Bool(a), Self::Bool(b)) => a.cmp(b),
            (Self::Integer(a), Self::Integer(b)) => a.cmp(b),
            (Self::Unsigned(a), Self::Unsigned(b)) => a.cmp(b),
            (Self::Integer(_), Self::Unsigned(_)) => Ordering::Less,
            (Self::Unsigned(_), Self::Integer(_)) => Ordering::Greater,
            (Self::Unsigned(a), Self::Float(b)) => (*a as f64).total_cmp(&f64::from_bits(*b)),
            (Self::Float(a), Self::Unsigned(b)) => f64::from_bits(*a).total_cmp(&(*b as f64)),
            (Self::Unsigned(a), Self::String(b)) => a.to_string().as_str().cmp(b.as_str()),
            (Self::String(a), Self::Unsigned(b)) => a.as_str().cmp(b.to_string().as_str()),
            (Self::Unsigned(_), Self::Bool(_)) => Ordering::Greater,
            (Self::Bool(_), Self::Unsigned(_)) => Ordering::Less,
            (Self::Float(a), Self::Float(b)) => f64::from_bits(*a).total_cmp(&f64::from_bits(*b)),
            (Self::Integer(a), Self::Float(b)) => (*a as f64).total_cmp(&f64::from_bits(*b)),
            (Self::Float(a), Self::Integer(b)) => f64::from_bits(*a).total_cmp(&(*b as f64)),
            (Self::String(a), Self::Integer(b)) => a.as_str().cmp(b.to_string().as_str()),
            (Self::Integer(a), Self::String(b)) => a.to_string().as_str().cmp(b.as_str()),
            (Self::String(a), Self::Float(b)) => {
                a.as_str().cmp(f64::from_bits(*b).to_string().as_str())
            }
            (Self::Float(a), Self::String(b)) => {
                f64::from_bits(*a).to_string().as_str().cmp(b.as_str())
            }
            (Self::Bool(a), Self::String(b)) => (if *a { "true" } else { "false" }).cmp(b.as_str()),
            (Self::String(a), Self::Bool(b)) => a.as_str().cmp(if *b { "true" } else { "false" }),
            (Self::Bool(a), Self::Integer(b)) => i64::from(*a).cmp(b),
            (Self::Integer(a), Self::Bool(b)) => a.cmp(&i64::from(*b)),
            (Self::Bool(a), Self::Float(b)) => {
                f64::from(u8::from(*a)).total_cmp(&f64::from_bits(*b))
            }
            (Self::Float(a), Self::Bool(b)) => {
                f64::from_bits(*a).total_cmp(&f64::from(u8::from(*b)))
            }
            (Self::GeoTile(a), Self::GeoTile(b)) => a.cmp(b),
            (Self::GeoTile(_), _) | (_, Self::GeoTile(_)) => Ordering::Equal,
            (Self::Null, _) | (_, Self::Null) => unreachable!(),
        };
        match order {
            CompositeSourceOrder::Asc => base,
            CompositeSourceOrder::Desc => base.reverse(),
        }
    }
}

fn cmp_tuple(
    a: &[CanonicalKeyVal],
    b: &[CanonicalKeyVal],
    orders: &[(CompositeSourceOrder, CompositeMissingOrder)],
) -> Ordering {
    for ((va, vb), &(order, missing)) in a.iter().zip(b.iter()).zip(orders.iter()) {
        let c = va.cmp_with_order(vb, order, missing);
        if c != Ordering::Equal {
            return c;
        }
    }
    Ordering::Equal
}

fn source_orders(spec: &CompositeSpec) -> Vec<(CompositeSourceOrder, CompositeMissingOrder)> {
    spec.sources
        .iter()
        .map(|s| (s.spec.order(), s.missing_order))
        .collect()
}

/// The key of a bucket by source name. Dates stay numbers without `formatted`.
fn shown_key(
    spec: &CompositeSpec,
    tuple: &[CanonicalKeyVal],
    formatted: bool,
) -> BTreeMap<String, CompositeKeyValue> {
    spec.sources
        .iter()
        .zip(tuple)
        .map(|(src, val)| {
            let kv = match (&src.spec, val) {
                (CompositeSourceSpec::DateHistogram(dh), CanonicalKeyVal::Integer(ms))
                    if formatted && dh.format.is_some() =>
                {
                    CompositeKeyValue::String(crate::histogram::format_epoch_millis_with_format(
                        *ms,
                        &resolve_time_zone(dh.time_zone.as_deref())
                            .unwrap_or(jiff::tz::TimeZone::UTC),
                        dh.format.as_deref(),
                    ))
                }
                _ => val.to_kv(),
            };
            (src.name.clone(), kv)
        })
        .collect()
}

/// The first page of the buckets that parts of a result have, with the keys as they are shown.
/// The parts have left out what comes before the `after` key.
pub(crate) fn first_page<T>(
    spec: &CompositeSpec,
    buckets: Vec<(Vec<CompositeKeyValue>, T)>,
) -> Vec<(BTreeMap<String, CompositeKeyValue>, T)> {
    let orders = source_orders(spec);
    let mut rows: Vec<(Vec<CanonicalKeyVal>, T)> = buckets
        .into_iter()
        .map(|(key, rest)| {
            let tuple = key
                .iter()
                .zip(&spec.sources)
                .map(|(value, source)| match (value, &source.spec) {
                    (CompositeKeyValue::String(text), CompositeSourceSpec::GeotileGrid(_)) => {
                        geotile_code(text).map_or_else(
                            || CanonicalKeyVal::from_kv(value),
                            CanonicalKeyVal::GeoTile,
                        )
                    }
                    _ => CanonicalKeyVal::from_kv(value),
                })
                .collect();
            (tuple, rest)
        })
        .collect();
    rows.sort_by(|a, b| cmp_tuple(&a.0, &b.0, &orders));
    rows.truncate(spec.size);
    rows.into_iter()
        .map(|(tuple, rest)| (shown_key(spec, &tuple, true), rest))
        .collect()
}

/// Extracts per-document key vectors for a single `composite` source in one segment.
fn extract_source_keys_for_segment(
    source: &CompositeSourceSpec,
    segment: &dyn SegmentReader,
    sec: &SecurityContext,
    active_docs: &[u32],
    base_batches: &[(u32, [u64; 16])],
) -> QuorixResult<HashMap<u32, Vec<CanonicalKeyVal>>> {
    let mut out: HashMap<u32, Vec<CanonicalKeyVal>> = HashMap::new();

    match source {
        CompositeSourceSpec::Terms(ts) => {
            if let Some(dv) = segment
                .field_id_by_name(&ts.field, sec)
                .and_then(|id| segment.agg_doc_values(id, sec))
            {
                for &(base_doc, ref eff) in base_batches {
                    match dv.column_kind() {
                        ColumnKind::SortedKeyword => {
                            let mut scratch = Vec::with_capacity(32);
                            dv.for_each_batch_1024_ordinals(base_doc, eff, |doc_id, ord| {
                                scratch.clear();
                                if let Ok(true) = dv.decode_ord_into(ord, &mut scratch)
                                    && let Ok(s) = core::str::from_utf8(&scratch)
                                {
                                    out.entry(doc_id)
                                        .or_default()
                                        .push(CanonicalKeyVal::String(s.to_owned()));
                                }
                            })
                            .map_err(|e| {
                                QuorixError::IllegalArgument {
                                    reason: format!("composite terms doc values error: {e}"),
                                }
                            })?;
                        }
                        ColumnKind::NumericI64 | ColumnKind::DateMillis => {
                            dv.for_each_batch_1024_i64(base_doc, eff, |doc_id, vals| {
                                let entry = out.entry(doc_id).or_default();
                                for &v in vals {
                                    entry.push(CanonicalKeyVal::Integer(v));
                                }
                            })
                            .map_err(|e| {
                                QuorixError::IllegalArgument {
                                    reason: format!("composite terms i64 doc values error: {e}"),
                                }
                            })?;
                        }
                        ColumnKind::Boolean => {
                            dv.for_each_batch_1024_bool(base_doc, eff, |doc_id, vals| {
                                let entry = out.entry(doc_id).or_default();
                                for &v in vals {
                                    entry.push(CanonicalKeyVal::Bool(v));
                                }
                            })
                            .map_err(|e| {
                                QuorixError::IllegalArgument {
                                    reason: format!("composite terms bool doc values error: {e}"),
                                }
                            })?;
                        }
                        ColumnKind::NumericU64 => {
                            dv.for_each_batch_1024_u64(base_doc, eff, |doc_id, vals| {
                                let entry = out.entry(doc_id).or_default();
                                for &v in vals {
                                    entry.push(CanonicalKeyVal::from_u64(v));
                                }
                            })
                            .map_err(|e| {
                                QuorixError::IllegalArgument {
                                    reason: format!("composite terms u64 doc values error: {e}"),
                                }
                            })?;
                        }
                        ColumnKind::NumericF64 => {
                            dv.for_each_batch_1024_f64(base_doc, eff, |doc_id, vals| {
                                let entry = out.entry(doc_id).or_default();
                                for &v in vals {
                                    if v.is_finite() {
                                        entry.push(CanonicalKeyVal::Float(v.to_bits()));
                                    }
                                }
                            })
                            .map_err(|e| {
                                QuorixError::IllegalArgument {
                                    reason: format!("composite terms f64 doc values error: {e}"),
                                }
                            })?;
                        }
                    }
                }
            }
        }
        CompositeSourceSpec::Histogram(hs) => {
            if !hs.interval.is_finite() || hs.interval <= 0.0 {
                return Err(QuorixError::IllegalArgument {
                    reason: format!(
                        "composite histogram [interval] must be positive and finite, got {}",
                        hs.interval
                    ),
                });
            }
            if let Some(dv) = segment
                .field_id_by_name(&hs.field, sec)
                .and_then(|id| segment.agg_doc_values(id, sec))
            {
                for &(base_doc, ref eff) in base_batches {
                    let push_val =
                        |map: &mut HashMap<u32, Vec<CanonicalKeyVal>>, doc_id: u32, v: f64| {
                            if v.is_finite() {
                                let bucket = (v / hs.interval).floor() * hs.interval;
                                let norm = if bucket == 0.0 { 0.0 } else { bucket };
                                map.entry(doc_id)
                                    .or_default()
                                    .push(CanonicalKeyVal::Float(norm.to_bits()));
                            }
                        };
                    match dv.column_kind() {
                        ColumnKind::NumericF64 => {
                            dv.for_each_batch_1024_f64(base_doc, eff, |doc_id, vals| {
                                for &v in vals {
                                    push_val(&mut out, doc_id, v);
                                }
                            })
                            .map_err(|e| {
                                QuorixError::IllegalArgument {
                                    reason: format!("composite histogram f64 error: {e}"),
                                }
                            })?;
                        }
                        ColumnKind::NumericI64 => {
                            dv.for_each_batch_1024_i64(base_doc, eff, |doc_id, vals| {
                                for &v in vals {
                                    push_val(&mut out, doc_id, v as f64);
                                }
                            })
                            .map_err(|e| {
                                QuorixError::IllegalArgument {
                                    reason: format!("composite histogram i64 error: {e}"),
                                }
                            })?;
                        }
                        ColumnKind::NumericU64 => {
                            dv.for_each_batch_1024_u64(base_doc, eff, |doc_id, vals| {
                                for &v in vals {
                                    push_val(&mut out, doc_id, v as f64);
                                }
                            })
                            .map_err(|e| {
                                QuorixError::IllegalArgument {
                                    reason: format!("composite histogram u64 error: {e}"),
                                }
                            })?;
                        }
                        _ => {}
                    }
                }
            }
        }
        CompositeSourceSpec::DateHistogram(dhs) => {
            let tz = resolve_time_zone(dhs.time_zone.as_deref())?;
            let offset_ms = parse_offset_ms(dhs.offset.as_deref())?;
            if let Some(dv) = segment
                .field_id_by_name(&dhs.field, sec)
                .and_then(|id| segment.agg_doc_values(id, sec))
            {
                let mut err: Option<QuorixError> = None;
                for &(base_doc, ref eff) in base_batches {
                    let bucket_ms = |ts: i64| -> QuorixResult<i64> {
                        let shifted = ts.saturating_sub(offset_ms);
                        let floored = if let Some(cal) = dhs.calendar_interval {
                            floor_calendar_ms(shifted, cal, &tz)?
                        } else if let Some(fix) = dhs.fixed_interval {
                            let width = fix.millis.max(1);
                            shifted.div_euclid(width).saturating_mul(width)
                        } else {
                            shifted
                        };
                        Ok(floored.saturating_add(offset_ms))
                    };
                    match dv.column_kind() {
                        ColumnKind::NumericI64 | ColumnKind::DateMillis => {
                            dv.for_each_batch_1024_i64(base_doc, eff, |doc_id, vals| {
                                if err.is_some() {
                                    return;
                                }
                                let entry = out.entry(doc_id).or_default();
                                for &v in vals {
                                    match bucket_ms(v) {
                                        Ok(b) => entry.push(CanonicalKeyVal::Integer(b)),
                                        Err(e) => {
                                            err = Some(e);
                                            return;
                                        }
                                    }
                                }
                            })
                            .map_err(|e| {
                                QuorixError::IllegalArgument {
                                    reason: format!("composite date_histogram i64 error: {e}"),
                                }
                            })?;
                        }
                        ColumnKind::NumericU64 => {
                            dv.for_each_batch_1024_u64(base_doc, eff, |doc_id, vals| {
                                if err.is_some() {
                                    return;
                                }
                                let entry = out.entry(doc_id).or_default();
                                for &v in vals {
                                    match bucket_ms(v as i64) {
                                        Ok(b) => entry.push(CanonicalKeyVal::Integer(b)),
                                        Err(e) => {
                                            err = Some(e);
                                            return;
                                        }
                                    }
                                }
                            })
                            .map_err(|e| {
                                QuorixError::IllegalArgument {
                                    reason: format!("composite date_histogram u64 error: {e}"),
                                }
                            })?;
                        }
                        _ => {}
                    }
                    if let Some(e) = err.take() {
                        return Err(e);
                    }
                }
            }
        }
        CompositeSourceSpec::GeotileGrid(ggs) => {
            if let Some(dv) = segment
                .field_id_by_name(&ggs.field, sec)
                .and_then(|id| segment.agg_doc_values(id, sec))
            {
                let mut mask = SelectionMask::new_empty();
                for &(base_doc, ref eff) in base_batches {
                    mask.clear_all();
                    for (w_idx, &w) in eff.iter().enumerate() {
                        if w != 0 {
                            for bit in 0..64 {
                                if (w & (1_u64 << bit)) != 0 {
                                    mask.set(w_idx * 64 + bit);
                                }
                            }
                        }
                    }
                    let mut err: Option<QuorixError> = None;
                    for_each_geo_point_doc_batch(&dv, base_doc, &mask, |doc_id, lat, lon| {
                        if err.is_some() {
                            return;
                        }
                        if let Some(b) = ggs.bounds
                            && !b.contains(lat, lon)
                        {
                            return;
                        }
                        match encode_geotile(lat, lon, ggs.precision) {
                            Ok(tile) => {
                                let key = geotile_code(&tile).map_or(
                                    CanonicalKeyVal::String(tile),
                                    CanonicalKeyVal::GeoTile,
                                );
                                out.entry(doc_id).or_default().push(key);
                            }
                            Err(e) => err = Some(e),
                        }
                    })?;
                    if let Some(e) = err {
                        return Err(e);
                    }
                }
            }
        }
    }

    if source.missing_bucket() {
        for &doc_id in active_docs {
            out.entry(doc_id)
                .or_insert_with(|| vec![CanonicalKeyVal::Null]);
        }
    }

    for vals in out.values_mut() {
        if vals.len() > 1 {
            vals.sort_by(|a, b| {
                a.cmp_with_order(b, CompositeSourceOrder::Asc, CompositeMissingOrder::Default)
            });
            vals.dedup();
        }
    }

    Ok(out)
}

/// Executes a `composite` multi-source paginated bucket aggregation.
pub fn execute_composite_agg<F>(
    spec: &CompositeSpec,
    sub_aggs: &AggTree,
    segments: &[Arc<dyn SegmentReader>],
    sec: &SecurityContext,
    ctx: AggContext<'_>,
    tracker: &mut AggMemoryTracker<'_>,
    fill_mask: &mut F,
) -> QuorixResult<CompositeResult>
where
    F: FnMut(usize, u32, &mut SelectionMask),
{
    if spec.sources.is_empty() {
        return Err(QuorixError::IllegalArgument {
            reason: "composite aggregation requires at least one source".to_owned(),
        });
    }
    if spec.size == 0 {
        return Err(QuorixError::IllegalArgument {
            reason: "composite [size] must be > 0".to_owned(),
        });
    }

    let orders = source_orders(spec);
    let after_tuple: Option<Vec<CanonicalKeyVal>> = spec.after_key.as_ref().map(|after_map| {
        spec.sources
            .iter()
            .map(|s| {
                match (after_map.get(&s.name), &s.spec) {
                    // A formatted date key comes back as text; the cursor compares epoch millis.
                    (
                        Some(CompositeKeyValue::String(text)),
                        CompositeSourceSpec::DateHistogram(dh),
                    ) if dh.format.is_some() => dh
                        .format
                        .as_deref()
                        .filter(|f| !f.eq_ignore_ascii_case("iso8601"))
                        .and_then(|f| quorix_index::parse_date_with_format(text, f))
                        .or_else(|| {
                            let tz = resolve_time_zone(dh.time_zone.as_deref()).ok()?;
                            crate::histogram::parse_date_math_ms_with_format(text, &tz, 0, None)
                                .ok()
                        })
                        .map_or_else(
                            || CanonicalKeyVal::String(text.clone()),
                            CanonicalKeyVal::Integer,
                        ),
                    (
                        Some(CompositeKeyValue::String(text)),
                        CompositeSourceSpec::GeotileGrid(_),
                    ) => geotile_code(text).map_or_else(
                        || CanonicalKeyVal::String(text.clone()),
                        CanonicalKeyVal::GeoTile,
                    ),
                    (Some(kv), _) => CanonicalKeyVal::from_kv(kv),
                    (None, _) => CanonicalKeyVal::Null,
                }
            })
            .collect()
    });

    let mut counts: HashMap<Vec<CanonicalKeyVal>, u64> = HashMap::new();
    let mut bucket_docs: HashMap<Vec<CanonicalKeyVal>, Vec<Vec<u32>>> = HashMap::new();
    let mut mask = SelectionMask::new_empty();

    for (seg_idx, segment) in segments.iter().enumerate() {
        let eff_docs = segment.effective_live_docs(sec);
        let max_doc = eff_docs.max_doc();
        if max_doc == 0 {
            continue;
        }

        let mut base_batches: Vec<(u32, [u64; 16])> = Vec::new();
        let mut active_docs: Vec<u32> = Vec::new();
        let mut base_doc = 0_u32;

        while base_doc < max_doc {
            mask.clear_all();
            fill_mask(seg_idx, base_doc, &mut mask);
            let rem = (max_doc - base_doc) as usize;
            if rem < MICRO_BATCH_DOCS {
                mask.mask_tail(rem);
            }
            let mut eff_words = *mask.as_words();
            let mut any = false;
            for (w_idx, word) in eff_words.iter_mut().enumerate() {
                let mut out_w = 0_u64;
                let mut bits = *word;
                while bits != 0 {
                    let bit = bits.trailing_zeros() as usize;
                    bits &= bits - 1;
                    let doc_id = base_doc + (w_idx * 64 + bit) as u32;
                    if doc_id < max_doc && eff_docs.is_live(doc_id) {
                        out_w |= 1_u64 << bit;
                        active_docs.push(doc_id);
                        any = true;
                    }
                }
                *word = out_w;
            }
            if any {
                base_batches.push((base_doc, eff_words));
            }
            let Some(next) = base_doc.checked_add(MICRO_BATCH_DOCS as u32) else {
                break;
            };
            base_doc = next;
        }

        if active_docs.is_empty() {
            continue;
        }

        let mut per_source_maps: Vec<HashMap<u32, Vec<CanonicalKeyVal>>> =
            Vec::with_capacity(spec.sources.len());
        for src in &spec.sources {
            per_source_maps.push(extract_source_keys_for_segment(
                &src.spec,
                segment.as_ref(),
                sec,
                &active_docs,
                &base_batches,
            )?);
        }

        for &doc_id in &active_docs {
            // Skip doc if any source lacks a value (when `missing_bucket` is false).
            let mut missing_any = false;
            for map in &per_source_maps {
                match map.get(&doc_id) {
                    Some(v) if !v.is_empty() => {}
                    _ => {
                        missing_any = true;
                        break;
                    }
                }
            }
            if missing_any {
                continue;
            }

            // Build Cartesian product across multi-valued sources for this doc.
            let mut combos: Vec<Vec<CanonicalKeyVal>> =
                vec![Vec::with_capacity(spec.sources.len())];
            for map in &per_source_maps {
                let vals = &map[&doc_id];
                let mut next = Vec::with_capacity(combos.len().saturating_mul(vals.len()));
                for prefix in &combos {
                    for v in vals {
                        let mut tup = prefix.clone();
                        tup.push(v.clone());
                        next.push(tup);
                    }
                }
                combos = next;
            }

            for tup in combos {
                if let Some(ref after) = after_tuple
                    && cmp_tuple(&tup, after, &orders) != Ordering::Greater
                {
                    continue;
                }
                if let Some(c) = counts.get_mut(&tup) {
                    *c += 1;
                } else {
                    let est_bytes = (tup.len() as u64).saturating_mul(32).saturating_add(48);
                    tracker.reserve(est_bytes)?;
                    counts.insert(tup.clone(), 1);
                }
                if !sub_aggs.is_empty() {
                    bucket_docs
                        .entry(tup)
                        .or_insert_with(|| vec![Vec::new(); segments.len()])[seg_idx]
                        .push(doc_id);
                }
            }
        }
    }

    let mut entries: Vec<(Vec<CanonicalKeyVal>, u64)> = counts.into_iter().collect();
    entries.sort_by(|a, b| cmp_tuple(&a.0, &b.0, &orders));
    entries.truncate(spec.size);

    let mut buckets = Vec::with_capacity(entries.len());
    let mut last_key: Option<BTreeMap<String, CompositeKeyValue>> = None;

    for (tup, doc_count) in entries {
        let key_map = shown_key(spec, &tup, ctx.partial().is_none());
        let sub_res = if !sub_aggs.is_empty()
            && let Some(mut per_seg) = bucket_docs.remove(&tup)
        {
            for docs in &mut per_seg {
                docs.sort_unstable();
                docs.dedup();
            }
            run_doc_list_sub_aggs(sub_aggs, segments, sec, ctx, &per_seg)?
        } else {
            BTreeMap::new()
        };
        last_key = Some(key_map.clone());
        buckets.push(CompositeBucket {
            key: key_map,
            doc_count,
            sub_aggs: sub_res,
        });
    }

    Ok(CompositeResult {
        after_key: last_key,
        buckets,
    })
}
