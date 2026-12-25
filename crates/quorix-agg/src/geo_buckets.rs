//! Spatial bucket aggregations (`geo_distance`, `geohash_grid`, `geotile_grid`, `geohex_grid`)
//!.
//!
//! Reuses `quorix_query` geo math helpers and
//! `quorix_index::ScopedDocValues::for_each_batch_1024_geo_points` with fail-closed
//! `&SecurityContext` scoping and `AggMemoryTracker` circuit-breaker reservations.

use std::collections::BTreeMap;
use std::sync::Arc;

use hashbrown::HashMap;
use quorix_common::{QuorixError, QuorixResult, SecurityContext};
use quorix_index::{
    ColumnKind, MAX_LATITUDE, MAX_LONGITUDE, MIN_LATITUDE, MIN_LONGITUDE, ScopedDocValues,
    SegmentReader, decode_geo_point,
};
use quorix_query::{
    GeoDistanceType, GeoDistanceUnit, GeoPoint, MICRO_BATCH_DOCS, SelectionMask,
    geo_distance_meters,
};

use crate::ast::{
    AggResult, AggTree, GeoDistanceBucket, GeoDistanceResult, GeoDistanceSpec, GeoGridBounds,
    GeoGridBucket, GeoGridResult, GeohashGridSpec, GeohexGridSpec, GeotileGridSpec,
};
use crate::executor::execute_sub_aggs;
use crate::parallel::MonotonicDocCursor;
use crate::traits::{AggContext, AggMemoryTracker};

const GEOHASH_BASE32: &[u8; 32] = b"0123456789bcdefghjkmnpqrstuvwxyz";

/// Validates `(lat, lon)` against WGS-84 bounds.
#[inline]
fn is_valid_geo(lat: f64, lon: f64) -> bool {
    lat.is_finite()
        && lon.is_finite()
        && (MIN_LATITUDE..=MAX_LATITUDE).contains(&lat)
        && (MIN_LONGITUDE..=MAX_LONGITUDE).contains(&lon)
}

/// Parses a `"lat,lon"` keyword representation into `(lat, lon)`.
fn parse_geo_point_str(raw: &[u8]) -> Option<(f64, f64)> {
    let s = core::str::from_utf8(raw).ok()?;
    let (lat_s, lon_s) = s.split_once(',')?;
    let lat = lat_s.trim().parse::<f64>().ok()?;
    let lon = lon_s.trim().parse::<f64>().ok()?;
    is_valid_geo(lat, lon).then_some((lat, lon))
}

/// Visits every valid `(doc_id, lat, lon)` coordinate for active, live, permitted documents in
/// `[base_doc, base_doc + 1024)` using [`ScopedDocValues::for_each_batch_1024_geo_points`] for
/// packed `NumericU64` columns (with `NumericI64` and `SortedKeyword` `"lat,lon"` fallbacks).
pub(crate) fn for_each_geo_point_doc_batch(
    dv: &ScopedDocValues<'_>,
    base_doc: u32,
    mask: &SelectionMask,
    mut on_point: impl FnMut(u32, f64, f64),
) -> QuorixResult<()> {
    match dv.column_kind() {
        ColumnKind::NumericU64 => {
            dv.for_each_batch_1024_geo_points(base_doc, mask.as_words(), |doc_id, pts| {
                for &(lat, lon) in pts {
                    if is_valid_geo(lat, lon) {
                        on_point(doc_id, lat, lon);
                    }
                }
            })
            .map_err(|e| QuorixError::IllegalArgument {
                reason: format!("failed reading geo_point u64 doc values: {e}"),
            })?;
        }
        ColumnKind::NumericI64 => {
            dv.for_each_batch_1024_i64(base_doc, mask.as_words(), |doc_id, vals| {
                for &v in vals {
                    let (lat, lon) = decode_geo_point((v as u64).to_be_bytes());
                    if is_valid_geo(lat, lon) {
                        on_point(doc_id, lat, lon);
                    }
                }
            })
            .map_err(|e| QuorixError::IllegalArgument {
                reason: format!("failed reading geo_point i64 doc values: {e}"),
            })?;
        }
        ColumnKind::SortedKeyword => {
            let mut scratch = Vec::with_capacity(32);
            dv.for_each_batch_1024_ordinals(base_doc, mask.as_words(), |doc_id, ord| {
                scratch.clear();
                if let Ok(true) = dv.decode_ord_into(ord, &mut scratch)
                    && let Some((lat, lon)) = parse_geo_point_str(&scratch)
                {
                    on_point(doc_id, lat, lon);
                }
            })
            .map_err(|e| QuorixError::IllegalArgument {
                reason: format!("failed reading geo_point keyword doc values: {e}"),
            })?;
        }
        other => {
            return Err(QuorixError::IllegalArgument {
                reason: format!(
                    "expected geo_point doc values column (numeric_u64, numeric_i64, or sorted_keyword), got {other:?}"
                ),
            });
        }
    }
    Ok(())
}

/// Encodes `(lat, lon)` into a base-32 geohash string of length `precision` (`1..=12`).
///
/// Exact inverse of [`quorix_query::decode_geohash_bbox`].
pub fn encode_geohash(lat: f64, lon: f64, precision: u8) -> QuorixResult<String> {
    if !(1..=12).contains(&precision) {
        return Err(QuorixError::IllegalArgument {
            reason: format!("geohash precision must be in 1..=12, got {precision}"),
        });
    }
    let mut min_lat = MIN_LATITUDE;
    let mut max_lat = MAX_LATITUDE;
    let mut min_lon = MIN_LONGITUDE;
    let mut max_lon = MAX_LONGITUDE;
    let mut is_lon = true;
    let mut bit = 0_u8;
    let mut ch = 0_u8;
    let mut out = String::with_capacity(precision as usize);

    while out.len() < precision as usize {
        if is_lon {
            let mid = (min_lon + max_lon) * 0.5;
            if lon >= mid {
                ch |= 1 << (4 - bit);
                min_lon = mid;
            } else {
                max_lon = mid;
            }
        } else {
            let mid = (min_lat + max_lat) * 0.5;
            if lat >= mid {
                ch |= 1 << (4 - bit);
                min_lat = mid;
            } else {
                max_lat = mid;
            }
        }
        is_lon = !is_lon;
        bit += 1;
        if bit == 5 {
            out.push(GEOHASH_BASE32[ch as usize] as char);
            bit = 0;
            ch = 0;
        }
    }
    Ok(out)
}

/// Encodes `(lat, lon)` into a Web Mercator XYZ tile string `"{zoom}/{x}/{y}"` (`zoom` in
/// `0..=29`).
///
/// Exact inverse of [`quorix_query::decode_geotile_bbox`].
pub fn encode_geotile(lat: f64, lon: f64, precision: u8) -> QuorixResult<String> {
    if precision > 29 {
        return Err(QuorixError::IllegalArgument {
            reason: format!("geotile precision must be in 0..=29, got {precision}"),
        });
    }
    let clamped_lat = lat.clamp(-85.051_128_78, 85.051_128_78);
    let n = (1_u64 << precision) as f64;
    let max_coord = (1_u64 << precision) - 1;
    let x = (((lon + 180.0) / 360.0) * n)
        .floor()
        .clamp(0.0, max_coord as f64) as u32;
    let lat_rad = clamped_lat.to_radians();
    let merc = (lat_rad.tan() + 1.0 / lat_rad.cos()).ln();
    let y = (((1.0 - merc / std::f64::consts::PI) * 0.5) * n)
        .floor()
        .clamp(0.0, max_coord as f64) as u32;
    Ok(format!("{precision}/{x}/{y}"))
}

/// Encodes `(lat, lon)` into a deterministic 15-hex-digit H3-format cell index (`mode=1`,
/// `resolution=precision` in `0..=15`, `base_cell` in `0..122`) compatible with
/// [`quorix_query::decode_geohex_bbox`].
pub fn encode_geohex(lat: f64, lon: f64, precision: u8) -> QuorixResult<String> {
    if precision > 15 {
        return Err(QuorixError::IllegalArgument {
            reason: format!("geohex precision must be in 0..=15, got {precision}"),
        });
    }
    // Map (lat, lon) deterministically onto the 122 base cells via latitude bands & longitude.
    let lat_norm = ((lat - MIN_LATITUDE) / (MAX_LATITUDE - MIN_LATITUDE)).clamp(0.0, 0.999_999);
    let lon_norm = ((lon - MIN_LONGITUDE) / (MAX_LONGITUDE - MIN_LONGITUDE)).clamp(0.0, 0.999_999);
    let base_cell = ((lat_norm * 121.999).floor() as u64).min(121);

    // Pack hierarchical digit sequence (3 bits each for resolutions 1..=precision; unused = 7).
    let mut digits = 0_u64;
    let mut u = lon_norm;
    let mut v = lat_norm;
    for r in 0..15_u8 {
        let d = if r < precision {
            // Subdivide into 7-like Morton cell buckets deterministically per resolution.
            let bx = (u * 2.0).floor() as u64;
            let by = (v * 3.0).floor() as u64;
            u = (u * 2.0).fract();
            v = (v * 3.0).fract();
            ((by * 2 + bx) % 7) & 0x7
        } else {
            7_u64
        };
        digits |= d << ((14 - r) * 3);
    }

    let mode = 1_u64 << 59;
    let res = (u64::from(precision) & 0x0f) << 52;
    let bc = (base_cell & 0x7f) << 45;
    let h3_index = mode | res | bc | digits;
    Ok(format!("{h3_index:015x}"))
}

fn format_geo_distance_key(from: Option<f64>, to: Option<f64>, custom: Option<&str>) -> String {
    if let Some(k) = custom {
        return k.to_owned();
    }
    let f = from.map_or_else(|| "*".to_owned(), |v| format!("{v:.1}"));
    let t = to.map_or_else(|| "*".to_owned(), |v| format!("{v:.1}"));
    format!("{f}-{t}")
}

/// Executes a `geo_distance` concentric distance ring bucket aggregation.
pub fn execute_geo_distance_agg<F>(
    spec: &GeoDistanceSpec,
    sub_aggs: &AggTree,
    segments: &[Arc<dyn SegmentReader>],
    sec: &SecurityContext,
    ctx: AggContext<'_>,
    tracker: &mut AggMemoryTracker<'_>,
    fill_mask: &mut F,
) -> QuorixResult<GeoDistanceResult>
where
    F: FnMut(usize, u32, &mut SelectionMask),
{
    let unit = GeoDistanceUnit::parse(&spec.unit)?;
    let dist_type = GeoDistanceType::parse(&spec.distance_type)?;
    let origin = GeoPoint::new(spec.origin.lat, spec.origin.lon);
    let num_ranges = spec.ranges.len();
    let mut counts = vec![0_u64; num_ranges];
    let mut bucket_docs: Vec<Vec<Vec<u32>>> = if sub_aggs.is_empty() {
        Vec::new()
    } else {
        (0..num_ranges)
            .map(|_| vec![Vec::new(); segments.len()])
            .collect()
    };

    tracker.reserve((num_ranges as u64).saturating_mul(32))?;
    let mut mask = SelectionMask::new_empty();
    let mut last_doc = vec![u32::MAX; num_ranges];

    // OpenSearch accepts an empty array origin `[]` as `(NaN, NaN)` and emits empty buckets.
    if origin.lat.is_finite() && origin.lon.is_finite() {
        for (seg_idx, segment) in segments.iter().enumerate() {
            let Some(field_id) = segment.field_id_by_name(&spec.field, sec) else {
                continue;
            };
            let Some(dv) = segment.doc_values(field_id, sec) else {
                continue;
            };
            last_doc.fill(u32::MAX);
            let max_doc = segment.effective_live_docs(sec).max_doc();
            let mut base_doc = 0_u32;
            while base_doc < max_doc {
                mask.clear_all();
                fill_mask(seg_idx, base_doc, &mut mask);
                let rem = (max_doc - base_doc) as usize;
                if rem < MICRO_BATCH_DOCS {
                    mask.mask_tail(rem);
                }
                if !mask.is_empty() {
                    for_each_geo_point_doc_batch(&dv, base_doc, &mask, |doc_id, lat, lon| {
                        let meters =
                            geo_distance_meters(origin, GeoPoint::new(lat, lon), dist_type);
                        let dist = unit.from_meters(meters);
                        for (r_idx, range) in spec.ranges.iter().enumerate() {
                            let ge_from = range.from.is_none_or(|f| dist >= f);
                            let lt_to = range.to.is_none_or(|t| dist < t);
                            if ge_from && lt_to && last_doc[r_idx] != doc_id {
                                last_doc[r_idx] = doc_id;
                                counts[r_idx] += 1;
                                if !sub_aggs.is_empty() {
                                    bucket_docs[r_idx][seg_idx].push(doc_id);
                                }
                            }
                        }
                    })?;
                }
                let Some(next) = base_doc.checked_add(MICRO_BATCH_DOCS as u32) else {
                    break;
                };
                base_doc = next;
            }
        }
    }

    let mut buckets = Vec::with_capacity(num_ranges);
    for (r_idx, range) in spec.ranges.iter().enumerate() {
        let sub_res = if !sub_aggs.is_empty() {
            let mut per_seg = core::mem::take(&mut bucket_docs[r_idx]);
            for docs in &mut per_seg {
                docs.sort_unstable();
                docs.dedup();
            }
            run_doc_list_sub_aggs(sub_aggs, segments, sec, ctx, &per_seg)?
        } else {
            BTreeMap::new()
        };
        buckets.push(GeoDistanceBucket {
            key: format_geo_distance_key(range.from, range.to, range.key.as_deref()),
            from: Some(range.from.unwrap_or(0.0)),
            to: range.to,
            doc_count: counts[r_idx],
            sub_aggs: sub_res,
        });
    }

    if spec.keyed {
        let mut map = BTreeMap::new();
        for mut b in buckets {
            let key = std::mem::take(&mut b.key);
            map.insert(key, b);
        }
        Ok(GeoDistanceResult::Keyed { buckets: map })
    } else {
        Ok(GeoDistanceResult::Unkeyed { buckets })
    }
}

/// Signed 64-bit sort key matching OpenSearch `Geohash.longEncode` and
/// `BaseGeoGridBucket.compareTo` (precision 12 fills bits 63..4, so `'h'..'z'` sort negative).
fn geohash_sort_key(key: &str) -> Option<i64> {
    let len = key.len();
    if !(1..=12).contains(&len) {
        return None;
    }
    let mut bits = 0_u64;
    for b in key.bytes() {
        let idx = GEOHASH_BASE32.iter().position(|&c| c == b)? as u64;
        bits = (bits << 5) | idx;
    }
    Some(((bits << 4) | (len as u64)) as i64)
}

/// Cells with the same count come in descending order of their number. Geohashes follow
/// OpenSearch's signed `longEncode` order; H3 cells sort lexicographically; tiles are parsed.
fn cell_order(key: &str) -> (i64, u64, u64, &str) {
    let mut parts = key.split('/').skip(1).map(str::parse::<u64>);
    match (parts.next(), parts.next()) {
        (Some(Ok(x)), Some(Ok(y))) => (0, x, y, key),
        _ => match geohash_sort_key(key) {
            Some(h) => (h, 0, 0, key),
            None => (0, 0, 0, key),
        },
    }
}

/// Order of the cells of a grid, given by key and count.
pub(crate) fn compare_cells(a: (&str, u64), b: (&str, u64)) -> std::cmp::Ordering {
    b.1.cmp(&a.1)
        .then_with(|| cell_order(b.0).cmp(&cell_order(a.0)))
}

/// Shared execution kernel for `geohash_grid`, `geotile_grid`, and `geohex_grid`. Every cell is
/// counted exactly, so `shard_size` has nothing to limit.
#[allow(clippy::too_many_arguments)]
fn execute_geo_grid_common<F, E>(
    field: &str,
    size: usize,
    bounds: Option<GeoGridBounds>,
    encode: E,
    sub_aggs: &AggTree,
    segments: &[Arc<dyn SegmentReader>],
    sec: &SecurityContext,
    ctx: AggContext<'_>,
    tracker: &mut AggMemoryTracker<'_>,
    fill_mask: &mut F,
) -> QuorixResult<GeoGridResult>
where
    F: FnMut(usize, u32, &mut SelectionMask),
    E: Fn(f64, f64) -> QuorixResult<String>,
{
    let mut global_counts: HashMap<String, u64> = HashMap::new();
    let mut global_docs: HashMap<String, Vec<Vec<u32>>> = HashMap::new();
    let mut mask = SelectionMask::new_empty();

    for (seg_idx, segment) in segments.iter().enumerate() {
        let Some(field_id) = segment.field_id_by_name(field, sec) else {
            continue;
        };
        let Some(dv) = segment.doc_values(field_id, sec) else {
            continue;
        };
        let max_doc = segment.effective_live_docs(sec).max_doc();
        let mut seg_counts: HashMap<String, (u64, u32)> = HashMap::new();
        let mut seg_docs: HashMap<String, Vec<u32>> = HashMap::new();
        let mut base_doc = 0_u32;

        while base_doc < max_doc {
            mask.clear_all();
            fill_mask(seg_idx, base_doc, &mut mask);
            let rem = (max_doc - base_doc) as usize;
            if rem < MICRO_BATCH_DOCS {
                mask.mask_tail(rem);
            }
            if !mask.is_empty() {
                let mut err: Option<QuorixError> = None;
                for_each_geo_point_doc_batch(&dv, base_doc, &mask, |doc_id, lat, lon| {
                    if err.is_some() {
                        return;
                    }
                    if let Some(b) = bounds
                        && !b.contains(lat, lon)
                    {
                        return;
                    }
                    let key = match encode(lat, lon) {
                        Ok(k) => k,
                        Err(e) => {
                            err = Some(e);
                            return;
                        }
                    };
                    if let Some((c, last_doc)) = seg_counts.get_mut(&key) {
                        if *last_doc == doc_id {
                            return;
                        }
                        *last_doc = doc_id;
                        *c += 1;
                    } else {
                        if let Err(e) = tracker.reserve((key.len() as u64).saturating_add(48)) {
                            err = Some(e);
                            return;
                        }
                        seg_counts.insert(key.clone(), (1, doc_id));
                    }
                    if !sub_aggs.is_empty() {
                        seg_docs.entry(key).or_default().push(doc_id);
                    }
                })?;
                if let Some(e) = err {
                    return Err(e);
                }
            }
            let Some(next) = base_doc.checked_add(MICRO_BATCH_DOCS as u32) else {
                break;
            };
            base_doc = next;
        }

        for (key, (count, _)) in seg_counts {
            *global_counts.entry(key.clone()).or_insert(0) += count;
            if !sub_aggs.is_empty()
                && let Some(docs) = seg_docs.remove(&key)
            {
                let per_seg = global_docs
                    .entry(key)
                    .or_insert_with(|| vec![Vec::new(); segments.len()]);
                per_seg[seg_idx].extend(docs);
            }
        }
    }

    let mut entries: Vec<(String, u64)> = global_counts.into_iter().collect();
    entries.sort_by(|a, b| compare_cells((&a.0, a.1), (&b.0, b.1)));
    entries.truncate(size);

    let mut buckets = Vec::with_capacity(entries.len());
    for (key, doc_count) in entries {
        let sub_res = if !sub_aggs.is_empty()
            && let Some(mut per_seg) = global_docs.remove(&key)
        {
            for docs in &mut per_seg {
                docs.sort_unstable();
                docs.dedup();
            }
            run_doc_list_sub_aggs(sub_aggs, segments, sec, ctx, &per_seg)?
        } else {
            BTreeMap::new()
        };
        buckets.push(GeoGridBucket {
            key,
            doc_count,
            sub_aggs: sub_res,
        });
    }

    Ok(GeoGridResult { buckets })
}

/// Executes a `geohash_grid` spatial bucket aggregation.
pub fn execute_geohash_grid_agg<F>(
    spec: &GeohashGridSpec,
    sub_aggs: &AggTree,
    segments: &[Arc<dyn SegmentReader>],
    sec: &SecurityContext,
    ctx: AggContext<'_>,
    tracker: &mut AggMemoryTracker<'_>,
    fill_mask: &mut F,
) -> QuorixResult<GeoGridResult>
where
    F: FnMut(usize, u32, &mut SelectionMask),
{
    let prec = spec.precision;
    execute_geo_grid_common(
        &spec.field,
        spec.size,
        spec.bounds,
        move |lat, lon| encode_geohash(lat, lon, prec),
        sub_aggs,
        segments,
        sec,
        ctx,
        tracker,
        fill_mask,
    )
}

/// Executes a `geotile_grid` spatial bucket aggregation.
pub fn execute_geotile_grid_agg<F>(
    spec: &GeotileGridSpec,
    sub_aggs: &AggTree,
    segments: &[Arc<dyn SegmentReader>],
    sec: &SecurityContext,
    ctx: AggContext<'_>,
    tracker: &mut AggMemoryTracker<'_>,
    fill_mask: &mut F,
) -> QuorixResult<GeoGridResult>
where
    F: FnMut(usize, u32, &mut SelectionMask),
{
    let prec = spec.precision;
    execute_geo_grid_common(
        &spec.field,
        spec.size,
        spec.bounds,
        move |lat, lon| encode_geotile(lat, lon, prec),
        sub_aggs,
        segments,
        sec,
        ctx,
        tracker,
        fill_mask,
    )
}

/// Executes a `geohex_grid` spatial bucket aggregation.
pub fn execute_geohex_grid_agg<F>(
    spec: &GeohexGridSpec,
    sub_aggs: &AggTree,
    segments: &[Arc<dyn SegmentReader>],
    sec: &SecurityContext,
    ctx: AggContext<'_>,
    tracker: &mut AggMemoryTracker<'_>,
    fill_mask: &mut F,
) -> QuorixResult<GeoGridResult>
where
    F: FnMut(usize, u32, &mut SelectionMask),
{
    let prec = spec.precision;
    execute_geo_grid_common(
        &spec.field,
        spec.size,
        spec.bounds,
        move |lat, lon| encode_geohex(lat, lon, prec),
        sub_aggs,
        segments,
        sec,
        ctx,
        tracker,
        fill_mask,
    )
}

/// Executes `sub_aggs` restricted to the sorted per-segment `doc_id` lists.
pub(crate) fn run_doc_list_sub_aggs(
    sub_aggs: &AggTree,
    segments: &[Arc<dyn SegmentReader>],
    sec: &SecurityContext,
    ctx: AggContext<'_>,
    per_seg_docs: &[Vec<u32>],
) -> QuorixResult<BTreeMap<String, AggResult>> {
    let mut cursors: Vec<MonotonicDocCursor<'_>> = per_seg_docs
        .iter()
        .map(|docs| MonotonicDocCursor::new(docs))
        .collect();
    execute_sub_aggs(sub_aggs, segments, sec, ctx, |seg_idx, base_doc, m| {
        if let Some(cursor) = cursors.get_mut(seg_idx) {
            cursor.fill_window(base_doc, m);
        }
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn geohash_precision_12_uses_signed_long_order() {
        assert_eq!(
            compare_cells(("81b2gkkn4z55", 1), ("xcz8us7yjphg", 1)),
            std::cmp::Ordering::Less
        );
        assert_eq!(
            compare_cells(("xcz8u", 1), ("81b2g", 1)),
            std::cmp::Ordering::Less
        );
    }
}
